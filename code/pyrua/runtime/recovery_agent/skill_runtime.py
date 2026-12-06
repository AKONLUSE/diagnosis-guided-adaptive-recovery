
import copy
import json
import numpy as np
from .execution_supervisor import ActionPostconditionFailed
from .plan_state import PlanState,SKILLS


def json_record(value):
    
    def plain(item):
        if isinstance(item,np.ndarray):return plain(item.tolist())
        if isinstance(item,np.generic):return plain(item.item())
        if isinstance(item,dict):return {key:plain(v) for key,v in item.items()}
        if isinstance(item,(tuple,list)):return [plain(v) for v in item]
        if item is None or isinstance(item,(str,bool,int,float)):return item
        raise TypeError('unsupported skill record value: '+type(item).__name__)
    result=plain(value)
    json.dumps(result,allow_nan=False)
    return result


class SkillRuntime:
    def __init__(self,api):
        self.api=api;self.plan=PlanState();self.events=[];self.active=None

    def replace(self,steps,reason='model replacement'):
        return self.plan.replace(steps,reason)

    def run_next(self):
        if any(s['status']=='FAILED' for s in self.plan.steps):
            raise ValueError('failed plan requires replacement before continuing')
        step=self.plan.next()
        if step is None:raise ValueError('no pending skill; reobserve or replace plan')
        step['status']='RUNNING'
        try:
            result=self.execute(step['skill'],**step['args'])
            step['status']='DONE';step['result']=result
            return result
        except Exception:
            step['status']='FAILED'
            for s in self.plan.steps:
                if s['status']=='PENDING':s['status']='INVALIDATED'
            raise

    def execute(self,name,**args):
        if name not in SKILLS:raise ValueError('unknown recovery skill')
        if self.active is not None:raise ValueError('nested physical skills unavailable')
        before=self.api.verify();start=int(self.api.steps())
        event=dict(skill=name,args=json_record(args),start_step=start,status='RUNNING',effect_verified=False)
        self.events.append(event);self.active=name
        try:
            method=getattr(self,'_'+name)
            result=method(**args)
            after=self.api.verify()
            effect=self._effect(name,before,after,start)
            event.update(status='SUCCEEDED' if effect else 'EFFECT_UNVERIFIED',
                         effect_verified=bool(effect),result=json_record(result),
                         holding=json_record(after.get('holding')),completion_verified=after.get('completion_verified',False))
            if name in ('regrasp','close_lift','verify_hold') and not effect:
                self._fail('GRASP_EFFECT_UNVERIFIED','Close/lift ran but the original target did not verifiably follow. Remeasure before carry.')
        except Exception as exc:
            event.update(status='FAILED',error=str(exc)[:1800])
            raise
        finally:
            event['end_step']=int(self.api.steps());self.active=None
            self.api._g._log('[SKILL_RUNTIME] '+json.dumps(event,allow_nan=False))
        return copy.deepcopy(event)

    def _effect(self,name,before,after,start):
        if name in ('regrasp','close_lift','verify_hold'):
            return self.api._attachment.status=='CONFIRMED'
        if name=='carry':return self.api._attachment.status=='CONFIRMED' and self.api.steps()>start
        if name in ('place','release_verify'):return bool(after.get('completion_verified',False))
        if name in ('retreat','contact_escape'):
            post=(self.api._last_motion or {}).get('postcondition',{})
            return bool(post.get('reached') and post.get('actual_displacement_m',0)>=.005)
        return False

    def _fail(self,code,instruction):
        raise ActionPostconditionFailed(dict(code=code,reached=False,instruction=instruction))

    def _observe(self,camera=None,xyz=None):
        if xyz is not None:self.api.move(xyz,profile='approach',seconds=.5)
        if camera is not None:self.api.capture(str(camera))
        return self.api.verify()

    def _verify_hold(self,direction=None,distance=.02):
        distance=float(distance)
        if not .016<=distance<=.024:raise ValueError('attachment probe must be 16 to 24 mm')
        if not self.api._g.api.closed_command:raise ValueError('attachment probe requires closed fingers')
        direction=np.asarray([0.,0.,1.] if direction is None else direction,float)
        if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-6:
            raise ValueError('finite observed probe direction required')
        target=np.asarray(self.api.eef())+distance*direction/np.linalg.norm(direction)
        self.api.move(target,rotation=self.api.tool_rotation(),seconds=.4,profile='lift')
        return self.api.verify()

    def _regrasp(self,target_id=None,candidate_index=None,width_m=0.,lift_m=.06):
        if self.api._attachment.snapshot()['possible']:
            self._fail('CARGO_POSSIBLY_HELD','Preserve possible cargo. Observe or carry before choosing a new grasp.')
        summary=self.api.grasp_candidate_summary()
        selected=target_id or summary.get('selected_target_id')
        candidates=[c for c in summary['candidates'] if c.get('target_id')==selected and c.get('xyz') is not None]
        if not candidates:raise ValueError('no measured grasp candidate: refine source mask or supply a measured close_lift pose')
        candidate=candidates[0 if candidate_index is None else int(candidate_index)]
        p=np.asarray(candidate['xyz'],float);r=np.asarray(candidate['rotation'],float)
        hover=np.asarray(candidate.get('approach_xyz',p+[0.,0.,.10]),float)
        
        current=np.asarray(self.api.eef(),float)
        safe=max(float(hover[2]),float(current[2]),float(self.api._table)+.14)
        if float(self.api.gripper().get('width_m',0))<.07:self.api.grip(.08)
        if current[2]<safe-.006:self.api.move([current[0],current[1],safe],seconds=.4,profile='approach')
        self.api.move([hover[0],hover[1],safe],rotation=r,seconds=.6,profile='approach')
        self.api.move(p,rotation=r,seconds=.5,profile='approach')
        return self._close_lift(width_m=width_m,lift_m=lift_m)

    def _close_lift(self,width_m=0.,lift_m=.06,xyz=None,rotation=None,accept_contact=False,target_id=None):
        lift_m=float(lift_m)
        if not .03<=lift_m<=.12:raise ValueError('lift must be 3 to 12 cm')
        if xyz is not None:self.api.move(xyz,rotation=rotation,seconds=.4,profile='approach')
        self.api.grip(float(width_m),intent='grasp_contact' if accept_contact else 'grasp',target_id=target_id)
        p=np.asarray(self.api.eef());p[2]+=lift_m
        self.api.move(p,rotation=self.api.tool_rotation(),seconds=.5,profile='lift')
        return self.api.verify()

    def _carry(self,xyz=None,object_xyz=None,rotation=None,seconds=.8):
        self.api.verify()
        if not self.api._attachment.snapshot()['carry_allowed']:
            self._fail('HOLD_NOT_VERIFIED','Obtain fresh object-motion evidence before carry; keep the current grip while inspecting.')
        if (xyz is None)==(object_xyz is None):raise ValueError('carry requires exactly one of TCP xyz or object_xyz')
        r=np.asarray(self.api.tool_rotation() if rotation is None else rotation,float)
        p=np.asarray(xyz,float) if xyz is not None else np.asarray(object_xyz,float)-self.api._attachment.offset_world(r)
        self._transit(p,r,float(seconds))
        return self.api.verify()

    def _transit(self,target,rotation,seconds):
        current=np.asarray(self.api.eef(),float)
        target=np.asarray(target,float)
        
        
        if np.linalg.norm(target[:2]-current[:2])>.02 and abs(target[2]-current[2])>.008:
            corner=(np.r_[current[:2],target[2]] if target[2]>current[2]
                    else np.r_[target[:2],current[2]])
            self.api.move(corner,rotation=rotation,seconds=max(.5,seconds/2),profile='carry')
        self.api.move(target,rotation=rotation,seconds=seconds,profile='carry')

    def _place(self,object_xy=None,surface_z=None,release=True):
        evidence=self.api.verify()
        if not self.api._attachment.snapshot()['carry_allowed']:
            self._fail('HOLD_NOT_VERIFIED','Placement requires measured cargo. Reobserve or regrasp first.')
        placement=evidence.get('placement') or {}
        center=placement.get('receiver_center')
        floor=placement.get('visible_central_surface_z') if surface_z is None else float(surface_z)
        if center is None or floor is None:raise ValueError('receiver support is unknown; measure it before place')
        xy=np.asarray(center[:2] if object_xy is None else object_xy,float)
        offset=self.api._attachment.offset_world(self.api.tool_rotation())
        tool=np.asarray(self.api.eef(),float)
        if placement.get('registration_reliable') and placement.get('target_envelope_lo') is not None:
            base_offset=float(placement['target_envelope_lo'][2])-tool[2]
        else:raise ValueError('object base geometry uncertain; refine target or use a measured custom placement')
        target=np.r_[xy-offset[:2],float(floor)-base_offset+.006]
        hover=target.copy();hover[2]=max(tool[2],target[2]+.08)
        self._transit(hover,self.api.tool_rotation(),.7)
        self.api.move(target,rotation=self.api.tool_rotation(),seconds=.6,profile='placement')
        if release:return self._release_verify()
        return self.api.verify()

    def _release_verify(self):
        self.api.grip(.08)
        self.api.retreat(direction=[0.,0.,1.],distance=.03)
        self.api.settle(.1)
        return self.api.completion_status()

    def _retreat(self,direction=None,distance=.025,release_contact=False):
        return self.api.retreat(direction,distance,release_contact)

    def _contact_escape(self,directions=None,distance=.02,release_contact=True,grip_mode=None):
        distance=float(distance)
        if not .005<=distance<=.03:raise ValueError('contact escape distance must be 5 to 30 mm')
        evidence=self.api.verify()
        attachment=self.api._attachment.snapshot()
        if attachment['possible']:
            self._fail('CARGO_POSSIBLY_HELD','Contact escape cannot release possible cargo; preserve grip and inspect.')
        grip_mode=grip_mode or ('open' if release_contact else 'preserve')
        if grip_mode not in ('open','preserve','narrow'):raise ValueError('contact grip_mode must be open, preserve or narrow')
        if grip_mode=='open' and self.api._g.api.closed_command:self.api.grip(.08)
        if grip_mode=='narrow':self.api.grip(0.,intent='contact_clearance')
        current=np.asarray(self.api.eef(),float)
        if directions is None:
            directions=[]
            prior=next((np.asarray(s['xyz']) for s in reversed(self.api._motion_samples)
                        if .005<np.linalg.norm(np.asarray(s['xyz'])-current)<.12),None)
            if prior is not None:directions.append((prior-current).tolist())
            directions.extend([[0.,0.,1.]])
            failed=(self.api._last_motion or {}).get('requested')
            if failed is not None and np.linalg.norm(np.asarray(failed)-current)>.005:
                directions.append((current-np.asarray(failed)).tolist())
        if not isinstance(directions,list) or not 1<=len(directions)<=4:
            raise ValueError('supply one to four measured retreat directions')
        attempts=[]
        for direction in directions:
            try:
                self.api.retreat(direction=direction,distance=distance)
                return dict(escaped=True,attempts=attempts)
            except ActionPostconditionFailed as exc:
                attempts.append(dict(direction=direction,failure=exc.report))
        self._fail('CONTACT_ESCAPE_EXHAUSTED','Measured short escape candidates failed. Reobserve contact/reachability and choose a different approach; no escape is verified.')

    def recommendations(self,evidence):
        attachment=self.api._attachment.snapshot(self.api.eef())
        failures=list(evidence.get('contradictions',[]))
        rows=[]
        if self.api._motion_failure and not attachment['possible']:
            rows.append(dict(skill='contact_escape',when='no possible cargo and measured contact binding',
                             args=dict(distance=.02,grip_mode='narrow' if self.api.completion_status().get('task_class')=='non_transport' else 'open')))
        if attachment['carry_allowed']:
            rows.extend([dict(skill='carry',when='transport cargo with measured object/tool offset'),
                         dict(skill='place',when='receiver and source base measured')])
        elif attachment['possible']:
            rows.append(dict(skill='verify_hold',when='possible cargo has stale evidence; bounded 2 cm diagnostic motion',
                             args=dict(distance=.02)))
        else:
            rows.append(dict(skill='regrasp',when='current source candidate is measured; no cargo held'))
        if not evidence.get('completion_verified',False):
            rows.append(dict(skill='observe',when='identity/support/attachment unknown; use camera or a measured inspection pose'))
        return dict(attachment=attachment,diagnostics=failures,skills=rows,
                    plan=self.plan.snapshot(),last_skill=copy.deepcopy(self.events[-1]) if self.events else None)
