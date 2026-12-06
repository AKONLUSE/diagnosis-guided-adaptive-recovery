




from functools import wraps
import json
import os
from pathlib import Path
from types import MethodType
import numpy as np

KIND='receptacle_relocate_12'
STEPS=18


class ReceiverRelocation:
    def __init__(self,injector,robot,out):
        self.injector=injector;self.robot=robot;self.out=Path(out)
        self.phase='WAITING';self.done=False;self.finalized=False
        self.trigger_step=None;self.first_step=None;self.accepted_steps=0
        self.pose_change_steps=0;self.realized=False;self.reason=None
        self.held=None;self.magnitude=.12;self.endpoint_error=None
        self.final_xyz=None
        self.write_summary()

    def record(self,event,**fields):
        row=dict(event=event,kind=KIND,step=int(self.robot.sim_steps),
                 injector_step=int(self.injector.step),receptacle=self.injector.rec_name,**fields)
        with (self.out/'disturbance.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

    def summary(self):
        i=self.injector
        return dict(schema='receiver-relocation-scoped-v1',kind=KIND,phase=self.phase,
            finalized=self.finalized,fired=self.first_step is not None,realized=self.realized,
            reason=self.reason,trigger_step=self.trigger_step,first_step=self.first_step,
            last_native_step=int(self.robot.sim_steps),scheduled_steps=STEPS,
            accepted_steps=self.accepted_steps,pose_change_steps=self.pose_change_steps,
            remaining_steps=int(i.rec_left),target=i.target_name,receiver=i.rec_name,
            requested_magnitude_m=self.magnitude,
            start_xyz=None if i.rec_start is None else np.asarray(i.rec_start).tolist(),
            expected_end_xyz=None if i.rec_end is None else np.asarray(i.rec_end).tolist(),
            final_xyz=self.final_xyz,endpoint_error_m=self.endpoint_error,
            qpos_ownership='receiver free-joint pose only',qvel_ownership='receiver dof:dof+6 only',
            physical_steps_added=0)

    def write_summary(self):
        path=self.out/'receiver_relocation_summary.json'
        pending=path.with_suffix('.pending')
        pending.write_text(json.dumps(self.summary(),indent=2,allow_nan=False)+'\n')
        pending.replace(path)

    def end(self,reason=None):
        i=self.injector;info=i.objs[i.rec_name]
        actual=np.asarray(i.sim().data.qpos[info['adr']:info['adr']+3]).copy()
        self.final_xyz=actual.tolist()
        self.endpoint_error=None if i.rec_end is None else float(np.linalg.norm(actual[:2]-i.rec_end[:2]))
        self.realized=bool(reason is None and self.accepted_steps==STEPS and
                           self.first_step is not None and self.endpoint_error<=.01)
        self.reason=reason;self.phase='COMPLETE' if self.realized else 'REJECTED' if reason else 'INCOMPLETE'
        self.done=True;self.finalized=True;i.rec_left=0
        self.record('ext_move_end',realized=self.realized,fired=self.first_step is not None,
                    reason=reason,accepted_steps=self.accepted_steps,scheduled_steps=STEPS,
                    endpoint_error_m=self.endpoint_error,final_xyz=self.final_xyz)
        self.write_summary()

    def finish(self):
        if self.finalized:return
        if self.trigger_step is None:
            self.phase='NOT_TRIGGERED';self.reason='TRIGGER_NOT_REACHED'
            self.done=True;self.finalized=True
            self.record('receptacle_not_triggered',reason=self.reason)
            self.write_summary()
        else:self.end('EPISODE_ENDED_BEFORE_RELOCATION_COMPLETE')

    def on_receptacle(self,obs):
        i=self.injector
        if self.done:return
        if i.rec_left>0:
            info=i.objs[i.rec_name];sim=i.sim();adr,dof=info['adr'],info['dof']
            index=STEPS-i.rec_left+1
            before=np.asarray(sim.data.qpos).copy();before_vel=np.asarray(sim.data.qvel).copy()
            pose=before[adr:adr+7].copy();pose[:3]=i.rec_start
            pose[0]=float(np.clip(i.rec_start[0]+self.magnitude*index/STEPS,-.35,.35))
            
            
            accepted=bool(i.apply_pose(info,pose,zero_vel=True))
            after=np.asarray(sim.data.qpos).copy();after_vel=np.asarray(sim.data.qvel).copy()
            qp=np.ones(len(before),bool);qp[adr:adr+7]=False
            qv=np.ones(len(before_vel),bool);qv[dof:dof+6]=False
            scoped=bool(np.array_equal(before[qp],after[qp]) and np.array_equal(before_vel[qv],after_vel[qv]))
            if not scoped:
                sim.data.qpos[:]=before;sim.data.qvel[:]=before_vel;sim.forward()
                self.record('receptacle_error',reason='UNBOUND_STATE_MUTATION',move_index=index)
                self.end('UNBOUND_STATE_MUTATION')
                raise RuntimeError('RECEPTACLE_UNBOUND_STATE_MUTATION')
            delta=after[adr:adr+3]-before[adr:adr+3]
            changed=bool(np.linalg.norm(delta)>1e-12)
            self.record('ext_move_step',move_index=index,scheduled_steps=STEPS,
                        accepted=accepted,position_changed=changed,
                        before_xyz=before[adr:adr+3].tolist(),requested_xyz=pose[:3].tolist(),
                        after_xyz=after[adr:adr+3].tolist(),position_delta_m=delta.tolist(),
                        qpos_range=[adr,adr+7],qvel_dof_range=[dof,dof+6],unbound_state_unchanged=scoped)
            if not accepted:
                self.record('receptacle_skipped',reason='CONTACT_PENETRATION',move_index=index,
                            partial=self.accepted_steps>0,accepted_steps=self.accepted_steps)
                self.end('CONTACT_PENETRATION')
                return
            self.accepted_steps+=1;self.pose_change_steps+=int(changed);i.rec_left-=1
            if self.first_step is None and changed:
                self.first_step=int(self.robot.sim_steps);i.fired=True
                self.record('ext_trigger',held=self.held,magnitude_m=self.magnitude,
                            eligibility_step=self.trigger_step,move_index=index)
            audit=dict(step=int(self.robot.sim_steps),kind=KIND,role='receiver',
                object=i.rec_name,move_index=index,scheduled_steps=STEPS,
                position_changed=changed,position_delta_m=delta.tolist(),rotation_deg=0.,
                before_xyz=before[adr:adr+3].tolist(),after_xyz=after[adr:adr+3].tolist(),
                qpos_range=[adr,adr+7],qvel_dof_range=[dof,dof+6],unbound_state_unchanged=True)
            with (self.out/'disturbance_pose_audit.jsonl').open('a') as f:f.write(json.dumps(audit)+'\n')
            self.phase='MOVING'
            if i.rec_left==0:self.end()
            else:self.write_summary()
            return
        
        if i.fired or i.step<20 or (i.step-20)%10:return
        held=i.held_object(obs)
        if not held:return
        name,info=held;q=i.sim().data.qpos[info['adr']:info['adr']+3]
        if float(np.linalg.norm(q[:2]-info['q0'][:2]))<.04:return
        receiver=i.objs.get(i.rec_name)
        if receiver is None:
            self.done=True;self.finalized=True;self.phase='REJECTED';self.reason='RECEPTACLE_UNRESOLVED'
            self.record('receptacle_skipped',reason=self.reason);self.write_summary();return
        rq=i.sim().data.qpos[receiver['adr']:receiver['adr']+3]
        clearance=float(os.environ.get('DISTURB_REC_EEF_MIN','.06'))
        if float(np.linalg.norm(rq[:2]-i.obs_eef(obs)[:2]))<clearance:return
        self.magnitude=float(os.environ.get('DISTURB_REC_MAG','.12'))
        self.held=name;self.trigger_step=int(self.robot.sim_steps)
        i.rec_start=rq.copy();i.rec_end=rq.copy()
        i.rec_end[0]=float(np.clip(i.rec_start[0]+self.magnitude,-.35,.35))
        if float(np.linalg.norm(i.rec_end[:2]-i.rec_start[:2]))<=1e-12:
            self.record('receptacle_skipped',reason='WORKSPACE_CLIPPED_ZERO_DISPLACEMENT')
            self.end('WORKSPACE_CLIPPED_ZERO_DISPLACEMENT');return
        i.rec_left=STEPS;self.phase='READY'
        
        
        self.record('receptacle_ready',held=name,magnitude_m=self.magnitude,
                    expected_end_xyz=i.rec_end.tolist(),scheduled_steps=STEPS)
        self.write_summary()


def attach(injector,robot,out):
    if getattr(injector,'_receiver_relocation_runtime',None) is not None:return injector
    state=ReceiverRelocation(injector,robot,out)
    injector._receiver_relocation_runtime=state
    injector._receptacle=MethodType(lambda instance,obs:state.on_receptacle(obs),injector)
    robot._receiver_relocation_runtime=state
    return injector


def install():
    from collision_guardian import unified_disturbances,env_server
    original=unified_disturbances.install
    if not getattr(original,'_receiver_relocation_adapter',False):
        @wraps(original)
        def install_disturbance(robot,config,out):
            injector=original(robot,config,out)
            return attach(injector,robot,out) if config.get('kind')==KIND and injector is not None else injector
        install_disturbance._receiver_relocation_adapter=True
        unified_disturbances.install=install_disturbance
    original_build=env_server.build_facade
    if not getattr(original_build,'_receiver_relocation_finalizer',False):
        @wraps(original_build)
        def build_facade(*args,**kwargs):
            facade,robot=original_build(*args,**kwargs)
            state=getattr(robot,'_receiver_relocation_runtime',None)
            if state is not None:
                dispatch=facade._dispatch
                def finalizing_dispatch(method,args,kwargs):
                    if method=='env.record_finish':state.finish()
                    return dispatch(method,args,kwargs)
                facade._dispatch=finalizing_dispatch
            return facade,robot
        build_facade._receiver_relocation_finalizer=True
        env_server.build_facade=build_facade
