
from functools import wraps
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
import json
import os
import sys

import numpy as np

from .common import read_json, write_json
from .gt_state import goal_entities
from .native import robot_element_ids

WORK = Path(__file__).resolve().parents[1]
POSE_INPUTS = WORK/'reference/encore_extra_pose'
POSE = 'object_pose_change'
DRIFT = 'target_slow_drift'
KINDS = ('object_bump', DRIFT, POSE, 'arm_retract')
source = WORK/'reference/bridge/runtime/bridge_disturb_base.py'
module_spec = spec_from_file_location('_encore_extra_fair', source)
source_module = module_from_spec(module_spec)
module_spec.loader.exec_module(source_module)


def task_binding(parsed, kind, seed, suite, task, bddl_file):
    pose = None
    reason = None
    if kind == POSE:
        pose = read_json(POSE_INPUTS/'bindings.json').get(f'{suite}:{task}')
        if pose is None or not bddl_file or Path(bddl_file).name != pose['bddl']:
            reason = 'NO_FROZEN_ENCORE_POSE_CASE'
    elif kind == 'object_bump':
        if sum(len(names) for names in parsed.get('objects', {}).values()) < 2:
            reason = 'INSUFFICIENT_SCENE_OBJECTS'
    binding = dict(kind=kind, seed=int(seed), applicable=reason is None, reason=reason,
                   target=pose['moved_token'] if pose else None, pose=pose,
                   trigger='encore-before-native-action')
    if kind == DRIFT:
        objects = sorted({name for names in parsed.get('objects', {}).values() for name in names})
        source = goal_entities(parsed.get('goal_state', []), 'source')
        movable = [name for name in objects if any(ref == name or ref.startswith(name + '_') for ref in source)]
        if not objects:
            binding.update(applicable=False, reason='INSUFFICIENT_SCENE_OBJECTS')
        else:
            
            
            binding.update(target=(movable or objects)[0],
                           target_selection='task_source' if movable else 'fixed_scene_object')
    return binding


def sync_shadow(live, shadow):
    import mujoco
    model = live.model._model
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, live.data._data, state, spec)
    mujoco.mj_setState(model, shadow.data._data, state, spec)
    shadow.forward()


def contacts(sim):
    values = {}
    for contact in sim.data.contact[:sim.data.ncon]:
        pair = tuple(sorted((int(contact.geom1), int(contact.geom2))))
        values[pair] = min(values.get(pair, float('inf')), float(contact.dist))
    return values


def legal_contacts(sim, prior, robot_geoms):
    for pair, gap in contacts(sim).items():
        old_gap = prior.get(pair, 0.)
        if gap < -.001 and gap < old_gap-.001:
            return False
        if pair not in prior and gap < 0 and any(g in robot_geoms for g in pair):
            return False
    return True


class ScopedFair(source_module.FairDisturbance):
    def __init__(self, robot, config, out):
        self.records = []
        self.total_drift = np.zeros(3)
        self.bump_origin = None
        self.bump_body = None
        self.bump_motion = 0.
        self.bump_samples = 0
        super().__init__(robot, config['kind'], config['seed'], out)
        sim = self._sim()
        self.shadow = type(sim)(sim.model._model)
        self.robot_geoms = set(robot_element_ids(sim.model, 'geom'))
        self.arm_ids = [sim.model.joint_name2id(n) for n in robot.env.env.robots[0].robot_joints]
        assert len(self.arm_ids) == 7 and len(set(self.arm_ids)) == 7
        knobs = {'FAIR_DRIFT_MM':'1','FAIR_DRIFT_STEPS':'60','FAIR_BUMP_TARGET':'0',
                 'FAIR_BUMP_V_LO':'0.3','FAIR_BUMP_V_HI':'0.6','FAIR_AR_SCALE':'0.15'}
        if any(os.environ.get(k,v) != v for k,v in knobs.items()):
            raise ValueError('UNEXPECTED_ENCORE_DOSE_OVERRIDE')
        if self.kind == 'object_bump' and len(self.objs) < 2:
            raise ValueError('INSUFFICIENT_NATIVE_FREE_OBJECTS')
        self.fixed_drift_body = None
        if self.kind == DRIFT:
            target = config.get('target')
            if target is None:
                
                
                self.fixed_drift_body = super()._nearest_object()
            else:
                matches = [name for name in (target, target + '_main') if name in self.objs]
                if len(matches) == 1:
                    self.fixed_drift_body = matches[0]
            if self.fixed_drift_body is None:
                raise ValueError('DRIFT_TARGET_NOT_UNIQUE_NATIVE_FREE_BODY')

    def _nearest_object(self, exclude=()):
        if self.kind == DRIFT:
            return self.fixed_drift_body if self.fixed_drift_body not in exclude else None
        return super()._nearest_object(exclude)

    def _scan_free_joints(self):
        super()._scan_free_joints()
        m = self._sim().model
        for j in range(m.njnt):
            if m.jnt_type[j] != 0:
                continue
            body = int(m.jnt_bodyid[j])
            name = m.body_id2name(body)
            if name in self.objs:
                info = self.objs[name]
                info.update(dof=int(m.jnt_dofadr[j]), body=body, name=name)
                bodies = {body}
                for b in range(body+1,m.nbody):
                    if int(m.body_parentid[b]) in bodies:
                        bodies.add(b)
                info['geoms'] = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies}

    def _record(self, event, **kwargs):
        with (self.out/'encore_source_events.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event, native_step=self.step, **kwargs))+'\n')

    def _log_write(self, op, accepted, **data):
        record = dict(operation=op, native_step=self.step, applied=accepted, **data)
        self.records.append(record)
        with (self.out/'encore_extra_writes.jsonl').open('a') as f:
            f.write(json.dumps(record, allow_nan=False)+'\n')

    def _write_scoped(self, qidx, q, vidx, v, *, arm=False, object_info=None, preview_bump=False):
        sim = self._sim()
        live = sim.data
        shadow = self.shadow
        before_q, before_v, before_time = live.qpos.copy(), live.qvel.copy(), float(live.time)
        prior = contacts(sim)
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            return 'NONFINITE_CANDIDATE'
        if object_info is not None:
            geoms = object_info['geoms']
            if any(g1 in geoms and g2 in self.robot_geoms or g2 in geoms and g1 in self.robot_geoms
                   for (g1,g2), gap in prior.items() if gap <= 0):
                return 'OBJECT_IN_ROBOT_CONTACT'
        sync_shadow(sim,shadow)
        shadow.data.qvel[vidx] = v
        checks = (.2,.4,.6,.8,1.) if arm else (1.,)
        for fraction in checks:
            shadow.data.qpos[qidx] = before_q[qidx]+fraction*(q-before_q[qidx])
            shadow.forward()
            if not legal_contacts(shadow,prior,self.robot_geoms):
                return 'CANDIDATE_CONTACT_REJECTED'
            if arm:
                eef = shadow.data.site_xpos[shadow.model.site_name2id('gripper0_grip_site')]
                if not (abs(eef[0]) <= .45 and abs(eef[1]) <= .45 and -.02 <= eef[2] <= 1.30):
                    return 'ARM_WORKSPACE_REJECTED'
        if preview_bump:
            n = max(1,round(.05/float(shadow.model.opt.timestep)))
            for _ in range(n):
                shadow.step()
            xyz = shadow.data.qpos[object_info['adr']:object_info['adr']+3]
            if (not np.isfinite(xyz).all() or np.any(np.abs(xyz[:2])>.50)
                    or xyz[2] < before_q[object_info['adr']+2]-.025
                    or not legal_contacts(shadow,prior,self.robot_geoms)):
                return 'BUMP_PREVIEW_REJECTED'
        live.qpos[qidx] = q
        live.qvel[vidx] = v
        sim.forward()
        expected_q, expected_v = before_q.copy(), before_v.copy()
        expected_q[qidx], expected_v[vidx] = q, v
        if not (np.array_equal(live.qpos,expected_q) and np.array_equal(live.qvel,expected_v)
                and float(live.time)==before_time):
            raise RuntimeError('UNSCOPED_DISTURBANCE_WRITE')
        return None

    def _impulse(self, info, v3):
        data = self._sim().data
        dof = np.arange(info['dof'],info['dof']+3)
        base = data.qpos[info['adr']:info['adr']+3].copy()
        reason = self._write_scoped(np.empty(0,int),np.empty(0),dof,data.qvel[dof]+v3,
                                    object_info=info,preview_bump=True)
        self._log_write('impulse',reason is None,target=info['name'],delta_v_m_s=v3.tolist(),
                        dof_indices=dof.tolist(),reason=reason,scoped=reason is None)
        if reason is None:
            self.bump_origin, self.bump_body = base, info

    def _teleport(self, info, xyz, zero_vel=True):
        data = self._sim().data
        pos = np.arange(info['adr'],info['adr']+3)
        dof = np.arange(info['dof'],info['dof']+6)
        delta = xyz-data.qpos[pos]
        reason = 'ZERO_OR_OUTSIDE_DRIFT' if np.linalg.norm(delta)> .00100001 or np.linalg.norm(delta)<1e-8 else None
        if reason is None:
            reason = self._write_scoped(pos,xyz,dof,np.zeros(6),object_info=info)
        self._log_write('drift_increment',reason is None,target=info['name'],delta_m=delta.tolist(),
                        reason=reason,scoped=reason is None)
        if reason is None:
            self.total_drift += delta

    def _arm_noise(self, scale=.15):
        sim = self._sim()
        joints = self.arm_ids
        pos, dof = np.asarray(sim.model.jnt_qposadr[joints]),np.asarray(sim.model.jnt_dofadr[joints])
        delta = self.rng.uniform(-scale,scale,size=7)
        q = sim.data.qpos[pos]+delta
        limits = sim.model.jnt_range[joints]
        reason = 'JOINT_RANGE_REJECTED' if np.any((q<limits[:,0]) | (q>limits[:,1])) else None
        site = sim.model.site_name2id('gripper0_grip_site')
        before = sim.data.site_xpos[site].copy()
        if reason is None:
            reason = self._write_scoped(pos,q,dof,np.zeros(7),arm=True)
        shift = float(np.linalg.norm(sim.data.site_xpos[site]-before)) if reason is None else 0.
        self._log_write('arm_joint_offset',reason is None,joint_delta_rad=delta.tolist(),qpos_indices=pos.tolist(),
                        dof_indices=dof.tolist(),eef_shift_m=shift,reason=reason,scoped=reason is None)

    def after(self):
        if self.bump_body is not None and self.bump_samples < 5:
            a = self.bump_body['adr']
            self.bump_motion = max(self.bump_motion,float(np.linalg.norm(self._sim().data.qpos[a:a+2]-self.bump_origin[:2])))
            self.bump_samples += 1

    def summary(self):
        applied = [r for r in self.records if r['applied']]
        if self.kind == 'object_bump':
            realized = bool(applied and self.bump_motion >= .005)
        elif self.kind == DRIFT:
            realized = len(applied)==60 and np.linalg.norm(self.total_drift)>=.059
        else:
            realized = bool(applied and max(map(abs,applied[0]['joint_delta_rad']))>1e-3)
        return dict(applied=bool(applied),realized=bool(realized),attempts=len(self.records),
                    accepted_writes=len(applied),first_step=applied[0]['native_step'] if applied else None,
                    targets=sorted({r['target'] for r in applied if 'target' in r}),
                    drift_injected_xy_m=self.total_drift[:2].tolist(),bump_displacement_xy_m=self.bump_motion,
                    bump_verification_steps=self.bump_samples,
                    reason=(next((r['reason'] for r in reversed(self.records) if r['reason']),None)
                            if self.records else 'TRIGGER_NOT_REACHED'))


def pose_event(robot, config, out):
    if str(POSE_INPUTS) not in sys.path:
        sys.path.insert(0,str(POSE_INPUTS))
    from extension.pose_inject import PoseChangeEvent
    from extension.pose_scene import PoseScene
    from extension.pose_spec import PoseEventSpec, load_pose_entry
    from stability import ShadowLab

    row = config['pose']
    library = str(POSE_INPUTS/'results/pose_library_full_v4.jsonl')
    spec = PoseEventSpec(event_id='pose-'+row['asset']+'-'+row['mode'],target=row['moved_token'],
                         asset=row['asset'],mode=row['mode'],library=library,suite=row['suite'],
                         task_id=row['task_id'],seed=config['seed'])
    entry,_ = load_pose_entry(library,spec.asset,spec.mode)
    scene = PoseScene(robot.env,spec)

    class IsolatedSettle:
        def __init__(self, live):
            self.live = live
            self.shadow = type(live)(live.model._model)
            self.lab = ShadowLab(self.shadow)

        def settle(self,*args,**kwargs):
            sync_shadow(self.live,self.shadow)
            return self.lab.settle(*args,**kwargs)

    class ScopedPose(PoseChangeEvent):
        def _commit(self,cand_qpos,shadow,sweep,evidence):
            data = self.scene.data
            time = float(data.time)
            q, v, warm = data.qpos.copy(),data.qvel.copy(),data.qacc_warmstart.copy()
            a, d = self.scene.target_qadr,self.scene.target_dadr
            super()._commit(cand_qpos,shadow,sweep,evidence)
            data.qacc_warmstart[:d] = warm[:d]
            data.qacc_warmstart[d+6:] = warm[d+6:]
            q[a:a+7], v[d:d+6] = cand_qpos, 0.
            if not (np.array_equal(data.qpos,q) and np.array_equal(data.qvel,v) and float(data.time)==time):
                raise RuntimeError('UNSCOPED_POSE_WRITE')
            self.record('write_scope_verified',native_action=self.steps+1,qpos_range=[a,a+7],qvel_range=[d,d+6])

    event=ScopedPose(scene,spec,entry,out/'encore_pose_event.jsonl')
    event.lab=IsolatedSettle(scene.sim)
    return event


class Runtime:
    def __init__(self,robot,config,out):
        self.robot,self.config,self.out=robot,config,Path(out)
        self.pose = pose_event(robot,config,out) if config['kind']==POSE else None
        self.fair = None if self.pose else ScopedFair(robot,config,out)
        self.done = False
        self.final = None
        binding = dict(config, boundary='before-native-action')
        if self.fair is not None and self.fair.fixed_drift_body is not None:
            binding['resolved_target'] = self.fair.fixed_drift_body
        write_json(self.out/'unified_disturbance_binding.json', binding)
        self._summary(False)

    def before(self,action,context):
        if self.pose:
            if self.pose.steps < self.pose.spec.max_steps:
                self.pose.before_step(action)
        else:
            self.fair.on_step()

    def after(self,obs):
        if self.pose:
            self.pose.after_step(obs)
        else:
            self.fair.after()

    def _summary(self,finalized):
        if self.pose:
            result=self.pose.close() if finalized else self.pose.result
            first=result.get('first_applied_step')
            row=dict(applied=result['applied'],realized=result['realized'],
                     first_step=first+1 if first is not None else None,
                     targets=[self.pose.spec.target] if result['applied'] else [],
                     reason=result['reason'],pose_evidence=result)
        else:
            row=self.fair.summary()
        row.update(kind=self.config['kind'],disturbance_seed=self.config['seed'],finalized=finalized)
        write_json(self.out/'encore_extra_summary.json',row)
        return row

    def finish(self):
        if not self.done:
            self.final=self._summary(True)
            self.done=True


def install(robot,config,out):
    if not config['applicable']:
        raise ValueError('ENCORE_EXTRA_NOT_APPLICABLE')
    state=Runtime(robot,config,out)
    before=getattr(robot,'before_action',None)
    after=getattr(robot,'after_physics',None)
    def on_before(action,context):
        if before is not None:
            before(action,context)
        state.before(action,context)
    def on_after(obs):
        if after is not None:
            after(obs)
        state.after(obs)
    robot.before_action=on_before
    robot.after_physics=on_after
    robot._encore_extra_runtime=state
    return state


def install_finalizer():
    from . import env_server
    build=env_server.build_facade
    @wraps(build)
    def patched(*args,**kwargs):
        facade,robot=build(*args,**kwargs)
        state=getattr(robot,'_encore_extra_runtime',None)
        if state is not None:
            dispatch=facade._dispatch
            def finish(method,args,kwargs):
                if method=='env.record_finish':
                    state.finish()
                return dispatch(method,args,kwargs)
            facade._dispatch=finish
        return facade,robot
    env_server.build_facade=patched

