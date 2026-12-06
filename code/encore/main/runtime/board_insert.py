import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from board_contract import validate_spec

BODY = 'encore_floating_board_fixture'
GEOM = 'encore_floating_board_geom'
PARK = [0., 0., -5.]
CLEARANCE_M = .002
LEAD_CANDIDATES = (0, 5, 10, 20, 40, 60)
DEFAULT_LEAD_STEPS = 60


def load_spec(path):
    return validate_spec(json.loads(Path(path).read_text()))


def fixture_xml(xml, size):
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    if world is None or root.find(f'.//body[@name="{BODY}"]') is not None:
        raise ValueError('board requires one fresh worldbody')
    body = ET.SubElement(world, 'body', name=BODY, mocap='true', pos='0 0 -5')
    ET.SubElement(body, 'geom', name=GEOM, type='box', size=' '.join(str(v/2) for v in size),
                  rgba='1 .28 .04 1', group='1', contype='1', conaffinity='1')
    return ET.tostring(root, encoding='unicode')


class BoardInjector:
    def __init__(self, robot, spec, out):
        import mujoco
        self.mj, self.robot, self.spec = mujoco, robot, validate_spec(spec)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sim = robot.env.env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        self.geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, GEOM)
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, BODY)
        if self.geom < 0 or body < 0 or self.model.body_mocapid[body] < 0:
            raise ValueError('board fixture missing')
        self.mocap = int(self.model.body_mocapid[body])
        if not np.array_equal(self.model.geom_size[self.geom], np.asarray(spec['size_m'])/2):
            raise ValueError('board fixture size mismatch')
        self.physical = [g for g in range(self.model.ngeom) if g != self.geom and (
            int(self.model.geom_contype[self.geom]) & int(self.model.geom_conaffinity[g]) or
            int(self.model.geom_contype[g]) & int(self.model.geom_conaffinity[self.geom]))]
        self.probe = mujoco.MjData(self.model)
        self.state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(self.model, self.state_type))
        self.initial_step = int(robot.sim_steps)
        self.lead_steps = int(os.environ.get('DIMURE_BOARD_LEAD_STEPS', str(DEFAULT_LEAD_STEPS)))
        if self.lead_steps not in LEAD_CANDIDATES:
            raise ValueError('unsupported board lead')
        self.audit_only = os.environ.get('DIMURE_BOARD_AUDIT_ONLY', '0') == '1'
        self.start_step = max(1, self.spec['insert_step'] - self.lead_steps)
        self.last_attempt_step, self.attempt_count = None, 0
        self.active, self.closed, self.attempted, self.inserted = True, False, False, False
        self.status, self.reason = 'ARMED', None
        self.actual_step = self.actual_sim_step = self.first_contact_step = None
        self.contact_samples, self.max_contact_force_n = 0, 0.
        self.last_contact_time = None
        self.events = (self.out/'disturbance.jsonl').open('a')
        self.contacts = (self.out/'board_contacts.jsonl').open('w')
        self.audit = (self.out/'board_clearance_audit.jsonl').open('w') if self.audit_only else None
        self.original_steps = {}
        initial = dict(sim_steps=self.initial_step, time_s=float(self.data.time),
            qpos=self.data.qpos.tolist(), qvel=self.data.qvel.tolist(),
            body_pos=self.model.body_pos.tolist(), body_quat=self.model.body_quat.tolist(),
            mocap_pos=self.data.mocap_pos.tolist(), mocap_quat=self.data.mocap_quat.tolist())
        (self.out/'board_initial_state.json').write_text(json.dumps(initial, allow_nan=False)+'\n')
        self.event('BOARD_ARMED', spec=spec, initial_sim_step=self.initial_step)
        self.save()

    def event(self, event, **fields):
        self.events.write(json.dumps(dict(event=event, kind='board_insert',
            episode_step=int(self.robot.sim_steps)-self.initial_step,
            sim_steps=int(self.robot.sim_steps), **fields), allow_nan=False)+'\n')
        self.events.flush()

    def summary(self):
        return dict(status=self.status, reason=self.reason, inserted=self.inserted,
            planned_insert_step=self.spec['insert_step'], actual_insert_step=self.actual_step,
            actual_insert_sim_step=self.actual_sim_step, initial_sim_step=self.initial_step,
            attempted=self.attempted, contact_seen=self.contact_samples > 0,
            lead_steps=self.lead_steps, window_start_step=self.start_step,
            attempt_count=self.attempt_count, audit_only=self.audit_only,
            first_contact_step=self.first_contact_step, contact_samples=self.contact_samples,
            max_contact_force_n=self.max_contact_force_n, contact_sampling='physics_step',
            clearance_m=CLEARANCE_M)

    def save(self):
        path = self.out/'board_summary.json'
        pending = path.with_suffix('.tmp')
        pending.write_text(json.dumps(self.summary(), indent=2, allow_nan=False)+'\n')
        pending.replace(path)

    def clearance(self):
        self.mj.mj_getState(self.model, self.data, self.state, self.state_type)
        self.mj.mj_setState(self.model, self.probe, self.state, self.state_type)
        self.probe.mocap_pos[self.mocap] = self.spec['position_m']
        self.probe.mocap_quat[self.mocap] = self.spec['quat_wxyz']
        self.mj.mj_forward(self.model, self.probe)
        return [dict(geom=g, distance_m=float(distance)) for g in self.physical
                if (distance := self.mj.mj_geomDistance(
                    self.model, self.probe, self.geom, g, CLEARANCE_M, None)) < CLEARANCE_M]

    def before_step(self):
        if not self.active or self.inserted or self.status in ('REJECTED', 'NOT_INSERTED', 'ERROR'):
            return
        if self.robot.terminated:
            self.stop('ENVIRONMENT_TERMINATED')
            return
        budget = getattr(self.robot, '_episode_step_budget', None)
        if budget is not None:
            limit = budget.native_horizon if budget.phase_start is None else budget.total_horizon
            if self.robot.sim_steps >= limit:
                self.stop('BUDGET_EXHAUSTED')
                return
        step = int(self.robot.sim_steps)-self.initial_step+1
        start = max(1, self.spec['insert_step'] - max(LEAD_CANDIDATES)) if self.audit_only else self.start_step
        if step < start:
            return
        if step > self.spec['insert_step']:
            if not self.audit_only:
                self.status, self.reason = 'NOT_INSERTED', 'STEP_MISSED'
                self.save()
            return
        if step == self.last_attempt_step:
            return
        self.last_attempt_step = step
        overlaps = self.clearance()
        if self.audit_only:
            self.audit.write(json.dumps(dict(step=step, clear=not overlaps, overlaps=overlaps))+'\n')
            self.audit.flush()
            return
        self.attempted = True
        self.attempt_count += 1
        if overlaps:
            self.event('BOARD_ATTEMPT_REJECTED', overlaps=overlaps, attempt_step=step,
                       planned_step=self.spec['insert_step'])
            if step == self.spec['insert_step']:
                self.status, self.reason = 'REJECTED', 'INSUFFICIENT_CLEARANCE'
                self.event('BOARD_REJECTED', overlaps=overlaps, planned_step=step)
        else:
            self.data.mocap_pos[self.mocap] = self.spec['position_m']
            self.data.mocap_quat[self.mocap] = self.spec['quat_wxyz']
            self.mj.mj_forward(self.model, self.data)
            self.inserted, self.status = True, 'INSERTED'
            self.actual_step = step
            self.actual_sim_step = int(self.robot.sim_steps)
            self.event('BOARD_INSERTED', insert_step=step,
                       affects_next_sim_step=self.actual_sim_step+1, spec=self.spec)
        self.save()

    def audit_contacts(self):
        if not self.active or not self.inserted or self.last_contact_time == float(self.data.time):
            return
        self.last_contact_time = float(self.data.time)
        contacts = []
        for index in range(self.data.ncon):
            c = self.data.contact[index]
            if self.geom not in (c.geom1, c.geom2) or c.efc_address < 0:
                continue
            force = np.zeros(6)
            self.mj.mj_contactForce(self.model, self.data, index, force)
            value = abs(float(force[0]))
            if value < .1:
                continue
            other = int(c.geom2 if c.geom1 == self.geom else c.geom1)
            body = int(self.model.geom_bodyid[other])
            contacts.append(dict(body=self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_BODY, body),
                                 normal_force_n=value))
            self.max_contact_force_n = max(self.max_contact_force_n, value)
        if contacts:
            step = int(self.robot.sim_steps)-self.initial_step+1
            self.first_contact_step = step if self.first_contact_step is None else self.first_contact_step
            self.contact_samples += 1
            self.contacts.write(json.dumps(dict(time_s=float(self.data.time), episode_step=step,
                                               contacts=contacts))+'\n')

    def stop(self, reason='PROGRAM_ENDED'):
        if not self.active:
            return
        self.active = False
        if self.audit_only:
            self.status, self.reason = 'AUDIT_COMPLETE', reason
        elif not self.inserted and self.status not in ('REJECTED', 'ERROR', 'NOT_INSERTED'):
            budget = getattr(self.robot, '_episode_step_budget', None)
            if self.robot.terminated:
                reason = 'ENVIRONMENT_TERMINATED'
            elif budget is not None and self.robot.sim_steps >= (
                    budget.native_horizon if budget.phase_start is None else budget.total_horizon):
                reason = 'BUDGET_EXHAUSTED'
            self.status, self.reason = 'NOT_INSERTED', reason
        self.event('BOARD_FINISHED', **self.summary())
        self.contacts.flush()
        if self.audit is not None:
            self.audit.flush()
        self.save()

    def close(self):
        if self.closed:
            return
        self.stop('EPISODE_CLOSED')
        for name, original in self.original_steps.items():
            setattr(self.sim, name, original)
        self.events.close()
        self.contacts.close()
        if self.audit is not None:
            self.audit.close()
        self.closed = True


def install(robot, spec, out):
    injector = BoardInjector(robot, spec, out)
    robot._board_injector = injector
    original_step, original_shutdown = robot._step_env, robot.shutdown

    def step(*args, **kwargs):
        try:
            injector.before_step()
        except Exception as exc:
            injector.attempted = True
            injector.status, injector.reason = 'ERROR', type(exc).__name__ + ': ' + str(exc)
            injector.stop('INJECTOR_ERROR')
            raise
        return original_step(*args, **kwargs)

    def shutdown():
        try:
            injector.close()
        finally:
            original_shutdown()

    robot._step_env, robot.shutdown = step, shutdown
    for name in ('step', 'step2'):
        if not callable(getattr(injector.sim, name, None)):
            continue
        original = getattr(injector.sim, name)
        injector.original_steps[name] = original
        def physics_step(*args, _original=original, **kwargs):
            result = _original(*args, **kwargs)
            injector.audit_contacts()
            return result
        setattr(injector.sim, name, physics_step)
    return injector
