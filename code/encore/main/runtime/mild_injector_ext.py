from __future__ import annotations

import os
import json
from pathlib import Path
import sys

import numpy as np

from mild_injector_fair import FairDisturbance as _BaseFair
from disturbance_errors import InvalidDisturbance

EXT_MAGNITUDES = {'receptacle_relocate_06': 0.06, 'receptacle_relocate_12': 0.12}
MOVE_STEPS = 18
POSE_KIND = 'object_pose_change'


class FairDisturbance(_BaseFair):
    def __init__(self, robot, kind, seed, out_dir):
        super().__init__(robot, kind, seed, out_dir)
        self.pose_event = None
        self.pose_invalid = None
        self.pose_summary_path = Path(out_dir) / 'pose_summary.json'
        if kind == POSE_KIND:
            try:
                self._init_pose(robot, seed, out_dir)
            except Exception as exc:
                self._pose_error('pose_init_error', exc)
        if kind in EXT_MAGNITUDES:
            self.mag = EXT_MAGNITUDES[kind]
            self.rec_name = ''
            want = os.environ.get('FAIR_EXT_RECEPTACLE', '')
            if want in self.objs:
                self.rec_name = want
            elif want + '_main' in self.objs:
                self.rec_name = want + '_main'
            self.rec_left = 0
            self.rec_start = None
            self.rec_end = None
            if self.rec_name and self.rec_name in self.objs:
                self._record('ext_armed', receptacle=self.rec_name,
                             magnitude_m=self.mag, in_scene=True)
            else:
                self._record('ext_armed', receptacle=self.rec_name,
                             magnitude_m=self.mag, in_scene=False,
                             scanned=sorted(self.objs.keys()))

    def _body_id(self, name):
        sim = self._sim()
        for b in range(sim.model.nbody):
            if sim.model.body(b).name == name:
                return b
        return -1

    def _target_xy_offset_safe(self):
        if self.fired or self.step != 30:
            return
        want = os.environ.get('FAIR_EXT_TARGET', '')
        name = ''
        for cand in (want, want + '_main'):
            if cand in self.objs:
                name = cand
                break
        if not name:
            self.fired = True
            self._record('target_xy_offset_skipped',
                         reason='TARGET_UNRESOLVED', requested=want)
            return
        sim = self._sim()
        info = self.objs[name]
        q0 = sim.data.qpos[info['adr']:info['adr'] + 3].copy()
        eef = self._eef()
        bid = self._body_id(name)
        others = [n for n in self.objs if n != name]
        for attempt in range(8):
            ang = float(self.rng.uniform(0, 2 * np.pi))
            r = float(self.rng.uniform(0.06, 0.10))
            tgt = q0 + np.array([r * np.cos(ang), r * np.sin(ang), 0.0])
            tgt[0] = float(np.clip(tgt[0], -0.35, 0.35))
            tgt[1] = float(np.clip(tgt[1], -0.35, 0.35))
            actual_m = float(np.linalg.norm(tgt[:2] - q0[:2]))
            if not (0.05 <= actual_m <= 0.12):
                continue
            eef_dist = float(np.linalg.norm(tgt[:2] - eef[:2]))
            if eef_dist < 0.10:
                continue
            mind = 1e9
            for n in others:
                a = self.objs[n]['adr']
                q = sim.data.qpos[a:a + 3]
                mind = min(mind, float(np.linalg.norm(tgt[:2] - q[:2])))
            if mind < 0.07:
                continue
            old = sim.data.qpos[info['adr']:info['adr'] + 3].copy()
            old_vel = sim.data.qvel[info['dadr']:info['dadr'] + 6].copy()
            sim.data.qpos[info['adr']:info['adr'] + 3] = tgt
            sim.data.qvel[info['dadr']:info['dadr'] + 6] = 0.0
            sim.forward()
            bad = False
            for ci in range(sim.data.ncon):
                c = sim.data.contact[ci]
                b1 = int(sim.model.geom_bodyid[int(c.geom1)])
                b2 = int(sim.model.geom_bodyid[int(c.geom2)])
                if bid != b1 and bid != b2:
                    continue
                oname = sim.model.body(b2 if bid == b1 else b1).name
                if oname == 'floor' or oname.startswith('table') or oname == 'world':
                    continue
                if float(c.dist) < -0.005:
                    bad = True
                    break
            if bad:
                sim.data.qpos[info['adr']:info['adr'] + 3] = old
                sim.data.qvel[info['dadr']:info['dadr'] + 6] = old_vel
                sim.forward()
                continue
            self.fired = True
            self._record('target_xy_offset', obj=name, r_m=round(r, 3),
                         actual_m=round(actual_m, 3),
                         target_xy=[round(float(v), 4) for v in tgt[:2]],
                         step=self.step, attempt=attempt, safe=True,
                         eef_dist=round(eef_dist, 3),
                         min_obj_dist=round(mind, 3))
            return
        self.fired = True
        self._record('target_xy_offset_skipped',
                     reason='NO_SAFE_CANDIDATE', requested=want)

    def _init_pose(self, robot, seed, out_dir):
        pkg = os.environ.get('FAIR_POSE_PKG') or os.environ.get('DIMURE_POSE_ROOT')
        if not pkg:
            raise RuntimeError('Configure the external pose extension with FAIR_POSE_PKG')
        if pkg not in sys.path:
            sys.path.insert(0, pkg)
        from extension.pose_inject import PoseChangeEvent
        from extension.pose_scene import PoseScene
        from extension.pose_spec import PoseEventSpec, load_pose_entry

        library = os.environ['FAIR_POSE_LIBRARY']
        asset = os.environ['FAIR_POSE_ASSET']
        mode = os.environ['FAIR_POSE_MODE']
        target = os.environ.get('FAIR_POSE_TARGET') or asset
        suite = os.environ.get('FAIR_POSE_SUITE', '')
        task_id = int(os.environ.get('FAIR_POSE_TASK_ID', '-1'))
        start_step = int(os.environ.get('FAIR_POSE_START_STEP', '20'))

        inner = robot.env.env
        names = list(getattr(inner, 'objects_dict', {}))
        if target not in names:
            for cand in (target + '_main', target):
                if cand in names:
                    target = cand
                    break
            else:
                hits = [n for n in names if n.startswith(asset)]
                if hits:
                    target = hits[0]
        self._record('pose_target_resolved', requested=os.environ.get('FAIR_POSE_TARGET'),
                     resolved=target, objects=names)

        spec = PoseEventSpec(
            event_id='pose-%s-%s' % (asset, mode), target=target, asset=asset,
            mode=mode, library=library, suite=suite or 'libero_object',
            task_id=task_id, seed=seed, start_step=start_step, max_steps=520)
        entry, line = load_pose_entry(library, asset, mode)
        self.pose_scene = PoseScene(robot.env, spec)
        log_path = Path(out_dir) / ('pose_event_%d.jsonl' % seed)
        self.pose_event = PoseChangeEvent(self.pose_scene, spec, entry, log_path)
        self._record('pose_armed', target=target, asset=asset, mode=mode,
                     library_row=line, candidate=self.pose_event.cand_label,
                     start_step=start_step, log=str(log_path))

    def _pose_error(self, stage, exc):
        self._record(stage, error=repr(exc)[:300])
        self.pose_invalid = dict(valid=False, status=stage, error=f'{type(exc).__name__}: {exc}')
        summary = self.finish_pose('INVALID_DISTURBANCE')
        raise InvalidDisturbance(summary) from exc

    def finish_pose(self, reason='EPISODE_ENDED'):
        result = dict(valid=True)
        if self.pose_event is not None:
            try:
                result.update(self.pose_event.close(reason))
            except Exception as exc:
                self.pose_invalid = self.pose_invalid or dict(
                    valid=False, status='pose_close_error', error=f'{type(exc).__name__}: {exc}')
                self.pose_event.log.close()
        else:
            result.update(applied=False, realized=False)
        result.update(self.pose_invalid or {})
        self.pose_summary_path.write_text(json.dumps(result, indent=2)+'\n')
        return result

    def after_step(self):
        if self.kind == POSE_KIND and self.pose_event is not None:
            try:
                self.pose_event.after_step(None)
            except Exception as exc:
                self._pose_error('pose_after_error', exc)

    def on_step(self):
        k = self.kind
        if k == 'target_xy_offset':
            self.step += 1
            self._target_xy_offset_safe()
            return
        if k not in EXT_MAGNITUDES and k != POSE_KIND:
            super().on_step()
            return
        if k == POSE_KIND:
            self.step += 1
            if self.pose_event is not None:
                try:
                    self.pose_event.before_step(np.zeros(7))
                except Exception as exc:
                    self._pose_error('pose_before_error', exc)
            return
        self.step += 1
        sim = self._sim()
        if self.rec_left > 0:
            info = self.objs[self.rec_name]
            a = info['adr']
            idx = MOVE_STEPS - self.rec_left + 1
            tgt = self.rec_start.copy()
            tgt[0] = float(np.clip(self.rec_start[0] + self.mag * idx / MOVE_STEPS,
                                   -0.35, 0.35))
            sim.data.qpos[a:a + 3] = tgt
            d = info['dadr']
            sim.data.qvel[d:d + 6] = 0.0
            sim.forward()
            self.rec_left -= 1
            if self.rec_left == 0:
                end = np.asarray(sim.data.qpos[a:a + 3]).copy()
                err = float(np.linalg.norm(end[:2] - self.rec_end[:2]))
                self._record('ext_move_end', endpoint_error_m=round(err, 4),
                             realized=bool(err <= 0.01), step=self.step)
            return
        if self.fired or self.step < 20 or (self.step - 20) % 10:
            return
        held = self._held_object()
        if os.environ.get('FAIR_EXT_DEBUG'):
            rinfo0 = self.objs.get(self.rec_name)
            rq0 = self._sim().data.qpos[rinfo0['adr']:rinfo0['adr'] + 3] if rinfo0 else None
            self._record('ext_check', step=self.step,
                         held=held[0] if held else None,
                         transport_xy=None if not held else round(float(np.linalg.norm(
                             self._sim().data.qpos[held[1]['adr']:held[1]['adr'] + 3][:2] - held[1]['q0'][:2])), 3),
                         eef_to_rec=None if rq0 is None else round(float(np.linalg.norm(rq0[:2] - self._eef()[:2])), 3))
        if not held:
            return
        name, info = held
        q = sim.data.qpos[info['adr']:info['adr'] + 3]
        if float(np.linalg.norm(q[:2] - info['q0'][:2])) < 0.04:
            return
        rinfo = self.objs.get(self.rec_name)
        if rinfo is None:
            return
        rq = sim.data.qpos[rinfo['adr']:rinfo['adr'] + 3]
        if float(np.linalg.norm(rq[:2] - self._eef()[:2])) < 0.15:
            return
        self.rec_start = rq.copy()
        self.rec_end = self.rec_start.copy()
        self.rec_end[0] = float(np.clip(self.rec_start[0] + self.mag, -0.35, 0.35))
        self.rec_left = MOVE_STEPS
        self.fired = True
        self._record('ext_trigger', held=name, receptacle=self.rec_name,
                     magnitude_m=self.mag, step=self.step)

    @staticmethod
    def install(robot, kind: str, seed: int, out_dir: Path):
        d = FairDisturbance(robot, kind, seed, out_dir)
        d._record('injector_protocol', protocol='mild_disturb_dofaddr_collisionrollback_v2_20261031',
                  base_file=str(Path(sys.modules[_BaseFair.__module__].__file__).resolve()),
                  extension_file=str(Path(__file__).resolve()),
                  qpos_address='jnt_qposadr', velocity_address='jnt_dofadr',
                  collision_rejection='restore_target_qpos_xyz_and_qvel_six')
        orig = robot._step_env
        if kind == POSE_KIND:
            robot._pose_injector = d
            def hooked(delta_pos, delta_rot=None):
                if d.pose_invalid is not None:
                    raise InvalidDisturbance(d.finish_pose('INVALID_DISTURBANCE'))
                d.on_step()
                result = orig(delta_pos, delta_rot)
                d.after_step()
                return result
        else:
            def hooked(delta_pos, delta_rot=None):
                try:
                    d.on_step()
                except Exception as e:
                    d._record('injector_error', error=repr(e)[:200])
                return orig(delta_pos, delta_rot)
        robot._step_env = hooked
        return d
