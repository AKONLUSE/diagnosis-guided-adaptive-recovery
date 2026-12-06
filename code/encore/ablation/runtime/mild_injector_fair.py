from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


class FairDisturbance:
    def __init__(self, robot, kind: str, seed: int, out_dir: Path) -> None:
        self.robot = robot
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.out = out_dir
        self.step = 0
        self.fired = False
        self.drift_left = 0
        self.drift_dir = None
        self.origin: dict[str, np.ndarray] = {}
        self._scan_free_joints()
        self._record("armed", kind=kind, seed=seed, objects=len(self.objs))

    def _sim(self):
        return self.robot.env.env.sim

    def _scan_free_joints(self) -> None:
        sim = self._sim()
        m = sim.model
        self.objs = {}
        for j in range(m.njnt):
            if int(m.jnt_type[j]) != 0:
                continue
            name = m.body(m.jnt_bodyid[j]).name
            if "robot" in name or name in ("world", "floor", "table", "root"):
                continue
            adr = int(m.jnt_qposadr[j])
            dadr = int(m.jnt_dofadr[j])
            q = sim.data.qpos[adr:adr + 3].copy()
            self.objs[name] = dict(adr=adr, dadr=dadr, q0=q.copy())
            self.origin[name] = q.copy()

    def _eef(self) -> np.ndarray:
        return np.asarray(self.robot.obs["robot0_eef_pos"], dtype=float)

    def _gripper_closed(self) -> bool:
        g = np.asarray(self.robot.obs["robot0_gripper_qpos"], dtype=float)
        return bool(np.mean(g) < 0.040)

    def _held_object(self):
        sim = self._sim()
        for name, info in self.objs.items():
            z = float(sim.data.qpos[info["adr"] + 2])
            if z > float(info["q0"][2]) + 0.05 and self._gripper_closed():
                return name, info
        return None

    def _nearest_object(self, exclude=()):
        sim = self._sim()
        eef = self._eef()
        best, bd = None, 1e9
        for name, info in self.objs.items():
            if name in exclude:
                continue
            q = sim.data.qpos[info["adr"]:info["adr"] + 3]
            d = float(np.linalg.norm(np.asarray(q[:2]) - eef[:2]))
            if d < bd:
                best, bd = name, d
        return best

    def _teleport(self, info, xyz, zero_vel=True) -> None:
        sim = self._sim()
        a = info["adr"]
        sim.data.qpos[a:a + 3] = xyz
        if zero_vel:
            d = info["dadr"]
            sim.data.qvel[d:d + 6] = 0.0
        sim.forward()

    def _impulse(self, info, v3) -> None:
        sim = self._sim()
        d = info["dadr"]
        sim.data.qvel[d:d + 3] += v3
        sim.forward()

    def _arm_noise(self, scale=0.15) -> None:
        sim = self._sim()
        sim.data.qpos[:7] += self.rng.uniform(-scale, scale, size=7)
        sim.data.qvel[:7] = 0.0
        sim.forward()

    def on_step(self) -> None:
        self.step += 1
        k = self.kind
        if k == "grasp_slip":
            if self.fired:
                return
            _min_s = int(os.environ.get('FAIR_DISTURB_MIN_STEP', '60'))
            if _min_s <= self.step <= 500 and self.step % 5 == 0:
                held = self._held_object()
                if held:
                    name, info = held
                    drop = float(self.rng.uniform(0.03, 0.05))
                    lat = self.rng.uniform(-0.02, 0.02, size=2)
                    q = self._sim().data.qpos[info["adr"]:info["adr"] + 3].copy()
                    tgt = q + np.array([lat[0], lat[1], -drop])
                    self._teleport(info, tgt)
                    self.fired = True
                    self._record("grasp_slip", obj=name, drop_m=round(drop, 3),
                                 xy_m=np.round(lat, 3).tolist(), step=self.step)
        elif k == "target_xy_offset":
            if self.fired or self.step != 30:
                return
            name = self._nearest_object()
            if name:
                info = self.objs[name]
                ang = float(self.rng.uniform(0, 2 * np.pi))
                r = float(self.rng.uniform(0.06, 0.10))
                q = self._sim().data.qpos[info["adr"]:info["adr"] + 3].copy()
                tgt = q + np.array([r * np.cos(ang), r * np.sin(ang), 0.0])
                tgt[0] = float(np.clip(tgt[0], -0.35, 0.35))
                tgt[1] = float(np.clip(tgt[1], -0.35, 0.35))
                self._teleport(info, tgt)
                self.fired = True
                self._record("target_xy_offset", obj=name, r_m=round(r, 3),
                             step=self.step)
        elif k == "target_slow_drift":
            if self.drift_dir is None and self.step == 20:
                name = self._nearest_object()
                if name:
                    ang = float(self.rng.uniform(0, 2 * np.pi))
                    self.drift_dir = np.array(
                        [np.cos(ang), np.sin(ang), 0.0]) * float(
                        os.environ.get("FAIR_DRIFT_MM", "1")) * 0.001
                    self.drift_name = name
                    self.drift_left = int(
                        os.environ.get("FAIR_DRIFT_STEPS", "60"))
                    self._record("target_slow_drift_start", obj=name, step=self.step)
            if self.drift_left > 0:
                info = self.objs[self.drift_name]
                q = self._sim().data.qpos[info["adr"]:info["adr"] + 3].copy()
                tgt = np.clip(q + self.drift_dir, [-0.35, -0.35, q[2] - 1e-9],
                              [0.35, 0.35, q[2] + 1e-9])
                self._teleport(info, tgt, zero_vel=True)
                self.drift_left -= 1
                if self.drift_left == 0:
                    self._record("target_slow_drift_end", step=self.step)
        elif k == "retrieve":
            if self.fired:
                return
            if self.step >= 80 and self.step % 5 == 0:
                sim = self._sim()
                for name, info in self.objs.items():
                    q = sim.data.qpos[info["adr"]:info["adr"] + 3]
                    if float(np.linalg.norm(q[:2] - info["q0"][:2])) > 0.08:
                        if self._held_object() and self._held_object()[0] == name:
                            self._teleport(info, info["q0"])
                            self.fired = True
                            self._record("retrieve", obj=name, step=self.step)
                            break
        elif k == "arm_retract":
            if self.fired:
                return
            trigger = int(self.rng.integers(30, 150))
            if self.step == trigger:
                self._arm_noise(scale=float(
                    os.environ.get("FAIR_AR_SCALE", "0.15")))
                self.fired = True
                self._record("arm_retract", step=self.step)
        elif k == "object_bump":
            if self.fired or self.step != 40:
                return
            near = self._nearest_object()
            if os.environ.get("FAIR_BUMP_TARGET", "0") == "1" and near:
                others = [near]
            else:
                others = [n for n in self.objs if n != near]
            if others:
                name = str(self.rng.choice(others))
                ang = float(self.rng.uniform(0, 2 * np.pi))
                v = float(self.rng.uniform(
                    float(os.environ.get("FAIR_BUMP_V_LO", "0.3")),
                    float(os.environ.get("FAIR_BUMP_V_HI", "0.6"))))
                self._impulse(self.objs[name],
                              np.array([v * np.cos(ang), v * np.sin(ang), 0.0]))
                self.fired = True
                self._record("object_bump", obj=name, v=round(v, 2), step=self.step)
        elif k == "target_tipover":
            if self.fired or self.step != 40:
                return
            name = self._nearest_object()
            if name:
                info = self.objs[name]
                sim = self._sim()
                a = info["adr"]
                az = float(self.rng.uniform(0, 2 * np.pi))
                deg = float(os.environ.get("FAIR_TIP_DEG", "90"))
                th = float(np.radians(deg))
                axv = np.array([np.cos(az), np.sin(az), 0.0])
                qR = np.concatenate([[np.cos(th / 2.0)], np.sin(th / 2.0) * axv])
                q0 = sim.data.qpos[a + 3:a + 7].copy()
                wn = qR[0] * q0[0] - float(np.dot(qR[1:], q0[1:]))
                vn = qR[0] * q0[1:] + q0[0] * qR[1:] + np.cross(qR[1:], q0[1:])
                qn = np.concatenate([[wn], vn])
                qn /= np.linalg.norm(qn)
                sim.data.qpos[a + 3:a + 7] = qn
                sim.data.qpos[a + 2] += 0.03
                d = info["dadr"]
                sim.data.qvel[d:d + 6] = 0.0
                sim.forward()
                self.fired = True
                self._record("target_tipover", obj=name, deg=deg,
                             az=round(az, 2), step=self.step)

    def _record(self, event: str, **kw) -> None:
        row = dict(event=event, t=round(time.time(), 3), episode_step=self.step, **kw)
        with (self.out / "disturbance.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def install(robot, kind: str, seed: int, out_dir: Path):
        d = FairDisturbance(robot, kind, seed, out_dir)
        orig = robot._step_env

        def hooked(delta_pos, delta_rot=None):
            try:
                d.on_step()
            except Exception as e:
                d._record("injector_error", error=repr(e)[:200])
            return orig(delta_pos, delta_rot)

        robot._step_env = hooked
        return d
