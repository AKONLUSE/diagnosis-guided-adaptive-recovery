

import math
import os

import mujoco
import numpy as np

PROTOCOL = "encore_target_contact_bump_v1_20261109"
CHECK_STEPS = (12, 16, 20)
SPEEDS = (0.35, 0.5, 0.65, 0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4)
WINDOW_S = 0.48
MIN_TARGET_XY_M = 0.008
MAX_TARGET_XY_M = 0.12
XY_LIMIT_M = 0.35
Z_LIMIT_M = 0.035
MIN_EEF_XY_M = 0.10
MIN_NORMAL_N = 0.10
MAX_PENETRATION_M = 0.005


def integration_state(model, data):
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def resolve(objects, requested):
    return next((x for x in (requested, requested + "_main") if x in objects), None)


class PairMonitor:
    def __init__(self, model, data, objects, collider, target, owners):
        self.model = model
        self.names = (collider, target)
        self.objects = objects
        self.owners = owners
        self.start = {n: self.position(data, n).copy() for n in self.names}
        self.started = float(data.time)
        self.first_contact = None
        self.peak = 0.0
        self.force = np.zeros(6)

    def position(self, data, name):
        i = self.objects[name]["adr"]
        return data.qpos[i:i + 3]

    def check(self, data):
        for name in self.names:
            pos = self.position(data, name)
            if not np.isfinite(pos).all():
                return "NONFINITE_STATE"
            if np.max(np.abs(pos[:2])) > XY_LIMIT_M:
                return "WORKSPACE_BOUNDARY"
            if abs(float(pos[2] - self.start[name][2])) > Z_LIMIT_M:
                return "HEIGHT_CHANGE"
        target = self.names[1]
        dxy = float(np.linalg.norm(self.position(data, target)[:2] - self.start[target][:2]))
        self.peak = max(self.peak, dxy)
        if self.peak > MAX_TARGET_XY_M:
            return "TARGET_TRAVEL_LIMIT"
        for i in range(int(data.ncon)):
            c = data.contact[i]
            if min(int(c.geom1), int(c.geom2)) < 0:
                continue
            bodies = tuple(int(self.model.geom_bodyid[int(g)]) for g in (c.geom1, c.geom2))
            roles = tuple(self.owners[b] for b in bodies)
            active = [j for j, name in enumerate(roles) if name in self.names]
            if not active or c.dist > 0.001:
                continue
            if c.dist < -MAX_PENETRATION_M:
                return "PENETRATION_LIMIT"
            mujoco.mj_contactForce(self.model, data, i, self.force)
            normal = float(self.force[0])
            if normal < MIN_NORMAL_N:
                continue
            if len(active) == 2:
                if roles[0] != roles[1] and self.first_contact is None:
                    self.first_contact = dict(elapsed_s=float(data.time) - self.started,
                                              normal_force_n=normal)
                continue
            j = 1 - active[0]
            name = self.model.body(bodies[j]).name.lower()
            if "robot" in name or "gripper" in name or "mount" in name:
                return "ROBOT_CONTACT"
            if roles[j] is not None:
                return "THIRD_OBJECT_CONTACT"
            if abs(float(c.frame[2])) < 0.70:
                return "FIXTURE_SIDE_CONTACT"
        return None

    def verified(self, failure):
        return failure is None and self.first_contact is not None and self.peak >= MIN_TARGET_XY_M


def body_owners(model, objects):
    roots = {int(model.body(name).id): name for name in objects}
    owners = []
    for body in range(model.nbody):
        n = body
        while n and n not in roots:
            n = int(model.body_parentid[n])
        owners.append(roots.get(n))
    return owners


def preview(model, live, scratch, objects, collider, target, owners, vector):
    mujoco.mj_copyData(scratch, model, live)
    check = PairMonitor(model, scratch, objects, collider, target, owners)
    i = objects[collider]["dadr"]
    scratch.qvel[i:i + 3] += vector
    for _ in range(math.ceil(WINDOW_S / model.opt.timestep)):
        mujoco.mj_step(model, scratch)
        failure = check.check(scratch)
        if failure:
            return None, failure
    if not check.verified(None):
        return None, "TARGET_MOTION_BELOW_MIN" if check.first_contact else "NO_TARGET_CONTACT"
    return dict(contact=check.first_contact, target_peak_xy_m=check.peak), None


def observe_live(fair, sim, check, collider, target):
    original_step = sim.step
    data = sim.data._data
    recorded = False

    def tracked_step(*args, **kwargs):
        nonlocal recorded
        result = original_step(*args, **kwargs)
        failure = check.check(data)
        if check.first_contact and not recorded:
            fair._record("target_bump_contact", collider=collider, target=target, **check.first_contact)
            recorded = True
        if failure or float(data.time) - check.started >= WINDOW_S:
            if failure:
                i = fair.objs[collider]["dadr"]
                data.qvel[i:i + 2] = 0.0
            sim.step = original_step
            fair._record("target_bump_end", collider=collider, target=target,
                         hit=bool(check.first_contact), safe=failure is None,
                         realized=check.verified(failure), reason=failure,
                         target_peak_xy_m=check.peak,
                         measured_s=float(data.time) - check.started)
        return result

    sim.step = tracked_step


def on_step(fair):
    fair.step += 1
    if fair.fired or fair.step not in CHECK_STEPS:
        return
    objects = fair.objs
    want = os.environ.get("FAIR_EXT_TARGET", "")
    target = resolve(objects, want)
    if target is None:
        fair.fired = True
        fair._record("target_bump_skipped", reason="TARGET_UNRESOLVED", requested=want)
        return
    receiver = resolve(objects, os.environ.get("FAIR_EXT_RECEPTACLE", ""))
    sim = fair._sim()
    model, data = sim.model._model, sim.data._data
    def xyz(name):
        j = objects[name]["adr"]
        return data.qpos[j:j + 3].copy()
    target_xyz = xyz(target)
    eef = fair._eef()
    if (abs(float(target_xyz[2] - objects[target]["q0"][2])) > 0.025
            or float(np.linalg.norm(target_xyz[:2] - eef[:2])) < MIN_EEF_XY_M):
        fair._record("target_bump_screen", reason="TARGET_LIFT_OR_TOOL_NEAR", target=target)
        return
    options = sorted((float(np.linalg.norm(xyz(n)[:2] - target_xyz[:2])), n)
                     for n in objects if n not in (target, receiver))
    before = integration_state(model, data)
    scratch = mujoco.MjData(model)
    owners = body_owners(model, objects)
    screened = []
    for rank, (distance, collider) in enumerate(options, 1):
        current = xyz(collider)
        i = objects[collider]["dadr"]
        if (distance < 0.015 or np.linalg.norm(current[:2] - eef[:2]) < MIN_EEF_XY_M
                or abs(float(current[2] - objects[collider]["q0"][2])) > 0.025
                or np.linalg.norm(data.qvel[i:i + 3]) > 0.12):
            screened.append(dict(collider=collider, distance_m=distance, reason="UNSAFE_START"))
            continue
        direction = np.r_[(target_xyz[:2] - current[:2]) / distance, 0.]
        rejected = {}
        for speed in SPEEDS:
            vector = direction * speed
            proof, failure = preview(model, data, scratch, objects, collider, target, owners, vector)
            if proof is None:
                rejected[failure] = rejected.get(failure, 0) + 1
                continue
            assert np.array_equal(before, integration_state(model, data)), "preview changed live simulator state"
            check = PairMonitor(model, data, objects, collider, target, owners)
            fair._impulse(objects[collider], vector)
            fair.fired = True
            fair._record("object_bump", obj=collider, target=target, receiver=receiver,
                         collider_rank=rank, distance_m=distance, target_xyz=target_xyz.tolist(),
                         collider_xyz=current.tolist(), velocity_delta_mps=vector.tolist(),
                         v=speed, step=fair.step, preview=proof, rejected_nearer=screened,
                         rejected_speeds=rejected, preview_state_unchanged=True)
            observe_live(fair, sim, check, collider, target)
            return
        screened.append(dict(collider=collider, distance_m=distance, reasons=rejected))
    assert np.array_equal(before, integration_state(model, data)), "preview changed live simulator state"
    fair._record("target_bump_screen", reason="NO_SAFE_COLLIDER", target=target, screened=screened)

