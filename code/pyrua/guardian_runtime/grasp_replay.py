

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


MOVE_SECONDS = .6
MAX_MOVE_STEPS = 72
MIN_RESERVE = 150


def select_approach(history, start, close):
    rows = [row for row in history
            if row.get('tool') == 'measured_native_motion'
            and max(start, close['step']-40) <= row['end_step'] < close['step']]
    close_xyz = np.asarray(close['xyz'], float)
    rows = [row for row in rows
            if .015 <= np.linalg.norm(np.asarray(row['actual_eef'])-close_xyz) <= .18]
    if not rows:
        return []
    path = [(rows[0]['actual_eef'], rows[0]['actual_rotation'])]
    if len(rows) >= 3:
        row = rows[len(rows)//2]
        if np.linalg.norm(np.asarray(row['actual_eef'])-path[0][0]) >= .015:
            path.append((row['actual_eef'],row['actual_rotation']))
    path.append((close['xyz'],close['rotation']))
    return path


def match_translation(original, candidates):
    from recovery_agent.evidence_verifier import geometry, color_signature, color_distance, sample_points

    points = original['clean_points']
    reference = geometry(points)
    colors = color_signature(original['clean_colors'])
    source = sample_points(points)
    matches = []
    for candidate in candidates:
        cloud = candidate['clean_points']
        current = geometry(cloud)
        delta = current['center']-reference['center']
        delta[2] = current['lo'][2]-reference['lo'][2]
        if np.linalg.norm(delta[:2]) > .22 or abs(delta[2]) > .035:
            continue
        extent = np.maximum(reference['extent'],current['extent'])
        if np.any(np.abs(reference['extent']-current['extent']) > np.maximum(.018,.30*extent)):
            continue
        anisotropic = max(reference['eigenvalues'][0],current['eigenvalues'][0]) > 1e-6 and any(
            g['eigenvalues'][0] > 1.8*g['eigenvalues'][1] for g in (reference,current))
        if anisotropic and abs(np.dot(reference['axes'][:,0],current['axes'][:,0])) < np.cos(np.deg2rad(15)):
            continue
        target = sample_points(cloud)
        translated = source+delta
        residual = max(float(np.quantile(cKDTree(target).query(translated)[0],.7)),
                       float(np.quantile(cKDTree(translated).query(target)[0],.7)))
        color = color_distance(colors,color_signature(candidate['clean_colors']))
        if residual <= .012 and color <= .40:
            matches.append((residual+.02*color,delta,current))
    matches.sort(key=lambda match:match[0])
    if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<.004):
        return None
    return matches[0][1:]


def make_plan(clip, robot, query, folder, *, clean_frame=None, clean_step=0):
    from guardian_runtime.local_target import (
        MIN_SUPPORT_CLEARANCE, bind_initial_source, bind_pick_source, reference_cloud,
        reobserve_pick_source, saved_frame, shape_fit,
    )
    from guardian_runtime.terminal_relations import placement_roles
    from recovery_agent.evidence_verifier import geometry

    roles = placement_roles(getattr(robot, 'task_language', ''))
    if clip is None:
        if clean_frame is None or roles is None:
            return dict(reason='NO_ORIGINAL_PICK_CLIP')
        reference = bind_initial_source(saved_frame(clean_frame), roles, folder/'initial',
                                        clean_step, robot.table_z)
        if reference is None:
            return dict(reason='NO_ORIGINAL_PICK_CLIP')
    else:
        close = clip.get('close_xyz')
        if close is None:
            close = clip['path'][-1][0]
        query = roles['target_query'] if roles else query
        before_path = clip.get('before_frame')
        before = saved_frame(before_path or clip['frame'])
        clean = saved_frame(clean_frame) if clean_frame is not None else before
        reference = bind_pick_source(clean, before, close, query, folder/'recorded',
                                     clip.get('before_step', clip['close_step']), robot.table_z)
        if reference is None and before_path is not None:
            
            
            reference = bind_pick_source(clean, saved_frame(clip['frame']), close, query,
                                         folder/'close', clip['close_step'], robot.table_z)
        if reference is None:
            return dict(reason='RECORDED_TARGET_UNBOUND')

    recorded = reference['recorded']
    current = reobserve_pick_source(reference, robot.capture('cam_high'), robot.sim_steps,
                                   folder/'current', robot.table_z)
    if current is None:
        return dict(reason='CURRENT_IDENTITY_OR_POSE_UNCERTAIN', binding=reference['method'])
    target, support, code = current
    provenance = 'INITIAL_INSTRUCTION' if clip is None else reference['method']
    locked = dict(binding='ENCORE_'+provenance+'_'+code, native_step=int(robot.sim_steps),
                  target_fit=shape_fit(target['points'], target['colors'], support),
                  target_reference=reference_cloud(recorded['points'], recorded['colors']))
    shape = geometry(target['points'])
    gap = robot.get_gripper()['width_m']
    eef = np.asarray(robot.get_cartesian(), float)
    if .003 < gap < .070 and np.linalg.norm(shape['center']-eef) < .10:
        return dict(reason='POSSIBLE_CURRENT_HOLD', **locked)

    if clip is None or not clip['path']:
        return dict(reason='NO_ORIGINAL_APPROACH', **locked)
    match = match_translation(
        dict(clean_points=recorded['points'], clean_colors=recorded['colors']),
        [dict(clean_points=target['points'], clean_colors=target['colors'])])
    if match is None or locked['target_fit'] is None:
        return dict(reason='CURRENT_IDENTITY_OR_POSE_UNCERTAIN', **locked)
    delta, shape = match
    if reference['method'] == 'COMPONENT':
        delta[2] = 0.  
    path = [((np.asarray(xyz)+delta).tolist(), rot) for xyz, rot in clip['path']]
    floor = max(float(robot.table_z), support) + MIN_SUPPORT_CLEARANCE
    if any(xyz[2] < floor for xyz, _ in path):
        return dict(reason='REPLAY_BELOW_SUPPORT', **locked)
    return dict(path=path, center=shape['center'].tolist(), top=float(shape['hi'][2]),
                delta=delta.tolist(), close_step=clip['close_step'],
                observation_query=reference['query'], **locked)


class NativeServo:
    
    def __init__(self, primitive, gripper):
        self.primitive = primitive
        self.gripper = gripper
        self.sim_steps = 0

    def get_cartesian(self, arm='arm'):
        return self.primitive._last_obs_eef_pos

    def get_tool_rotation(self, arm='arm'):
        return Rotation.from_rotvec(self.primitive._last_obs['states'][3:6]).as_matrix()

    def _step_env(self, translation, rotation):
        from recovery_agent.errors import AgentPhysicalStop
        env = self.primitive.env
        if env.episode_terminated or env.episode_truncated:
            raise AgentPhysicalStop('ENVIRONMENT_TERMINATED')
        self.primitive._step_env(np.r_[translation,rotation,self.gripper].astype(np.float32))
        self.sim_steps += 1


def servo_waypoint(primitive, xyz, rotation, gripper, tolerance, manager=None):
    from recovery_agent.checked_motion import checked_move

    def move(prim, target, **options):
        servo = NativeServo(prim,options['gripper'])
        return checked_move(servo,target,rotation,seconds=MOVE_SECONDS,
                            control=dict(position_tolerance_m=tolerance,rotation_tolerance_rad=.10,
                                         max_translation_step_m=.02))

    options = dict(gripper=gripper,max_steps=MAX_MOVE_STEPS,tol=tolerance)
    result = move(primitive,xyz,**options) if manager is None else manager.motion(move,xyz,options)
    servo = NativeServo(primitive,gripper)
    achieved = np.asarray(servo.get_cartesian(),float)
    error = float(np.linalg.norm(achieved-np.asarray(xyz,float)))
    angular = None if rotation is None else float(Rotation.from_matrix(
        np.asarray(rotation,float)@servo.get_tool_rotation().T).magnitude())
    report = dict(position_error_m=error,rotation_error_rad=angular,
                  native_steps=result.get('native_steps',result.get('steps_used')),
                  controller_status=result.get('status'),avoidance=result.get('avoidance'))
    ok = error <= tolerance and (angular is None or angular <= .10) and not (
        primitive.env.episode_terminated or primitive.env.episode_truncated)
    return ok,report


def execute(guardian, plan, *, manager=None):
    from guardian_runtime.local_recovery import lift_evidence, point

    path = plan['path']
    budget = (len(path)+3)*MAX_MOVE_STEPS + 12 + MIN_RESERVE
    if plan['horizon']-guardian._steps() < budget or guardian._steps()!=plan['native_step']:
        return 'STALE_OR_INSUFFICIENT_BUDGET'
    prim = guardian.prim
    start = point(guardian.eef())
    if start is None:
        return 'EEF_UNOBSERVABLE'

    def leg(xyz, rot, grip, phase, tolerance=.012):
        reached, report = servo_waypoint(prim,xyz,rot,grip,tolerance,manager)
        guardian._log('GRASP_REPLAY_CHECKPOINT',phase=phase,reached=reached,
                      native_step=guardian._steps(),**report)
        return reached

    prim.set_gripper(gripper=-1.,steps=4)
    achieved = point(guardian.eef())
    if achieved is None or guardian.terminated():
        return 'OPEN_POSE_UNAVAILABLE'
    clearance = max(achieved[2],plan['top']+.09,path[0][0][2])
    if clearance-achieved[2] > .012 and not leg(
            [achieved[0],achieved[1],clearance],None,-1.,'clearance'):
        return 'REPLAY_CLEARANCE_NOT_REACHED'
    first, rotation = path[0]
    if not leg([first[0],first[1],clearance],rotation,-1.,'hover'):
        return 'REPLAY_HOVER_NOT_REACHED'
    for i,(xyz,rotation) in enumerate(path):
        closing = i==len(path)-1
        if not leg(xyz,rotation,-1.,'close_pose' if closing else 'approach',
                   tolerance=.006 if closing else .012):
            return 'REPLAY_APPROACH_NOT_REACHED'
    from guardian_runtime.local_target import observe_hold, refresh_transport_reference
    fit = plan.get('target_fit')
    tool_before = point(guardian.eef())
    if tool_before is None:
        return 'REPLAY_TARGET_UNOBSERVABLE'
    if fit is not None:
        close_check = observe_hold(guardian,fit,tool_before,path[-1][1],lifting=False)
        if not close_check['verified']:
            return 'REPLAY_TARGET_UNOBSERVABLE'
        tool_before = np.asarray(close_check['tool'])
    else:
        before = guardian._seg_target()
        if before is None or point(before.center) is None:
            return 'REPLAY_TARGET_UNOBSERVABLE'
        if np.linalg.norm(np.asarray(before.center)-plan['center'])>.03:
            return 'REPLAY_TARGET_MOVED'
    close_step = guardian._steps()
    prim.set_gripper(gripper=1.,steps=8)
    lift = (tool_before+[0.,0.,.075]).tolist()
    if not leg(lift,path[-1][1],1.,'lift'):
        return after_close_failure(guardian,'REPLAY_LIFT_NOT_REACHED')
    if fit is not None:
        report = observe_hold(guardian,fit,tool_before,close_check['rotation'],lifting=True)
        verified = report.pop('verified')
        reason = report.pop('reason')
        metrics = {key:value for key,value in report.items()
                   if key not in ('tool','rotation','native_step')}
    else:
        after = guardian._seg_target()
        verified,reason,metrics = lift_evidence(guardian,before,tool_before,after,point(guardian.eef()),
                                               following_tolerance=.020)
    guardian._log('GRASP_REPLAY_LIFT',verified=verified,reason=reason,
                  native_step=guardian._steps(),**metrics)
    if verified:
        guardian.hold_verified = True
        guardian.pick_fail_streak = 0
        if fit is not None:
            refresh_transport_reference(guardian,fit,close_check['rotation'],close_step,report)
        else:
            guardian.target_before = after
        return 'VERIFIED'
    return after_close_failure(guardian,reason)


def after_close_failure(guardian, reason):
    gap = guardian.gap()
    if gap is None or not np.isfinite(gap) or guardian.limits.finger_empty < gap < guardian.limits.finger_open:
        return 'REPLAY_HOLD_UNCERTAIN'
    return reason
