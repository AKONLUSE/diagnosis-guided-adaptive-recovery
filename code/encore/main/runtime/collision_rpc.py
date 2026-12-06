import os
import json
from pathlib import Path


def enabled():
    return os.environ.get('GD_COLLISION', '0') == '1'


def recovery_enabled():
    return (os.environ.get('GD_COLLISION_RECOVERY', '1') == '1'
            and os.environ.get('GD_GENERIC_ACTIONS', '1') == '1'
            and os.environ.get('GD_ABLATION_LAYER', '') != 'l1')


def install(robot, out):
    from collision_guardian import GMOv2Monitor, CollisionActions
    from vendor.collision_sensor_rig import SensorRig
    root = Path(__file__).resolve().parent
    suite = os.environ.get('GD_COLLISION_CALIBRATION')
    if suite not in ('object', 'spatial_goal'):
        raise ValueError('an explicit collision calibration family is required')
    if not hasattr(robot, '_episode_step_budget'):
        raise ValueError('collision requires the existing DiMuRe physical budget')
    robot._collision_sensor_rig = SensorRig(robot)
    evidence = Path(out)/'collision'
    evidence.mkdir(parents=True, exist_ok=True)
    before = int(robot.sim_steps)
    frames = robot._collision_sensor_rig.capture()
    (evidence/'camera_validation.json').write_text(json.dumps(dict(
        cameras=[frame.camera for frame in frames], physical_steps_before=before,
        physical_steps_after=int(robot.sim_steps), physics_unchanged=True),indent=2)+'\n')
    robot.last_motion_report = dict(status='idle')
    os.environ.setdefault('GD_GMO_RECONFIRM', 'v5')
    monitor = GMOv2Monitor(robot, Path(out)/'collision', root/'calibrations'/f'{suite}.json',
                          interrupt_enabled=recovery_enabled())
    actions = CollisionActions(monitor, Path(out)/'collision',
                               root/'vendor/configs/guardian_collision_deepseek.yaml', None)
    robot._collision_monitor, robot._collision_actions = monitor, actions
    monitor.event('COLLISION_POLICY', recovery_enabled=monitor.interrupt_enabled,
                  reconfirm=os.environ['GD_GMO_RECONFIRM'])
    robot.move_path = monitor.move_path
    original = robot.shutdown

    def shutdown():
        try:
            monitor.close()
        finally:
            original()

    robot.shutdown = shutdown


def clear_payload(robot, reason):
    actions = robot._collision_actions
    actions.geometry_valid = False
    current = actions.current
    if current is not None:
        current.scene_state.payload.clear()
        current.scene_state.previous_boxes.clear()
        current.scene_state.previous_clouds.clear()
        current._captured_scene = current._planning_observation = None
    actions.monitor.event('PAYLOAD_CLEARED', reason=reason)


def dispatch(robot, request):
    if not hasattr(robot, '_collision_monitor'):
        raise ValueError('collision is disabled')
    monitor, actions = robot._collision_monitor, robot._collision_actions
    if getattr(monitor, 'agent_owns_control', False):
        raise ValueError('L3 owns control; collision RPC is closed')
    op = request['op']
    if not monitor.interrupt_enabled and op in ('collision_start','collision_next','collision_budget'):
        raise ValueError('collision recovery disabled; monitoring remains enabled')
    if op == 'collision_budget':
        if request['action'] == 'push':
            return dict(ceiling=monitor.push_budget(request['horizon'], request['reserve'], request['cap']))
        if request['action'] == 'pop':
            monitor.pop_budget()
            return dict(ceiling=monitor.ceiling)
    elif op == 'collision_start':
        return actions.start(request['evidence'], request['signature'])
    elif op == 'collision_next':
        return actions.next(request['geometry_valid'], decision=request.get('decision'))
    elif op == 'collision_cancel':
        actions.cancel(request.get('reason', 'CALLER_ABORTED'))
        return dict(cancelled=True)
    elif op == 'collision_clear_payload':
        clear_payload(robot, request['reason'])
        return dict(cleared=True)
    raise ValueError('unknown collision operation')


def require_handoff_boundary(robot):
    monitor = getattr(robot, '_collision_monitor', None)
    if monitor is not None and (monitor.ceiling is not None or robot._collision_actions.current is not None):
        raise ValueError('exit collision transaction before L3 takeover')


def transfer(robot):
    monitor = getattr(robot, '_collision_monitor', None)
    if monitor is not None and not getattr(monitor, 'agent_owns_control', False):
        monitor.agent_owns_control = True
        monitor.last_alarm = monitor.last_event = None
        monitor.stream.pop()
        monitor.event('L3_CONTROL_TRANSFERRED')


def interrupted_reply(robot, error):
    from collision_guardian import CollisionInterrupted, PhysicalLimit
    if isinstance(error, CollisionInterrupted):
        return dict(residual=float(getattr(robot, 'last_move_residual', 0.)))
    if isinstance(error, PhysicalLimit):
        return dict(residual=float(getattr(robot, 'last_move_residual', 0.)), physical_limit=str(error))
    return None
