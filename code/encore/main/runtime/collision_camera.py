def prepare(robot, image_size, *, cameras=True, board_size=None):
    from vendor.collision_geometry import overhead_xml
    from vendor.collision_sensor_rig import rig_xml
    inner = robot.env.env
    if not callable(getattr(inner, 'set_xml_processor', None)) or not inner.hard_reset:
        raise RuntimeError('collision cameras require a hard-reset XML processor')
    def process(xml):
        if board_size is not None:
            from board_insert import fixture_xml
            xml = fixture_xml(xml, board_size)
        return overhead_xml(rig_xml(xml)) if cameras else xml
    inner.set_xml_processor(process)
    if not cameras:
        return
    robot._camera_map['cam_top'] = 'guardian_topview'
    inner.camera_names = list(robot._camera_map.values())
    inner.num_cameras = len(inner.camera_names)
    inner.camera_heights = [image_size] * inner.num_cameras
    inner.camera_widths = [image_size] * inner.num_cameras
    inner.camera_depths = [True] * inner.num_cameras
    inner.camera_segmentations = [None] * inner.num_cameras
    original = inner._setup_observables

    def setup_observables():
        observables = original()
        for name, observable in observables.items():
            if name not in inner._observables:
                inner.add_observable(observable)
        return observables

    inner._setup_observables = setup_observables


def reset(robot):
    from robosuite.utils.errors import RandomizationError
    for attempt in range(20):
        try:
            robot.env.env.reset()
            return
        except RandomizationError:
            if attempt == 19:
                raise RuntimeError('collision camera placement reset exhausted') from None


def robot_element_ids(model, kind):
    result = []
    for element in range(getattr(model, 'n' + kind)):
        body = int(getattr(model, kind + '_bodyid')[element])
        while body:
            if (model.body_id2name(body) or '').startswith(('robot0', 'gripper0')):
                result.append(element)
                break
            body = int(model.body_parentid[body])
    return result
