




from __future__ import annotations
import math
import time
import xml.etree.ElementTree as ET

import numpy as np

from collision_guardian.frames import Frame
from .collision_scene_3d import DEFAULT_CONFIG

VIEW_NAMES = ('cam_top', 'cam_high', 'guardian_side_left', 'guardian_rear_low', 'guardian_side_right')
VIEW_PROFILES = {
    'five': VIEW_NAMES,
    'four': tuple(name for name in VIEW_NAMES if name != 'guardian_rear_low'),
}


def _support(root):
    table = root.find('.//body[@name="main_table"]')
    if table is None:
        table = root.find('.//body[@name="table"]')
    center = np.zeros(3) if table is None else np.fromstring(table.get('pos', '0 0 0'), sep=' ')
    top = float(center[2])
    if table is not None:
        for geom in table.findall('geom'):
            size = np.fromstring(geom.get('size', ''), sep=' ')
            offset = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
            if len(size) == 3:
                top = max(top, float(center[2] + offset[2] + size[2]))
    return np.r_[center[:2], top]


def _axes(position, target):
    
    back = position - target
    back /= np.linalg.norm(back)
    right = np.cross([0., 0., 1.], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return np.r_[right, up]


def rig_xml(xml, config=DEFAULT_CONFIG, *, views=VIEW_NAMES):
    if tuple(views) not in VIEW_PROFILES.values():
        raise ValueError('invalid collision sensor views')
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    if world is None:
        raise ValueError('missing worldbody')
    center = _support(root)
    agent = root.find('.//camera[@name="agentview"]')
    origin = np.array([1., 0., 1.]) if agent is None else np.fromstring(agent.get('pos', '1 0 1'), sep=' ')
    azimuth = math.atan2(origin[1]-center[1], origin[0]-center[0])
    target = center + [0, 0, config.rig_target_height_m]
    for name, angle, height in zip(VIEW_NAMES[2:], (math.pi/2, math.pi, 3*math.pi/2),
                                   (config.rig_side_height_m, config.rig_rear_height_m, config.rig_side_height_m)):
        if name not in views:
            existing = world.find(f'camera[@name="{name}"]')
            if existing is not None:
                world.remove(existing)
            continue
        if root.find(f'.//camera[@name="{name}"]') is not None:
            continue
        theta = azimuth + angle
        position = center + [config.rig_radius_m*math.cos(theta), config.rig_radius_m*math.sin(theta), height]
        ET.SubElement(world, 'camera', name=name, pos=' '.join(map(str, position)),
                      xyaxes=' '.join(map(str, _axes(position, target))), fovy=str(config.rig_fovy_deg))
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    global_ = visual.find('global')
    if global_ is None:
        global_ = ET.SubElement(visual, 'global')
    for key in ('offwidth', 'offheight'):
        global_.set(key, str(max(config.image_size, int(global_.get(key, '0')))))
    return ET.tostring(root, encoding='unicode')


def tool_pose(robot):
    pose = np.eye(4)
    pose[:3, 3] = robot.get_cartesian('arm')
    getter = getattr(robot, 'get_tool_rotation', None)
    if getter is not None:
        pose[:3, :3] = getter('arm')
    return pose


class SensorRig:
    def __init__(self, robot, config=DEFAULT_CONFIG, *, views=None):
        self.robot, self.config = robot, config
        self.views = tuple(VIEW_NAMES if views is None else views)
        if (not self.views or len(set(self.views)) != len(self.views)
                or any(name not in VIEW_NAMES for name in self.views)):
            raise ValueError('invalid collision sensor views')

    def capture(self, *, size=None, views=None, timing_callback=None):
        from collision_guardian.native import robot_element_ids as _robot_element_ids
        robot = self.robot
        sim = robot.env.env.sim
        size = int(size or self.config.image_size)
        step, sim_time = robot.sim_steps, float(sim.data.time)
        state = sim.get_state().flatten().copy()
        output = []
        views = self.views if views is None else views
        
        robot_geoms = _robot_element_ids(sim.model, 'geom')
        robot_sites = _robot_element_ids(sim.model, 'site')
        for name in views:
            camera = robot._camera_map.get(name, name)
            if timing_callback:timing_callback('CAMERA_RGBD_RENDER_START',camera=name)
            rgb, raw = sim.render(width=size, height=size, camera_name=camera, depth=True)
            if timing_callback:timing_callback('CAMERA_RGBD_RENDER_FINISH',camera=name)
            if timing_callback:timing_callback('CAMERA_SEGMENTATION_RENDER_START',camera=name)
            segmentation = sim.render(width=size, height=size, camera_name=camera, segmentation=True)[::-1]
            if timing_callback:timing_callback('CAMERA_SEGMENTATION_RENDER_FINISH',camera=name)
            if timing_callback:timing_callback('CAMERA_FRAME_PROCESS_START',camera=name)
            mask = (((segmentation[:, :, 0] == 5) & np.isin(segmentation[:, :, 1], robot_geoms)) |
                    ((segmentation[:, :, 0] == 6) & np.isin(segmentation[:, :, 1], robot_sites)))
            depth = robot._cu.get_real_depth_map(sim, np.asarray(raw)[::-1]).squeeze().astype(np.float32)
            frame = Frame(camera=name, rgb=np.asarray(rgb, np.uint8)[::-1].copy(), depth=depth,
                          intrinsics=robot._cu.get_camera_intrinsic_matrix(sim, camera, size, size),
                          t_base_cam=robot._cu.get_camera_extrinsic_matrix(sim, camera), t=time.time())
            frame.robot_self_mask = mask
            output.append(frame)
            if timing_callback:timing_callback('CAMERA_FRAME_PROCESS_FINISH',camera=name)
        if (robot.sim_steps != step or float(sim.data.time) != sim_time or
                not np.array_equal(state, sim.get_state().flatten())):
            raise RuntimeError('camera capture changed physics state')
        return output


def capture_frames(robot, geometry='instances-v2', config=DEFAULT_CONFIG, *, timing_callback=None):
    if geometry == 'instances-v2' and getattr(robot, '_collision_sensor_rig', None) is not None:
        rig=robot._collision_sensor_rig
        return rig.capture(timing_callback=timing_callback) if timing_callback else rig.capture()
    frames = [robot.capture(name) for name in ('cam_top', 'cam_high')]
    for frame in frames:
        frame.robot_self_mask = robot.camera_robot_mask(frame.camera)
    return frames
