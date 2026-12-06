
from __future__ import annotations

import numpy as np


def _ancestors(model, body):
    while body > 0:
        yield body
        parent = int(model.body_parentid[body])
        if parent == body:
            break
        body = parent


def grasp_state(robot):
    
    import mujoco

    sim = robot.env.env.sim
    model, data = sim.model, sim.data
    movable = {
        int(model.jnt_bodyid[index])
        for index in range(int(model.njnt))
        if int(model.jnt_type[index]) == 0
    }
    fingers = {"left": set(), "right": set()}
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model._model, data._data, index, force)
        if abs(float(force[0])) < 0.1:
            continue
        bodies = [int(model.geom_bodyid[int(geom)])
                  for geom in (contact.geom1, contact.geom2)]
        for finger, other in (bodies, bodies[::-1]):
            names = [model.body(body).name or "" for body in _ancestors(model, finger)]
            side = next((side for side in fingers
                         if any(name.startswith(f"gripper0_{side}finger") for name in names)), None)
            if side is None:
                continue
            root = next((body for body in _ancestors(model, other) if body in movable), None)
            if root is not None:
                fingers[side].add(model.body(root).name)
    command = float(getattr(robot, "_grip_cmd", -1.0))
    held = sorted(fingers["left"] & fingers["right"]) if command > 0 else []
    return dict(
        source="gt-bilateral-finger-contact",
        confirmed=bool(held),
        bodies=held,
        possible_bodies=sorted(fingers["left"] | fingers["right"]),
        gripper_command=command,
        finger_gap_m=float(np.abs(robot.obs["robot0_gripper_qpos"]).sum()),
    )


def target_state(robot):
    from .vendor.encore.tools.collision_scenarios import geom_boxes

    inner = robot.env.env
    model = inner.sim.model
    entities = {int(body): name for name, body in getattr(inner, "obj_body_id", {}).items()}
    objects = geom_boxes(robot)
    for item in objects:
        body = int(model.body_name2id(item["body"]))
        entity = next((entities[parent] for parent in _ancestors(model, body)
                       if parent in entities), item["body"])
        item["entity"] = str(entity)
    pose = np.eye(4)
    pose[:3, :3] = robot.get_tool_rotation()
    pose[:3, 3] = robot.get_cartesian()
    return dict(
        schema="pyrua-avoidance-gt-targets-v1",
        native_step=int(robot.sim_steps),
        objects=objects,
        task_goal_state=(getattr(inner, "parsed_problem", None) or {}).get("goal_state", []),
        task_language=robot.task_language,
        tool_pose=pose.tolist(),
        table_z=float(robot.table_z),
        workspace=[[-.65, -.75, robot.table_z-.02], [.65, .75, robot.table_z+.80]],
        hold=grasp_state(robot),
    )


def _body_name(model, body):
    return str(model.body(int(body)).name or "")


def _body_root(model, body, movable):
    current = int(body)
    while current > 0:
        if current in movable:
            return current
        parent = int(model.body_parentid[current])
        if parent == current:
            break
        current = parent
    return None


def _entity_for_body(inner, model, body):
    entities = {
        int(value): str(name)
        for name, value in getattr(inner, "obj_body_id", {}).items()
    }
    current = int(body)
    while current > 0:
        if current in entities:
            return entities[current]
        parent = int(model.body_parentid[current])
        if parent == current:
            break
        current = parent
    return _body_name(model, body) or None


def _geom_obb(model, data, geom):
    





    from .live_geometry import _geometry_corners_from_context

    kind = int(model.geom_type[geom])
    if kind == 0:
        return None
    half = np.asarray(model.geom_size[geom], float).copy()
    offset = np.zeros(3)
    if kind == 2:
        half[:] = half[0]
    elif kind in (3, 5):
        half = np.asarray(
            [half[0], half[0], half[1] + (half[0] if kind == 3 else 0.0)]
        )
    elif kind == 7:
        aabb = np.asarray(model.geom_aabb[geom], float)
        offset, half = aabb[:3].copy(), aabb[3:].copy()
    rotation = np.asarray(data.geom_xmat[geom], float).reshape(3, 3)
    center = np.asarray(data.geom_xpos[geom], float) + rotation @ offset
    corners = _geometry_corners_from_context(model, data, geom)
    return dict(
        center_xyz=center.tolist(),
        half_extents_xyz=half.tolist(),
        rotation_world_from_box=rotation.tolist(),
        corners=corners.tolist(),
    )


def geometry_state(robot, *, payload_bodies=None):
    





    from .live_geometry import _geometry_corners_from_context

    inner = robot.env.env
    sim = inner.sim
    model, data = sim.model, sim.data
    hold = grasp_state(robot)
    held_names = set(hold.get("bodies") or ()) if payload_bodies is None else set(payload_bodies)
    movable = {
        int(model.jnt_bodyid[index])
        for index in range(int(model.njnt))
        if int(model.jnt_type[index]) == 0
    }
    held_roots = {
        int(model.body_name2id(name))
        for name in held_names
        if int(model.body_name2id(name)) >= 0
    }
    before_time = float(data.time)
    before_qpos = np.asarray(data.qpos, float).copy()
    tool_pose = np.eye(4)
    tool_pose[:3, :3] = robot.get_tool_rotation()
    tool_pose[:3, 3] = robot.get_cartesian()
    tool_points = []
    payload_points = []
    payload_obbs = []
    tool_bodies = set()
    tool_geoms = set()
    payload_geoms = set()
    obstacles = []
    for geom in range(int(model.ngeom)):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        body = int(model.geom_bodyid[geom])
        name = _body_name(model, body)
        if not name:
            continue
        is_robot = name.startswith(("robot0", "gripper0"))
        root = _body_root(model, body, movable)
        is_held = root is not None and root in held_roots
        if is_robot:
            if name.startswith("gripper0"):
                tool_bodies.add(name)
                tool_geoms.add(geom)
                tool_points.extend(
                    _geometry_corners_from_context(model, data, geom).tolist()
                )
            continue
        if is_held:
            payload_geoms.add(geom)
            payload_points.extend(
                _geometry_corners_from_context(model, data, geom).tolist()
            )
            box = _geom_obb(model, data, geom)
            if box is not None:
                payload_obbs.append(
                    dict(
                        id=f"P{len(payload_obbs) + 1}",
                        entity=_entity_for_body(inner, model, body),
                        body=name,
                        geom=geom,
                        geom_name=str(model.geom(geom).name or ""),
                        **box,
                        source="gt_payload_geom_world_obb",
                    )
                )
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if name in ("world", "table") or "table" in name.lower():
            continue
        box = _geom_obb(model, data, geom)
        if box is None:
            continue
        entity = _entity_for_body(inner, model, body)
        obstacles.append(
            dict(
                id=f"O{len(obstacles) + 1}",
                entity=entity,
                body=name,
                geom=geom,
                geom_name=str(model.geom(geom).name or ""),
                **box,
                source="gt_geom_world_obb",
            )
        )
    tool_points = np.asarray(tool_points, float)
    payload_points = np.asarray(payload_points, float)
    eef = tool_pose[:3, 3]
    tool_local = (
        (tool_points - eef) @ tool_pose[:3, :3]
        if len(tool_points)
        else np.empty((0, 3))
    )
    payload_local = (
        (payload_points - eef) @ tool_pose[:3, :3]
        if len(payload_points)
        else np.empty((0, 3))
    )
    after_qpos = np.asarray(data.qpos, float).copy()
    return dict(
        schema="pyrua-avoidance-geometry-v1",
        session=getattr(
            getattr(robot, "_avoidance_monitor", None),
            "session",
            getattr(robot, "_session", None),
        ),
        native_step=int(robot.sim_steps),
        sim_time_s=before_time,
        source="gt_current_collision_geometry",
        frame="world",
        units="m",
        read_only=True,
        state_unchanged=bool(
            float(data.time) == before_time
            and np.array_equal(before_qpos, after_qpos)
        ),
        table_z_m=float(robot.table_z),
        workspace={
            "min_xyz": [-0.65, -0.75, float(robot.table_z) - 0.02],
            "max_xyz": [0.65, 0.75, float(robot.table_z) + 0.80],
        },
        tool_pose_world=tool_pose.tolist(),
        hold=hold,
        tool_body_names=sorted(tool_bodies),
        tool_collision_geom_ids=sorted(tool_geoms),
        tool_points_world=tool_points.tolist(),
        tool_points_eef=tool_local.tolist(),
        payload_body_names=sorted(held_names),
        payload_collision_geom_ids=sorted(payload_geoms),
        payload_obbs=payload_obbs,
        payload_points_world=payload_points.tolist(),
        payload_points_eef=payload_local.tolist(),
        obstacles=obstacles,
        task_goal_state=(
            (getattr(inner, "parsed_problem", None) or {}).get("goal_state", [])
        ),
        task_language=robot.task_language,
        provenance="MuJoCo geom FK; no contact or rendered observation",
    )


def goal_entities(goal, role):
    
    result = set()
    if isinstance(goal, (list, tuple)):
        if len(goal) >= 3 and str(goal[0]).lower() in ("on", "in"):
            value = goal[1 if role == "source" else 2]
            if isinstance(value, str):
                result.add(value)
        for item in goal:
            result.update(goal_entities(item, role))
    return result


def matches_entity(body, references):
    return any(body == entity or body.startswith(entity + "_")
               or entity.startswith(body + "_") for entity in references)
