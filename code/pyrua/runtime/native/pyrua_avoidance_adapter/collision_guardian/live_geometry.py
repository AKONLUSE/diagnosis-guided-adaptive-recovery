

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np


BOARD_BODY = "encore_floating_board_fixture"
BOARD_GEOM = "encore_floating_board_geom"
BOARD_ORIENTATION_POLICY = "fixed-world-xz"
DEFAULT_BOARD_Z_OFFSET_M = -0.05


def board_pose_at_horizon(
    eef: Sequence[float],
    velocity: Sequence[float],
    offsets: Sequence[Sequence[float]],
    size: Sequence[float],
    horizon_s: float,
    initial_clearance_m: float = 0.0,
    *,
    board_z_offset_m: float = DEFAULT_BOARD_Z_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    point = np.asarray(eef, dtype=float)
    speed = np.asarray(velocity, dtype=float)
    envelope = np.asarray(offsets, dtype=float)
    board_size = np.asarray(size, dtype=float)
    if (
        point.shape != (3,)
        or speed.shape != (3,)
        or not np.isfinite(speed).all()
        or float(np.linalg.norm(speed[:2])) <= 1e-12
        or envelope.ndim != 2
        or envelope.shape[1] != 3
        or not len(envelope)
        or board_size.shape != (3,)
        or not np.isfinite(horizon_s)
        or horizon_s <= 0.0
        or not np.isfinite(initial_clearance_m)
        or initial_clearance_m < 0.0
        or not np.isfinite(board_z_offset_m)
    ):
        raise ValueError("INVALID_LIVE_BOARD_GEOMETRY")
    rotation = np.eye(3)
    quat = np.asarray([1.0, 0.0, 0.0, 0.0])
    
    normal = rotation[:, 1] * (-1.0 if speed[1] < 0.0 else 1.0)
    tangent = rotation[:, 0]
    vertical = rotation[:, 2]
    u_mid = (
        float(np.min(envelope @ tangent)) + float(np.max(envelope @ tangent))
    ) / 2.0
    z_mid = (
        float(np.min(envelope @ vertical)) + float(np.max(envelope @ vertical))
    ) / 2.0
    front = float(np.max(envelope @ normal))
    anchor = (
        point
        + u_mid * tangent
        + z_mid * vertical
        + (front + board_size[1] / 2.0 + float(initial_clearance_m)) * normal
    )
    center = anchor + speed * float(horizon_s)
    center[2] += float(board_z_offset_m)
    return center, rotation, quat


def board_corners(
    center: Sequence[float],
    rotation: Sequence[Sequence[float]],
    size: Sequence[float],
) -> np.ndarray:
    center = np.asarray(center, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    if center.shape != (3,) or rotation.shape != (3, 3) or half.shape != (3,):
        raise ValueError("INVALID_BOARD_BOX")
    signs = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    return center + (signs * half) @ rotation.T


def clip_board_height(center, size, lower_z, upper_z):
    
    center = np.asarray(center, dtype=float).copy()
    size = np.asarray(size, dtype=float).copy()
    bottom, top = center[2] - size[2] / 2.0, center[2] + size[2] / 2.0
    clipped_bottom, clipped_top = max(bottom, lower_z), min(top, upper_z)
    evidence = dict(
        requested_bottom_m=float(bottom), requested_top_m=float(top),
        allowed_bottom_m=float(lower_z), allowed_top_m=float(upper_z),
        removed_bottom_m=float(max(0.0, clipped_bottom - bottom)),
        removed_top_m=float(max(0.0, top - clipped_top)),
        clipped=bool(bottom < lower_z or top > upper_z),
    )
    if clipped_top - clipped_bottom <= 1e-9:
        return None, None, evidence
    if evidence['clipped']:
        center[2] = (clipped_bottom + clipped_top) / 2.0
        size[2] = clipped_top - clipped_bottom
    evidence.update(bottom_m=float(clipped_bottom), top_m=float(clipped_top))
    return center, size, evidence


def _geometry_corners_from_context(model: Any, data: Any, geom: int) -> np.ndarray:
    
    kind = int(model.geom_type[geom])
    half = np.asarray(model.geom_size[geom], dtype=float).copy()
    offset = np.zeros(3)
    if kind == 2:
        half[:] = half[0]
    elif kind in (3, 5):
        half = np.asarray([half[0], half[0], half[1] + (half[0] if kind == 3 else 0.0)])
    elif kind == 7:
        aabb = np.asarray(model.geom_aabb[geom], dtype=float)
        offset, half = aabb[:3], aabb[3:]
    signs = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    rotation = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)
    return (offset + signs * half) @ rotation.T + np.asarray(
        data.geom_xpos[geom], dtype=float
    )


def convex_hull_xy(points: Iterable[Sequence[float]]) -> np.ndarray:
    values = np.asarray(list(points), dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or not len(values):
        raise ValueError("PROTECTED_POINTS_EMPTY")
    values = np.unique(np.round(values[:, :2], decimals=12), axis=0)
    if len(values) == 1:
        return values + np.asarray(
            [[-1e-6, -1e-6], [1e-6, -1e-6], [1e-6, 1e-6], [-1e-6, 1e-6]]
        )
    values = values[np.lexsort((values[:, 1], values[:, 0]))]

    def cross(origin: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
        return float(np.cross(first - origin, second - origin))

    lower = []
    for point in values:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    upper = []
    for point in values[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def _point_segment_distance(
    point: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> float:
    edge = second - first
    denominator = float(edge @ edge)
    if denominator <= 1e-20:
        return float(np.linalg.norm(point - first))
    factor = float(np.clip((point - first) @ edge / denominator, 0.0, 1.0))
    return float(np.linalg.norm(point - (first + factor * edge)))


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    inside = False
    previous = len(polygon) - 1
    for current in range(len(polygon)):
        xi, yi = polygon[current]
        xj, yj = polygon[previous]
        if (yi > point[1]) != (yj > point[1]):
            crossing = (xj - xi) * (point[1] - yi) / (yj - yi) + xi
            if point[0] < crossing:
                inside = not inside
        previous = current
    return inside


def _segments_intersect(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> bool:
    def orientation(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float(np.cross(q - p, r - p))

    def on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1, o2 = orientation(a, b, c), orientation(a, b, d)
    o3, o4 = orientation(c, d, a), orientation(c, d, b)
    if ((o1 > 1e-12 and o2 < -1e-12) or (o1 < -1e-12 and o2 > 1e-12)) and (
        (o3 > 1e-12 and o4 < -1e-12) or (o3 < -1e-12 and o4 > 1e-12)
    ):
        return True
    return (
        abs(o1) <= 1e-12
        and on_segment(a, c, b)
        or abs(o2) <= 1e-12
        and on_segment(a, d, b)
        or abs(o3) <= 1e-12
        and on_segment(c, a, d)
        or abs(o4) <= 1e-12
        and on_segment(c, b, d)
    )


def polygon_distance(
    first: Iterable[Sequence[float]],
    second: Iterable[Sequence[float]],
) -> float:
    a = convex_hull_xy(first)
    b = convex_hull_xy(second)
    if _point_in_polygon(a[0], b) or _point_in_polygon(b[0], a):
        return 0.0
    for index in range(len(a)):
        for other in range(len(b)):
            if _segments_intersect(
                a[index],
                a[(index + 1) % len(a)],
                b[other],
                b[(other + 1) % len(b)],
            ):
                return 0.0
    return min(
        *[
            _point_segment_distance(point, b[index], b[(index + 1) % len(b)])
            for point in a
            for index in range(len(b))
        ],
        *[
            _point_segment_distance(point, a[index], a[(index + 1) % len(a)])
            for point in b
            for index in range(len(a))
        ],
    )


def board_height_margin(
    center: Sequence[float],
    size: Sequence[float],
    table_z: float,
    relative_range: Sequence[float],
) -> float:
    board_center_z = float(np.asarray(center, dtype=float)[2])
    height = float(np.asarray(size, dtype=float)[2])
    lower = float(table_z) + float(relative_range[0])
    upper = float(table_z) + float(relative_range[1])
    return min(
        board_center_z - height / 2.0 - lower,
        upper - board_center_z - height / 2.0,
    )


def board_workspace_margin(
    center: Sequence[float],
    rotation: Sequence[Sequence[float]],
    size: Sequence[float],
    safety: Any,
) -> float:
    corners = board_corners(center, rotation, size)
    low = np.asarray(
        [
            float(np.asarray(safety.workspace_x, dtype=float)[0]),
            float(np.asarray(safety.workspace_y, dtype=float)[0]),
            float(np.asarray(safety.workspace_z, dtype=float)[0]),
        ]
    )
    high = np.asarray(
        [
            float(np.asarray(safety.workspace_x, dtype=float)[1]),
            float(np.asarray(safety.workspace_y, dtype=float)[1]),
            float(np.asarray(safety.workspace_z, dtype=float)[1]),
        ]
    )
    return float(np.min(np.r_[corners - low, high - corners]))


def _slab_interval(
    position: np.ndarray,
    velocity: np.ndarray,
    low: Sequence[float],
    high: Sequence[float],
) -> tuple[float, float] | None:
    entry, exit_ = 0.0, float("inf")
    for axis in range(3):
        p, value = float(position[axis]), float(velocity[axis])
        lo, hi = float(low[axis]), float(high[axis])
        if abs(value) <= 1e-12:
            if p < lo - 1e-12 or p > hi + 1e-12:
                return None
            continue
        first = (lo - p) / value
        second = (hi - p) / value
        if first > second:
            first, second = second, first
        entry = max(entry, first)
        exit_ = min(exit_, second)
        if entry > exit_ + 1e-12:
            return None
    return entry, exit_


def predicted_contact_time(
    offsets: Sequence[Sequence[float]],
    velocity: Sequence[float],
    eef: Sequence[float],
    center: Sequence[float],
    rotation: Sequence[Sequence[float]],
    size: Sequence[float],
) -> dict[str, Any]:
    envelope = np.asarray(offsets, dtype=float)
    speed = np.asarray(velocity, dtype=float)
    origin = np.asarray(eef, dtype=float)
    middle = np.asarray(center, dtype=float)
    turn = np.asarray(rotation, dtype=float)
    half = np.asarray(size, dtype=float) / 2.0
    first_contact = None
    intervals = []
    for index, offset in enumerate(envelope):
        local_position = turn.T @ (origin + offset - middle)
        local_velocity = turn.T @ speed
        interval = _slab_interval(local_position, local_velocity, -half, half)
        if interval is None:
            continue
        entry, exit_ = interval
        if exit_ < 0.0:
            continue
        entry = max(entry, 0.0)
        intervals.append(dict(envelope_index=index, entry_s=entry, exit_s=exit_))
        if first_contact is None or entry < first_contact:
            first_contact = entry
    return {
        "first_contact_time_s": first_contact,
        "contact_intervals": intervals,
        "constant_pose_translation": True,
        "finite_board": True,
        "semantics": "point-or-corner envelope against finite OBB",
    }


class ReadonlyBoardGeometry:
    

    def __init__(self, robot: Any, size: Sequence[float]):
        import mujoco

        self.robot = robot
        self.sim = robot.env.env.sim
        self.model = self.sim.model
        self.data = self.sim.data
        self._mujoco = mujoco
        self.board_geom = int(self.model.geom_name2id(BOARD_GEOM))
        self.board_body = int(self.model.body_name2id(BOARD_BODY))
        self.mocap = int(self.model.body_mocapid[self.board_body])
        self.set_size(size)
        board_type = int(self.model.geom_contype[self.board_geom])
        board_affinity = int(self.model.geom_conaffinity[self.board_geom])
        self._collision_geoms = [
            geom
            for geom in range(int(self.model.ngeom))
            if geom != self.board_geom
            and (
                board_type & int(self.model.geom_conaffinity[geom])
                or int(self.model.geom_contype[geom]) & board_affinity
            )
        ]
        self._body_names = [
            self.model.body(index).name or "world"
            for index in range(int(self.model.nbody))
        ]
        self._body_parents = np.asarray(self.model.body_parentid, dtype=int)
        self._temp = None

    def set_size(self, size: Sequence[float]) -> None:
        size = np.asarray(size, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0.0):
            raise ValueError("INVALID_BOARD_SIZE")
        self.size = size.copy()
        half = self.size / 2.0
        self.model.geom_size[self.board_geom] = half
        self.model.geom_rbound[self.board_geom] = float(np.linalg.norm(half))
        self.model.geom_aabb[self.board_geom] = np.r_[np.zeros(3), half]

    def _has_held_ancestor(self, body: int, held: set[str]) -> bool:
        current = int(body)
        while current > 0:
            if self._body_names[current] in held:
                return True
            parent = int(self._body_parents[current])
            if parent == current:
                break
            current = parent
        return False

    def tool_offsets(
        self,
        eef: Sequence[float],
        carried: Iterable[str],
    ) -> np.ndarray:
        point = np.asarray(eef, dtype=float)
        held = set(carried)
        chunks = []
        for geom in self._collision_geoms:
            body_id = int(self.model.geom_bodyid[geom])
            body = self._body_names[body_id]
            if body.startswith("gripper0") or self._has_held_ancestor(body_id, held):
                chunks.append(
                    _geometry_corners_from_context(self.model, self.data, geom) - point
                )
        if not chunks:
            raise ValueError("TOOL_ENVELOPE_UNAVAILABLE")
        return np.concatenate(chunks, axis=0)

    def gripper_contacts(self) -> set[str]:
        model, data = self.model, self.data
        free_bodies = {
            int(model.jnt_bodyid[index])
            for index in range(int(model.njnt))
            if int(model.jnt_type[index]) == 0
        }
        result = set()
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            if int(contact.efc_address) < 0:
                continue
            force = np.zeros(6)
            self._mujoco.mj_contactForce(
                model._model,
                data._data,
                index,
                force,
            )
            if abs(float(force[0])) < 0.1:
                continue
            bodies = [
                int(model.geom_bodyid[int(contact.geom1)]),
                int(model.geom_bodyid[int(contact.geom2)]),
            ]
            if not any(
                self._body_names[body].startswith("gripper0") for body in bodies
            ):
                continue
            result.update(
                self._body_names[body] for body in bodies if body in free_bodies
            )
        return result

    def _temporary_data(self):
        if self._temp is None:
            self._temp = self._mujoco.MjData(self.model._model)
        return self._temp

    def distances(
        self,
        center: Sequence[float],
        rotation: Sequence[Sequence[float]],
    ) -> list[tuple[int, str, float]]:
        data = self._temporary_data()
        data.geom_xpos[:] = self.data.geom_xpos
        data.geom_xmat[:] = self.data.geom_xmat
        data.geom_xpos[self.board_geom] = np.asarray(center, dtype=float)
        data.geom_xmat[self.board_geom] = np.asarray(rotation, dtype=float).reshape(9)
        result = []
        for geom in self._collision_geoms:
            distance = float(
                self._mujoco.mj_geomDistance(
                    getattr(self.model, "_model", self.model),
                    getattr(data, "_data", data),
                    self.board_geom,
                    geom,
                    0.05,
                    None,
                )
            )
            result.append(
                (
                    geom,
                    self._body_names[int(self.model.geom_bodyid[geom])],
                    distance,
                )
            )
        return result

    def pin(self, center: Sequence[float], quat_wxyz: Sequence[float]) -> None:
        self.data.mocap_pos[self.mocap] = np.asarray(center, dtype=float)
        quat = np.asarray(quat_wxyz, dtype=float)
        if quat.shape != (4,) or not np.isfinite(quat).all():
            raise ValueError("INVALID_BOARD_QUATERNION")
        self.data.mocap_quat[self.mocap] = quat / np.linalg.norm(quat)

    def remove(self) -> None:
        
        self.model.geom_contype[self.board_geom] = 0
        self.model.geom_conaffinity[self.board_geom] = 0
        self.pin([0.0, 0.0, -5.0], [1.0, 0.0, 0.0, 0.0])
        self.sim.forward()
