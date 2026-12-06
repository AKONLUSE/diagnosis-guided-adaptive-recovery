




from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable, Sequence

import numpy as np

ORIGIN_RETREAT_POLICY = "origin-to-collision-8cm-v1"
MIN_DIRECTION_DISPLACEMENT_M = 0.005


@dataclass(frozen=True)
class RetreatConfig:
    requested_empty_m: float = 0.10
    requested_held_m: float = 0.10
    segment_length_m: float = 0.025
    minimum_projected_empty_m: float = 0.08
    minimum_projected_held_m: float = 0.08
    per_segment_native_step_cap: int = 20
    local_direction_attempts: int = 3

    def __post_init__(self):
        values = (
            self.requested_empty_m,
            self.requested_held_m,
            self.segment_length_m,
            self.minimum_projected_empty_m,
            self.minimum_projected_held_m,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("INVALID_RETREAT_CONFIG")
        if self.minimum_projected_held_m > self.requested_held_m:
            raise ValueError("RETREAT_MINIMUM_EXCEEDS_REQUEST")
        if self.minimum_projected_empty_m > self.requested_empty_m:
            raise ValueError("RETREAT_MINIMUM_EXCEEDS_REQUEST")
        if (
            not 1 <= int(self.local_direction_attempts) <= 3
            or int(self.per_segment_native_step_cap) < 1
        ):
            raise ValueError("INVALID_RETREAT_CONFIG")

    def requested(self, carrying: bool) -> float:
        return float(self.requested_held_m if carrying else self.requested_empty_m)

    def minimum_projected(self, carrying: bool) -> float:
        return float(
            self.minimum_projected_held_m
            if carrying
            else self.minimum_projected_empty_m
        )


@dataclass
class RetreatResult:
    status: str
    requested_distance_m: float
    projected_progress_m: float
    auxiliary_distance_m: float
    residual_to_requested_target_m: float
    direction_source: str
    segments: list[dict]
    signal_clear: bool
    termination_reason: str
    final_eef: list[float]
    escape_projected_progress_m: float = 0.0
    escape_direction_world: list[float] | None = None

    def as_dict(self):
        return asdict(self)


def unit_direction(value: Sequence[float]) -> np.ndarray:
    direction = np.asarray(value, float)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("RETREAT_DIRECTION_UNAVAILABLE")
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        raise ValueError("RETREAT_DIRECTION_UNAVAILABLE")
    return direction / length


def recent_motion_world(history: Iterable[Sequence[float]]) -> list[float] | None:
    
    points = list(history)[-100:]
    if not points:
        return None
    current = np.asarray(points[-1], float)
    if current.shape != (3,) or not np.isfinite(current).all():
        return None
    for point in reversed(points[:-1]):
        point = np.asarray(point, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            continue
        displacement = current - point
        if np.linalg.norm(displacement) >= MIN_DIRECTION_DISPLACEMENT_M:
            return displacement.tolist()
    return None


def origin_retreat_direction(
    origin: Sequence[float],
    collision: Sequence[float],
    recent_motion: Sequence[float] | None = None,
) -> tuple[np.ndarray, str]:
    
    start, current = np.asarray(origin, float), np.asarray(collision, float)
    if (start.shape != (3,) or current.shape != (3,)
            or not np.isfinite(start).all() or not np.isfinite(current).all()):
        raise ValueError("RETREAT_DIRECTION_UNAVAILABLE")
    displacement = current - start
    if np.linalg.norm(displacement) >= MIN_DIRECTION_DISPLACEMENT_M:
        return unit_direction(displacement), "origin_to_collision"
    if recent_motion is not None:
        recent = np.asarray(recent_motion, float)
        if (recent.shape == (3,) and np.isfinite(recent).all()
                and np.linalg.norm(recent) >= MIN_DIRECTION_DISPLACEMENT_M):
            return unit_direction(recent), "recent_effective_motion"
    raise ValueError("RETREAT_DIRECTION_UNAVAILABLE")


def projected_progress(
    start: Sequence[float],
    current: Sequence[float],
    direction: Sequence[float],
) -> float:
    return float(
        (np.asarray(current, float) - np.asarray(start, float))
        @ unit_direction(direction)
    )


def signal_is_clear(
    packet: dict,
    *,
    previous_sample_count: int | None = None,
) -> bool:
    current = packet.get("gmo_current") or {}
    if not current.get("available"):
        return False
    try:
        score = float(current["score"])
        threshold = float(current["threshold"])
        sample_count = int(current["sample_count"])
        latched = bool(current.get("latched"))
    except (KeyError, TypeError, ValueError):
        return False
    if (
        not math.isfinite(score)
        or not math.isfinite(threshold)
        or threshold <= 0
        or latched
    ):
        return False
    if previous_sample_count is not None and sample_count <= int(
        previous_sample_count
    ):
        return False
    return score < 0.8 * threshold


def feasible_target(
    current: Sequence[float],
    direction: Sequence[float],
    distance: float,
    packet: dict,
) -> tuple[np.ndarray, str | None]:
    point = np.asarray(current, float)
    target = point + unit_direction(direction) * float(distance)
    workspace = packet.get("workspace") or {}
    low = np.asarray(
        (workspace.get("min_xyz") or [-0.65, -0.75, -0.02]), float
    )
    high = np.asarray(
        (workspace.get("max_xyz") or [0.65, 0.75, 1.30]), float
    )
    if low.shape != (3,) or high.shape != (3,):
        raise ValueError("INVALID_RETREAT_WORKSPACE")
    
    tool = np.asarray(packet.get("tool_points_eef") or [], float)
    payload = np.asarray(packet.get("payload_points_eef") or [], float)
    points = np.concatenate(
        [value for value in (tool, payload) if len(value)],
        axis=0,
    ) if (len(tool) or len(payload)) else np.zeros((1, 3))
    pose = np.asarray(packet.get("tool_pose_world", np.eye(4)), float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("INVALID_RETREAT_TOOL_POSE")
    offsets_world = points @ pose[:3, :3].T
    minimum_offset_z = float(offsets_world[:, 2].min())
    table_z = float(packet.get("table_z_m", low[2]))
    minimum_center_z = table_z + 0.005 - minimum_offset_z
    if target[2] < minimum_center_z:
        target[2] = minimum_center_z
    if np.any(target < low) or np.any(target > high):
        return target, "RETREAT_WORKSPACE_LIMIT"
    return target, None


def auxiliary_directions(
    primary: Sequence[float],
    *,
    attempts: int,
) -> list[np.ndarray]:
    direction = unit_direction(primary)
    left = np.asarray([-direction[1], direction[0], 0.0], float)
    left_length = float(np.linalg.norm(left))
    candidates = [np.asarray([0.0, 0.0, 1.0])]
    if left_length > 1e-9:
        candidates.append(left / left_length)
        candidates.append(-left / left_length)
    return candidates[: max(0, int(attempts) - 1)]
