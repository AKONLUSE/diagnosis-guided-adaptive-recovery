

from __future__ import annotations

import numpy as np


def predict_contact(
    points_world, velocity, board_center, board_rotation, board_size
) -> dict:
    













    try:
        points = np.asarray(points_world, dtype=float)
        speed = np.asarray(velocity, dtype=float)
        center = np.asarray(board_center, dtype=float)
        rotation = np.asarray(board_rotation, dtype=float)
        size = np.asarray(board_size, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("inputs must be numeric arrays") from error

    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("points_world must be a nonempty Nx3 array")
    if speed.shape != (3,) or center.shape != (3,) or size.shape != (3,):
        raise ValueError("velocity, board_center and board_size must have shape (3,)")
    if rotation.shape != (3, 3):
        raise ValueError("board_rotation must have shape (3, 3)")
    if not all(np.isfinite(value).all() for value in (points, speed, center, rotation, size)):
        raise ValueError("all inputs must be finite")
    if np.any(size <= 0.0):
        raise ValueError("board_size must contain positive full side lengths")
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6) or (
        np.linalg.det(rotation) <= 0.0
    ):
        raise ValueError("board_rotation must be a proper orthonormal rotation")

    points_local = (points - center) @ rotation
    velocity_local = speed @ rotation
    lower = points_local.min(axis=0)
    upper = points_local.max(axis=0)
    half_size = size / 2.0
    result = {
        "first_contact_time_s": None,
        "exit_time_s": None,
        "semantics": "constant_translation_projected_bounds",
        "physics_verified": False,
    }
    entry_time = 0.0
    exit_time = float("inf")
    for low, high, axis_speed, half in zip(lower, upper, velocity_local, half_size):
        if axis_speed == 0.0:
            if high < -half or low > half:
                return result
            continue

        first = (-half - high) / axis_speed
        last = (half - low) / axis_speed
        entry_time = max(entry_time, min(first, last))
        exit_time = min(exit_time, max(first, last))
        if entry_time > exit_time:
            return result

    result["first_contact_time_s"] = float(entry_time)
    result["exit_time_s"] = float(exit_time) if np.isfinite(exit_time) else None
    return result
