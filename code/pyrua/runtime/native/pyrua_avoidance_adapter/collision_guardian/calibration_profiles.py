
from __future__ import annotations

from pathlib import Path


ENCORE_PROFILE_FILES = {
    "libero_object": "object.json",
    "libero_spatial": "spatial_goal.json",
    "libero_goal": "spatial_goal.json",
}


def encore_profile(suite, root):
    try:
        filename = ENCORE_PROFILE_FILES[suite]
    except KeyError as exc:
        raise ValueError(f"no borrowed Encore calibration for suite: {suite}") from exc
    root = Path(root)
    path = root / filename
    if not path.is_file():
        raise ValueError(f"borrowed Encore calibration missing: {path}")
    return path
