
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Iterable, Sequence

import numpy as np

from avoidance.vendor.collision_scene_3d import OrientedBox, segment_box_distance
from avoidance.vendor.collision_three_mode import envelope


DEFAULT_APPROACH_GAPS_M = (0.03, 0.06, 0.10)


def planning_signature(*, holding: bool) -> dict:
    
    if holding:
        return dict(
            holding=True,
            foot=0.20,
            h=0.30,
            source="conservative unknown payload bounds",
        )
    return dict(
        holding=False,
        foot=0.10,
        h=0.12,
        source="conservative empty-tool bounds",
    )


@dataclass(frozen=True)
class BoxGeometry:
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], ...]
    raw_id: str = ""
    track_id: int | None = None

    @classmethod
    def from_obb(cls, box):
        center = np.asarray(box.center, float)
        half = np.asarray(box.half, float)
        rotation = np.asarray(box.rotation, float)
        if (
            center.shape != (3,)
            or half.shape != (3,)
            or rotation.shape != (3, 3)
            or not np.isfinite(center).all()
            or not np.isfinite(half).all()
            or not np.isfinite(rotation).all()
            or (half < 0).any()
        ):
            raise ValueError("invalid OBB geometry")
        raw_track_id = getattr(box, "track_id", None)
        return cls(
            tuple(float(v) for v in center),
            tuple(float(v) for v in half),
            tuple(tuple(float(v) for v in row) for row in rotation),
            raw_id=str(getattr(box, "id", "")),
            track_id=(
                int(raw_track_id) or None
                if raw_track_id is not None
                else None
            ),
        )

    @property
    def center_xyz(self) -> np.ndarray:
        return np.asarray(self.center, float)

    @property
    def half_xyz(self) -> np.ndarray:
        return np.asarray(self.half_extents, float)

    @property
    def rotation_matrix(self) -> np.ndarray:
        return np.asarray(self.rotation, float)

    def corners(self) -> np.ndarray:
        signs = np.asarray(
            [
                [x, y, z]
                for x in (-1.0, 1.0)
                for y in (-1.0, 1.0)
                for z in (-1.0, 1.0)
            ],
            float,
        )
        return (
            (signs * self.half_xyz) @ self.rotation_matrix.T + self.center_xyz
        )

    @property
    def top_z(self) -> float:
        return float(self.corners()[:, 2].max())

    def as_dict(self):
        return asdict(self)


def box_geometry(box) -> BoxGeometry:
    if isinstance(box, BoxGeometry):
        return box
    return BoxGeometry.from_obb(box)


def _segment_compatible(box):
    if isinstance(box, BoxGeometry):
        return OrientedBox(
            box.center_xyz.copy(),
            box.half_xyz.copy(),
            box.rotation_matrix.copy(),
            id=box.raw_id,
            track_id=int(box.track_id or 0),
        )
    return box


@dataclass(frozen=True)
class ToolEnvelope:
    

    vertices_eef: tuple[tuple[float, float, float], ...]
    route_radius_m: float
    source: str = "configured tool envelope"

    @classmethod
    def from_planning_signature(
        cls,
        signature: dict,
        *,
        tool_rotation: np.ndarray | None = None,
    ):
        shape = envelope(signature)
        
        
        
        del tool_rotation
        horizontal = min(0.05, float(shape["radius"]))
        down = float(shape["down"])
        up = float(shape["up"])
        vertices = [
            (x, y, z)
            for x in (-horizontal, horizontal)
            for y in (-horizontal, horizontal)
            for z in (-down, up)
        ]
        return cls(
            tuple(vertices),
            float(shape["radius"]),
            source=str(signature.get("source", "configured tool envelope")),
        )

    def as_dict(self):
        return asdict(self)


def downward_clearance(tool_rotation: np.ndarray, envelope: ToolEnvelope) -> float:
    rotation = np.asarray(tool_rotation, float)
    vertices = np.asarray(envelope.vertices_eef, float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("tool_rotation must be a finite 3x3 matrix")
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not len(vertices)
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("envelope vertices must be a nonempty Nx3 array")
    return float(max(0.0, np.max(-(vertices @ rotation.T)[:, 2])))


@dataclass(frozen=True)
class EndpointCandidate:
    xyz: tuple[float, float, float]
    orientation: tuple[tuple[float, float, float], ...]
    target_top_z_m: float
    envelope_down_m: float
    approach_gap_m: float
    valid: bool
    reason: str | None = None
    nearest_clearance_m: float | None = None

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EndpointEstimate:
    goal_role: str
    source_description: str
    target_binding_id: str
    target_track_id: int | None
    capture_step: int
    candidate: EndpointCandidate
    envelope: ToolEnvelope
    candidates: tuple[EndpointCandidate, ...]
    frame: str = "world"
    units: str = "m"

    def as_dict(self):
        value = asdict(self)
        value["candidate"] = self.candidate.as_dict()
        value["envelope"] = self.envelope.as_dict()
        value["candidates"] = [item.as_dict() for item in self.candidates]
        return value


def _within_bounds(point: np.ndarray, bounds) -> bool:
    low = np.asarray(bounds[0], float)
    high = np.asarray(bounds[1], float)
    return bool(
        low.shape == (3,)
        and high.shape == (3,)
        and np.isfinite(point).all()
        and np.all(point >= low)
        and np.all(point <= high)
    )


def _point_clearance(
    point: np.ndarray,
    boxes: Iterable,
    *,
    radius_m: float,
    ignored_track_id: int | None,
) -> tuple[float | None, str | None]:
    minimum = math.inf
    nearest_box = None
    for item in boxes:
        box = box_geometry(item)
        if ignored_track_id is not None and box.track_id == ignored_track_id:
            continue
        distance, _ = segment_box_distance(
            point,
            point,
            _segment_compatible(item),
        )
        clearance = float(distance) - float(radius_m)
        if clearance < minimum:
            minimum = clearance
            nearest_box = box.raw_id or str(box.track_id)
    if math.isinf(minimum):
        return None, None
    return minimum, nearest_box


def generate_endpoint_candidates(
    target,
    *,
    goal_role: str,
    source_description: str,
    target_binding_id: str,
    capture_step: int,
    tool_rotation: np.ndarray,
    tool_envelope: ToolEnvelope,
    bounds,
    gaps_m: Sequence[float] = DEFAULT_APPROACH_GAPS_M,
    payload_offset_world_xy: Sequence[float] | None = None,
    other_boxes: Iterable = (),
    clearance_margin_m: float = 0.0,
) -> EndpointEstimate:
    





    if goal_role not in ("pregrasp", "preplace"):
        raise ValueError("goal_role must be pregrasp or preplace")
    target = box_geometry(target)
    gaps = tuple(float(value) for value in gaps_m)
    if (
        not gaps
        or any(not math.isfinite(value) or value <= 0 for value in gaps)
        or tuple(sorted(gaps)) != gaps
    ):
        raise ValueError("approach gaps must be positive and ascending")
    rotation = np.asarray(tool_rotation, float)
    other_boxes = list(other_boxes)
    down = downward_clearance(rotation, tool_envelope)
    route_radius = float(tool_envelope.route_radius_m)
    if (
        not math.isfinite(route_radius)
        or route_radius < 0
        or not math.isfinite(down)
        or not math.isfinite(float(clearance_margin_m))
        or float(clearance_margin_m) < 0
    ):
        raise ValueError("invalid tool envelope dimensions")
    clearance_radius = max(down, route_radius) + float(clearance_margin_m)
    target_xy = target.center_xyz[:2]
    if payload_offset_world_xy is not None:
        offset = np.asarray(payload_offset_world_xy, float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("payload offset must contain two finite values")
        target_xy = target_xy - offset

    candidates = []
    chosen = None
    for gap in gaps:
        xyz = np.r_[target_xy, target.top_z + down + gap]
        reason = None
        nearest_clearance = None
        nearest_box = None
        if not _within_bounds(xyz, bounds):
            reason = "ENDPOINT_OUT_OF_WORKSPACE"
        else:
            nearest_clearance, nearest_box = _point_clearance(
                xyz,
                other_boxes,
                radius_m=clearance_radius,
                ignored_track_id=target.track_id,
            )
            if nearest_clearance is not None and nearest_clearance < 0:
                reason = f"ENDPOINT_BLOCKED:{nearest_box}"
        candidate = EndpointCandidate(
            tuple(float(value) for value in xyz),
            tuple(tuple(float(value) for value in row) for row in rotation),
            target.top_z,
            down,
            gap,
            reason is None,
            reason,
            nearest_clearance,
        )
        candidates.append(candidate)
        if candidate.valid and chosen is None:
            chosen = candidate
    if chosen is None:
        raise ValueError(
            "NO_VALID_ENDPOINT:" + ",".join(
                sorted({str(item.reason) for item in candidates})
            )
        )
    return EndpointEstimate(
        goal_role=goal_role,
        source_description=source_description,
        target_binding_id=target_binding_id,
        target_track_id=target.track_id,
        capture_step=int(capture_step),
        candidate=chosen,
        envelope=tool_envelope,
        candidates=tuple(candidates),
    )


@dataclass
class RouteValidation:
    status: str
    minimum_clearance_m: float | None
    radius_m: float
    ignored_track_ids: tuple[int, ...] = field(default_factory=tuple)
    segments: tuple[dict, ...] = field(default_factory=tuple)

    @property
    def accepted(self) -> bool:
        return self.status == "passed"

    def as_dict(self):
        return asdict(self)


def validate_route(
    points: Sequence[Sequence[float]],
    boxes: Iterable,
    *,
    radius_m: float,
    ignored_track_ids: Iterable[int] | None = None,
) -> RouteValidation:
    route = np.asarray(points, float)
    if (
        route.ndim != 2
        or route.shape[1] != 3
        or len(route) < 2
        or not np.isfinite(route).all()
    ):
        raise ValueError("INVALID_ROUTE")
    ignored = tuple(
        int(value)
        for value in (ignored_track_ids or ())
        if value is not None
    )
    sources = list(boxes)
    obstacles = [box_geometry(item) for item in sources]
    minimum = math.inf
    rows = []
    for index, (start, end) in enumerate(zip(route[:-1], route[1:])):
        nearest = None
        for source, box in zip(sources, obstacles):
            if box.track_id is not None and box.track_id in ignored:
                continue
            distance, parameter = segment_box_distance(
                start,
                end,
                _segment_compatible(source),
            )
            clearance = float(distance) - float(radius_m)
            if clearance < minimum:
                minimum = clearance
            row = dict(
                obstacle=box.raw_id or str(box.track_id),
                clearance_m=clearance,
                segment_parameter=float(parameter),
            )
            if nearest is None or clearance < nearest["clearance_m"]:
                nearest = row
        rows.append(
            dict(
                segment=index,
                start=start.tolist(),
                end=end.tolist(),
                nearest=nearest,
            )
        )
    return RouteValidation(
        "passed" if not rows or minimum >= 0 else "rejected",
        None if math.isinf(minimum) else float(minimum),
        float(radius_m),
        ignored,
        tuple(rows),
    )


def mask_box_scores(
    *,
    views: np.ndarray,
    pixels: np.ndarray,
    raw_boxes: Sequence,
    mask: np.ndarray,
    camera_index: int,
) -> dict[str, dict]:
    






    views = np.asarray(views, int)
    pixels = np.asarray(pixels, int)
    mask = np.asarray(mask, bool)
    if views.shape != (len(pixels),) or pixels.shape != (len(views), 2):
        raise ValueError("views and pixels do not describe one fused cloud")
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    in_camera = views == int(camera_index)
    if not in_camera.any():
        return {}
    v = pixels[in_camera, 0]
    u = pixels[in_camera, 1]
    inside_image = (
        (v >= 0)
        & (v < mask.shape[0])
        & (u >= 0)
        & (u < mask.shape[1])
    )
    visible_indices = np.flatnonzero(in_camera)[inside_image]
    visible_mask = np.zeros(len(views), bool)
    visible_mask[visible_indices] = mask[
        pixels[visible_indices, 0], pixels[visible_indices, 1]
    ]
    mask_points = int(visible_mask.sum())
    if mask_points == 0:
        return {}
    results = {}
    for box in raw_boxes:
        indices = np.asarray(getattr(box, "point_indices", ()), int)
        if not len(indices):
            continue
        camera_points = in_camera[indices]
        visible_count = int(camera_points.sum())
        if visible_count == 0:
            continue
        hits = int(visible_mask[indices[camera_points]].sum())
        coverage = hits / visible_count
        purity = hits / mask_points
        score = (
            0.0
            if coverage <= 0 or purity <= 0
            else 2.0 * coverage * purity / (coverage + purity)
        )
        results[str(getattr(box, "id", ""))] = dict(
            raw_id=str(getattr(box, "id", "")),
            track_id=int(getattr(box, "track_id", 0)) or None,
            coverage=float(coverage),
            purity=float(purity),
            score=float(score),
            hits=hits,
            visible_points=visible_count,
        )
    return results
