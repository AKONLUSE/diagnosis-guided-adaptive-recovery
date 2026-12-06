

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any

import numpy as np

from .common import identity
from .live_geometry import (
    _geometry_corners_from_context,
    board_corners,
    convex_hull_xy,
    polygon_distance,
)


SCHEMA = "pyrua-live-protected-regions-v1"
BACKGROUND = {
    "floor",
    "main_table",
    "table",
    "countertop",
    "coffee_table",
    "kitchen_table",
    "living_room_table",
    "study_table",
}


@dataclass(frozen=True)
class ProtectedColumn:
    region_id: str
    role: str
    source: str
    polygon_xy: np.ndarray
    margin_xy_m: float
    bound_at: str
    dynamic: bool = False
    vertical_policy: str = "unbounded-column"

    def record(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "role": self.role,
            "source": self.source,
            "polygon_xy": np.asarray(self.polygon_xy, dtype=float).tolist(),
            "margin_xy_m": float(self.margin_xy_m),
            "bound_at": self.bound_at,
            "dynamic": bool(self.dynamic),
            "height_policy": self.vertical_policy,
        }


def _descendant_bodies(model: Any, root: int) -> set[int]:
    result = {int(root)}
    changed = True
    while changed:
        changed = False
        for body in range(1, int(model.nbody)):
            if body in result:
                continue
            if int(model.body_parentid[body]) in result:
                result.add(body)
                changed = True
    return result


def _body_polygon(model: Any, data: Any, body: int) -> np.ndarray:
    bodies = _descendant_bodies(model, body)
    geoms = [
        geom
        for geom in range(int(model.ngeom))
        if int(model.geom_bodyid[geom]) in bodies
        and (
            int(model.geom_contype[geom]) != 0 or int(model.geom_conaffinity[geom]) != 0
        )
    ]
    chunks = [_geometry_corners_from_context(model, data, geom) for geom in geoms]
    if not chunks:
        center = np.asarray(data.body_xpos[body], dtype=float)
        half = max(float(model.body_rbound[body]), 0.005)
        chunks = [
            center
            + np.asarray(
                [
                    [-half, -half, 0.0],
                    [-half, half, 0.0],
                    [half, half, 0.0],
                    [half, -half, 0.0],
                ]
            )
        ]
    return convex_hull_xy(np.concatenate(chunks, axis=0)[:, :2])


def _site_polygon(model: Any, data: Any, site: int) -> np.ndarray:
    center = np.asarray(data.site_xpos[site], dtype=float)
    rotation = np.asarray(data.site_xmat[site], dtype=float).reshape(3, 3)
    size = np.asarray(model.site_size[site], dtype=float)
    if int(model.site_type[site]) in (3, 4, 5):
        half_x = max(float(size[0]), 0.005)
        half_y = max(float(size[1]), 0.005)
    else:
        radius = max(
            float(np.max(size[:2])) if size.size >= 2 else float(size[0]),
            0.005,
        )
        half_x = half_y = radius
    local = np.asarray(
        [
            [-half_x, -half_y, 0.0],
            [-half_x, half_y, 0.0],
            [half_x, half_y, 0.0],
            [half_x, -half_y, 0.0],
        ]
    )
    return convex_hull_xy((center + local @ rotation.T)[:, :2])


def _flatten_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        result = []
        for key, item in value.items():
            result.append(str(key))
            result.extend(_flatten_strings(item))
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(_flatten_strings(item))
        return result
    return []


def _task_phrases(name: str) -> set[str]:
    base = str(name).lower()
    for suffix in (
        "_contain_region",
        "_target_object_region",
        "_other_object_region",
        "_bin_region",
        "_region",
        "_main",
    ):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    parts = base.split("_")
    while parts and parts[-1].isdigit():
        parts.pop()
    base = " ".join(parts)
    phrases = {base} if base else set()
    words = [item for item in parts if len(item) > 2 and item not in ("main",)]
    if words:
        phrases.add(" ".join(words))
        if len(words) == 1:
            phrases.add(words[0])
        phrases.update(words)
    return phrases


def _language_references(name: str, language: str) -> bool:
    normalized = " ".join(
        language.lower().replace("_", " ").replace("-", " ").replace("'", "").split()
    )
    if not normalized:
        return False
    return any(
        len(phrase) >= 3
        and phrase in normalized
        and (len(phrase.split()) > 1 or phrase not in {"the", "and"})
        for phrase in _task_phrases(name)
    )


class LiveProtection:
    

    def __init__(
        self,
        robot: Any,
        *,
        fixed: Iterable[ProtectedColumn],
        body_sources: Iterable[tuple[str, str, str]],
        site_sources: Iterable[tuple[str, str, str]],
        errors: Iterable[str],
        margin_xy_m: float,
    ):
        self.robot = robot
        self.inner = robot.env.env
        self.model = self.inner.sim.model
        self.data = self.inner.sim.data
        self.fixed = tuple(fixed)
        self.body_sources = tuple(body_sources)
        self.site_sources = tuple(site_sources)
        self.errors = tuple(errors)
        self.margin_xy_m = float(margin_xy_m)
        self._initial_columns = self._resolve_columns()
        self.resolved = bool(self._initial_columns) and not self.errors

    @classmethod
    def build(cls, robot: Any, *, margin_xy_m: float) -> LiveProtection:
        inner = robot.env.env
        problem = getattr(inner, "parsed_problem", None) or {}
        body_ids = dict(getattr(inner, "obj_body_id", {}))
        objects = set((getattr(inner, "objects_dict", None) or {}).keys())
        fixtures = set((getattr(inner, "fixtures_dict", None) or {}).keys())
        if not objects:
            for names in (problem.get("objects") or {}).values():
                objects.update(names)
        if not fixtures:
            for names in (problem.get("fixtures") or {}).values():
                fixtures.update(names)
        goal_references = set(_flatten_strings(problem.get("goal_state") or []))
        language = str(
            problem.get("language_instruction")
            or getattr(robot, "task_language", "")
            or ""
        )
        candidates = (objects | fixtures) - BACKGROUND
        named = {
            name
            for name in candidates
            if name in goal_references or _language_references(name, language)
        }

        errors = []
        if not named:
            errors.append("NO_TASK_ENTITY_RESOLVED")
        for name in sorted(named):
            if name in body_ids:
                continue
            if name in (getattr(inner, "object_sites_dict", None) or {}):
                continue
            
            if name in objects or name in fixtures:
                errors.append(f"UNBOUND_TASK_ENTITY:{name}")
        body_sources = [
            (f"entity:{name}", "task-entity", "body")
            for name in sorted(named)
            if name in body_ids
        ]
        site_candidates = getattr(inner, "object_sites_dict", None) or {}
        site_sources = [
            (f"region:{name}", "task-region", "site")
            for name in sorted(site_candidates)
            if name in goal_references or _language_references(name, language)
        ]
        for region_id, _, _ in site_sources:
            name = region_id.split(":", 1)[1]
            try:
                int(inner.sim.model.site_name2id(name))
            except ValueError:
                if name in goal_references:
                    errors.append(f"UNBOUND_GOAL_SITE:{name}")
        fixed = []
        initial_names = {name for name in named if name in objects and name in body_ids}
        for name in sorted(initial_names):
            polygon = _body_polygon(
                inner.sim.model,
                inner.sim.data,
                int(body_ids[name]),
            )
            fixed.append(
                ProtectedColumn(
                    region_id=f"initial:{name}",
                    role="grasp-origin",
                    source=f"task-language-or-goal object={name}",
                    polygon_xy=polygon,
                    margin_xy_m=float(margin_xy_m),
                    bound_at="reset",
                    dynamic=False,
                )
            )
        return cls(
            robot,
            fixed=fixed,
            body_sources=body_sources,
            site_sources=site_sources,
            errors=errors,
            margin_xy_m=margin_xy_m,
        )

    @classmethod
    def unresolved(
        cls,
        robot: Any,
        *,
        margin_xy_m: float,
        reason: str,
    ) -> LiveProtection:
        value = cls.__new__(cls)
        value.robot = robot
        value.inner = robot.env.env
        value.model = value.inner.sim.model
        value.data = value.inner.sim.data
        value.fixed = ()
        value.body_sources = ()
        value.site_sources = ()
        value.errors = (reason,)
        value.margin_xy_m = float(margin_xy_m)
        value._initial_columns = []
        value.resolved = False
        return value

    def _resolve_columns(self) -> list[ProtectedColumn]:
        result = list(self.fixed)
        body_ids = dict(getattr(self.inner, "obj_body_id", {}))
        for region_id, role, _ in self.body_sources:
            name = region_id.split(":", 1)[1]
            body = body_ids.get(name)
            if body is None:
                continue
            result.append(
                ProtectedColumn(
                    region_id=region_id,
                    role=role,
                    source=f"current GT body={name}",
                    polygon_xy=_body_polygon(self.model, self.data, int(body)),
                    margin_xy_m=self.margin_xy_m,
                    bound_at="candidate",
                    dynamic=True,
                )
            )
        for region_id, role, _ in self.site_sources:
            name = region_id.split(":", 1)[1]
            try:
                site = int(self.model.site_name2id(name))
            except Exception:
                continue
            result.append(
                ProtectedColumn(
                    region_id=region_id,
                    role=role,
                    source=f"current GT site={name}",
                    polygon_xy=_site_polygon(self.model, self.data, site),
                    margin_xy_m=self.margin_xy_m,
                    bound_at="candidate",
                    dynamic=True,
                )
            )
        return result

    def snapshot(self) -> dict[str, Any]:
        columns = self._resolve_columns()
        value = {
            "schema": SCHEMA,
            "status": "RESOLVED" if self.resolved else "UNRESOLVED",
            "scope": "task-entities-and-bound-regions-at-candidate-time",
            "height_policy": "unbounded-vertical-column",
            "margin_xy_m": self.margin_xy_m,
            "source": (
                "BDDL object/fixture/goal entities plus current private GT; "
                f"task_language={getattr(self.robot, 'task_language', '')!r}; "
                "no future actions"
            ),
            "errors": list(self.errors),
            "regions": [column.record() for column in columns],
        }
        value["sha256"] = identity(value)
        return value

    def record(self) -> dict[str, Any]:
        return self.snapshot()

    def overlaps(
        self,
        center: Iterable[float],
        rotation: Iterable[Iterable[float]],
        size: Iterable[float],
    ) -> list[dict[str, Any]]:
        board = convex_hull_xy(board_corners(center, rotation, size))
        result = []
        for column in self._resolve_columns():
            distance = polygon_distance(board, column.polygon_xy)
            if distance <= column.margin_xy_m + 1e-12:
                result.append(
                    dict(
                        column.record(),
                        distance_m=distance,
                        required_margin_m=column.margin_xy_m,
                    )
                )
        return result

    def minimum_margin(
        self,
        center: Iterable[float],
        rotation: Iterable[Iterable[float]],
        size: Iterable[float],
    ) -> float:
        board = convex_hull_xy(board_corners(center, rotation, size))
        values = [
            polygon_distance(board, column.polygon_xy) - column.margin_xy_m
            for column in self._resolve_columns()
        ]
        return min(values, default=float("inf"))
