
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import Counter
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

from .common import identity, read_json, write_json, timestamp
from .gt_state import geometry_state, goal_entities, matches_entity
from .live_geometry import (
    ReadonlyBoardGeometry, board_corners, clip_board_height, polygon_distance,
)
from .step_preview import StepPreview
from .board_crossing import FINITE_POLICY, LEGACY_POLICY, passage_evidence
from .startup_injection import STARTUP_POLICY, VERIFIED_PLACEMENT, StartupInjectionMixin


CONFIG_SCHEMA = "pyrua-live-step-config-v1"
MODE = "live-step-v1"


def _finite_vector(value, shape, name):
    result = np.asarray(value, float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError("INVALID_STEP_CONFIG:" + name)
    return tuple(float(item) for item in result)


@dataclass(frozen=True)
class StepInjectionConfig:
    schema: str
    mode: str
    board_size_m: tuple[float, float, float]
    height_above_table_m: tuple[float, float]
    vertical: bool
    orientation_policy: str
    preview_control_steps: int
    max_candidates: int
    initial_clearance_m: float
    operation_padding_xy_m: float
    payload_lift_clearance_m: float
    min_free_horizontal_displacement_m: float
    max_vertical_to_horizontal_displacement: float
    max_tool_rotation_rad: float
    transport_progress_max: float
    subject_policy: str
    phase_progress_max: float
    candidate_z_offsets_m: tuple[float, ...]
    contact_force_threshold_n: float
    min_contact_duration_s: float
    max_forward_progress_ratio: float
    min_forward_progress_reduction_m: float
    max_penetration_m: float
    max_insertions_per_episode: int
    control_period_s: float
    max_contact_time_s: float
    task_start_cooldown_s: float
    remove_after_crossing: bool = False
    crossing_clearance_m: float = 0.01
    crossing_confirm_steps: int = 3
    crossing_policy: str = LEGACY_POLICY
    insertion_policy: str = VERIFIED_PLACEMENT
    startup_observation_steps: int = 2

    @classmethod
    def load(cls, path: str | Path):
        value = read_json(path)
        result = cls.from_mapping(value)
        object.__setattr__(result, "_source", str(Path(path).resolve()))
        return result

    @classmethod
    def from_mapping(cls, value):
        required = {
            "schema",
            "mode",
            "board_size_m",
            "height_above_table_m",
            "vertical",
            "orientation_policy",
            "preview_control_steps",
            "max_candidates",
            "initial_clearance_m",
            "operation_padding_xy_m",
            "payload_lift_clearance_m",
            "min_free_horizontal_displacement_m",
            "max_vertical_to_horizontal_displacement",
            "max_tool_rotation_rad",
            "transport_progress_max",
            "subject_policy",
            "phase_progress_max",
            "candidate_z_offsets_m",
            "contact_force_threshold_n",
            "min_contact_duration_s",
            "max_forward_progress_ratio",
            "min_forward_progress_reduction_m",
            "max_penetration_m",
            "max_insertions_per_episode",
            "control_period_s",
            "phase_progress_max",
        }
        missing = sorted(required - set(value))
        if missing:
            raise ValueError("MISSING_STEP_CONFIG:" + ",".join(missing))
        if value["schema"] != CONFIG_SCHEMA or value["mode"] != MODE:
            raise ValueError("STEP_INJECTION_MODE_MISMATCH")
        board = _finite_vector(value["board_size_m"], (3,), "board_size_m")
        height = _finite_vector(
            value["height_above_table_m"], (2,), "height_above_table_m"
        )
        offsets = tuple(float(item) for item in value["candidate_z_offsets_m"])
        if not offsets or any(not math.isfinite(item) for item in offsets):
            raise ValueError("INVALID_STEP_CONFIG:candidate_z_offsets_m")
        scalar_names = (
            "initial_clearance_m",
            "operation_padding_xy_m",
            "payload_lift_clearance_m",
            "min_free_horizontal_displacement_m",
            "max_vertical_to_horizontal_displacement",
            "max_tool_rotation_rad",
            "transport_progress_max",
            "phase_progress_max",
            "contact_force_threshold_n",
            "min_contact_duration_s",
            "max_forward_progress_ratio",
            "min_forward_progress_reduction_m",
            "max_penetration_m",
            "control_period_s",
            "max_contact_time_s",
            "task_start_cooldown_s",
        )
        scalars = {}
        for name in scalar_names:
            try:
                
                if name == "max_contact_time_s":
                    item = float(value.get(name, value["control_period_s"]))
                elif name == "task_start_cooldown_s":
                    item = float(value.get(name, 0.0))
                else:
                    item = float(value[name])
            except (TypeError, ValueError) as exc:
                raise ValueError("INVALID_STEP_CONFIG:" + name) from exc
            if not math.isfinite(item) or item < 0:
                raise ValueError("INVALID_STEP_CONFIG:" + name)
            scalars[name] = item
        if any(item <= 0 for item in board):
            raise ValueError("INVALID_STEP_CONFIG:board_size_m")
        if height[0] < 0 or height[1] <= height[0]:
            raise ValueError("INVALID_STEP_CONFIG:height_above_table_m")
        if not bool(value["vertical"]) or value["orientation_policy"] != "horizontal_step_normal":
            raise ValueError("INVALID_STEP_CONFIG:orientation_policy")
        if not 0 < scalars["max_forward_progress_ratio"] <= 1:
            raise ValueError("INVALID_STEP_CONFIG:max_forward_progress_ratio")
        if not 1 <= int(value["preview_control_steps"]) <= 1:
            raise ValueError("INVALID_STEP_CONFIG:preview_control_steps")
        if not 1 <= int(value["max_candidates"]) <= 3:
            raise ValueError("INVALID_STEP_CONFIG:max_candidates")
        if int(value["max_insertions_per_episode"]) != 1:
            raise ValueError("STEP_INSERTIONS_PER_EPISODE_MUST_BE_ONE")
        if not 0 < scalars["transport_progress_max"] <= 1:
            raise ValueError("INVALID_STEP_CONFIG:transport_progress_max")
        if value["subject_policy"] != "tool-or-payload-v2":
            raise ValueError("INVALID_STEP_CONFIG:subject_policy")
        if scalars["phase_progress_max"] != scalars["transport_progress_max"]:
            raise ValueError("STEP_PHASE_PROGRESS_MUST_MATCH_TRANSPORT_LEGACY")
        if not 0 < scalars["control_period_s"] <= scalars["max_contact_time_s"] <= 0.15 + 1e-12:
            raise ValueError("INVALID_STEP_CONFIG:max_contact_time_s")
        remove_after_crossing = value.get("remove_after_crossing", False)
        if not isinstance(remove_after_crossing, bool):
            raise ValueError("INVALID_STEP_CONFIG:remove_after_crossing")
        try:
            clearance = float(value.get("crossing_clearance_m", 0.01))
        except (TypeError, ValueError) as exc:
            raise ValueError("INVALID_STEP_CONFIG:crossing_clearance_m") from exc
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("INVALID_STEP_CONFIG:crossing_clearance_m")
        confirm_steps = value.get("crossing_confirm_steps", 3)
        if type(confirm_steps) is not int or confirm_steps < 1:
            raise ValueError("INVALID_STEP_CONFIG:crossing_confirm_steps")
        crossing_policy = value.get("crossing_policy", LEGACY_POLICY)
        if crossing_policy not in (LEGACY_POLICY, FINITE_POLICY):
            raise ValueError("INVALID_STEP_CONFIG:crossing_policy")
        insertion_policy = value.get('insertion_policy', VERIFIED_PLACEMENT)
        if insertion_policy not in (VERIFIED_PLACEMENT, STARTUP_POLICY):
            raise ValueError('INVALID_STEP_CONFIG:insertion_policy')
        observation_steps = value.get('startup_observation_steps', 2)
        if type(observation_steps) is not int or observation_steps != 2:
            raise ValueError('INVALID_STEP_CONFIG:startup_observation_steps')
        return cls(
            schema=value["schema"],
            mode=value["mode"],
            board_size_m=board,
            height_above_table_m=height,
            vertical=bool(value["vertical"]),
            orientation_policy=str(value["orientation_policy"]),
            preview_control_steps=int(value["preview_control_steps"]),
            max_candidates=int(value["max_candidates"]),
            max_insertions_per_episode=int(
                value["max_insertions_per_episode"]
            ),
            subject_policy=str(value["subject_policy"]),
            candidate_z_offsets_m=offsets,
            remove_after_crossing=remove_after_crossing,
            crossing_clearance_m=clearance,
            crossing_confirm_steps=confirm_steps,
            crossing_policy=crossing_policy,
            insertion_policy=insertion_policy,
            startup_observation_steps=observation_steps,
            **scalars,
        )

    def record(self):
        value = asdict(self)
        value.pop("_source", None)
        return value

    @property
    def sha256(self):
        return identity(self.record())


def _center(points):
    return np.mean(np.asarray(points, float), axis=0)


def _horizontal_unit(vector):
    value = np.asarray(vector, float)
    value[2] = 0.0
    length = float(np.linalg.norm(value))
    if length <= 1e-9:
        return None
    return value / length


def _receiver_center(geometry):
    references = goal_entities(geometry.get("task_goal_state", []), "receiver")
    candidates = []
    for item in geometry.get("obstacles") or ():
        entity = str(item.get("entity") or item.get("body") or "")
        if references and matches_entity(entity, references):
            candidates.append(np.asarray(item["center_xyz"], float))
    if candidates:
        return np.mean(candidates, axis=0)
    return None


def _operation_points(geometry, role):
    references = goal_entities(geometry.get("task_goal_state", []), role)
    chunks = []
    for item in geometry.get("obstacles") or ():
        if matches_entity(str(item.get("entity") or item.get("body") or ""), references):
            corners = item.get("corners")
            chunks.append(np.asarray(corners, float) if corners else board_corners(
                item["center_xyz"], item["rotation_world_from_box"],
                2.0 * np.asarray(item["half_extents_xyz"], float),
            ))
    return np.concatenate(chunks) if chunks else np.empty((0, 3))


@dataclass(frozen=True)
class InjectionSubject:
    

    kind: str
    body_names: tuple[str, ...]
    collision_geom_ids: tuple[int, ...]
    tracked_collision_geom_ids: tuple[int, ...]
    allowed_collision_geom_ids: tuple[int, ...]
    points_world: np.ndarray
    reference_position: np.ndarray
    episode_phase: str
    hold_confirmed: bool
    possible_bodies: tuple[str, ...] = ()
    contact_body_names: tuple[str, ...] = ()

    def as_dict(self):
        return dict(
            kind=self.kind,
            body_names=list(self.body_names),
            collision_geom_ids=list(self.collision_geom_ids),
            tracked_collision_geom_ids=list(self.tracked_collision_geom_ids),
            allowed_collision_geom_ids=list(self.allowed_collision_geom_ids),
            points_world=self.points_world.tolist(),
            reference_position=self.reference_position.tolist(),
            episode_phase=self.episode_phase,
            hold_confirmed=self.hold_confirmed,
            possible_bodies=list(self.possible_bodies),
            contact_body_names=list(self.contact_body_names),
        )


def _tool_points_world(geometry):
    if geometry.get("tool_points_world"):
        return np.asarray(geometry["tool_points_world"], float)
    local = np.asarray(geometry.get("tool_points_eef") or [], float)
    if not len(local):
        return np.empty((0, 3), float)
    pose = np.asarray(geometry["tool_pose_world"], float)
    return pose[:3, 3] + local @ pose[:3, :3].T


def resolve_injection_subject(geometry):
    
    hold = geometry.get("hold") or {}
    tool_points = _tool_points_world(geometry)
    tool_bodies = tuple(geometry.get("tool_body_names") or ())
    tool_geoms = tuple(int(x) for x in geometry.get("tool_collision_geom_ids") or ())
    possible = tuple(hold.get("possible_bodies") or ())
    if hold.get("confirmed") and hold.get("bodies"):
        points = np.asarray(geometry.get("payload_points_world") or [], float)
        if not len(points) or not np.isfinite(points).all():
            return None, "SUBJECT_GEOMETRY_MISSING"
        payload_bodies = tuple(hold.get("bodies") or ())
        payload_geoms = tuple(
            int(x) for x in geometry.get("payload_collision_geom_ids") or ()
        )
        return InjectionSubject(
            kind="payload",
            body_names=payload_bodies,
            collision_geom_ids=payload_geoms,
            tracked_collision_geom_ids=payload_geoms,
            allowed_collision_geom_ids=tuple(sorted(set(payload_geoms + tool_geoms))),
            points_world=points,
            reference_position=_center(points),
            episode_phase="transport",
            hold_confirmed=True,
            possible_bodies=possible,
            contact_body_names=tuple(sorted(set(payload_bodies + tool_bodies))),
        ), None
    if not len(tool_points) or not np.isfinite(tool_points).all():
        return None, "TOOL_GEOMETRY_MISSING"
    return InjectionSubject(
        kind="tool",
        body_names=tool_bodies,
        collision_geom_ids=tool_geoms,
        tracked_collision_geom_ids=tool_geoms,
        allowed_collision_geom_ids=tool_geoms,
        points_world=tool_points,
        reference_position=np.asarray(
            geometry["tool_pose_world"], float
        )[:3, 3].copy(),
        episode_phase="hold_uncertain" if possible else "approach",
        hold_confirmed=False,
        possible_bodies=possible,
        contact_body_names=tool_bodies,
    ), None


def _coerce_injection_subject(subject):
    if not isinstance(subject, dict):
        return subject
    return InjectionSubject(
        kind=str(subject.get("kind") or "tool"),
        body_names=tuple(subject.get("body_names") or ()),
        collision_geom_ids=tuple(
            int(x) for x in subject.get("collision_geom_ids") or ()
        ),
        tracked_collision_geom_ids=tuple(
            int(x)
            for x in subject.get("tracked_collision_ids")
            or subject.get("collision_geom_ids")
            or ()
        ),
        allowed_collision_geom_ids=tuple(
            int(x)
            for x in subject.get("allowed_collision_geom_ids")
            or subject.get("collision_geom_ids")
            or ()
        ),
        points_world=np.asarray(
            subject.get("points_world") or subject.get("points") or [], float
        ),
        reference_position=np.asarray(
            subject.get("reference_position") or [0.0, 0.0, 0.0], float
        ),
        episode_phase=str(subject.get("episode_phase") or "approach"),
        hold_confirmed=bool(subject.get("hold_confirmed", False)),
        possible_bodies=tuple(subject.get("possible_bodies") or ()),
        contact_body_names=tuple(subject.get("contact_body_names") or ()),
    )


class StepInjectionRuntime(StartupInjectionMixin):
    

    def __init__(self, robot, config: StepInjectionConfig, out, event=None):
        self.robot = robot
        self.config = config
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.event = event or (lambda *args, **kwargs: None)
        self.preview = StepPreview(
            robot,
            board_size=config.board_size_m,
        )
        self.preview_board = ReadonlyBoardGeometry(
            self.preview.robot,
            config.board_size_m,
        )
        self.board = ReadonlyBoardGeometry(robot, config.board_size_m)
        self.source_anchor = None
        self.source_points_xy = None
        self.source_frozen = False
        self.inserted = False
        self.removed = False
        self.active_board = None
        self.removal = None
        self._crossing_count = 0
        self._crossing_last_step = None
        self._crossing_payload_bodies = []
        self.task_start_time_s = float(robot.env.env.sim.data.time)
        self.injection_allowed_after_s = (
            self.task_start_time_s + config.task_start_cooldown_s
        )
        self.pending = None
        self.actual_contacts = []
        self.actual_substeps = []
        self.insertion_step = None
        self.first_contact_step = None
        self.last_verification = None
        self.counts = Counter()
        self.action_timings_s = []
        self._jsonl_streams = {}
        self._action_sequence = 0
        self._candidate_sequence = 0
        self._last_session = None
        self._last_hold_confirmed = False
        self._candidate_index = 0
        if config.insertion_policy == STARTUP_POLICY:
            self._init_startup()
        self._original_step = robot.env.env.sim.step
        self._original_step2 = robot.env.env.sim.step2
        self._last_actual_time = None

        def observe_actual(*args, **kwargs):
            result = self._original_step(*args, **kwargs)
            self._record_actual_physics()
            return result

        def observe_actual2(*args, **kwargs):
            result = self._original_step2(*args, **kwargs)
            self._record_actual_physics()
            return result

        robot.env.env.sim.step = observe_actual
        robot.env.env.sim.step2 = observe_actual2
        write_json(self.out / "step_injection_config.json", config.record())

    def _append_jsonl(self, name, row):
        if not hasattr(self, "_jsonl_streams"):
            self._jsonl_streams = {}
        stream = self._jsonl_streams.get(name)
        if stream is None or stream.closed:
            stream = (self.out / name).open("a")
            self._jsonl_streams[name] = stream
        stream.write(
            __import__("json").dumps(
                row,
                default=lambda value: value.tolist()
                if hasattr(value, "tolist")
                else str(value),
            )
            + "\n"
        )
        if name in ("injection_action_audit.jsonl", "injection_candidate_audit.jsonl"):
            stream.flush()

    def _record_actual_physics(self):
        if self.pending is None:
            return
        from .step_preview import _contact_rows

        data = self.robot.env.env.sim.data
        now = float(data.time)
        if (
            self._last_actual_time is not None
            and now <= self._last_actual_time + 1e-12
        ):
            return
        self._last_actual_time = now
        self.actual_substeps.append(dict(sim_time_s=now))
        rows = _contact_rows(self.robot)
        if self.pending.get('until_passage'):
            rows = [row for row in rows if 'encore_floating_board_fixture' in row['bodies']]
        self.actual_contacts.extend(rows)
        for row in rows:
            if "encore_floating_board_fixture" not in row["bodies"]:
                continue
            self._append_jsonl(
                "injection_contact_truth.jsonl",
                dict(
                    action_id=(self.pending or {}).get("action_id"),
                    sim_time_s=now,
                    native_step=(self.pending or {}).get("context", {}).get(
                        "native_step"
                    ),
                    bodies=row["bodies"],
                    geom_ids=row["geom_ids"],
                    force_n=row["force_n"],
                    distance_m=row["distance_m"],
                    truth_source="mujoco_contact_independent_of_gmo",
                ),
            )

    def _geometry(self):
        return geometry_state(self.robot)

    def _subject_rollout_dict(self, rollout, subject):
        value = rollout.as_dict()
        value["subject_kind"] = subject.kind
        for endpoint in ("start", "end"):
            current = value.get(f"{endpoint}_subject")
            if current is None:
                value[f"{endpoint}_subject"] = (
                    getattr(rollout, f"{endpoint}_payload", None)
                    if subject.kind == "payload"
                    else getattr(rollout, f"{endpoint}_eef", None)
                )
        return value

    def _eligible(self, action, geometry):
        if self.inserted:
            return False, "ALREADY_INSERTED"
        hold = geometry.get("hold") or {}
        session = geometry.get("session")
        if session != getattr(self, "_last_session", None):
            self.source_anchor = None
            self.source_points_xy = None
            self.source_frozen = False
            self._last_session = session
        if not self.source_frozen:
            source_points = _operation_points(geometry, "source")
            if len(source_points):
                self.source_anchor = _center(source_points).copy()
                self.source_points_xy = source_points[:, :2].copy()
                self.source_frozen = True
        subject, subject_reason = resolve_injection_subject(geometry)
        if subject is None:
            return False, subject_reason
        
        
        
        if hold.get("confirmed") and not getattr(self, "_last_hold_confirmed", False):
            if subject.kind == "payload":
                self.source_anchor = subject.reference_position.copy()
                self.source_points_xy = subject.points_world[:, :2].copy()
                self.source_frozen = True
        self._last_hold_confirmed = bool(hold.get("confirmed"))
        receiver = _receiver_center(geometry)
        if receiver is None:
            return False, "PHASE_PROGRESS_UNAVAILABLE:RECEIVER_UNAVAILABLE"
        if self.source_anchor is None:
            return False, "PHASE_PROGRESS_UNAVAILABLE:SOURCE_ANCHOR_UNAVAILABLE"
        source = np.asarray(self.source_anchor, float)
        delta = receiver[:2] - source[:2]
        denominator = float(delta @ delta)
        if denominator < 0.05 ** 2:
            return False, "PHASE_PROGRESS_UNAVAILABLE:SOURCE_RECEIVER_TOO_CLOSE"
        progress = float(
            (subject.reference_position[:2] - source[:2]) @ delta / denominator
        )
        if progress < 0.0 or progress > self.config.phase_progress_max:
            return False, f"PROGRESS_OUT_OF_RANGE:{progress:.3f}"
        return True, dict(
            subject=subject.as_dict(),
            subject_kind=subject.kind,
            episode_phase=subject.episode_phase,
            subject_reference=subject.reference_position.tolist(),
            receiver_center=receiver.tolist(),
            phase_progress=progress,
            transport_progress=progress,
            diagnostics=dict(
                gripper_command=float(hold.get("gripper_command", 0.0)),
                hold_confirmed=bool(hold.get("confirmed")),
                hold_bodies=list(hold.get("bodies") or []),
                possible_bodies=list(hold.get("possible_bodies") or []),
                payload_lift_clearance_m=self.config.payload_lift_clearance_m,
                payload_lift_requirement_legacy=True,
            ),
        )

    def _candidate_boards(
        self, action, geometry, free, reason, subject=None, audits=None
    ):
        if subject is None:
            subject, subject_reason = resolve_injection_subject(geometry)
            if subject is None:
                if audits is not None:
                    audits.append(dict(candidate_index=None, first_failure=subject_reason))
                return
        else:
            subject = _coerce_injection_subject(subject)
        payload = np.asarray(subject.points_world, float)
        subject_start = (
            free.start_subject
            if getattr(free, "start_subject", None) is not None
            else free.start_payload
            if subject.kind == "payload"
            else free.start_eef
        )
        subject_end = (
            free.end_subject
            if getattr(free, "end_subject", None) is not None
            else free.end_payload
            if subject.kind == "payload"
            else free.end_eef
        )
        if subject_start is None or subject_end is None:
            if audits is not None:
                audits.append(dict(
                    candidate_index=None, first_failure="SUBJECT_TRACKING_LOST",
                    subject=subject.kind,
                ))
            return
        free_start = np.asarray(subject_start, float)
        free_end = np.asarray(subject_end, float)
        direction = _horizontal_unit(free_end - free_start)
        if direction is None:
            if audits is not None:
                audits.append(dict(
                    candidate_index=None, first_failure="ZERO_HORIZONTAL",
                    free_dx_m=float(free_end[0] - free_start[0]),
                    free_dy_m=float(free_end[1] - free_start[1]),
                    free_dz_m=float(free_end[2] - free_start[2]),
                ))
            return
        free_forward = float((free_end - free_start)[:2] @ direction[:2])
        minimum_travel = max(
            self.config.min_free_horizontal_displacement_m,
            self.config.initial_clearance_m / self.config.max_forward_progress_ratio,
            self.config.initial_clearance_m + self.config.min_forward_progress_reduction_m,
        )
        if self.config.max_contact_time_s > self.config.control_period_s + 1e-12:
            
            
            minimum_travel = self.config.min_free_horizontal_displacement_m
        if free_forward < minimum_travel:
            if audits is not None:
                audits.append(dict(
                    candidate_index=None, first_failure="SINGLE_STEP_TOO_SHORT",
                    free_forward_m=free_forward, minimum_travel_m=minimum_travel,
                ))
            return
        vertical = abs(float((free_end - free_start)[2]))
        ratio = vertical / max(free_forward, 1e-12)
        if ratio > self.config.max_vertical_to_horizontal_displacement + 1e-12:
            if audits is not None:
                audits.append(dict(
                    candidate_index=None, first_failure="VERTICAL_RATIO_EXCEEDED",
                    vertical_m=vertical, free_forward_m=free_forward,
                    vertical_ratio=ratio,
                    threshold=self.config.max_vertical_to_horizontal_displacement,
                ))
            return
        if free.start_tool_rotation is not None and free.end_tool_rotation is not None:
            relative = np.asarray(free.end_tool_rotation) @ np.asarray(free.start_tool_rotation).T
            angle = math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))
            if angle > self.config.max_tool_rotation_rad:
                if audits is not None:
                    audits.append(dict(
                        candidate_index=None, first_failure="TOOL_ROTATION_EXCEEDED",
                        rotation_rad=angle,
                        threshold=self.config.max_tool_rotation_rad,
                    ))
                return
        
        tangent = np.asarray([direction[1], -direction[0], 0.0])
        z_axis = np.asarray([0.0, 0.0, 1.0])
        rotation = np.column_stack((tangent, direction, z_axis))
        along = payload @ direction
        tangent_values = payload @ tangent
        z_values = payload[:, 2]
        front = float(along.max())
        tangent_mid = (float(tangent_values.min()) + float(tangent_values.max())) / 2.0
        z_mid = (float(z_values.min()) + float(z_values.max())) / 2.0
        source_points = self.source_points_xy
        if source_points is None:
            source_points = np.asarray(self.source_anchor, float).reshape(1, 3)[:, :2]
        receiver_points = _operation_points(geometry, "receiver")
        for index, offset in enumerate(self.config.candidate_z_offsets_m):
            if index >= self.config.max_candidates:
                break
            center = (
                tangent_mid * tangent
                + (front + self.config.board_size_m[1] / 2.0
                   + self.config.initial_clearance_m) * direction
                + (z_mid + float(offset)) * z_axis
            )
            low, high = np.asarray(geometry["workspace"]["min_xyz"]), np.asarray(
                geometry["workspace"]["max_xyz"]
            )
            table_z = float(geometry.get("table_z_m", 0.0))
            center, size, height_clip = clip_board_height(
                center, self.config.board_size_m,
                max(float(low[2]), table_z + self.config.height_above_table_m[0]),
                min(float(high[2]), table_z + self.config.height_above_table_m[1]),
            )
            if center is None:
                if audits is not None:
                    audits.append(dict(
                        candidate_index=index, first_failure="NO_BOARD_AFTER_HEIGHT_CLIP",
                        height_clip=height_clip,
                    ))
                continue
            corners = board_corners(center, rotation, size)
            height_audit = dict(height_clip=height_clip, size_m=size.tolist())
            if np.any(corners[:, :2] < low[:2]) or np.any(corners[:, :2] > high[:2]):
                if audits is not None:
                    audits.append(dict(
                        candidate_index=index, first_failure="OUT_OF_WORKSPACE",
                        board_lowest_m=float(corners[:, 2].min()),
                        board_highest_m=float(corners[:, 2].max()),
                        **height_audit,
                    ))
                continue
            source_distance = polygon_distance(corners[:, :2], source_points)
            if source_distance < self.config.operation_padding_xy_m:
                if audits is not None:
                    audits.append(dict(
                        candidate_index=index, first_failure="SOURCE_XY_PROTECTED",
                        source_xy_distance_m=float(source_distance),
                        threshold_m=self.config.operation_padding_xy_m,
                        **height_audit,
                    ))
                continue
            receiver_distance = (
                polygon_distance(corners[:, :2], receiver_points[:, :2])
                if len(receiver_points)
                else None
            )
            if receiver_distance is not None and receiver_distance < self.config.operation_padding_xy_m:
                if audits is not None:
                    audits.append(dict(
                        candidate_index=index, first_failure="RECEIVER_XY_PROTECTED",
                        receiver_xy_distance_m=float(receiver_distance),
                        threshold_m=self.config.operation_padding_xy_m,
                        **height_audit,
                    ))
                continue
            
            
            self.preview.restore(self.preview.capture())
            self.preview_board.set_size(size)
            distances = self.preview_board.distances(center, rotation)
            minimum_distance = min(
                (float(distance) for _, _, distance in distances), default=0.0
            )
            if minimum_distance < self.config.initial_clearance_m:
                if audits is not None:
                    audits.append(dict(
                        candidate_index=index,
                        first_failure="INITIAL_CLEARANCE_TOO_SMALL",
                        initial_clearance_m=minimum_distance,
                        threshold_m=self.config.initial_clearance_m,
                        **height_audit,
                    ))
                continue
            prediction = None
            if self.config.max_contact_time_s > self.config.control_period_s + 1e-12:
                from .contact_prediction import predict_contact

                prediction = predict_contact(
                    payload, (free_end - free_start) / self.config.control_period_s,
                    center, rotation, size,
                )
                contact_time = prediction["first_contact_time_s"]
                if contact_time is None or contact_time > self.config.max_contact_time_s + 1e-12:
                    if audits is not None:
                        audits.append(dict(
                            candidate_index=index,
                            first_failure="CONTACT_OUTSIDE_TIME_LIMIT",
                            prediction=prediction,
                            max_contact_time_s=self.config.max_contact_time_s,
                            **height_audit,
                        ))
                    continue
            if audits is not None:
                audits.append(dict(
                    candidate_index=index, first_failure=None,
                    subject=subject.kind, free_forward_m=free_forward,
                    vertical_ratio=ratio, initial_clearance_m=minimum_distance,
                    board_lowest_m=float(corners[:, 2].min()),
                    board_highest_m=float(corners[:, 2].max()),
                    **height_audit,
                ))
            yield dict(
                center=center.tolist(),
                rotation=rotation.tolist(),
                size_m=size.tolist(),
                height_clip=height_clip,
                candidate_index=index,
                direction=direction.tolist(),
                free_forward_m=free_forward,
                initial_clearance_m=self.config.initial_clearance_m,
                subject=subject.as_dict(),
                contact_prediction=prediction,
                max_contact_time_s=self.config.max_contact_time_s,
            )

    def _contact_valid(self, rollout, board, subject):
        board_name = "encore_floating_board_fixture"
        threshold = self.config.contact_force_threshold_n
        if not isinstance(subject, dict):
            subject = dict(
                kind="payload",
                body_names=tuple(subject),
                contact_body_names=tuple(subject),
                collision_geom_ids=(),
            )
        allowed_bodies = set(subject.get("contact_body_names") or subject.get("body_names") or ())
        allowed_geoms = set(
            int(x)
            for x in subject.get("allowed_collision_geom_ids")
            or subject.get("collision_geom_ids")
            or ()
        )

        def intended_contact(row):
            bodies = tuple(row.get("bodies") or ())
            geoms = tuple(row.get("geom_ids") or ())
            if not geoms:
                return any(
                    body != board_name and body in allowed_bodies
                    for body in bodies
                )
            return any(
                body != board_name and (body in allowed_bodies or int(geom) in allowed_geoms)
                for body, geom in zip(
                    bodies,
                    geoms,
                )
            )

        board_contacts = [row for row in rollout.contacts
                          if board_name in row["bodies"] and row["force_n"] >= threshold]
        if any(not intended_contact(row) for row in board_contacts):
            return False, "UNINTENDED_BOARD_CONTACT"
        hits = [
            row
            for row in rollout.contacts
            if board_name in row["bodies"]
            and max(row["force_n"], 0.0) >= threshold
            and intended_contact(row)
        ]
        if not hits:
            return False, "NO_SUBJECT_CONTACT"
        times = sorted({float(row["sim_time_s"]) for row in hits})
        duration_s = getattr(rollout, "duration_s", self.config.control_period_s)
        dt = duration_s / max(1, len(rollout.substeps))
        duration = longest = dt
        for before, after in zip(times, times[1:]):
            duration = duration + dt if after - before <= 1.5 * dt else dt
            longest = max(longest, duration)
        if longest + 1e-12 < self.config.min_contact_duration_s:
            return False, "CONTACT_TOO_SHORT"
        return True, None

    def before_action(self, action, context):
        started = time.perf_counter()
        if not hasattr(self, "_action_sequence"):
            self._action_sequence = 0
        self._action_sequence += 1
        sequence = int(self._action_sequence)
        self._current_action_audit = dict(
            action_id=f"injection-action-{sequence:08d}",
            action_sequence=sequence,
            native_step=context.get("native_step"),
            sim_time_s=context.get("sim_time_s"),
            wall_time_s=time.time(),
            recovery_phase=context.get("recovery_phase"),
            session=context.get("session"),
            raw_action=np.asarray(action, float).tolist(),
            stage_reached="HOOK_ENTERED",
            final_reason=None,
            subject=None,
            episode_phase=None,
            phase_progress=None,
            diagnostics={},
            config_sha256=self.config.sha256,
            compute_s=None,
        )
        try:
            return self._before_action(action, context)
        finally:
            elapsed = time.perf_counter() - started
            if getattr(self, "_current_action_audit", None) is not None:
                self._current_action_audit["compute_s"] = elapsed
                self._append_jsonl(
                    "injection_action_audit.jsonl",
                    self._current_action_audit,
                )
                self._current_action_audit = None
            self.action_timings_s.append(elapsed)
            self.counts['observed_actions'] += 1
            self._append_jsonl('step_preview_timings.jsonl', dict(
                native_step=context.get('native_step'), phase='total',
                compute_s=elapsed, control_period_s=self.config.control_period_s,
                over_control_period=elapsed > self.config.control_period_s,
            ))

    def _before_action(self, action, context):
        audit = self._current_action_audit
        if self.inserted:
            self._refresh_pending_contact_action(action, context)
            if audit is not None:
                audit.update(stage_reached="INSERTED", final_reason="ALREADY_INSERTED")
            return None
        if self.config.insertion_policy == STARTUP_POLICY:
            return self._before_startup_action(action, context)
        if context.get("recovery_phase") != "PROGRAM":
            if audit is not None:
                audit.update(
                    stage_reached="RECOVERY_PHASE",
                    final_reason="PHASE_NOT_PROGRAM",
                    recovery_phase=context.get("recovery_phase"),
                )
            return None
        current_time = context.get("sim_time_s")
        if current_time is None:
            try:
                current_time = float(self.robot.env.env.sim.data.time)
            except (AttributeError, TypeError, ValueError):
                current_time = None
        task_start = getattr(self, "task_start_time_s", None)
        allowed_after = getattr(self, "injection_allowed_after_s", None)
        if task_start is None and current_time is not None:
            task_start = float(current_time)
            allowed_after = task_start + self.config.task_start_cooldown_s
            self.task_start_time_s = task_start
            self.injection_allowed_after_s = allowed_after
        elapsed = (
            float(current_time) - float(task_start)
            if current_time is not None
            and task_start is not None
            and math.isfinite(float(current_time))
            and math.isfinite(float(task_start))
            else None
        )
        if (
            elapsed is not None
            and allowed_after is not None
            and elapsed + 1e-9 < self.config.task_start_cooldown_s
        ):
            reason = "TASK_START_COOLDOWN_ACTIVE"
            self.counts[reason] += 1
            if audit is not None:
                audit.update(
                    stage_reached="TASK_COOLDOWN",
                    final_reason=reason,
                    diagnostics=dict(
                        task_start_time_s=float(task_start),
                        sim_time_s=float(current_time),
                        elapsed_s=float(elapsed),
                        cooldown_s=self.config.task_start_cooldown_s,
                        injection_allowed_after_s=float(allowed_after),
                    ),
                )
            self.event(
                "STEP_INJECTION_COOLDOWN",
                reason=reason,
                task_start_time_s=float(task_start),
                elapsed_s=float(elapsed),
                cooldown_s=self.config.task_start_cooldown_s,
                injection_allowed_after_s=float(allowed_after),
            )
            return None
        geometry = self._geometry()
        if audit is not None:
            audit.update(
                stage_reached="GEOMETRY_READ",
                diagnostics=dict(
                    sim_time_s=geometry.get("sim_time_s"),
                    native_step=geometry.get("native_step"),
                    gripper_command=(geometry.get("hold") or {}).get("gripper_command"),
                    hold_confirmed=(geometry.get("hold") or {}).get("confirmed"),
                    hold_bodies=(geometry.get("hold") or {}).get("bodies", []),
                    possible_bodies=(geometry.get("hold") or {}).get("possible_bodies", []),
                ),
            )
        eligible, detail = self._eligible(action, geometry)
        subject = None
        if eligible:
            subject = _coerce_injection_subject(detail["subject"])
            if audit is not None:
                audit.update(
                    stage_reached="ELIGIBILITY_PASS",
                    subject=subject.as_dict(),
                    episode_phase=subject.episode_phase,
                    phase_progress=detail.get("phase_progress"),
                )
        self._append_jsonl(
            "step_eligibility.jsonl",
            dict(
                native_step=context.get("native_step"),
                eligible=bool(eligible),
                detail=detail,
                subject=None if subject is None else subject.as_dict(),
            ),
        )
        if not eligible:
            reason = str(detail)
            self.counts[reason.split(":")[0]] += 1
            if audit is not None:
                audit.update(stage_reached="ELIGIBILITY", final_reason=reason)
            self.event(
                "STEP_INJECTION_NOT_ELIGIBLE",
                reason=reason,
                native_step=context.get("native_step"),
            )
            return None
        self.counts["eligible_actions"] += 1
        snapshot = self.preview.capture()
        payload_bodies = list(subject.body_names) if subject.kind == "payload" else []
        subject_dict = subject.as_dict()
        free = self.preview.rollout(
            action, payload_bodies=payload_bodies, subject=subject_dict
        )
        self.counts["free_previews"] += 1
        self.preview.assert_main_unchanged(snapshot)
        if audit is not None:
            audit.update(stage_reached="FREE_PREVIEW")
        self._append_jsonl(
            "step_preview_timings.jsonl",
            dict(
                native_step=context.get("native_step"),
                phase="free",
                subject_kind=subject.kind,
                compute_s=free.compute_s,
                substeps=len(free.substeps),
            ),
        )
        candidate_audits = []
        candidate = None
        selected_ratio = selected_reduction = selected_penetration = None
        for proposed in self._candidate_boards(
            action,
            geometry,
            free,
            detail,
            subject=subject,
            audits=candidate_audits,
        ):
            if not hasattr(self, "_candidate_sequence"):
                self._candidate_sequence = 0
            self._candidate_sequence += 1
            candidate_id = f"injection-candidate-{self._candidate_sequence:08d}"
            proposed["candidate_id"] = candidate_id
            for row in candidate_audits:
                if (
                    row.get("candidate_index") == proposed["candidate_index"]
                    and row.get("candidate_id") is None
                ):
                    row["candidate_id"] = candidate_id
            self.counts["candidate_previews"] += 1
            self._append_jsonl("step_candidates.jsonl", proposed)
            board = dict(center=proposed["center"], rotation=proposed["rotation"],
                         size_m=proposed.get("size_m", self.config.board_size_m))
            rollout = self.preview.rollout(
                action,
                board=board,
                payload_bodies=payload_bodies,
                subject=subject_dict,
            )
            self.preview.assert_main_unchanged(snapshot)
            self._append_jsonl(
                "step_preview_timings.jsonl",
                dict(
                    native_step=context.get("native_step"),
                    phase="board",
                    candidate_id=candidate_id,
                    candidate_index=proposed["candidate_index"],
                    subject_kind=subject.kind,
                    compute_s=rollout.compute_s,
                    substeps=len(rollout.substeps),
                ),
            )
            valid, reason = self._contact_valid(rollout, board, subject_dict)
            prediction = proposed.get("contact_prediction") or {}
            contact_time = prediction.get("first_contact_time_s")
            preview_penetration = max(
                (max(0.0, -float(row["distance_m"])) for row in rollout.contacts
                 if "encore_floating_board_fixture" in row["bodies"]), default=0.0,
            )
            if (not valid and reason == "NO_SUBJECT_CONTACT"
                    and contact_time is not None
                    and self.config.control_period_s < contact_time <= self.config.max_contact_time_s + 1e-12
                    and preview_penetration <= self.config.max_penetration_m):
                
                
                candidate = proposed
                candidate["validation_mode"] = "predicted_contact_pending_actual"
                for row in candidate_audits:
                    if row.get("candidate_index") == proposed["candidate_index"] and row.get("first_failure") is None:
                        row.update(
                            physics_verified=False,
                            contact_prediction=prediction,
                            validation_mode=candidate["validation_mode"],
                        )
                break
            if not valid:
                self.counts[reason] += 1
                for row in candidate_audits:
                    if row.get("candidate_index") == proposed["candidate_index"] and row.get("first_failure") is None:
                        row.update(first_failure=reason, contact_reason=reason)
                self.event(
                    "STEP_INJECTION_NO_VALID_CANDIDATE",
                    reason=reason,
                    candidate=proposed,
                )
                continue
            points = [
                getattr(free, "start_subject", None)
                if getattr(free, "start_subject", None) is not None
                else free.start_payload
                if subject.kind == "payload"
                else free.start_eef,
                getattr(free, "end_subject", None)
                if getattr(free, "end_subject", None) is not None
                else free.end_payload
                if subject.kind == "payload"
                else free.end_eef,
                getattr(rollout, "start_subject", None)
                if getattr(rollout, "start_subject", None) is not None
                else rollout.start_payload
                if subject.kind == "payload"
                else rollout.start_eef,
                getattr(rollout, "end_subject", None)
                if getattr(rollout, "end_subject", None) is not None
                else rollout.end_payload
                if subject.kind == "payload"
                else rollout.end_eef,
            ]
            if any(
                p is None or not np.isfinite(np.asarray(p, float)).all()
                for p in points
            ):
                reason = "SUBJECT_TRACKING_LOST"
                self.counts[reason] += 1
                for row in candidate_audits:
                    if row.get("candidate_index") == proposed["candidate_index"] and row.get("first_failure") is None:
                        row.update(first_failure=reason)
                self.event(
                    "STEP_INJECTION_NO_VALID_CANDIDATE",
                    reason=reason,
                    candidate=proposed,
                )
                continue
            free_start, free_end, board_start, board_end = (
                np.asarray(p, float) for p in points
            )
            direction = np.asarray(proposed["direction"], float)
            d_free = float((free_end - free_start) @ direction)
            d_board = float((board_end - board_start) @ direction)
            reduction = d_free - d_board
            ratio = d_board / max(d_free, 1e-9)
            penetration = max(
                (
                    max(0.0, -float(row["distance_m"]))
                    for row in rollout.contacts
                    if "encore_floating_board_fixture" in row["bodies"]
                ),
                default=0.0,
            )
            if penetration > self.config.max_penetration_m:
                reason = "PENETRATION_TOO_LARGE"
            elif ratio > self.config.max_forward_progress_ratio:
                reason = "BLOCK_RATIO_TOO_HIGH"
            elif reduction < self.config.min_forward_progress_reduction_m:
                reason = "BLOCK_REDUCTION_TOO_SMALL"
            else:
                reason = None
            for row in candidate_audits:
                if row.get("candidate_index") == proposed["candidate_index"] and row.get("first_failure") is None:
                    row.update(
                        first_failure=reason,
                        free_forward_m=d_free,
                        board_forward_m=d_board,
                        forward_progress_ratio=ratio,
                        forward_progress_reduction_m=reduction,
                        board_penetration_m=penetration,
                        thresholds=dict(
                            max_forward_progress_ratio=self.config.max_forward_progress_ratio,
                            min_forward_progress_reduction_m=self.config.min_forward_progress_reduction_m,
                            max_penetration_m=self.config.max_penetration_m,
                        ),
                    )
            if reason is not None:
                self.counts[reason] += 1
                self.event(
                    "STEP_INJECTION_NO_VALID_CANDIDATE",
                    reason=reason,
                    candidate=proposed,
                    ratio=ratio,
                    reduction_m=reduction,
                    free_forward_m=d_free,
                    board_forward_m=d_board,
                    board_penetration_m=penetration,
                )
                continue
            candidate = proposed
            selected_ratio, selected_reduction = ratio, reduction
            selected_penetration = penetration
            break
        action_id = audit["action_id"] if audit is not None else f"native-{context.get('native_step')}"
        for row in candidate_audits:
            row.update(
                action_id=action_id,
                native_step=context.get("native_step"),
                sim_time_s=context.get("sim_time_s"),
                subject_kind=subject.kind,
                episode_phase=subject.episode_phase,
                config_sha256=self.config.sha256,
            )
            row.setdefault("candidate_id", None)
            self._append_jsonl("injection_candidate_audit.jsonl", row)
        if candidate is None:
            self.counts["no_verified_candidate"] += 1
            failures = [str(row.get("first_failure")) for row in candidate_audits if row.get("first_failure")]
            final_reason = failures[-1] if failures else "NO_FEASIBLE_BOARD_GEOMETRY"
            if audit is not None:
                audit.update(
                    stage_reached="CANDIDATE_PREVIEW",
                    final_reason=final_reason,
                    candidate_audit_count=len(candidate_audits),
                )
            self.event(
                "STEP_INJECTION_NO_VALID_CANDIDATE",
                reason=final_reason,
                phase_progress=detail.get("phase_progress"),
                subject=subject.as_dict(),
            )
            return None
        self.preview.assert_main_unchanged(snapshot)
        self.board.set_size(candidate.get("size_m", self.config.board_size_m))
        self.board.pin(
            candidate["center"],
            _rotation_to_wxyz(candidate["rotation"]),
        )
        self.inserted = True
        self.active_board = candidate
        self._crossing_payload_bodies = list(payload_bodies)
        self.insertion_step = int(context["native_step"])
        self.counts["insertions"] += 1
        self.actual_contacts = []
        self.actual_substeps = []
        self._last_actual_time = None
        self.pending = dict(
            snapshot=snapshot,
            candidate=candidate,
            free=self._subject_rollout_dict(free, subject),
            preview=self._subject_rollout_dict(rollout, subject),
            context=dict(context),
            subject=subject_dict,
            payload_bodies=payload_bodies,
            held_bodies=payload_bodies,
            action_id=action_id,
        )
        if candidate.get("validation_mode") == "predicted_contact_pending_actual":
            start_time = float(geometry.get("sim_time_s", context.get("sim_time_s") or 0.0))
            self.pending.update(
                contact_window=True,
                insertion_time_s=start_time,
                contact_deadline_s=start_time + self.config.max_contact_time_s,
                first_contact_time_s=None,
                current_free=self._subject_rollout_dict(free, subject),
                current_preview=self._subject_rollout_dict(rollout, subject),
                current_start_time_s=start_time,
            )
        write_json(
            self.out / "step_preview_selected.npz.json",
            dict(
                candidate=candidate,
                free=self._subject_rollout_dict(free, subject),
                preview=self._subject_rollout_dict(rollout, subject),
                subject=subject_dict,
            ),
        )
        np.savez_compressed(
            self.out / "step_preview_selected.npz",
            free_eef=np.asarray([row["eef"] for row in free.substeps], float),
            board_eef=np.asarray([row["eef"] for row in rollout.substeps], float),
            free_subject=np.asarray([free.start_subject, free.end_subject], float),
            board_subject=np.asarray([rollout.start_subject, rollout.end_subject], float),
            board_contacts=np.asarray(
                [[row["sim_time_s"], row["distance_m"], row["force_n"]] for row in rollout.contacts],
                float,
            ),
        )
        if self.source_anchor is not None:
            write_json(
                self.out / "task_operation_regions.json",
                dict(
                    schema="pyrua-live-step-regions-v1",
                    source_anchor_xyz=self.source_anchor.tolist(),
                    receiver_center_xyz=detail.get("receiver_center"),
                    source_padding_xy_m=self.config.operation_padding_xy_m,
                ),
            )
        if audit is not None:
            audit.update(
                stage_reached="SELECTED",
                final_reason=None,
                candidate_id=candidate["candidate_id"],
                candidate_audit_count=len(candidate_audits),
            )
        self.event(
            "STEP_INJECTION_PREDICTED" if self.pending.get("contact_window") else "STEP_INJECTION_VERIFIED",
            candidate=candidate,
            subject=subject_dict,
            ratio=selected_ratio,
            reduction_m=selected_reduction,
            board_penetration_m=selected_penetration,
        )
        return dict(inserted=True, candidate=candidate, subject=subject_dict)

    def _refresh_pending_contact_action(self, action, context):
        pending = getattr(self, "pending", None)
        if not pending or not pending.get("contact_window"):
            return
        if pending.get('until_passage'):
            pending['context'] = dict(context)
            pending['current_action_program'] = context.get('recovery_phase') == 'PROGRAM'
            if not pending['current_action_program']:
                pending['current_free'] = None
                return
        if context.get("recovery_phase") != "PROGRAM":
            pending["interrupted_reason"] = "RECOVERY_INTERRUPTED_CONTACT_WINDOW"
            return
        
        
        
        snapshot = self.preview.capture()
        free = self.preview.rollout(
            action,
            board=dict(center=[0.0, 0.0, -5.0], rotation=np.eye(3).tolist()),
            payload_bodies=pending["payload_bodies"],
            subject=pending["subject"],
        )
        self.preview.assert_main_unchanged(snapshot)
        pending["current_free"] = free.as_dict()
        pending["current_preview"] = None
        pending["current_start_time_s"] = float(context["sim_time_s"])
        self.counts["contact_window_free_previews"] += 1

    def _verify_pending_contact(self, context, outcome, actual_center):
        pending = self.pending
        if pending.get('until_passage'):
            return self._verify_startup_contact(context, outcome, actual_center)
        now = float(outcome["sim_time_s"])
        elapsed = now - pending["insertion_time_s"]
        deadline = pending["contact_deadline_s"]
        board_contacts = [
            row for row in self.actual_contacts
            if "encore_floating_board_fixture" in row["bodies"]
            and row["force_n"] >= self.config.contact_force_threshold_n
        ]
        if board_contacts and pending["first_contact_time_s"] is None:
            pending["first_contact_time_s"] = min(float(row["sim_time_s"]) for row in board_contacts)
            if self.first_contact_step is None:
                self.first_contact_step = int(context["native_step"])
        contact_valid, contact_reason = self._contact_valid(
            SimpleNamespace(contacts=self.actual_contacts, substeps=self.actual_substeps,
                            duration_s=elapsed),
            pending["candidate"], pending["subject"],
        )
        timely = (pending["first_contact_time_s"] is not None
                  and pending["first_contact_time_s"] <= deadline + 1e-9)
        free = pending["current_free"]
        start = np.asarray(free["start_subject"], float)
        direction = np.asarray(pending["candidate"]["direction"], float)
        free_forward = float((np.asarray(free["end_subject"], float) - start) @ direction)
        actual_forward = (float((np.asarray(actual_center, float) - start) @ direction)
                          if actual_center is not None and np.isfinite(actual_center).all() else None)
        ratio = (actual_forward / free_forward
                 if actual_forward is not None and free_forward > 1e-9 else None)
        penetration = max((max(0.0, -float(row["distance_m"])) for row in self.actual_contacts
                           if "encore_floating_board_fixture" in row["bodies"]), default=0.0)
        
        
        
        effective = bool(
            timely and contact_valid and ratio is not None
            and free_forward >= self.config.min_free_horizontal_displacement_m
            and ratio <= self.config.max_forward_progress_ratio
            and free_forward - actual_forward >= self.config.min_forward_progress_reduction_m
            and penetration <= self.config.max_penetration_m
            and not pending.get("interrupted_reason")
        )
        invalid = ("SUBJECT_TRACKING_LOST" if actual_forward is None
                   else "UNINTENDED_BOARD_CONTACT" if contact_reason == "UNINTENDED_BOARD_CONTACT"
                   else "PENETRATION_TOO_LARGE" if penetration > self.config.max_penetration_m
                   else pending.get("interrupted_reason"))
        
        
        expired = (now >= deadline - 1e-9 if not timely else
                   now >= max(deadline, pending["first_contact_time_s"]
                              + self.config.min_contact_duration_s) - 1e-9)
        complete = bool(effective or invalid or expired or outcome.get("terminated"))
        reason = (invalid or (None if effective else
                  "CONTACT_DEADLINE_EXCEEDED" if not timely and now >= deadline - 1e-9 else
                  contact_reason if not contact_valid else
                  "ACTUAL_BLOCK_NOT_VERIFIED"))
        preview = pending.get("current_preview")
        preview_forward = (float((np.asarray(preview["end_subject"], float)
                                  - np.asarray(preview["start_subject"], float)) @ direction)
                           if preview is not None else None)
        result = dict(
            schema="pyrua-live-step-actual-verification-v3",
            action_id=pending.get("action_id"), native_step=context.get("native_step"),
            subject=pending["subject"], validation_mode="predicted_contact_pending_actual",
            pending=not complete, insertion_time_s=pending["insertion_time_s"],
            max_contact_time_s=self.config.max_contact_time_s,
            first_contact_time_s=pending["first_contact_time_s"],
            elapsed_s=elapsed, contact_within_deadline=bool(timely),
            contact_reason=contact_reason, intended_contact=bool(contact_valid),
            actual_forward_m=actual_forward, free_forward_m=free_forward,
            actual_forward_progress_ratio=ratio, preview_forward_m=preview_forward,
            board_penetration_m=penetration, effective_block=effective,
            mismatch=bool(invalid), mismatch_reason=invalid,
            verification_reason=reason if complete else None,
            subject_center=actual_center, task_success=bool(outcome.get("task_success")),
            contacts=self.actual_contacts,
        )
        self._append_jsonl("step_contact_window.jsonl", result)
        write_json(self.out / "step_actual_verification.json", result)
        if not complete:
            return None
        self.last_verification = result
        self.pending = None
        self.counts["actual_effective_blocks"] += int(effective)
        self.counts["preview_actual_mismatches"] += int(bool(invalid))
        if reason is not None:
            self.counts[reason] += 1
        self.event("BOARD_INSERTED" if effective else "STEP_CONTACT_NOT_VERIFIED",
                   first_contact_time_s=result["first_contact_time_s"],
                   contact_within_deadline=bool(timely), reason=reason)
        return result

    def after_action(self, action, context, outcome):
        if self.config.insertion_policy == STARTUP_POLICY and not self.inserted:
            self._observe_startup_step(action, context)
        result = self._verify_after_action(action, context, outcome)
        self._remove_if_crossed(context, outcome)
        return result

    def _remove_if_crossed(self, context, outcome):
        if (
            not self.config.remove_after_crossing
            or not getattr(self, "inserted", False)
            or getattr(self, "removed", False)
            or getattr(self, "active_board", None) is None
        ):
            return
        step = int(context["native_step"])
        previous_step = getattr(self, "_crossing_last_step", None)
        if step == previous_step:
            return
        self._crossing_last_step = step
        geometry = self._geometry()
        tracked = set(getattr(self, "_crossing_payload_bodies", ()))
        tracked.update((geometry.get("hold") or {}).get("bodies") or ())
        if tracked != set(geometry.get("payload_body_names") or ()):
            geometry = geometry_state(self.robot, payload_bodies=sorted(tracked))
        tool = _tool_points_world(geometry)
        payload = np.asarray(geometry.get("payload_points_world") or [], float)
        valid = bool(
            len(tool) and np.isfinite(tool).all()
            and (not tracked or (len(payload) and np.isfinite(payload).all()))
        )
        candidate = self.active_board
        center = np.asarray(candidate["center"], float)
        points = np.concatenate([tool, payload.reshape(-1, 3)]) if len(payload) else tool
        passage = passage_evidence(
            points if valid else [], geometry.get("tool_pose_world"), candidate,
            self.config.board_size_m, self.config.crossing_clearance_m,
            self.config.crossing_policy,
        )
        passed = bool(valid and passage['passage_clear'])
        clearance = None
        payload_clearance = None
        if passed:
            distances = self.board.distances(candidate["center"], candidate["rotation"])
            robot_distances = [
                distance for _, body, distance in distances
                if body.startswith(("robot0_", "gripper0_"))
            ]
            if robot_distances and all(math.isfinite(v) for v in robot_distances):
                
                
                clearance = min(0.05, float(min(robot_distances)))
            payload_clear = not tracked
            if tracked:
                ids = set(geometry.get("payload_collision_geom_ids") or ())
                measured = {geom: distance for geom, _, distance in distances}
                if ids and ids <= measured.keys() and all(math.isfinite(measured[g]) for g in ids):
                    payload_clearance = min(0.05, min(measured[g] for g in ids))
                    payload_clear = payload_clearance >= self.config.crossing_clearance_m
            passed = bool(
                clearance is not None and math.isfinite(clearance)
                and clearance >= self.config.crossing_clearance_m
                and payload_clear
                and (self.pending is None or self.pending.get('until_passage'))
            )
        previous = getattr(self, "_crossing_count", 0) if previous_step == step - 1 else 0
        self._crossing_count = previous + 1 if passed else 0
        evidence = dict(
            schema="pyrua-board-crossing-v2", native_step=step,
            observed_sim_time_s=outcome.get("sim_time_s"),
            **passage,
            minimum_robot_clearance_m=clearance,
            minimum_payload_clearance_m=payload_clearance,
            required_clearance_m=self.config.crossing_clearance_m,
            payload_bodies=sorted(tracked), geometry_available=valid,
            consecutive_clear_steps=self._crossing_count,
            required_clear_steps=self.config.crossing_confirm_steps,
            crossed=passed,
        )
        self._append_jsonl("board_crossing.jsonl", evidence)
        if self._crossing_count < self.config.crossing_confirm_steps:
            return
        if self.pending is not None and self.pending.get('until_passage'):
            self._finish_startup_contact('BOARD_PASSED_WITHOUT_VERIFIED_BLOCK')
        self.board.remove()
        self.removed = True
        self.removal = dict(evidence, reason="BOARD_CROSSED", board_center=center.tolist())
        self.counts["removals_after_crossing"] += 1
        write_json(self.out / "board_removal.json", self.removal)
        self.event("BOARD_REMOVED_AFTER_CROSSING", **self.removal)

    def _verify_after_action(self, action, context, outcome):
        if self.pending is None:
            return None
        pending = self.pending
        subject = pending["subject"]
        geometry = geometry_state(
            self.robot,
            payload_bodies=pending["payload_bodies"],
        )
        if subject["kind"] == "payload":
            points = np.asarray(geometry.get("payload_points_world") or [], float)
            actual_center = (
                _center(points).tolist() if len(points) and np.isfinite(points).all() else None
            )
        else:
            actual_center = np.asarray(
                geometry["tool_pose_world"], float
            )[:3, 3].tolist()
        if pending.get("contact_window"):
            return self._verify_pending_contact(context, outcome, actual_center)
        direction = np.asarray(pending["candidate"]["direction"], float)
        start_subject = np.asarray(pending["preview"]["start_subject"], float)
        actual_end = (
            np.asarray(actual_center, float)
            if actual_center is not None and np.isfinite(actual_center).all()
            else None
        )
        actual_forward = (
            float((actual_end - start_subject) @ direction)
            if actual_end is not None
            else None
        )
        preview_forward = float(
            (
                np.asarray(pending["preview"]["end_subject"], float)
                - start_subject
            )
            @ direction
        )
        contact_valid, contact_reason = self._contact_valid(
            SimpleNamespace(
                contacts=self.actual_contacts, substeps=self.actual_substeps
            ),
            pending["candidate"],
            subject,
        )
        if any(
            "encore_floating_board_fixture" in row["bodies"]
            and row["force_n"] >= self.config.contact_force_threshold_n
            for row in self.actual_contacts
        ):
            self.first_contact_step = int(context["native_step"])
        free_forward = pending["candidate"]["free_forward_m"]
        actual_ratio = (
            actual_forward / max(free_forward, 1e-9)
            if actual_forward is not None
            else None
        )
        effective_block = bool(
            contact_valid
            and actual_ratio is not None
            and actual_ratio <= self.config.max_forward_progress_ratio
            and free_forward - actual_forward
            >= self.config.min_forward_progress_reduction_m
        )
        if actual_forward is None:
            mismatch_reason = "SUBJECT_TRACKING_LOST"
        elif abs(actual_forward - preview_forward) > 0.001:
            mismatch_reason = "PREVIEW_MAIN_MISMATCH"
        elif not contact_valid:
            mismatch_reason = contact_reason
        else:
            mismatch_reason = None
        mismatch = mismatch_reason is not None
        result = dict(
            schema="pyrua-live-step-actual-verification-v2",
            action_id=pending.get("action_id"),
            native_step=context.get("native_step"),
            subject=subject,
            actual_forward_m=actual_forward,
            preview_forward_m=preview_forward,
            mismatch=bool(mismatch),
            mismatch_reason=mismatch_reason,
            contacts=self.actual_contacts,
            subject_center=actual_center,
            payload_center=actual_center,
            task_success=bool(outcome.get("task_success")),
            intended_contact=contact_valid,
            contact_reason=contact_reason,
            actual_forward_progress_ratio=actual_ratio,
            effective_block=effective_block,
        )
        write_json(self.out / "step_actual_verification.json", result)
        self.event(
            "PREVIEW_ACTUAL_MISMATCH" if mismatch else "BOARD_INSERTED",
            actual_forward_m=actual_forward,
            preview_forward_m=preview_forward,
            mismatch_reason=mismatch_reason,
        )
        self.pending = None
        self.last_verification = result
        self.counts["actual_effective_blocks"] += int(effective_block)
        self.counts["preview_actual_mismatches"] += int(mismatch)
        if mismatch_reason is not None:
            self.counts[mismatch_reason] += 1
        return result

    def summary(self):
        timing = {}
        if self.action_timings_s:
            timing = dict(p50_s=float(np.percentile(self.action_timings_s, 50)),
                          p95_s=float(np.percentile(self.action_timings_s, 95)),
                          max_s=float(max(self.action_timings_s)),
                          over_control_period=sum(t > self.config.control_period_s for t in self.action_timings_s))
        return dict(
            schema='pyrua-live-step-summary-v1', mode=self.config.mode,
            inserted=bool(self.inserted), placed=bool(self.inserted),
            board_active=bool(self.inserted and not getattr(self, "removed", False)),
            removed_after_crossing=bool(getattr(self, "removed", False)),
            removal=getattr(self, "removal", None),
            board_size_m=(getattr(self, "active_board", None) or {}).get("size_m"),
            height_clip=(getattr(self, "active_board", None) or {}).get("height_clip"),
            insertion_policy=self.config.insertion_policy,
            startup_status=getattr(self, 'startup_status', None),
            startup_failure=getattr(self, 'startup_failure', None),
            insertion_step=self.insertion_step, first_contact_step=self.first_contact_step,
            task_start_time_s=getattr(self, "task_start_time_s", None),
            task_start_cooldown_s=self.config.task_start_cooldown_s,
            injection_allowed_after_s=getattr(
                self, "injection_allowed_after_s", None
            ),
            status=('NOT_INSERTED' if not self.inserted else 'INSERTED_UNVERIFIED'
                    if self.last_verification is None else 'ACTUAL_BLOCK_VERIFIED'
                    if self.last_verification['effective_block'] else 'ACTUAL_BLOCK_NOT_VERIFIED'),
            counts=dict(self.counts), action_latency=timing,
            actual_verification=self.last_verification,
            source_anchor=None if self.source_anchor is None else self.source_anchor.tolist(),
        )

    def finish(self):
        if self.pending is not None and self.pending.get('until_passage'):
            self._finish_startup_contact('EPISODE_FINISHED_WITHOUT_VERIFIED_BLOCK')
        try:
            self.robot.env.env.sim.step = self._original_step
            self.robot.env.env.sim.step2 = self._original_step2
        finally:
            self.preview.close()
        summary = self.summary()
        write_json(self.out / "live_step_summary.json", summary)
        for stream in getattr(self, "_jsonl_streams", {}).values():
            try:
                stream.flush()
            finally:
                stream.close()
        return summary


def _rotation_to_wxyz(rotation):
    from scipy.spatial.transform import Rotation

    value = Rotation.from_matrix(np.asarray(rotation, float)).as_quat()
    return [float(value[3]), float(value[0]), float(value[1]), float(value[2])]


def load_injection_config(path):
    value = read_json(path)
    if value.get("mode") == MODE:
        return StepInjectionConfig.load(path)
    from .live_injection import LiveVelocityConfig
    return LiveVelocityConfig.load(path)
