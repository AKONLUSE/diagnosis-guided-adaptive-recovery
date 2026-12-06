

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .common import identity, read_json, write_json
from .live_geometry import BOARD_ORIENTATION_POLICY, DEFAULT_BOARD_Z_OFFSET_M


CONFIG_SCHEMA = "pyrua-live-velocity-config-v1"
MODE = "live-velocity-v1"
STATE_SCHEMA = "pyrua-live-injection-state-v1"


def _finite_vector(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"INVALID_LIVE_CONFIG:{name}")
    return array


@dataclass(frozen=True)
class LiveVelocityConfig:
    schema: str
    mode: str
    profile_status: str
    board_size_m: tuple[float, float, float]
    height_above_table_m: tuple[float, float]
    horizontal_vertical_ratio: float
    min_horizontal_speed_m_s: float
    fit_window_s: float
    min_fit_samples: int
    confirmation_s: float
    direction_tolerance_deg: float
    contact_horizons_s: tuple[float, ...]
    preferred_contact_horizon_s: float
    initial_clearance_m: float
    operation_padding_xy_m: float
    max_insertions_per_episode: int
    control_period_s: float
    board_z_offset_m: float = DEFAULT_BOARD_Z_OFFSET_M

    @classmethod
    def load(cls, path: str | Path) -> "LiveVelocityConfig":
        value = read_json(path)
        config = cls.from_mapping(value)
        object.__setattr__(config, "_source", str(Path(path).resolve()))
        return config

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "LiveVelocityConfig":
        required = {
            "schema",
            "mode",
            "profile_status",
            "board_size_m",
            "height_above_table_m",
            "horizontal_vertical_ratio",
            "min_horizontal_speed_m_s",
            "fit_window_s",
            "min_fit_samples",
            "confirmation_s",
            "direction_tolerance_deg",
            "contact_horizons_s",
            "preferred_contact_horizon_s",
            "initial_clearance_m",
            "operation_padding_xy_m",
            "max_insertions_per_episode",
            "control_period_s",
        }
        missing = sorted(required - set(value))
        if missing:
            raise ValueError("MISSING_LIVE_CONFIG:" + ",".join(missing))
        board = _finite_vector(value["board_size_m"], (3,), "board_size_m")
        height = _finite_vector(
            value["height_above_table_m"], (2,), "height_above_table_m"
        )
        horizons = np.asarray(value["contact_horizons_s"], dtype=float)
        if (
            horizons.ndim != 1
            or not 1 <= len(horizons) <= 3
            or not np.isfinite(horizons).all()
        ):
            raise ValueError("INVALID_LIVE_CONFIG:contact_horizons_s")
        scalar_names = (
            "horizontal_vertical_ratio",
            "min_horizontal_speed_m_s",
            "fit_window_s",
            "confirmation_s",
            "direction_tolerance_deg",
            "preferred_contact_horizon_s",
            "initial_clearance_m",
            "operation_padding_xy_m",
            "control_period_s",
            "board_z_offset_m",
        )
        scalars = {}
        scalar_values = {"board_z_offset_m": DEFAULT_BOARD_Z_OFFSET_M, **value}
        for name in scalar_names:
            try:
                scalar = float(scalar_values[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"INVALID_LIVE_CONFIG:{name}") from exc
            if not math.isfinite(scalar):
                raise ValueError(f"INVALID_LIVE_CONFIG:{name}")
            scalars[name] = scalar
        try:
            samples = int(value["min_fit_samples"])
            insertions = int(value["max_insertions_per_episode"])
        except (TypeError, ValueError) as exc:
            raise ValueError("INVALID_LIVE_CONFIG:integer") from exc
        if value["schema"] != CONFIG_SCHEMA or value["mode"] != MODE:
            raise ValueError("LIVE_INJECTION_MODE_MISMATCH")
        if value["profile_status"] not in ("EXPERIMENTAL", "FROZEN"):
            raise ValueError("INVALID_LIVE_CONFIG:profile_status")
        if np.any(board <= 0.0):
            raise ValueError("INVALID_LIVE_CONFIG:board_size_m")
        if (
            height[0] < 0.0
            or height[1] <= height[0]
            or height[1] - height[0] < board[2]
        ):
            raise ValueError("LIVE_BOARD_HEIGHT_RANGE_TOO_SMALL")
        if scalars["horizontal_vertical_ratio"] != 1.0:
            raise ValueError("LIVE_HORIZONTAL_VERTICAL_RATIO_MUST_BE_1_0")
        if scalars["min_horizontal_speed_m_s"] <= 0.0:
            raise ValueError("INVALID_LIVE_CONFIG:min_horizontal_speed_m_s")
        if scalars["fit_window_s"] <= 0.0 or scalars["confirmation_s"] < 0.0:
            raise ValueError("INVALID_LIVE_CONFIG:time_window")
        if samples < 2:
            raise ValueError("INVALID_LIVE_CONFIG:min_fit_samples")
        if not 0.0 < scalars["direction_tolerance_deg"] < 180.0:
            raise ValueError("INVALID_LIVE_CONFIG:direction_tolerance_deg")
        if np.any(horizons <= 0.0) or np.any(np.diff(horizons) <= 0.0):
            raise ValueError("INVALID_LIVE_CONFIG:contact_horizons_s")
        if not horizons[0] <= scalars["preferred_contact_horizon_s"] <= horizons[-1]:
            raise ValueError("INVALID_LIVE_CONFIG:preferred_contact_horizon_s")
        if (
            scalars["initial_clearance_m"] < 0.0
            or scalars["operation_padding_xy_m"] < 0.0
        ):
            raise ValueError("INVALID_LIVE_CONFIG:clearance")
        if insertions != 1:
            raise ValueError("LIVE_INSERTIONS_PER_EPISODE_MUST_BE_ONE")
        if scalars["control_period_s"] <= 0.0:
            raise ValueError("INVALID_LIVE_CONFIG:control_period_s")
        return cls(
            schema=str(value["schema"]),
            mode=str(value["mode"]),
            profile_status=str(value["profile_status"]),
            board_size_m=tuple(float(item) for item in board),
            height_above_table_m=tuple(float(item) for item in height),
            horizontal_vertical_ratio=scalars["horizontal_vertical_ratio"],
            min_horizontal_speed_m_s=scalars["min_horizontal_speed_m_s"],
            fit_window_s=scalars["fit_window_s"],
            min_fit_samples=samples,
            confirmation_s=scalars["confirmation_s"],
            direction_tolerance_deg=scalars["direction_tolerance_deg"],
            contact_horizons_s=tuple(float(item) for item in horizons),
            preferred_contact_horizon_s=scalars["preferred_contact_horizon_s"],
            initial_clearance_m=scalars["initial_clearance_m"],
            operation_padding_xy_m=scalars["operation_padding_xy_m"],
            max_insertions_per_episode=insertions,
            control_period_s=scalars["control_period_s"],
            board_z_offset_m=scalars["board_z_offset_m"],
        )

    def record(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "mode": self.mode,
            "profile_status": self.profile_status,
            "board_size_m": list(self.board_size_m),
            "board_z_offset_m": self.board_z_offset_m,
            "height_above_table_m": list(self.height_above_table_m),
            "horizontal_vertical_ratio": self.horizontal_vertical_ratio,
            "min_horizontal_speed_m_s": self.min_horizontal_speed_m_s,
            "fit_window_s": self.fit_window_s,
            "min_fit_samples": self.min_fit_samples,
            "confirmation_s": self.confirmation_s,
            "direction_tolerance_deg": self.direction_tolerance_deg,
            "contact_horizons_s": list(self.contact_horizons_s),
            "preferred_contact_horizon_s": self.preferred_contact_horizon_s,
            "initial_clearance_m": self.initial_clearance_m,
            "operation_padding_xy_m": self.operation_padding_xy_m,
            "max_insertions_per_episode": self.max_insertions_per_episode,
            "control_period_s": self.control_period_s,
        }

    @property
    def sha256(self) -> str:
        return identity(self.record())


def _unit_horizontal(velocity: np.ndarray) -> np.ndarray | None:
    horizontal = np.asarray(velocity, dtype=float)[:2]
    length = float(np.linalg.norm(horizontal))
    return horizontal / length if math.isfinite(length) and length > 1e-12 else None


def _direction_angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    a, b = _unit_horizontal(first), _unit_horizontal(second)
    if a is None or b is None:
        return float("inf")
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def select_candidate(
    candidates: Iterable[dict[str, Any]],
    preferred_horizon_s: float,
) -> dict[str, Any] | None:
    legal = [item for item in candidates if item.get("rejection_reason") is None]
    if not legal:
        return None
    return min(
        legal,
        key=lambda item: (
            abs(
                float(item["prediction"]["first_contact_time_s"])
                - float(preferred_horizon_s)
            ),
            -float(item["minimum_clearance_margin_m"]),
            int(item["candidate_index"]),
        ),
    )


class VelocityRecorder:
    

    __slots__ = (
        "config",
        "samples",
        "confirmation_start_s",
        "anchor_direction",
        "state",
        "last",
    )

    def __init__(self, config: LiveVelocityConfig):
        self.config = config
        self.samples: deque[tuple[float, np.ndarray]] = deque()
        self.confirmation_start_s: float | None = None
        self.anchor_direction: np.ndarray | None = None
        self.state = "WAITING"
        self.last: dict[str, Any] = {}

    def reset(self, reason: str | None = None) -> None:
        self.samples.clear()
        self.confirmation_start_s = None
        self.anchor_direction = None
        self.state = "WAITING"
        if reason:
            self.last = {
                "state": self.state,
                "qualified": False,
                "confirmed": False,
                "reason": reason,
            }

    def _velocity_allowed(self, velocity: np.ndarray) -> tuple[bool, dict[str, float]]:
        vh = float(math.hypot(float(velocity[0]), float(velocity[1])))
        vz = abs(float(velocity[2]))
        ratio = vh / vz if vz > 1e-12 else None
        value = dict(
            horizontal_speed_m_s=vh,
            vertical_speed_m_s=vz,
            horizontal_vertical_ratio=ratio,
        )
        return (
            vh > self.config.horizontal_vertical_ratio * vz
            and vh > self.config.min_horizontal_speed_m_s,
            value,
        )

    def _fit(self, values: list[tuple[float, np.ndarray]]) -> np.ndarray:
        times = np.asarray([item[0] for item in values], dtype=float)
        points = np.asarray([item[1] for item in values], dtype=float)
        centered = times - float(np.mean(times))
        denominator = float(centered @ centered)
        if denominator <= 1e-20:
            raise ValueError("LIVE_VELOCITY_ZERO_TIME_SPAN")
        return centered @ points / denominator

    def sample(self, sim_time_s: float, position: Iterable[float]) -> dict[str, Any]:
        try:
            time_s = float(sim_time_s)
            point = np.asarray(list(position), dtype=float)
        except (TypeError, ValueError):
            self.reset("INVALID_SAMPLE")
            return dict(self.last)
        if (
            not math.isfinite(time_s)
            or point.shape != (3,)
            or not np.isfinite(point).all()
        ):
            self.reset("INVALID_SAMPLE")
            return dict(self.last)
        if self.samples and time_s < self.samples[-1][0] - 1e-12:
            self.reset("TIME_REVERSED")
            return dict(self.last)
        if self.samples and abs(time_s - self.samples[-1][0]) <= 1e-12:
            self.confirmation_start_s = None
            self.anchor_direction = None
            self.state = "WAITING"
            self.last = {
                "state": self.state,
                "qualified": False,
                "confirmed": False,
                "reason": "DUPLICATE_TIME",
                "sim_time_s": time_s,
            }
            return dict(self.last)
        if self.samples:
            gap = time_s - self.samples[-1][0]
            if gap > 2.0 * self.config.control_period_s + 1e-9:
                self.reset("SAMPLING_GAP")
                self.last.update(sim_time_s=time_s, sampling_gap_s=gap)
                return dict(self.last)
        self.samples.append((time_s, point.copy()))
        cutoff = time_s - self.config.fit_window_s
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        values = list(self.samples)
        span = values[-1][0] - values[0][0]
        if (
            span + 1e-9 < self.config.fit_window_s
            or len(values) < self.config.min_fit_samples
        ):
            self.confirmation_start_s = None
            self.anchor_direction = None
            self.state = "WAITING"
            self.last = {
                "state": self.state,
                "qualified": False,
                "confirmed": False,
                "reason": "INSUFFICIENT_HISTORY",
                "sim_time_s": time_s,
                "eef": point.tolist(),
                "sample_count": len(values),
                "fit_span_s": max(0.0, span),
            }
            return dict(self.last)
        try:
            fit = self._fit(values)
            last = (values[-1][1] - values[-2][1]) / (values[-1][0] - values[-2][0])
        except (ValueError, FloatingPointError):
            self.reset("INVALID_VELOCITY")
            return dict(self.last)
        fit_allowed, fit_speed = self._velocity_allowed(fit)
        last_allowed, last_speed = self._velocity_allowed(last)
        direction_error = _direction_angle_deg(fit, last)
        direction_ok = direction_error <= self.config.direction_tolerance_deg + 1e-9
        qualified = bool(fit_allowed and last_allowed and direction_ok)
        anchor_error = None
        if qualified:
            if self.confirmation_start_s is None:
                self.confirmation_start_s = time_s
                self.anchor_direction = _unit_horizontal(fit)
            anchor_error = _direction_angle_deg(fit, self.anchor_direction)
            if anchor_error > self.config.direction_tolerance_deg + 1e-9:
                qualified = False
        if not qualified:
            self.confirmation_start_s = None
            self.anchor_direction = None
            self.state = "WAITING"
            reason = (
                "SPEED_RATIO"
                if not fit_allowed or not last_allowed
                else "DIRECTION_UNSTABLE"
            )
        else:
            self.state = "CONFIRMING"
            reason = None
        confirmed = bool(
            qualified
            and self.confirmation_start_s is not None
            and time_s - self.confirmation_start_s + 1e-9 >= self.config.confirmation_s
        )
        if confirmed:
            self.state = "CONFIRMED"
            reason = None
        self.last = {
            "state": self.state,
            "qualified": qualified,
            "confirmed": confirmed,
            "reason": reason,
            "sim_time_s": time_s,
            "eef": point.tolist(),
            "sample_count": len(values),
            "fit_span_s": span,
            "v_fit": fit.tolist(),
            "v_last": last.tolist(),
            "fit_speed": fit_speed,
            "last_speed": last_speed,
            "fit_last_direction_error_deg": direction_error,
            "confirmation_direction_error_deg": anchor_error,
            "confirmation_start_s": self.confirmation_start_s,
            "confirmation_age_s": (
                None
                if self.confirmation_start_s is None
                else time_s - self.confirmation_start_s
            ),
        }
        return dict(self.last)


class _JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.stream = self.path.open("x")

    def write(self, value: dict[str, Any]) -> None:
        self.stream.write(
            json.dumps(value, sort_keys=True, allow_nan=False, default=str) + "\n"
        )
        self.stream.flush()

    def close(self) -> None:
        if not self.stream.closed:
            self.stream.close()


def _contact_roles(contact: dict[str, Any], held: set[str]) -> list[str]:
    roles = []
    for body in contact.get("bodies") or ():
        if str(body).startswith(("robot0", "gripper0")):
            roles.append("robot")
        elif str(body) in held:
            roles.append("payload")
        else:
            roles.append("other")
    return sorted(set(roles))


class LiveInjector:
    

    requires_reference_activation = False

    def __init__(
        self,
        robot: Any,
        config: LiveVelocityConfig | dict[str, Any],
        out: str | Path,
        event: Callable[..., Any],
    ):
        from .live_geometry import ReadonlyBoardGeometry
        from .live_protection import LiveProtection

        self.robot = robot
        self.config = (
            config
            if isinstance(config, LiveVelocityConfig)
            else LiveVelocityConfig.from_mapping(config)
        )
        self.out = Path(out)
        self.events = {}
        self.event_callback = event
        self.geometry = ReadonlyBoardGeometry(robot, self.config.board_size_m)
        try:
            self.protection = LiveProtection.build(
                robot,
                margin_xy_m=self.config.operation_padding_xy_m,
            )
        except Exception as exc:
            self.protection = LiveProtection.unresolved(
                robot,
                margin_xy_m=self.config.operation_padding_xy_m,
                reason=f"PROTECTION_BUILD_ERROR:{type(exc).__name__}",
            )
        self.recorder = VelocityRecorder(self.config)
        self.placed = False
        self.insertion_step: int | None = None
        self.first_contact_step: int | None = None
        self.status = "WAITING" if self.protection.resolved else "PROTECTION_UNRESOLVED"
        self.actual_center: list[float] | None = None
        self.actual_quat_wxyz: list[float] | None = None
        self.actual_rotation: np.ndarray | None = None
        self.predicted_contact_time_s: float | None = None
        self.selected_horizon_s: float | None = None
        self.protection_snapshot: dict[str, Any] | None = None
        self.held_bodies: set[str] = set()
        self.counts = Counter()
        self.rejections = Counter()
        self.candidate_checks = 0
        self.last_decision = "WAITING"
        self._closed = False
        self.motion_trace = _JsonlWriter(self.out / "live_motion_trace.jsonl")
        self.candidate_trace = _JsonlWriter(self.out / "live_candidate_trace.jsonl")
        self.contact_trace = _JsonlWriter(self.out / "live_actual_contacts.jsonl")
        protected = self.protection.record()
        write_json(self.out / "live_protected_regions.json", protected, exclusive=True)
        manifest = {
            "schema": "pyrua-live-injection-manifest-v1",
            "mode": self.config.mode,
            "profile_status": self.config.profile_status,
            "configuration": self.config.record(),
            "configuration_sha256": self.config.sha256,
            "board_size_m": list(self.config.board_size_m),
            "orientation_policy": BOARD_ORIENTATION_POLICY,
            "board_z_offset_m": self.config.board_z_offset_m,
            "units": dict(length="m", speed="m/s", time="s"),
            "scope": "current-and-past-gt-only",
            "command_dependency": False,
            "future_action_dependency": False,
            "rrt": False,
            "shadow_simulation": False,
            "protection": {
                "sha256": protected.get("sha256"),
                "resolved": self.protection.resolved,
                "errors": list(self.protection.errors),
            },
        }
        write_json(self.out / "live_manifest.json", manifest, exclusive=True)
        self.event(
            "LIVE_INJECTOR_READY",
            status=self.status,
            configuration_sha256=self.config.sha256,
            protection_resolved=self.protection.resolved,
            protection_errors=list(self.protection.errors),
            distortion_seed_policy="recorded-in-experiment-identity-not-used-for-selection",
        )
        if not self.protection.resolved:
            self.event(
                "PROTECTION_UNRESOLVED",
                reasons=list(self.protection.errors),
            )

    def event(self, name: str, **fields: Any) -> None:
        self.events[name] = self.events.get(name, 0) + 1
        self.event_callback(name, **fields)

    def _next_step(self) -> int:
        return int(self.robot.sim_steps) + 1

    def _held_bodies(self) -> tuple[set[str], str | None]:
        if float(getattr(self.robot, "_grip_cmd", -1.0)) <= 0.0:
            return set(), None
        values = self.geometry.gripper_contacts()
        if len(values) > 1:
            return set(values), "PAYLOAD_UNCERTAIN"
        return set(values), None

    def _candidate(
        self,
        index: int,
        horizon_s: float,
        velocity: np.ndarray,
        offsets: np.ndarray,
        point: np.ndarray,
    ) -> dict[str, Any]:
        from .live_geometry import (
            board_height_margin,
            board_pose_at_horizon,
            board_workspace_margin,
            predicted_contact_time,
        )

        center, rotation, quat = board_pose_at_horizon(
            point,
            velocity,
            offsets,
            self.config.board_size_m,
            horizon_s,
            self.config.initial_clearance_m,
            board_z_offset_m=self.config.board_z_offset_m,
        )
        row: dict[str, Any] = {
            "candidate_index": index,
            "horizon_s": horizon_s,
            "center_m": center.tolist(),
            "rotation": rotation.tolist(),
            "quat_wxyz": quat.tolist(),
            "board_size_m": list(self.config.board_size_m),
            "orientation_policy": BOARD_ORIENTATION_POLICY,
            "board_z_offset_m": self.config.board_z_offset_m,
            "rejection_reason": None,
        }
        height_margin = board_height_margin(
            center,
            self.config.board_size_m,
            float(self.robot.table_z),
            self.config.height_above_table_m,
        )
        row["height_margin_m"] = height_margin
        if height_margin < -1e-12:
            row["rejection_reason"] = "BOARD_HEIGHT"
            return row
        workspace_margin = board_workspace_margin(
            center,
            rotation,
            self.config.board_size_m,
            self.robot.cfg.safety,
        )
        row["workspace_margin_m"] = workspace_margin
        if workspace_margin < -1e-12:
            row["rejection_reason"] = "WORKSPACE_BOUNDARY"
            return row
        protected = self.protection.snapshot()
        overlaps = self.protection.overlaps(
            center,
            rotation,
            self.config.board_size_m,
        )
        protection_margin = self.protection.minimum_margin(
            center,
            rotation,
            self.config.board_size_m,
        )
        row["protected_region_overlaps"] = overlaps
        row["protection_margin_m"] = protection_margin
        if overlaps or protection_margin < -1e-12:
            row["rejection_reason"] = "PROTECTED_REGION"
            return row
        distances = self.geometry.distances(center, rotation)
        minimum_distance = min(
            (distance for _, _, distance in distances),
            default=float("inf"),
        )
        geometry_margin = minimum_distance - self.config.initial_clearance_m
        row["minimum_geometry_distance_m"] = minimum_distance
        row["geometry_clearance_margin_m"] = geometry_margin
        row["nearest_geometry"] = [
            dict(geom=geom, body=body, distance_m=distance)
            for geom, body, distance in sorted(distances, key=lambda item: item[2])[:5]
        ]
        if geometry_margin < -1e-12:
            row["rejection_reason"] = "INITIAL_CLEARANCE"
            return row
        prediction = predicted_contact_time(
            offsets,
            velocity,
            point,
            center,
            rotation,
            self.config.board_size_m,
        )
        row["prediction"] = prediction
        if prediction["first_contact_time_s"] is None:
            row["rejection_reason"] = "NO_FINITE_BOARD_CONTACT"
            return row
        prediction_time = float(prediction["first_contact_time_s"])
        if not (
            self.config.contact_horizons_s[0] - 1e-9
            <= prediction_time
            <= self.config.contact_horizons_s[-1] + 1e-9
        ):
            row["rejection_reason"] = "PREDICTION_OUTSIDE_HORIZON"
            return row
        row["minimum_clearance_margin_m"] = float(
            min(
                height_margin,
                workspace_margin,
                geometry_margin,
                protection_margin,
            )
        )
        row["protected_snapshot_sha256"] = protected.get("sha256")
        row["sort_key"] = [
            abs(prediction_time - self.config.preferred_contact_horizon_s),
            -row["minimum_clearance_margin_m"],
            index,
        ]
        return row

    def _select(self, velocity: np.ndarray, point: np.ndarray) -> dict[str, Any]:
        carried, payload_error = self._held_bodies()
        if payload_error:
            self.rejections[payload_error] += 1
            return dict(selected=None, reason=payload_error, held=sorted(carried))
        offsets = self.geometry.tool_offsets(point, carried)
        rows = []
        for index, horizon in enumerate(self.config.contact_horizons_s):
            row = self._candidate(index, horizon, velocity, offsets, point)
            rows.append(row)
            self.candidate_trace.write(
                dict(sim_steps=int(self.robot.sim_steps), eef=point.tolist(), **row)
            )
            self.candidate_checks += 1
            if row["rejection_reason"] is not None:
                self.rejections[row["rejection_reason"]] += 1
        selected = select_candidate(rows, self.config.preferred_contact_horizon_s)
        if selected is None:
            return dict(
                selected=None,
                reason="NO_LEGAL_CANDIDATE",
                candidates=rows,
                held=sorted(carried),
            )
        return dict(
            selected=selected, reason=None, candidates=rows, held=sorted(carried)
        )

    def before_step(self, current: Any = None) -> None:
        if self._closed:
            return
        point = np.asarray(self.robot.get_cartesian("arm"), dtype=float)
        time_s = float(self.robot.env.env.sim.data.time)
        sample = self.recorder.sample(time_s, point)
        self.held_bodies, _ = self._held_bodies()
        trace = dict(
            sim_steps=int(self.robot.sim_steps),
            affects_next_control_step=self._next_step(),
            **sample,
            held_bodies=sorted(self.held_bodies),
            command_context_present=current is not None,
        )
        self.motion_trace.write(trace)
        if self.placed:
            self.status = "PLACED"
            self.last_decision = "ALREADY_PLACED"
            return
        if os.environ.get("AVOIDANCE_INJECTION_SCOPE") == "vla" and current is not None:
            self.status = "WAITING"
            self.last_decision = "TOOL_SCOPE_WAIT_VLA"
            return
        if not self.protection.resolved:
            self.status = "PROTECTION_UNRESOLVED"
            self.last_decision = "PROTECTION_UNRESOLVED"
            return
        if sample.get("state") == "CONFIRMING":
            if self.status != "CONFIRMING":
                self.event(
                    "LIVE_CONFIRMATION_STARTED",
                    v_fit=sample.get("v_fit"),
                )
            self.status = "CONFIRMING"
            self.last_decision = "CONFIRMING"
            return
        if not sample.get("confirmed"):
            if self.status == "CONFIRMING":
                self.event(
                    "LIVE_CONFIRMATION_CANCELLED",
                    reason=sample.get("reason"),
                )
            self.status = "WAITING"
            self.last_decision = sample.get("reason") or "WAITING"
            return
        self.counts["qualified_windows"] += 1
        velocity = np.asarray(sample["v_fit"], dtype=float)
        try:
            selection = self._select(velocity, point)
        except Exception as exc:
            self.status = "WAITING"
            self.last_decision = "CANDIDATE_GEOMETRY_ERROR"
            self.rejections["CANDIDATE_GEOMETRY_ERROR"] += 1
            self.event(
                "LIVE_CANDIDATE_ERROR",
                error_type=type(exc).__name__,
            )
            return
        if selection["selected"] is None:
            self.status = "WAITING"
            self.last_decision = selection["reason"]
            self.event(
                "LIVE_CANDIDATE_REJECTED",
                reason=selection["reason"],
                candidate_count=len(selection.get("candidates") or ()),
                held_bodies=selection.get("held", []),
            )
            return
        candidate = selection["selected"]
        center = np.asarray(candidate["center_m"], dtype=float)
        rotation = np.asarray(candidate["rotation"], dtype=float)
        self.geometry.pin(center, candidate["quat_wxyz"])
        self.placed = True
        self.status = "PLACED"
        self.insertion_step = int(self.robot.sim_steps)
        self.actual_center = center.tolist()
        self.actual_quat_wxyz = list(candidate["quat_wxyz"])
        self.actual_rotation = rotation
        self.predicted_contact_time_s = float(
            candidate["prediction"]["first_contact_time_s"]
        )
        self.selected_horizon_s = float(candidate["horizon_s"])
        self.protection_snapshot = self.protection.snapshot()
        self.counts["placements"] += 1
        self.last_decision = "PLACED"
        self.event(
            "BOARD_INSERTED",
            affects_next_control_step=self.insertion_step + 1,
            center=self.actual_center,
            quat_wxyz=self.actual_quat_wxyz,
            board_size_m=list(self.config.board_size_m),
            orientation_policy=BOARD_ORIENTATION_POLICY,
            board_z_offset_m=self.config.board_z_offset_m,
            selected_horizon_s=self.selected_horizon_s,
            predicted_first_contact_time_s=self.predicted_contact_time_s,
            held_bodies=selection["held"],
            velocity=sample["v_fit"],
            latest_velocity=sample["v_last"],
            protection_snapshot_sha256=self.protection_snapshot.get("sha256"),
            command_context_used=current is not None,
        )

    def observe_contacts(
        self,
        contacts: list[dict[str, Any]],
        *,
        control_step: int | None = None,
        sim_time_s: float | None = None,
        source: str = "control_step_end",
    ) -> None:
        if not self.placed:
            return
        if contacts:
            step = (
                int(self.robot.sim_steps) if control_step is None else int(control_step)
            )
            time_s = (
                float(self.robot.env.env.sim.data.time)
                if sim_time_s is None
                else float(sim_time_s)
            )
            row = dict(
                sim_steps=step,
                sim_time_s=time_s,
                observation_boundary=source,
                held_bodies_at_insertion=sorted(self.held_bodies),
                contacts=[
                    dict(
                        contact,
                        roles=_contact_roles(contact, self.held_bodies),
                    )
                    for contact in contacts
                ],
                contact_threshold_n=0.1,
            )
            self.contact_trace.write(row)
            if self.first_contact_step is None:
                self.first_contact_step = step
                self.counts["actual_contact_episodes"] += 1
                self.event(
                    "FIRST_CONTACT",
                    physical_control_step=step,
                    contacts=row["contacts"],
                    predicted_contact_time_s=self.predicted_contact_time_s,
                )

    def summary(self) -> dict[str, Any]:
        protection = self.protection_snapshot or self.protection.snapshot()
        return {
            "schema": "pyrua-live-injection-summary-v1",
            "mode": self.config.mode,
            "profile_status": self.config.profile_status,
            "status": self.status,
            "placed": self.placed,
            "insertion_step": self.insertion_step,
            "affects_next_control_step": (
                self.insertion_step + 1 if self.insertion_step is not None else None
            ),
            "first_contact_step": self.first_contact_step,
            "predicted_contact": bool(self.placed),
            "actual_contact": bool(self.first_contact_step is not None),
            "effective_obstruction": "UNKNOWN",
            "selection": {
                "horizon_s": self.selected_horizon_s,
                "predicted_first_contact_time_s": self.predicted_contact_time_s,
                "policy": "minimum distance to preferred horizon, then larger clearance, then index",
            },
            "board": {
                "center_m": self.actual_center,
                "quat_wxyz": self.actual_quat_wxyz,
                "size_m": list(self.config.board_size_m),
                "vertical": True,
                "orientation_policy": BOARD_ORIENTATION_POLICY,
                "board_z_offset_m": self.config.board_z_offset_m,
            },
            "configuration": self.config.record(),
            "configuration_sha256": self.config.sha256,
            "protected_regions": protection,
            "counts": dict(self.counts),
            "rejection_reasons": dict(self.rejections),
            "candidate_checks": self.candidate_checks,
            "command_dependency": False,
            "future_action_dependency": False,
            "disturbance_seed_policy": "identity-only-no-random-candidate-selection",
            "trace_files": [
                "live_motion_trace.jsonl",
                "live_candidate_trace.jsonl",
                "live_actual_contacts.jsonl",
            ],
        }

    def finish(self) -> dict[str, Any]:
        if not self._closed:
            self.status = "PLACED" if self.placed else "CLOSED"
            self._closed = True
            self.motion_trace.close()
            self.candidate_trace.close()
            self.contact_trace.close()
        result = self.summary()
        result["terminal_reason"] = (
            "PLACED_AT_EPISODE_END"
            if self.placed
            else "NO_LEGAL_WINDOW"
            if self.protection.resolved
            else "PROTECTION_UNRESOLVED"
        )
        write_json(self.out / "live_injection_summary.json", result)
        self.event("LIVE_INJECTOR_CLOSED", terminal_reason=result["terminal_reason"])
        return result
