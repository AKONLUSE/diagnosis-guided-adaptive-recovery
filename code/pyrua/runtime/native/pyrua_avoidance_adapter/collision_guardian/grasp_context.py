





from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Iterable

import numpy as np

from .holding import HoldingEvidence


APPROACH_GRASP = "APPROACH_GRASP"
TRANSPORT_PLACE = "TRANSPORT_PLACE"
GRASP_COMPLETE = "GRASP_COMPLETE"
RELEASE_PENDING = "RELEASE_PENDING"
HOLD_LOST_OR_UNCERTAIN = "HOLD_LOST_OR_UNCERTAIN"
UNKNOWN = "UNKNOWN"
UNSUPPORTED_SKILL = "UNSUPPORTED_SKILL"
EPISODE_ENDED = "EPISODE_ENDED"

GRASP_ONLY = "grasp_only"
PLACE_ONLY = "place_only"
PICK_AND_PLACE = "pick_and_place"
EXPLICIT_MOTION = "explicit_motion"
UNSUPPORTED = "unsupported"

_UNSUPPORTED_INTERACTION = re.compile(
    r"\b(?:open|close|pull|push|turn|slide|rotate|unlock|lock)\b"
    r".*\b(?:drawer|door|cabinet|microwave|knob|handle|stove)\b",
    re.IGNORECASE,
)
_PLACE = re.compile(
    r"^\s*(?:put|place|move)\s+(?P<source>.+?)\s+"
    r"(?:in|into|inside|on|onto)\s+(?P<receiver>.+?)\s*[.!]?\s*$",
    re.IGNORECASE,
)
_PICK = re.compile(
    r"^\s*(?:pick(?:\s+up)?|grasp|grab|lift)\s+"
    r"(?P<source>.+?)(?:\s+and\s+(?:put|place|move)\b.*)?[.!]?\s*$",
    re.IGNORECASE,
)
_RELATIONAL_TAIL = re.compile(
    r"\s+(?:on|in|inside|onto|near|next\s+to|beside)\s+.*$",
    re.IGNORECASE,
)
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_GENERIC_SOURCE = {"it", "this", "that", "them", "those", "the object", "object"}


def _clean(text: str | None) -> str | None:
    if not isinstance(text, str):
        return None
    value = " ".join(text.strip().split())
    value = value.rstrip(" .")
    return value or None


def semantic_description(text: str | None, *, drop_relations: bool = False) -> str | None:
    
    value = _clean(text)
    if value is None:
        return None
    place = _PLACE.match(value)
    pick = _PICK.match(value)
    if place is not None:
        value = _clean(place.group("source"))
    elif pick is not None:
        value = _clean(pick.group("source"))
    if drop_relations and value is not None:
        value = _clean(_RELATIONAL_TAIL.sub("", value))
    return value or None


def object_noun(text: str | None) -> str | None:
    
    value = semantic_description(text)
    if value is None:
        return None
    return _ARTICLE.sub("", value)


@dataclass(frozen=True)
class SkillCommand:
    tool_name: str
    original_prompt: str
    parameters: dict
    command_id: int | None
    worker_session: str | None
    scope: str
    source_description: str | None
    receiver_description: str | None
    reason: str | None = None

    @property
    def allow_grasp(self) -> bool:
        return self.scope in (GRASP_ONLY, PICK_AND_PLACE)

    @property
    def allow_place(self) -> bool:
        return self.scope in (PLACE_ONLY, PICK_AND_PLACE)

    @property
    def supported(self) -> bool:
        return self.scope != UNSUPPORTED

    def as_dict(self):
        return asdict(self)


def resolve_skill_command(
    tool_name: str,
    prompt: str | None,
    parameters: dict | None = None,
    *,
    command_id: int | None = None,
    worker_session: str | None = None,
) -> SkillCommand:
    




    parameters = dict(parameters or {})
    text = _clean(prompt) or ""
    source = semantic_description(text)
    receiver = None
    place = _PLACE.match(text)
    pick = _PICK.match(text)
    if place is not None:
        source = _clean(place.group("source"))
        receiver = _clean(place.group("receiver"))
    elif pick is not None:
        tail = re.split(r"\band\s+", text, maxsplit=1, flags=re.IGNORECASE)
        placement = _PLACE.match(tail[1]) if len(tail) == 2 else None
        if placement is not None:
            receiver = _clean(placement.group("receiver"))
    if source is not None:
        source_key = _ARTICLE.sub("", source).lower()
        if source_key.endswith(" up"):
            source_key = source_key[:-3]
        if source_key in _GENERIC_SOURCE:
            source = None

    if tool_name == "pi0_pick":
        scope = GRASP_ONLY
    elif tool_name == "pi0_doubled":
        
        
        scope = (PLACE_ONLY if place is not None else
                 PICK_AND_PLACE if pick is not None and receiver is not None else
                 GRASP_ONLY if pick is not None else UNSUPPORTED)
    elif tool_name in ("move_to", "move_pose"):
        scope = EXPLICIT_MOTION
    else:
        scope = UNSUPPORTED

    reason = None
    if _UNSUPPORTED_INTERACTION.search(text):
        scope = UNSUPPORTED
        reason = "UNSUPPORTED_SKILL"
    elif scope not in (EXPLICIT_MOTION, UNSUPPORTED) and source is None:
        reason = "SOURCE_UNRESOLVED"
    elif scope in (PLACE_ONLY, PICK_AND_PLACE) and receiver is None:
        reason = "RECEIVER_ACCESS_UNRESOLVED"

    return SkillCommand(
        tool_name=tool_name,
        original_prompt=text,
        parameters=parameters,
        command_id=command_id,
        worker_session=worker_session,
        scope=scope,
        source_description=source,
        receiver_description=receiver,
        reason=reason,
    )


@dataclass(frozen=True)
class PhaseObservation:
    step: int
    eef_xyz: tuple[float, float, float]
    gripper_command: float
    gripper_gap_m: float
    target_center_xyz: tuple[float, float, float] | None = None
    target_track_id: int | None = None
    target_binding_id: str | None = None
    binding_valid: bool = True
    physical_holding: HoldingEvidence | None = None

    @classmethod
    def create(
        cls,
        step: int,
        eef_xyz: Iterable[float],
        gripper_command: float,
        gripper_gap_m: float,
        *,
        target_center_xyz: Iterable[float] | None = None,
        target_track_id: int | None = None,
        target_binding_id: str | None = None,
        binding_valid: bool = True,
        physical_holding: HoldingEvidence | None = None,
    ):
        eef = np.asarray(tuple(eef_xyz), float)
        center = (
            None
            if target_center_xyz is None
            else np.asarray(tuple(target_center_xyz), float)
        )
        if eef.shape != (3,) or not np.isfinite(eef).all():
            raise ValueError("eef_xyz must be three finite values")
        if center is not None and (
            center.shape != (3,) or not np.isfinite(center).all()
        ):
            raise ValueError("target_center_xyz must be three finite values")
        gap = float(gripper_gap_m)
        command = float(gripper_command)
        if not math.isfinite(gap) or gap < 0:
            raise ValueError("gripper_gap_m must be finite and nonnegative")
        if not math.isfinite(command):
            raise ValueError("gripper_command must be finite")
        return cls(
            step=int(step),
            eef_xyz=tuple(float(v) for v in eef),
            gripper_command=command,
            gripper_gap_m=gap,
            target_center_xyz=(
                None if center is None else tuple(float(v) for v in center)
            ),
            target_track_id=target_track_id,
            target_binding_id=target_binding_id,
            binding_valid=bool(binding_valid),
            physical_holding=physical_holding,
        )

    def as_dict(self):
        return asdict(self)


@dataclass
class PhaseEvidence:
    phase: str
    holding_confirmed: bool
    reasons: list[str] = field(default_factory=list)
    observations_used: int = 0
    eef_displacement_m: float = 0.0
    relative_center_spread_m: float | None = None
    target_lift_m: float | None = None
    target_track_id: int | None = None
    target_binding_id: str | None = None
    physical_holding: HoldingEvidence | None = None
    target_held: bool | None = None

    def as_dict(self):
        return asdict(self)


class PhaseRecorder:
    

    def __init__(
        self,
        command: SkillCommand,
        *,
        min_observations: int = 3,
        min_eef_displacement_m: float = 0.02,
        max_relative_center_spread_m: float = 0.015,
        min_target_lift_m: float = 0.02,
        min_closed_gap_m: float = 0.003,
        max_closed_gap_m: float = 0.070,
        max_evidence_age_steps: int = 10,
    ):
        self.command = command
        self.min_observations = int(min_observations)
        self.min_eef_displacement_m = float(min_eef_displacement_m)
        self.max_relative_center_spread_m = float(
            max_relative_center_spread_m
        )
        self.min_target_lift_m = float(min_target_lift_m)
        self.min_closed_gap_m = float(min_closed_gap_m)
        self.max_closed_gap_m = float(max_closed_gap_m)
        self.max_evidence_age_steps = int(max_evidence_age_steps)
        if (
            self.min_observations < 1
            or self.min_eef_displacement_m < 0
            or self.max_relative_center_spread_m < 0
            or self.min_target_lift_m < 0
            or self.min_closed_gap_m < 0
            or self.max_closed_gap_m <= self.min_closed_gap_m
            or self.max_evidence_age_steps < 0
        ):
            raise ValueError("invalid phase evidence thresholds")
        self.observations: list[PhaseObservation] = []
        self.phase = (
            APPROACH_GRASP
            if command.allow_grasp
            else TRANSPORT_PLACE
            if command.allow_place
            else UNKNOWN
        )
        self.last_confirmed: PhaseEvidence | None = None
        self._last_confirmed_step: int | None = None
        self.last_release_step: int | None = None
        self.trace: list[dict] = []
        self._last_step = -1

    def add(self, observation: PhaseObservation) -> PhaseEvidence:
        if observation.step < self._last_step:
            raise ValueError("phase observations must be in control-step order")
        if observation.step == self._last_step and self.observations:
            self.observations[-1] = observation
        else:
            self.observations.append(observation)
        self._last_step = observation.step
        if observation.gripper_command < 0:
            self.last_release_step = observation.step
        return self.evaluate()

    def mark_episode_ended(self) -> PhaseEvidence:
        self.phase = EPISODE_ENDED
        evidence = PhaseEvidence(self.phase, False, ["EPISODE_ENDED"])
        self.trace.append(evidence.as_dict())
        return evidence

    def evaluate(self) -> PhaseEvidence:
        current = self.observations[-1] if self.observations else None
        if current is None:
            evidence = PhaseEvidence(self.phase, False, ["NO_OBSERVATIONS"])
        elif (
            self.last_confirmed is not None
            and self._last_confirmed_step is not None
            and current.step - self._last_confirmed_step
            > self.max_evidence_age_steps
        ):
            evidence = PhaseEvidence(
                HOLD_LOST_OR_UNCERTAIN,
                False,
                ["VISUAL_EVIDENCE_STALE"],
            )
        else:
            evidence = self._holding_evidence(current)

        if evidence.holding_confirmed:
            self.last_confirmed = evidence
            self._last_confirmed_step = current.step
            self.phase = (
                TRANSPORT_PLACE
                if self.command.allow_place
                else GRASP_COMPLETE
                if self.command.allow_grasp
                else TRANSPORT_PLACE
            )
        elif (
            self.last_confirmed is not None
            and self.last_release_step is not None
            and current is not None
            and current.gripper_command < 0
        ):
            self.phase = RELEASE_PENDING
        elif (
            self.last_confirmed is not None
            and self.command.allow_place
            and current is not None
            and current.gripper_command > 0
        ):
            self.phase = HOLD_LOST_OR_UNCERTAIN
        elif self.phase in (TRANSPORT_PLACE,) and self.last_confirmed is not None:
            self.phase = HOLD_LOST_OR_UNCERTAIN

        evidence.phase = self.phase
        evidence.physical_holding = current.physical_holding
        evidence.target_held = (
            current.physical_holding.expected_target_held
            if current.physical_holding is not None
            else None
        )
        self.trace.append(evidence.as_dict())
        return evidence

    def _holding_evidence(self, current: PhaseObservation) -> PhaseEvidence:
        reasons: list[str] = []
        recent = [
            row
            for row in self.observations
            if current.step - row.step <= self.max_evidence_age_steps
        ][-self.min_observations :]
        if len(recent) < self.min_observations:
            reasons.append("INSUFFICIENT_VISUAL_OBSERVATIONS")
        usable = [
            row
            for row in recent
            if row.target_center_xyz is not None and row.binding_valid
        ]
        if len(usable) < self.min_observations:
            reasons.append("TARGET_NOT_STABLY_OBSERVED")
            return PhaseEvidence(
                self.phase,
                False,
                reasons,
                observations_used=len(usable),
            )
        if any(row.gripper_command <= 0 for row in usable):
            reasons.append("GRIPPER_NOT_CLOSING")
        if any(
            not (
                self.min_closed_gap_m
                <= row.gripper_gap_m
                <= self.max_closed_gap_m
            )
            and not (
                row.physical_holding is not None
                and row.physical_holding.confirmed
            )
            for row in usable
        ):
            reasons.append("FINGER_GAP_OUTSIDE_HOLD_RANGE")

        track_ids = {
            row.target_track_id
            for row in usable
            if row.target_track_id is not None
        }
        binding_ids = {
            row.target_binding_id
            for row in usable
            if row.target_binding_id is not None
        }
        if len(track_ids) > 1 or len(binding_ids) > 1:
            reasons.append("TARGET_IDENTITY_DRIFT")
        eef = np.asarray([row.eef_xyz for row in usable], float)
        centers = np.asarray([row.target_center_xyz for row in usable], float)
        relative = centers - eef
        eef_displacement = float(np.linalg.norm(eef[-1] - eef[0]))
        relative_spread = float(
            np.max(np.linalg.norm(relative - relative.mean(0), axis=1))
        )
        target_lift = float(centers[-1, 2] - centers[0, 2])
        if eef_displacement < self.min_eef_displacement_m:
            reasons.append("EEF_DISPLACEMENT_TOO_SMALL")
        if relative_spread > self.max_relative_center_spread_m:
            reasons.append("TARGET_NOT_FOLLOWING_TOOL")
        if target_lift < self.min_target_lift_m:
            reasons.append("TARGET_NOT_LIFTED")
        confirmed = not reasons
        return PhaseEvidence(
            self.phase,
            confirmed,
            reasons,
            observations_used=len(usable),
            eef_displacement_m=eef_displacement,
            relative_center_spread_m=relative_spread,
            target_lift_m=target_lift,
            target_track_id=next(iter(track_ids)) if len(track_ids) == 1 else None,
            target_binding_id=(
                next(iter(binding_ids)) if len(binding_ids) == 1 else None
            ),
        )
