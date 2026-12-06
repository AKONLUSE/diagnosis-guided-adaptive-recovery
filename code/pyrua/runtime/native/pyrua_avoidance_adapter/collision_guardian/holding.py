





from __future__ import annotations

from dataclasses import dataclass, replace
import math


HOLDING = "HOLDING"
EMPTY = "EMPTY"
UNKNOWN = "UNKNOWN"

FINGER_EMPTY_M = 0.003
FINGER_OPEN_M = 0.070


def _finite_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def body_tuple(value) -> tuple[str, ...] | None:
    if not isinstance(value, (list, tuple)):
        return None
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            return None
        result.append(item)
    return tuple(result)


def matches_entity(body: str, references) -> bool:
    
    body = str(body)
    for entity in references:
        entity = str(entity)
        if (
            body == entity
            or body.startswith(entity + "_")
            or entity.startswith(body + "_")
        ):
            return True
    return False


@dataclass(frozen=True)
class HoldingEvidence:
    status: str
    confirmed: bool
    held_bodies: tuple[str, ...]
    possible_bodies: tuple[str, ...]
    gripper_command: float
    finger_gap_m: float | None
    source: str
    session: str
    native_step: int
    lost_after_verified: bool
    expected_target_held: bool | None
    reason: str

    def as_dict(self) -> dict:
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, tuple):
                result[key] = list(value)
            else:
                result[key] = value
        return result


@dataclass(frozen=True)
class _PacketHold:
    confirmed: bool
    bodies: tuple[str, ...]
    possible_bodies: tuple[str, ...]
    gripper_command: float
    finger_gap_m: float
    source: str


class HoldingTracker:
    

    def __init__(self):
        self._session: str | None = None
        self._last_native_step: int | None = None
        self._cached: HoldingEvidence | None = None
        self._verified_bodies: tuple[str, ...] = ()
        self._possible_bodies: tuple[str, ...] = ()
        self._empty_candidate_step: int | None = None

    @property
    def last_evidence(self) -> HoldingEvidence | None:
        return self._cached

    def _unavailable(
        self,
        *,
        session: str,
        native_step: int,
        reason: str,
        gripper_command: float = -1.0,
        finger_gap_m: float | None = None,
    ) -> HoldingEvidence:
        possible = self._possible_bodies or self._verified_bodies
        return HoldingEvidence(
            status=UNKNOWN,
            confirmed=False,
            held_bodies=(),
            possible_bodies=possible,
            gripper_command=gripper_command,
            finger_gap_m=finger_gap_m,
            source="unavailable",
            session=session,
            native_step=native_step,
            lost_after_verified=False,
            expected_target_held=None,
            reason=reason,
        )

    @staticmethod
    def _read_packet(packet: dict) -> _PacketHold | None:
        hold = packet.get("hold")
        if not isinstance(hold, dict):
            return None
        confirmed = hold.get("confirmed")
        if not isinstance(confirmed, bool):
            return None
        bodies = body_tuple(hold.get("bodies"))
        possible = body_tuple(hold.get("possible_bodies"))
        if bodies is None or possible is None:
            return None
        command = _finite_float(hold.get("gripper_command"))
        gap = _finite_float(hold.get("finger_gap_m"))
        if command is None or gap is None or gap < 0:
            return None
        source = hold.get("source")
        if source != "gt-bilateral-finger-contact":
            return None
        return _PacketHold(
            confirmed=confirmed,
            bodies=tuple(sorted(bodies)),
            possible_bodies=tuple(sorted(set(possible) | set(bodies))),
            gripper_command=command,
            finger_gap_m=gap,
            source=str(source),
        )

    def observe(
        self,
        packet: dict | None,
        *,
        expected_session: str | None = None,
        expected_native_step: int | None = None,
        expected_entities=(),
    ) -> HoldingEvidence:
        references = (
            (expected_entities,)
            if isinstance(expected_entities, str)
            else tuple(expected_entities)
        )
        if not isinstance(packet, dict):
            return self._unavailable(
                session=str(self._session or ""),
                native_step=int(self._last_native_step or -1),
                reason="HOLD_PACKET_UNAVAILABLE",
            )

        raw_session = packet.get("session")
        raw_step = packet.get("native_step")
        if isinstance(raw_session, (str, int)) and not isinstance(raw_session, bool):
            session = str(raw_session)
        else:
            session = str(self._session or "")
            return self._unavailable(
                session=session,
                native_step=-1,
                reason="SESSION_UNAVAILABLE",
            )
        if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0:
            native_step = raw_step
        else:
            return self._unavailable(
                session=session,
                native_step=-1,
                reason="NATIVE_STEP_UNAVAILABLE",
            )
        if expected_session is not None and session != str(expected_session):
            return self._unavailable(
                session=session,
                native_step=native_step,
                reason="SESSION_MISMATCH",
            )
        if (
            expected_native_step is not None
            and native_step != int(expected_native_step)
        ):
            return self._unavailable(
                session=session,
                native_step=native_step,
                reason="NATIVE_STEP_MISMATCH",
            )

        if session != self._session:
            self._session = session
            self._last_native_step = None
            self._cached = None
            self._verified_bodies = ()
            self._possible_bodies = ()
            self._empty_candidate_step = None
        elif native_step == self._last_native_step and self._cached is not None:
            evidence = self._cached
            if references and evidence.expected_target_held is None:
                return replace(
                    evidence,
                    expected_target_held=(
                        evidence.confirmed
                        and any(matches_entity(body, references) for body in evidence.held_bodies)
                    ),
                )
            return evidence

        hold = self._read_packet(packet)
        if hold is None:
            
            self._empty_candidate_step = None
            evidence = self._unavailable(
                session=session,
                native_step=native_step,
                reason="GT_HOLD_EVIDENCE_INVALID",
                finger_gap_m=None,
            )
        elif hold.gripper_command < 0:
            self._verified_bodies = ()
            self._possible_bodies = ()
            self._empty_candidate_step = None
            evidence = HoldingEvidence(
                status=EMPTY,
                confirmed=False,
                held_bodies=(),
                possible_bodies=(),
                gripper_command=hold.gripper_command,
                finger_gap_m=hold.finger_gap_m,
                source="gap_history",
                session=session,
                native_step=native_step,
                lost_after_verified=False,
                expected_target_held=False if references else None,
                reason="EXPECTED_RELEASE",
            )
        elif hold.confirmed and hold.bodies:
            self._verified_bodies = hold.bodies
            self._possible_bodies = hold.possible_bodies
            self._empty_candidate_step = None
            target_held = None
            if references:
                target_held = any(
                    matches_entity(body, expected_entities)
                    for body in hold.bodies
                )
            evidence = HoldingEvidence(
                status=HOLDING,
                confirmed=True,
                held_bodies=hold.bodies,
                possible_bodies=hold.possible_bodies,
                gripper_command=hold.gripper_command,
                finger_gap_m=hold.finger_gap_m,
                source="gt_bilateral",
                session=session,
                native_step=native_step,
                lost_after_verified=False,
                expected_target_held=target_held,
                reason="GT_BILATERAL_FINGER_CONTACT",
            )
        elif hold.confirmed and not hold.bodies:
            evidence = self._unavailable(
                session=session,
                native_step=native_step,
                reason="GT_CONFIRMED_WITHOUT_BODY_IDENTITY",
                gripper_command=hold.gripper_command,
                finger_gap_m=hold.finger_gap_m,
            )
        elif self._verified_bodies and hold.finger_gap_m <= FINGER_EMPTY_M:
            if self._empty_candidate_step is None:
                self._empty_candidate_step = native_step
                evidence = HoldingEvidence(
                    status=UNKNOWN,
                    confirmed=False,
                    held_bodies=(),
                    possible_bodies=self._possible_bodies,
                    gripper_command=hold.gripper_command,
                    finger_gap_m=hold.finger_gap_m,
                    source="gap_history",
                    session=session,
                    native_step=native_step,
                    lost_after_verified=False,
                    expected_target_held=None,
                    reason="EMPTY_GAP_PENDING_SECOND_CONTROL_STEP",
                )
            else:
                lost = self._empty_candidate_step != native_step
                evidence = HoldingEvidence(
                    status=EMPTY if lost else UNKNOWN,
                    confirmed=False,
                    held_bodies=(),
                    possible_bodies=self._possible_bodies,
                    gripper_command=hold.gripper_command,
                    finger_gap_m=hold.finger_gap_m,
                    source="gap_history",
                    session=session,
                    native_step=native_step,
                    lost_after_verified=lost,
                    expected_target_held=(
                        False if references else None
                    ) if lost else None,
                    reason=(
                        "GT_NEGATIVE_AND_EMPTY_GAP_AFTER_VERIFIED"
                        if lost
                        else "EMPTY_GAP_PENDING_SECOND_CONTROL_STEP"
                    ),
                )
                if lost:
                    self._verified_bodies = ()
                    self._possible_bodies = ()
                    self._empty_candidate_step = None
        elif not self._verified_bodies and hold.finger_gap_m <= FINGER_EMPTY_M:
            evidence = HoldingEvidence(
                status=EMPTY,
                confirmed=False,
                held_bodies=(),
                possible_bodies=hold.possible_bodies,
                gripper_command=hold.gripper_command,
                finger_gap_m=hold.finger_gap_m,
                source="gap_history",
                session=session,
                native_step=native_step,
                lost_after_verified=False,
                expected_target_held=False if references else None,
                reason="GT_NEGATIVE_AND_EMPTY_FINGER_GAP",
            )
        else:
            self._empty_candidate_step = None
            evidence = HoldingEvidence(
                status=UNKNOWN,
                confirmed=False,
                held_bodies=(),
                possible_bodies=(
                    self._possible_bodies
                    if self._verified_bodies
                    else hold.possible_bodies
                ),
                gripper_command=hold.gripper_command,
                finger_gap_m=hold.finger_gap_m,
                source="gap_history",
                session=session,
                native_step=native_step,
                lost_after_verified=False,
                expected_target_held=None,
                reason=(
                    "PREVIOUS_HOLD_GAP_UNCERTAIN"
                    if self._verified_bodies
                    else "NO_CONFIRMED_HOLD_OR_UNRELIABLE_GAP"
                ),
            )

        self._last_native_step = native_step
        self._cached = evidence
        return evidence


def holding_tracker_for(owner) -> HoldingTracker:
    
    tracker = getattr(owner, "_collision_holding_tracker", None)
    if not isinstance(tracker, HoldingTracker):
        tracker = HoldingTracker()
        owner._collision_holding_tracker = tracker
    return tracker
