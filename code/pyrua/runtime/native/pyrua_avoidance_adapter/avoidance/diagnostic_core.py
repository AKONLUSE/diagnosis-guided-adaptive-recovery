





from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence
import math


@dataclass(frozen=True)
class Limits:
    min_translation: float = .025
    residual_limit: float = .035
    stable_translation: float = .003
    finger_empty: float = .003
    finger_open: float = .070
    identity_radius: float = .085
    shape_ratio_low: float = .87
    shape_ratio_high: float = 1.15
    geometry_change_min_m: float = .008
    geometric_margin: float = .004


@dataclass(frozen=True)
class ObjectEvidence:
    center: Sequence[float]
    extent: Sequence[float]
    observed: bool = True
    confidence: float = 1.
    supported: Optional[bool] = None
    follows_tool: Optional[bool] = None


@dataclass(frozen=True)
class Region:
    center: Sequence[float]
    size: Sequence[float]
    surface_z: float
    relation: str
    confidence: float = 1.


@dataclass(frozen=True)
class CollisionEvidence:
    event_id: int
    detector: str
    native_step: int
    score: float
    threshold: float
    phase: str
    command_id: Optional[int] = None
    start: Optional[Sequence[float]] = None
    goal: Optional[Sequence[float]] = None
    original_goal: Optional[Sequence[float]] = None
    source: Optional[str] = None
    rotation: Optional[Sequence] = None
    eef: Optional[Sequence[float]] = None
    internal_time_s: Optional[float] = None
    escape_direction_world: Optional[Sequence[float]] = None
    escape_direction_source: Optional[str] = None
    commanded_translation_world: Optional[Sequence[float]] = None
    actual_displacement_world: Optional[Sequence[float]] = None
    direction_native_step: Optional[int] = None


@dataclass(frozen=True)
class Context:
    consumed: int
    horizon: int
    phase: str
    completion_reserve: int = 150
    recovery_cost: int = 150
    target_before: Optional[ObjectEvidence] = None
    target_now: Optional[ObjectEvidence] = None
    identity_consistent: Optional[bool] = None
    target_ambiguous: bool = False
    geometry_resolved: Optional[bool] = None
    goal: Optional[Region] = None
    predicted_footprint: Optional[Sequence[float]] = None
    desired_xyz: Optional[Sequence[float]] = None
    achieved_xyz: Optional[Sequence[float]] = None
    tool_motion: float = 0.
    movement_attempted: bool = False
    native_steps_advanced: Optional[int] = None
    gripper_closed_command: bool = False
    finger_gap: Optional[float] = None
    released: bool = False
    release_verified: Optional[bool] = None
    previous_hold_verified: bool = False
    goal_before: Optional[Region] = None
    attachment_recalibrated: bool = False
    finger_gap_at_close: Optional[float] = None
    lift_attempted: bool = False
    collision: Optional[CollisionEvidence] = None


@dataclass(frozen=True)
class Diagnosis:
    code: str
    confidence: float
    action: str
    evidence: Dict = field(default_factory=dict)

    def as_dict(self):
        return dict(code=self.code, confidence=self.confidence,
                    action=self.action, evidence=self.evidence)


def _distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class GenericDiagnoser:
    VERSION = "bridge-gmo-v2-diagnostic-v1"

    def __init__(self, limits=None):
        self.limits = limits or Limits()

    def diagnose(self, ctx: Context) -> Diagnosis:
        if ctx.horizon <= 0 or ctx.consumed < 0 or ctx.phase not in (
                "GRASP", "TRANSPORT", "PLACE", "VERIFY"):
            raise ValueError("explicit horizon, nonnegative steps and known phase are required")
        for obj in (ctx.target_before,ctx.target_now):
            if obj is not None and (len(obj.center)!=3 or len(obj.extent)!=3
                                    or any(not math.isfinite(float(v)) for v in (*obj.center,*obj.extent))
                                    or any(float(v)<0 for v in obj.extent)):
                raise ValueError("object geometry must be finite 3D sensor measurements")
        left = max(0,ctx.horizon-ctx.consumed)
        if left == 0:
            return Diagnosis("BUDGET_EXHAUSTED",1.,"STOP",dict(remaining=left))
        if ctx.collision is not None:
            e = ctx.collision
            if (e.detector != "gmo-v2" or e.event_id < 1 or e.native_step < 0
                    or e.native_step > ctx.consumed
                    or not all(math.isfinite(v) for v in (e.score,e.threshold))
                    or e.threshold <= 0 or e.score <= e.threshold
                    or e.phase not in ("open","closed")):
                raise ValueError("invalid GMO-v2 sensor evidence")
            points = (e.start,e.goal,e.original_goal)
            if any(p is None for p in points):
                return Diagnosis("GMO_ALARM_WITHOUT_TRANSLATION",1.,"STOP",
                                 dict(event_id=e.event_id,detector=e.detector))
            if any(len(p)!=3 or any(not math.isfinite(float(v)) for v in p) for p in points):
                raise ValueError("collision command evidence must be finite 3D")
            if _distance(e.start,e.goal) < 1e-6:
                return Diagnosis("GMO_ALARM_WITHOUT_TRANSLATION",1.,"STOP",
                                 dict(event_id=e.event_id,detector=e.detector))
            return Diagnosis("GMO_COLLISION_ALARM",1.,"RECOVER_COLLISION",
                dict(event_id=e.event_id,detector=e.detector,score=e.score,
                     threshold=e.threshold,native_step=e.native_step,
                     command_id=e.command_id,start=list(e.start),goal=list(e.goal),
                     original_goal=list(e.original_goal)))
        if ctx.target_ambiguous:
            return Diagnosis("TARGET_AMBIGUOUS",1.,"REOBSERVE",{})
        if ctx.identity_consistent is False:
            return Diagnosis("TARGET_IDENTITY_DRIFT",1.,"RETURN_TO_LOCKED_TARGET",{})
        if ctx.geometry_resolved is False:
            return Diagnosis("TARGET_GEOMETRY_UNRESOLVED",0.,"REFINE_SEGMENTATION_OR_CHANGE_VIEW",{})
        now, before, l = ctx.target_now,ctx.target_before,self.limits
        if ctx.movement_attempted and ctx.desired_xyz is not None and ctx.achieved_xyz is not None:
            residual = _distance(ctx.desired_xyz,ctx.achieved_xyz)
            if residual > l.residual_limit:
                if ctx.native_steps_advanced == 0:
                    return Diagnosis("ENVIRONMENT_NOT_ADVANCING",1.,"STOP",
                                     dict(residual_m=residual,reason="motion produced no physical control step"))
                return Diagnosis("MOTION_TARGET_UNREACHED",1.,"RETREAT_AND_REOBSERVE",
                                 dict(residual_m=residual,tool_motion_m=ctx.tool_motion))
        if (ctx.phase=="GRASP" and not ctx.gripper_closed_command and not ctx.released
                and before is not None and now is not None):
            if before.observed and now.observed and before.extent[2] > .005:
                ratio = float(now.extent[2])/float(before.extent[2])
                changed_height=abs(float(now.extent[2])-float(before.extent[2]))
                if changed_height>=l.geometry_change_min_m and (ratio < l.shape_ratio_low or ratio > l.shape_ratio_high):
                    return Diagnosis("GRASP_GEOMETRY_CHANGED",min(now.confidence,before.confidence),
                                     "RECOMPUTE_GRASP_FROM_CURRENT_GEOMETRY",dict(height_ratio=ratio))
                moved=_distance(before.center[:2],now.center[:2])
                if moved>=l.min_translation and ctx.identity_consistent is True:
                    return Diagnosis("TARGET_TRANSLATED",min(now.confidence,before.confidence),
                                     "TRANSLATE_LOCKED_GRASP_TEMPLATE",dict(translation_m=moved))
        if ctx.gripper_closed_command:
            gap = ctx.finger_gap
            if gap is None or not math.isfinite(gap):
                return Diagnosis("HOLD_UNOBSERVABLE",0.,"REOBSERVE",{})
            if gap <= l.finger_empty:
                if ctx.previous_hold_verified:
                    return Diagnosis("HOLD_LOST_AFTER_VERIFIED",1.,"REOBSERVE_AND_REGRASP",
                                     dict(finger_gap_m=gap))
                if (ctx.lift_attempted and ctx.finger_gap_at_close is not None
                        and l.finger_empty<ctx.finger_gap_at_close<l.finger_open):
                    return Diagnosis('GRASP_CONTACT_LOST',.9,'REOBSERVE_AND_REGRASP',
                                     dict(finger_gap_m=gap,close_gap_m=ctx.finger_gap_at_close))
                return Diagnosis("EMPTY_GRASP",1.,"REGRASP_LOCKED_TARGET",dict(finger_gap_m=gap))
            if gap >= l.finger_open:
                return Diagnosis("GRIPPER_BLOCKED_OPEN",.9,"VERIFY_OBJECT_ATTACHMENT",
                                 dict(finger_gap_m=gap))
            if now is None or not now.observed or now.follows_tool is None:
                return Diagnosis("HOLD_UNOBSERVABLE",0.,"REOBSERVE",
                                 dict(finger_gap_m=gap,reason="gap alone cannot prove attachment"))
            if ctx.previous_hold_verified and ctx.goal is not None:
                goal=ctx.goal
                inside=all(abs(float(a)-float(b))<=float(s)/2+.020
                           for a,b,s in zip(now.center[:2],goal.center,goal.size))
                bottom=float(now.center[2])-float(now.extent[2])/2
                if inside and abs(bottom-float(goal.surface_z))<=.045:
                    return Diagnosis('PLACEMENT_CONTACT_POSSIBLE',.7,'VERIFY_RELEASE_BEFORE_REGRASP',
                                     dict(target_center=list(now.center),support_height=goal.surface_z,
                                          attachment='uncertain near declared receiver'))
            if now.supported is True and now.follows_tool is False:
                return Diagnosis("CONTACT_WITHOUT_LIFT",now.confidence,"REGRASP_LOCKED_TARGET",{})
            if now.follows_tool is False:
                return Diagnosis("OBJECT_SLIPPED",now.confidence,"REOBSERVE_AND_REGRASP",
                                 dict(target_center=list(now.center),target_extent=list(now.extent),
                                      goal_center=list(ctx.goal.center) if ctx.goal is not None else None))
            if now.follows_tool is True and now.supported is False:
                return Diagnosis("HOLD_VERIFIED",now.confidence,"CONTINUE",dict(finger_gap_m=gap))
        goal = ctx.goal
        if goal is not None:
            if goal.relation not in ("ON","IN") or len(goal.center)!=2 or len(goal.size)!=2:
                raise ValueError("goal must declare an ON/IN region in XY")
            if (any(not math.isfinite(float(v)) for v in (*goal.center,*goal.size,goal.surface_z))
                    or any(float(v)<0 for v in goal.size)):
                raise ValueError("goal geometry must be finite and nonnegative")
            if goal.confidence < .7:
                return Diagnosis("GOAL_REGION_UNOBSERVABLE",goal.confidence,"REOBSERVE",{})
            if ctx.goal_before is not None and not ctx.released:
                displacement=_distance(goal.center,ctx.goal_before.center)
                if displacement>=l.min_translation:
                    return Diagnosis("GOAL_REGION_MOVED",min(goal.confidence,ctx.goal_before.confidence),
                                     "REANCHOR_PROGRAM_PLACEMENT",dict(translation_m=displacement))
            if ctx.predicted_footprint is not None and any(
                    float(a)+2*l.geometric_margin > float(b)
                    for a,b in zip(ctx.predicted_footprint,goal.size)):
                return Diagnosis("PLACEMENT_GEOMETRY_MISMATCH",goal.confidence,
                                 "CHANGE_RELEASE_GEOMETRY_OR_REGRASP",
                                 dict(footprint_m=list(ctx.predicted_footprint),region_m=list(goal.size)))
            if ctx.phase=='PLACE' and ctx.attachment_recalibrated and not ctx.released:
                return Diagnosis('PLACEMENT_ATTACHMENT_RECALIBRATED',.8,
                                 'RECOMPUTE_RELEASE_FROM_CURRENT_ATTACHMENT',{})
            if ctx.released:
                if ctx.release_verified is False or (now is not None and now.follows_tool is True):
                    return Diagnosis("RELEASE_NOT_COMPLETED",.9,"VERIFY_AND_UNLOAD_SUPPORTED_CARGO",{})
                if ctx.release_verified is not True:
                    return Diagnosis("PLACEMENT_UNOBSERVABLE",0.,"VERIFY_DETACHMENT",{})
                if now is None or not now.observed:
                    return Diagnosis("PLACEMENT_UNOBSERVABLE",0.,"CLEAR_VIEW_AND_REOBSERVE",{})
                delta = [abs(float(a)-float(b)) for a,b in zip(now.center[:2],goal.center)]
                if any(d > float(s)/2 for d,s in zip(delta,goal.size)):
                    return Diagnosis("PLACED_OUTSIDE_REGION",now.confidence,"REGRASP_AND_REPLACE",{})
                if now.supported is not True:
                    return Diagnosis("PLACEMENT_NOT_STABLE",now.confidence,"OBSERVE_SETTLING",{})
                return Diagnosis("PLACEMENT_GEOMETRY_CONSISTENT",now.confidence,
                                 "OBSERVE",dict(official_success="not inferred"))
        if left < ctx.completion_reserve+ctx.recovery_cost:
            return Diagnosis("INSUFFICIENT_RECOVERY_BUDGET",1.,"PRESERVE_COMPLETION_BUDGET",
                             dict(remaining=left,required=ctx.completion_reserve+ctx.recovery_cost))
        if now is not None and not now.observed:
            return Diagnosis("TARGET_UNOBSERVABLE",0.,"CLEAR_VIEW_AND_REOBSERVE",{})
        return Diagnosis("NO_CONFIRMED_FAULT",1.,"CONTINUE",{})
