





from __future__ import annotations

from functools import wraps
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace
import re
import time
from weakref import WeakKeyDictionary
import zlib

import numpy as np

from avoidance.adapter import Interrupted
from avoidance.diagnostic_core import CollisionEvidence, Context
from .common import write_json
from .grasp_context import PhaseObservation, PhaseRecorder, resolve_skill_command
from .obb_endpoint import (
    ToolEnvelope,
    generate_endpoint_candidates,
    planning_signature,
    validate_route,
)
from .gt_scene import (
    geometry_packet_manifest,
    oriented_boxes_from_geometry,
    target_geometry_from_box,
    tool_envelope_from_geometry,
)
from .holding import body_tuple, holding_tracker_for
from .target_binding import SceneCapture, TargetResolutionError, TargetResolver
from .tape import ProgramTape
from .vla_boundary import VLAChunkInterrupted, boundary_for, install as install_boundary


def _gt_track_id(entity: str) -> int:
    return int(zlib.crc32(entity.encode("utf-8")) & 0x7FFFFFFF) or 1


def _payload_entity(body: str, references) -> str:
    body = str(body)
    for entity in references:
        entity = str(entity)
        if (
            body == entity
            or body.startswith(entity + "_")
            or entity.startswith(body + "_")
        ):
            return entity
    return body.removesuffix("_main") or body


def _payload_obb(item, entity: str, geom_id) -> "OrientedBox":
    from avoidance.vendor.collision_scene_3d import OrientedBox

    center = np.asarray(item["center_xyz"], float)
    half = np.asarray(item["half_extents_xyz"], float)
    rotation = np.asarray(item["rotation_world_from_box"], float)
    if (
        center.shape != (3,)
        or half.shape != (3,)
        or rotation.shape != (3, 3)
        or not np.isfinite(center).all()
        or not np.isfinite(half).all()
        or not np.isfinite(rotation).all()
        or (half < 0).any()
    ):
        raise ValueError("INVALID_GT_PAYLOAD_GEOMETRY_OBB")
    return OrientedBox(
        center,
        half,
        rotation,
        id=f"GT:{entity}",
        track_id=_gt_track_id(entity + ":" + str(geom_id)),
        members=(entity,),
    )


def gt_target_candidates(geometry, *, role):
    




    from .gt_state import goal_entities

    grouped: dict[str, dict] = {}
    boxes = oriented_boxes_from_geometry(geometry)
    for item, box in zip(geometry.get("obstacles") or (), boxes):
        entity = str(item.get("entity") or item.get("body") or box.id)
        grouped.setdefault(
            entity,
            {"boxes": [], "source": "gt_geom_world_obb"},
        )["boxes"].append(box)

    if role != "source":
        return grouped

    hold = geometry.get("hold") or {}
    if hold.get("confirmed") is not True:
        return grouped

    references = goal_entities(geometry.get("task_goal_state") or [], role)
    payload_items = geometry.get("payload_obbs")
    if isinstance(payload_items, list):
        for item in payload_items:
            if not isinstance(item, dict):
                raise ValueError("INVALID_GT_PAYLOAD_GEOMETRY")
            raw_entity = str(item.get("entity") or item.get("body") or "")
            entity = _payload_entity(raw_entity, references)
            box = _payload_obb(item, entity, item.get("geom", ""))
            candidate = grouped.setdefault(
                entity,
                {"boxes": [], "source": "gt_payload_geom_world_obb"},
            )
            if candidate["source"] == "gt_geom_world_obb":
                candidate["boxes"] = []
            candidate["boxes"].append(box)
            candidate["source"] = "gt_payload_geom_world_obb"
        return grouped

    bodies = body_tuple(geometry.get("payload_body_names"))
    points = np.asarray(geometry.get("payload_points_world") or [], float)
    if bodies is None or points.size == 0:
        return grouped
    if points.shape != (len(points), 3) or not np.isfinite(points).all():
        raise ValueError("INVALID_GT_PAYLOAD_POINTS")
    if len(bodies) != 1:
        
        
        
        for body in bodies:
            entity = _payload_entity(body, references)
            grouped.setdefault(
                entity,
                {"boxes": [], "source": "gt_payload_identity_only"},
            )
        return grouped

    from avoidance.vendor.collision_scene_3d import DEFAULT_CONFIG, fit_obb

    entity = _payload_entity(bodies[0], references)
    fitted = fit_obb(points, DEFAULT_CONFIG)
    fitted.id = f"GT:{entity}"
    fitted.track_id = _gt_track_id(entity)
    fitted.members = (entity,)
    grouped[entity] = {
        "boxes": [fitted],
        "source": "gt_payload_points_world_obb",
    }
    return grouped


class GraspRecoveryRuntime:
    def __init__(self, prim, out=None):
        self.prim = prim
        configured_out = out or os.environ.get(
            "AVOIDANCE_ENDPOINT_OUT",
            Path(os.environ.get("AVOIDANCE_OUT", "results"))
            / "task_endpoint",
        )
        self.out = Path(configured_out)
        self.out.mkdir(parents=True, exist_ok=True)
        from .rgbd_payload import scene_state_for
        self.resolver = TargetResolver(
            self.out,
            sam3_client=getattr(prim, "_sam3_client", None),
            state=scene_state_for(prim),
        )
        self.command_id = 0
        self.route_counter = 0
        self._transaction_ceiling = None
        self._command_targets = {}
        self._holding_tracker = holding_tracker_for(self.prim)
        self.events: list[dict] = []

    def event(self, name: str, **fields):
        row = dict(
            event=name,
            monotonic_s=time.monotonic(),
            wall_time_s=time.time(),
            **fields,
        )
        self.events.append(row)
        with (self.out / "recovery_events.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    row,
                    default=(
                        lambda value: value.tolist()
                        if hasattr(value, "tolist")
                        else str(value)
                    ),
                )
                + "\n"
            )

    def _boundary(self):
        boundary = boundary_for(self.prim, create=True)
        if boundary is None:
            raise RuntimeError("VLA chunk boundary is not installed")
        return boundary

    def _state(self):
        return self.prim.env._client.call("env.avoidance_state", timeout_s=30)

    def _holding_evidence(self, state=None):
        state = self._state() if state is None else state
        try:
            from guardian_avoidance_rpent import manager_for

            manager = manager_for(self.prim)
            holding_evidence = getattr(manager, "holding_evidence", None)
            if callable(holding_evidence):
                return holding_evidence(state)
        except (ImportError, AttributeError, RuntimeError):
            pass
        return self._holding_tracker.observe(state)

    def _current_gripper_command(self) -> float:
        return float(
            getattr(
                self.prim,
                "_bridge_last_gripper_command",
                -1.0,
            )
        )

    def _new_command(self, tool_name, prompt, kwargs) -> tuple:
        self.command_id += 1
        state = self._state()
        command = resolve_skill_command(
            tool_name,
            prompt,
            kwargs,
            command_id=self.command_id,
            worker_session=state.get("session"),
        )
        if command.source_description is None and tool_name == "pi0_pick":
            try:
                task_language = self.prim.env.get_task_language()
            except Exception:
                task_language = None
            task_command = resolve_skill_command(
                "pi0_pick",
                task_language,
            )
            if task_command.source_description is not None:
                command = replace(
                    command,
                    source_description=task_command.source_description,
                    reason=None,
                )
        command_dir = self.out / f"command_{self.command_id:04d}"
        command_dir.mkdir(parents=True, exist_ok=True)
        write_json(command_dir / "skill_context.json", command.as_dict())
        recorder = PhaseRecorder(command)
        return command, recorder, command_dir

    def _record_current_phase(
        self,
        command,
        recorder,
        command_dir,
        *,
        name,
        binding=None,
        target_error=None,
    ):
        state = self._state()
        eef = np.asarray(self.prim._last_obs_eef_pos, float)
        physical_holding = self._holding_evidence(state)
        expected_entities = ()
        if binding is not None and binding.role == "source" and binding.camera == "gt":
            expected_entity = binding.raw_id.removeprefix("GT:")
            expected_entities = (expected_entity,)
        if expected_entities:
            physical_holding = replace(
                physical_holding,
                expected_target_held=(
                    physical_holding.confirmed
                    and any(
                        body == expected_entity
                        or body.startswith(expected_entity + "_")
                        or expected_entity.startswith(body + "_")
                        for body in physical_holding.held_bodies
                    )
                ),
            )
        observation = PhaseObservation.create(
            int(state["native_step"]),
            eef,
            self._current_gripper_command(),
            float(self.prim._last_obs_gripper),
            target_center_xyz=(
                None if binding is None else binding.geometry.center
            ),
            target_track_id=None if binding is None else binding.track_id,
            target_binding_id=None if binding is None else binding.binding_id,
            binding_valid=binding is not None and target_error is None,
            physical_holding=physical_holding,
        )
        evidence = recorder.add(observation)
        row = observation.as_dict()
        row.update(
            event="PHASE_OBSERVATION",
            name=name,
            target_error=target_error,
            phase_evidence=evidence.as_dict(),
        )
        with (command_dir / "phase_trace.jsonl").open("a") as stream:
            stream.write(
                json.dumps(row, default=lambda value: value.tolist())
                + "\n"
            )
        return evidence

    def _resolve_target(self, command, command_dir, *, name, role="source"):
        if command.source_description is None:
            raise TargetResolutionError("SOURCE_UNRESOLVED")
        if os.environ.get("AVOIDANCE_ENDPOINT_TARGET_SOURCE", "rgbd") == "gt":
            return self._resolve_gt_target(command, name, role=role)
        self._last_geometry = None
        description = command.receiver_description if role == "receiver" else command.source_description
        if description is None:
            raise TargetResolutionError("RECEIVER_ACCESS_UNRESOLVED" if role == "receiver" else "SOURCE_UNRESOLVED")
        binding = self.resolver.resolve(
            self.prim,
            description,
            role=role,
            name=name,
        )
        previous = self._command_targets.get(command.command_id)
        if previous is not None:
            identity_changed = (
                previous.track_id is not None
                and binding.track_id is not None
                and previous.track_id != binding.track_id
            ) or (
                previous.track_id is None
                and binding.track_id is None
                and previous.binding_id != binding.binding_id
            )
            if identity_changed:
                raise TargetResolutionError(
                    "TARGET_IDENTITY_CHANGED",
                    expected_binding=previous.binding_id,
                    observed_binding=binding.binding_id,
                )
        self._command_targets[command.command_id] = binding
        return binding

    def _resolve_gt_target(self, command, name, *, role="source"):
        geometry = self._geometry()
        self._last_geometry = geometry
        if geometry is not None:
            return self._resolve_gt_geometry_target(
                command, name, role=role, geometry=geometry
            )
        from .obb_endpoint import BoxGeometry
        from .target_binding import TargetBinding
        from .gt_state import goal_entities, matches_entity
        from avoidance.vendor.collision_scene_3d import DEFAULT_CONFIG, OrientedBox

        payload = self.prim.env._client.call(
            "env.avoidance_gt_targets",
            timeout_s=30,
        )
        grouped = {}
        for item in payload.get("objects") or ():
            body = str(item.get("entity") or item.get("body") or "")
            if not body or body.startswith(("robot0_", "gripper0_")):
                continue
            minimum = np.asarray(item["minimum"], float)
            maximum = np.asarray(item["maximum"], float)
            if body not in grouped:
                grouped[body] = [minimum.copy(), maximum.copy()]
            else:
                grouped[body][0] = np.minimum(grouped[body][0], minimum)
                grouped[body][1] = np.maximum(grouped[body][1], maximum)
        
        
        artifact_dir = self.out / f"{int(payload['native_step']):05d}_{name}"
        artifact_dir.mkdir(parents=True, exist_ok=False)
        boxes = [OrientedBox(
            (minimum + maximum) / 2.0, (maximum - minimum) / 2.0, np.eye(3),
            id=f"GT:{body}",
            track_id=int(zlib.crc32(body.encode('utf-8')) & 0x7FFFFFFF) or 1,
        ) for body, (minimum, maximum) in grouped.items()]
        self.resolver.last_capture = capture = SceneCapture(
            frames=[],
            scene=SimpleNamespace(
                config=DEFAULT_CONFIG,
                geometry=SimpleNamespace(raw_boxes=boxes, boxes=boxes),
            ),
            bounds=tuple(np.asarray(payload['workspace'], float)),
            table_z=float(payload['table_z']),
            tool_pose=np.asarray(payload['tool_pose'], float),
            native_step=int(payload['native_step']),
            artifact_dir=artifact_dir,
        )
        write_json(artifact_dir / 'gt_targets.json', payload)
        stop = {"the", "a", "an", "main", "body", "object", "of"}
        wanted = {
            token
            for token in re.findall(r"[a-z]+", command.source_description.lower())
            if token not in stop
        }
        ranked = []
        for body, (minimum, maximum) in grouped.items():
            tokens = {
                token
                for token in re.findall(r"[a-z]+", body.lower())
                if token not in stop
            }
            score = len(wanted & tokens) / max(1, len(wanted))
            if score > 0:
                ranked.append((score, body, minimum, maximum))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        references = goal_entities(payload.get('task_goal_state', []), role)
        task_ranked = [item for item in ranked if matches_entity(item[1], references)]
        if task_ranked:
            ranked = task_ranked
        if not ranked:
            raise TargetResolutionError(
                "TARGET_NOT_FOUND",
                description=command.source_description,
                source="gt",
            )
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            raise TargetResolutionError(
                "TARGET_AMBIGUOUS",
                description=command.source_description,
                candidates=[item[1] for item in ranked[:5]],
                source="gt",
            )
        score, body, minimum, maximum = ranked[0]
        center = (minimum + maximum) / 2.0
        half = (maximum - minimum) / 2.0
        track_id = int(zlib.crc32(body.encode("utf-8")) & 0x7FFFFFFF) or 1
        binding = TargetBinding(
            description=command.source_description,
            role=role,
            raw_id=f"GT:{body}",
            binding_id=f"gt:{body}",
            track_id=track_id,
            geometry=BoxGeometry(
                tuple(float(v) for v in center),
                tuple(float(v) for v in half),
                tuple(tuple(float(v) for v in row) for row in np.eye(3)),
                raw_id=f"GT:{body}",
                track_id=track_id,
            ),
            camera="gt",
            sam3_score=None,
            coverage=float(score),
            purity=float(score),
            match_score=float(score),
            capture_step=int(payload["native_step"]),
        )
        previous = self._command_targets.get(command.command_id)
        if previous is not None and previous.binding_id != binding.binding_id:
            raise TargetResolutionError(
                "TARGET_IDENTITY_CHANGED",
                expected_binding=previous.binding_id,
                observed_binding=binding.binding_id,
            )
        self._command_targets[command.command_id] = binding
        write_json(
            capture.artifact_dir / "target_binding.json",
            binding.as_dict(),
        )
        self.event(
            "GT_TARGET_BOUND",
            command_id=command.command_id,
            body=body,
            match_score=score,
            geometry=binding.geometry.as_dict(),
        )
        return binding

    def _geometry(self):
        try:
            packet = self.prim.env._client.call(
                "env.avoidance_geometry",
                timeout_s=30,
            )
        except Exception:
            return None
        if (
            isinstance(packet, dict)
            and packet.get("schema") == "pyrua-avoidance-geometry-v1"
        ):
            return packet
        return None

    def _resolve_gt_geometry_target(self, command, name, *, role, geometry):
        from avoidance.vendor.collision_scene_3d import DEFAULT_CONFIG, fit_obb
        from .target_binding import SceneCapture, TargetBinding
        from .gt_state import goal_entities, matches_entity

        boxes = oriented_boxes_from_geometry(geometry)
        grouped = gt_target_candidates(geometry, role=role)
        artifact_dir = self.out / (
            f"{int(geometry['native_step']):05d}_{name}"
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        write_json(artifact_dir / "gt_geometry.json", geometry)
        write_json(
            artifact_dir / "geometry_manifest.json",
            geometry_packet_manifest(geometry),
        )
        stop = {"the", "a", "an", "main", "body", "object", "of"}
        wanted = {
            token
            for token in re.findall(
                r"[a-z]+", command.source_description.lower()
            )
            if token not in stop
        }
        ranked = []
        for entity, candidate in grouped.items():
            entity_boxes = candidate["boxes"]
            tokens = {
                token
                for token in re.findall(r"[a-z]+", entity.lower())
                if token not in stop
            }
            score = len(wanted & tokens) / max(1, len(wanted))
            if score > 0:
                ranked.append((score, entity, entity_boxes))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        references = goal_entities(
            geometry.get("task_goal_state", []), role
        )
        task_ranked = [
            item
            for item in ranked
            if matches_entity(item[1], references)
        ]
        if task_ranked:
            ranked = task_ranked
        if not ranked:
            raise TargetResolutionError(
                "TARGET_NOT_FOUND",
                description=command.source_description,
                source="gt_geometry",
            )
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            raise TargetResolutionError(
                "TARGET_AMBIGUOUS",
                description=command.source_description,
                candidates=[item[1] for item in ranked[:5]],
                source="gt_geometry",
            )
        score, entity, entity_boxes = ranked[0]
        if not entity_boxes:
            raise TargetResolutionError(
                "TARGET_GEOMETRY_UNAVAILABLE",
                description=command.source_description,
                body=entity,
                physical_holding_confirmed=bool(
                    (geometry.get("hold") or {}).get("confirmed")
                ),
                source=grouped[entity]["source"],
            )
        if len(entity_boxes) == 1:
            target_box = target_geometry_from_box(entity_boxes[0])
        else:
            corners = np.concatenate(
                [box.corners() for box in entity_boxes], axis=0
            )
            fitted = fit_obb(corners, DEFAULT_CONFIG)
            target_box = target_geometry_from_box(fitted)
        track_id = int(
            zlib.crc32(entity.encode("utf-8")) & 0x7FFFFFFF
        ) or 1
        binding = TargetBinding(
            description=command.source_description,
            role=role,
            raw_id=f"GT:{entity}",
            binding_id=f"gt:{entity}",
            track_id=track_id,
            geometry=target_box,
            camera="gt",
            sam3_score=None,
            coverage=float(score),
            purity=float(score),
            match_score=float(score),
            capture_step=int(geometry["native_step"]),
        )
        previous = self._command_targets.get(command.command_id)
        if previous is not None and previous.binding_id != binding.binding_id:
            raise TargetResolutionError(
                "TARGET_IDENTITY_CHANGED",
                expected_binding=previous.binding_id,
                observed_binding=binding.binding_id,
            )
        self._command_targets[command.command_id] = binding
        self._last_geometry = geometry
        self.resolver.last_capture = capture = SceneCapture(
            frames=[],
            scene=SimpleNamespace(
                config=DEFAULT_CONFIG,
                geometry=SimpleNamespace(
                    raw_boxes=list(boxes),
                    boxes=list(boxes),
                ),
            ),
            bounds=(
                np.asarray(geometry["workspace"]["min_xyz"], float),
                np.asarray(geometry["workspace"]["max_xyz"], float),
            ),
            table_z=float(geometry["table_z_m"]),
            tool_pose=np.asarray(geometry["tool_pose_world"], float),
            native_step=int(geometry["native_step"]),
            artifact_dir=artifact_dir,
        )
        write_json(
            artifact_dir / "target_binding.json",
            binding.as_dict(),
        )
        self.event(
            "GT_TARGET_BOUND",
            command_id=command.command_id,
            body=entity,
            match_score=score,
            geometry=binding.geometry.as_dict(),
            source="gt_current_collision_geometry",
            candidate_source=grouped[entity]["source"],
        )
        return binding

    def _endpoint(self, binding, command_dir, *, holding=False,
                  goal_role="pregrasp", payload_offset_world_xy=None):
        capture = self.resolver.last_capture
        if capture is None:
            raise RuntimeError(
                "NO_VALID_ENDPOINT:TARGET_CAPTURE_UNAVAILABLE"
            )
        geometry_packet = getattr(self, "_last_geometry", None)
        if geometry_packet is not None:
            actual_holding = bool(
                holding
                or (geometry_packet.get("hold") or {}).get("confirmed")
            )
            tool_envelope = tool_envelope_from_geometry(
                geometry_packet,
                holding=actual_holding,
            )
        else:
            from .rgbd_payload import measured_tool_envelope
            tool_envelope = measured_tool_envelope(getattr(capture.scene,'state',None),holding=holding)
        target_members = {binding.raw_id}
        if binding.camera == "gt":
            target_geometry = binding.geometry
            padded_half = target_geometry.half_xyz + np.asarray(
                [0.025, 0.025, 0.030]
            )
            for box in capture.raw_boxes:
                local = (
                    np.asarray(box.center, float) - target_geometry.center_xyz
                ) @ target_geometry.rotation_matrix
                if np.all(np.abs(local) <= padded_half):
                    target_members.add(str(getattr(box, "id", "")))
        if binding.track_id is not None:
            for box in capture.obstacle_boxes:
                if int(getattr(box, "track_id", 0) or 0) == binding.track_id:
                    target_members.update(getattr(box, "members", ()))
        other_boxes = [
            box
            for box in capture.raw_boxes
            if str(getattr(box, "id", "")) not in target_members | {'PAYLOAD'}
        ]
        point_clearance_enabled = (
            os.environ.get("AVOIDANCE_ENDPOINT_POINT_CLEARANCE", "0") == "1"
        )
        estimate = generate_endpoint_candidates(
            binding.geometry,
            goal_role=goal_role,
            source_description=binding.description,
            target_binding_id=binding.binding_id,
            capture_step=binding.capture_step,
            tool_rotation=capture.tool_pose[:3, :3],
            tool_envelope=tool_envelope,
            bounds=capture.bounds,
            other_boxes=other_boxes if point_clearance_enabled else (),
            clearance_margin_m=(
                capture.scene.config.safety_margin_m
                + capture.scene.config.movement_tolerance_m
            ),
            payload_offset_world_xy=payload_offset_world_xy,
        )
        write_json(
            command_dir
            / f"endpoint_{binding.capture_step:05d}.json",
            estimate.as_dict(),
        )
        return estimate

    @staticmethod
    def _evidence(interruption, command_id, *, motion_origin=None):
        alert = dict(interruption.get("raw_alert") or {})
        start = np.asarray(interruption.get("eef_before", [])
                           if motion_origin is None else motion_origin, float)
        goal = np.asarray(interruption.get("eef_after", []), float)
        if start.shape != (3,) or goal.shape != (3,):
            raise ValueError("ESCAPE_DIRECTION_UNRESOLVED")
        if not np.isfinite(start).all() or not np.isfinite(goal).all():
            raise ValueError("ESCAPE_DIRECTION_UNRESOLVED")
        action = np.asarray(interruption.get("action") or (), float)
        actual = goal - start
        actual_length = float(np.linalg.norm(actual))
        commanded = np.zeros(3)
        commanded_length = 0.0
        if action.shape == (7,) and np.isfinite(action).all():
            commanded = np.asarray(action[:3], float).copy()
            commanded_length = float(np.linalg.norm(commanded))
        if motion_origin is not None:
            from avoidance.retreat import origin_retreat_direction
            try:
                escape, direction_source = origin_retreat_direction(
                    start, goal, interruption.get('recent_motion_world'))
            except ValueError:
                escape, direction_source = np.zeros(3), 'unavailable'
        elif commanded_length > 1e-6:
            escape = commanded / commanded_length
            direction_source = "executed_native_action"
        elif actual_length > 1e-6:
            escape = actual / actual_length
            direction_source = "actual_displacement"
        else:
            raise ValueError("ESCAPE_DIRECTION_UNRESOLVED")
        return dict(
            event_id=int(interruption["event_id"]),
            detector="gmo-v2",
            native_step=int(interruption["native_step"]),
            score=float(alert["score"]),
            threshold=float(alert["threshold"]),
            phase=str(alert["phase"]),
            command_id=command_id,
            start=start.tolist(),
            goal=goal.tolist(),
            original_goal=goal.tolist(),
            escape_direction_world=escape.tolist(),
            escape_direction_source=direction_source,
            commanded_translation_world=commanded.tolist(),
            actual_displacement_world=actual.tolist(),
            direction_native_step=int(
                interruption.get(
                    "executed_native_step",
                    interruption.get("native_step", 0),
                )
                or 0
            ),
            source="vla-chunk",
            eef=goal.tolist(),
        )

    def _route_validator(self, command_dir):
        def validate(points, planner):
            scene = getattr(planner, "last_scene", None)
            self.route_counter += 1
            if scene is None:
                result = {
                    "status": "unavailable",
                    "minimum_clearance_m": None,
                    "radius_m": None,
                    "ignored_track_ids": [],
                    "segments": [],
                    "advisory": True,
                    "enforced": False,
                    "reason": "SCENE_UNAVAILABLE",
                }
            else:
                try:
                    checked = validate_route(
                        points,
                        scene.geometry.boxes,
                        radius_m=float(scene.padding),
                    ).as_dict()
                    result = dict(
                        checked,
                        advisory=not checked["status"] == "passed",
                        enforced=False,
                    )
                except Exception as exc:
                    result = {
                        "status": "unavailable",
                        "minimum_clearance_m": None,
                        "radius_m": None,
                        "ignored_track_ids": [],
                        "segments": [],
                        "advisory": True,
                        "enforced": False,
                        "reason": type(exc).__name__,
                    }
            write_json(
                command_dir
                / f"route_{self.route_counter:03d}_{planner.last_mode}.json",
                result,
            )
            if result.get("advisory"):
                self.event(
                    "ROUTE_ADVISORY_REJECTED",
                    mode=planner.last_mode,
                    reason=result.get("reason"),
                    minimum_clearance_m=result.get("minimum_clearance_m"),
                    enforced=False,
                )
            return result

        return validate

    def _refreshed_endpoint(
        self,
        command,
        command_dir,
        initial_binding,
        *,
        name,
        role="source",
        **endpoint_options,
    ):
        binding = self._resolve_target(
            command,
            command_dir,
            name=f"{name}_refresh_target",
            role=role,
        )
        if (
            initial_binding.track_id is not None
            and binding.track_id != initial_binding.track_id
        ):
            raise TargetResolutionError(
                "TARGET_IDENTITY_CHANGED",
                expected_binding=initial_binding.binding_id,
                observed_binding=binding.binding_id,
            )
        estimate = self._endpoint(binding, command_dir, **endpoint_options)
        self.event(
            "ENDPOINT_REFRESHED",
            command_id=command.command_id,
            binding=binding.binding_id,
            endpoint=estimate.candidate.xyz,
        )
        return estimate

    def motion(self, manager, interrupted, original_goal, kwargs, pose=False):
        
        from .gt_state import matches_entity

        language = self.prim.env.get_task_language()
        task = resolve_skill_command('pi0_pick', language)
        if not task.supported or task.source_description is None:
            self.event('MOTION_ENDPOINT_UNAVAILABLE', reason=task.reason or 'SOURCE_UNRESOLVED',
                       original_goal=original_goal)
            return manager.recover(interrupted, original_goal, kwargs, pose)
        carrying = manager.holding() or (
            float(kwargs.get('gripper', -1.0)) > 0
            and float(self.prim._last_obs_gripper) > .003
        )
        role = 'receiver' if carrying else 'source'
        description = task.receiver_description if carrying else task.source_description
        if description is None:
            self.event('MOTION_ENDPOINT_UNAVAILABLE', reason='RECEIVER_ACCESS_UNRESOLVED',
                       original_goal=original_goal)
            return manager.recover(interrupted, original_goal, kwargs, pose)
        command, _, command_dir = self._new_command(
            'move_pose' if pose else 'move_to', language, kwargs)
        command = replace(command, source_description=description,
                          receiver_description=task.receiver_description)
        write_json(command_dir / 'skill_context.json', command.as_dict())
        options = dict(holding=carrying, goal_role='preplace' if carrying else 'pregrasp')
        try:
            binding = self._resolve_target(command, command_dir,
                                           name=f'motion_{command.command_id}_target', role=role)
            if carrying:
                
                hold = manager.state().get('hold') or {}
                payloads = set(hold.get('bodies') or ())
                capture = self.resolver.last_capture
                payload_boxes = [
                    box
                    for box in capture.raw_boxes
                    if box.id == 'PAYLOAD' or matches_entity(box.id.removeprefix('GT:'), payloads)
                    or any(
                        matches_entity(member, payloads)
                        for member in getattr(box, "members", ())
                    )
                ]
                geometry = getattr(self, '_last_geometry', None) or {}
                payload_points = np.asarray(geometry.get('payload_points_world') or [], float)
                if len(payload_points) or payload_boxes:
                    center = (
                        np.mean(payload_points, axis=0) if len(payload_points)
                        else np.mean([box.center for box in payload_boxes], axis=0)
                    )
                    options['payload_offset_world_xy'] = (
                        center[:2] - np.asarray(self.prim._last_obs_eef_pos)[:2]
                    )
            estimate = self._endpoint(binding, command_dir, **options)
        except (TargetResolutionError, KeyError, TypeError, ValueError) as exc:
            self.event('MOTION_ENDPOINT_UNAVAILABLE',
                       reason=getattr(exc, 'reason', str(exc)[:200]), original_goal=original_goal)
            return manager.recover(interrupted, original_goal, kwargs, pose)
        self.event('MOTION_ENDPOINT_RECOVERY_START', original_goal=original_goal,
                   endpoint=estimate.candidate.xyz, target_role=role,
                   binding=binding.binding_id)
        with ProgramTape.recovery():
            result = manager.recover(
                interrupted, estimate.candidate.xyz, kwargs, pose,
                route_validator=self._route_validator(command_dir),
                endpoint_refresher=lambda: self._refreshed_endpoint(
                    command, command_dir, binding,
                    name=f'motion_{command.command_id}', role=role, **options,
                ).candidate.xyz,
            )
        result.update(original_goal=original_goal, goal_role=options['goal_role'],
                      endpoint_reached=result.get('status') == 'recovered',
                      returned_to_planner=True)
        self.event('MOTION_ENDPOINT_RECOVERY_FINISH', result=result)
        return result

    def _recover(
        self,
        interruption,
        command,
        recorder,
        command_dir,
        *,
        name,
    ):
        from guardian_avoidance_rpent import manager_for

        if not command.supported or command.source_description is None:
            return dict(
                status="failed",
                reason=command.reason or "SOURCE_UNRESOLVED",
            )
        manager = manager_for(self.prim)
        if manager.transactions >= manager.cfg.max_events:
            return dict(status="failed", reason="MAX_RECOVERY_EVENTS")
        manager.last_alarm = max(
            manager.last_alarm,
            int(interruption.get("event_id", 0) or 0),
        )
        action = np.asarray(interruption.get("action") or (), float)
        trigger_gripper = (
            float(action[-1])
            if action.shape == (7,)
            else self._current_gripper_command()
        )
        physical_holding = self._holding_evidence()
        if (
            (
                trigger_gripper > 0
                or str((interruption.get("raw_alert") or {}).get("phase"))
                == "closed"
            )
            and float(self.prim._last_obs_gripper) > 0.003
            and physical_holding.status != "HOLDING"
        ):
            self.event(
                "HOLD_UNCERTAIN_CONTINUE",
                command_id=command.command_id,
                event_id=interruption.get("event_id"),
                trigger_gripper_command=trigger_gripper,
                finger_gap_m=float(self.prim._last_obs_gripper),
                physical_holding=physical_holding.as_dict(),
            )
        recovery_gripper = (
            trigger_gripper if trigger_gripper > 0
            else 1.0 if str((interruption.get('raw_alert') or {}).get('phase')) == 'closed'
            else -1.0
        )
        role = ("receiver" if command.tool_name == "pi0_doubled"
                and command.allow_place and physical_holding.confirmed else "source")
        endpoint_options = (dict(holding=True, goal_role="preplace")
                            if role == "receiver" else {})
        try:
            binding = self._resolve_target(
                command,
                command_dir,
                name=f"{name}_target",
                role=role,
            )
            self._record_current_phase(
                command,
                recorder,
                command_dir,
                name=f"{name}_collision",
                binding=binding,
            )
            estimate = self._endpoint(binding, command_dir, **endpoint_options)
            evidence = self._evidence(interruption, command.command_id)
            diagnosis = manager.diagnoser.diagnose(
                Context(
                    int(interruption["native_step"]),
                    manager.cfg.horizon,
                    "GRASP",
                    collision=CollisionEvidence(**evidence),
                )
            )
        except TargetResolutionError as exc:
            return dict(
                status="failed",
                reason=exc.reason,
                details=exc.details,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return dict(
                status="failed",
                reason=str(exc)[:200] or "ENDPOINT_UNRESOLVED",
            )
        if diagnosis.action != "RECOVER_COLLISION":
            return dict(status="failed", reason=diagnosis.code)
        self._transaction_ceiling = min(
            manager.cfg.horizon - manager.cfg.completion_reserve,
            int(interruption["native_step"]) + manager.cfg.recovery_cap,
        )
        interrupted = Interrupted(diagnosis, evidence)
        self.event(
            "ENDPOINT_RECOVERY_START",
            command_id=command.command_id,
            event_id=evidence["event_id"],
            endpoint=estimate.candidate.xyz,
        )
        with ProgramTape.recovery():
            result = manager.recover(
                interrupted,
                np.asarray(estimate.candidate.xyz, float),
                dict(gripper=recovery_gripper, max_steps=manager.cfg.move_max_steps),
                False,
                route_validator=self._route_validator(command_dir),
                endpoint_refresher=lambda: self._refreshed_endpoint(
                    command,
                    command_dir,
                    binding,
                    name=name,
                    role=role,
                    **endpoint_options,
                ).candidate.xyz,
            )
        self.event(
            "ENDPOINT_RECOVERY_FINISH",
            command_id=command.command_id,
            event_id=evidence["event_id"],
            result=result,
        )
        return result

    def pick(self, native, prompt, kwargs):
        command, recorder, command_dir = self._new_command(
            "pi0_pick",
            prompt,
            kwargs,
        )
        boundary = self._boundary()
        start_chunks = boundary.chunk_invocations
        start_state = self._state()
        self._record_current_phase(
            command,
            recorder,
            command_dir,
            name="pre_vla",
            binding=None,
            target_error="NOT_OBSERVED_BEFORE_COLLISION",
        )
        current_interruption = None
        try:
            return native(self.prim, prompt, **kwargs)
        except VLAChunkInterrupted as exc:
            current_interruption = exc
            self.event(
                "VLA_COLLISION_INTERRUPTED",
                command_id=command.command_id,
                interruption=exc.interruption,
            )

        recovery = []
        while True:
            result = self._recover(
                current_interruption.interruption,
                command,
                recorder,
                command_dir,
                name=f"recovery_{len(recovery) + 1:02d}",
            )
            recovery.append(result)
            self.event(
                "RECOVERY_TRANSACTION_FINISH",
                command_id=command.command_id,
                transaction=len(recovery),
                result=result,
            )
            if result.get("status") != "recovered":
                break
            max_chunks = int(kwargs.get("max_chunks", 24))
            while boundary.chunk_invocations - start_chunks < max_chunks:
                if self.prim.env.episode_terminated or self.prim.env.episode_truncated:
                    evidence = recorder.mark_episode_ended()
                    return self._result(
                        prompt,
                        kwargs,
                        start_state,
                        recorder,
                        start_chunks,
                        success=bool(self.prim.env.episode_terminated),
                        recovery=recovery,
                        phase=evidence.phase,
                    )
                try:
                    remaining = self._remaining_transaction_steps()
                    if remaining <= 0:
                        return self._result(
                            prompt,
                            kwargs,
                            start_state,
                            recorder,
                            start_chunks,
                            success=False,
                            recovery=recovery,
                            phase=recorder.phase,
                        )
                    
                    
                    
                    self.prim.env._pyrua_max_chunk_actions = min(
                        int(remaining),
                        3,
                    )
                    with ProgramTape.recovery():
                        self.prim._vlm_chunk(prompt)
                except VLAChunkInterrupted as next_interrupted:
                    current_interruption = next_interrupted
                    self.event(
                        "VLA_RECONTACT",
                        command_id=command.command_id,
                        interruption=current_interruption.interruption,
                    )
                    break
                finally:
                    try:
                        del self.prim.env._pyrua_max_chunk_actions
                    except AttributeError:
                        pass
                binding = None
                target_error = None
                try:
                    binding = self._resolve_target(
                        command,
                        command_dir,
                        name=(
                            "phase_"
                            f"{boundary.chunk_invocations - start_chunks:02d}"
                        ),
                    )
                except TargetResolutionError as exc:
                    target_error = exc.reason
                evidence = self._record_current_phase(
                    command,
                    recorder,
                    command_dir,
                    name=(
                        "post_chunk_"
                        f"{boundary.chunk_invocations - start_chunks:02d}"
                    ),
                    binding=binding,
                    target_error=target_error,
                )
                if not self._check_budget():
                    return self._result(
                        prompt,
                        kwargs,
                        start_state,
                        recorder,
                        start_chunks,
                        success=False,
                        recovery=recovery,
                        phase=recorder.phase,
                    )
                if evidence.holding_confirmed:
                    return self._result(
                        prompt,
                        kwargs,
                        start_state,
                        recorder,
                        start_chunks,
                        success=True,
                        recovery=recovery,
                        phase=evidence.phase,
                    )
            else:
                return self._result(
                    prompt,
                    kwargs,
                    start_state,
                    recorder,
                    start_chunks,
                    success=False,
                    recovery=recovery,
                    phase=recorder.phase,
                )
        return self._result(
            prompt,
            kwargs,
            start_state,
            recorder,
            start_chunks,
            success=False,
            recovery=recovery,
            phase=recorder.phase,
        )

    def _check_budget(self):
        from guardian_avoidance_rpent import manager_for

        manager = manager_for(self.prim)
        remaining = manager.cfg.horizon - self._state()["native_step"]
        return remaining > manager.cfg.completion_reserve

    def _remaining_transaction_steps(self):
        if self._transaction_ceiling is None:
            return 0
        return int(self._transaction_ceiling) - int(
            self._state()["native_step"]
        )

    def _result(
        self,
        prompt,
        kwargs,
        start_state,
        recorder,
        start_chunks,
        *,
        success,
        recovery,
        phase,
    ):
        boundary = self._boundary()
        state = self._state()
        chunks = boundary.chunk_invocations - start_chunks
        eef = np.asarray(self.prim._last_obs_eef_pos, float)
        physical_holding = next(
            (
                row.physical_holding
                for row in reversed(recorder.observations)
                if row.physical_holding is not None
            ),
            None,
        )
        endpoint_reached = bool(recovery) and all(
            item.get("status") == "recovered" for item in recovery
        )
        reason = None
        if not success:
            reason = (
                (recovery[-1].get("reason") if recovery else None)
                or "GRASP_NOT_CONFIRMED"
            )
        return dict(
            name="pick",
            instruction=prompt,
            success=bool(success),
            chunks_used=int(chunks),
            max_chunks=int(kwargs.get("max_chunks", 24)),
            peak_lift_m=None,
            min_gripper_opening=float(
                min(
                    (
                        row.gripper_gap_m
                        for row in recorder.observations
                    ),
                    default=self.prim._last_obs_gripper,
                )
            ),
            final_gripper_opening=float(self.prim._last_obs_gripper),
            libero_terminated=bool(self.prim.env.episode_terminated),
            diagnostics=dict(
                mode="bridge_endpoint_recovery",
                phase=phase,
                start_native_step=int(start_state["native_step"]),
                final_native_step=int(state["native_step"]),
                final_eef=np.asarray(eef, float).tolist(),
                grasp_success_basis="semantic target co-movement, not lift heuristic",
                skill_completion_status=(
                    "completed"
                    if success
                    else "interrupted_or_unknown"
                ),
                physical_holding=(
                    physical_holding.as_dict()
                    if physical_holding is not None
                    else None
                ),
                target_held=(
                    physical_holding.expected_target_held
                    if physical_holding is not None
                    else None
                ),
            ),
            bridge_recovery=dict(
                status="recovered" if endpoint_reached else "failed",
                reason=reason,
                endpoint_reached=endpoint_reached,
                vla_resumed=bool(recovery and chunks > 1),
                grasp_verified=bool(success),
                grasp_verified_basis="existing semantic co-movement/lift completion contract",
                returned_to_planner=True,
                transactions=recovery,
            ),
        )

    def _recover_doubled(self, interruption, command, recorder, command_dir, *, name):
        if command.supported and command.source_description is not None:
            return self._recover(interruption, command, recorder, command_dir, name=name)
        from guardian_avoidance_rpent import manager_for

        manager = manager_for(self.prim)
        if manager.transactions >= manager.cfg.max_events:
            return dict(status="failed", reason="MAX_RECOVERY_EVENTS")
        try:
            evidence = self._evidence(interruption, command.command_id)
        except (KeyError, TypeError, ValueError) as exc:
            return dict(status="failed", reason=str(exc)[:200])
        diagnosis = manager.diagnoser.diagnose(Context(
            int(interruption["native_step"]), manager.cfg.horizon, "CONTACT",
            collision=CollisionEvidence(**evidence),
        ))
        if diagnosis.action != "RECOVER_COLLISION":
            return dict(status="failed", reason=diagnosis.code)
        manager.last_alarm = max(manager.last_alarm, evidence["event_id"])
        self._transaction_ceiling = min(
            manager.cfg.horizon - manager.cfg.completion_reserve,
            int(interruption["native_step"]) + manager.cfg.recovery_cap,
        )
        action = np.asarray(interruption.get("action") or (), float)
        gripper = float(action[-1]) if action.shape == (7,) else self._current_gripper_command()
        self.event("CONTACT_VLA_RECOVERY_START", command_id=command.command_id,
                   event_id=evidence["event_id"], semantic_context=command.reason or command.scope)
        with ProgramTape.recovery():
            result = manager.recover(
                Interrupted(diagnosis, evidence), evidence["eef"],
                dict(gripper=gripper, max_steps=manager.cfg.move_max_steps), False,
                resume_vla_after_retreat=True,
            )
        self.event("CONTACT_VLA_RECOVERY_FINISH", command_id=command.command_id,
                   event_id=evidence["event_id"], result=result)
        return result

    def doubled(self, native, prompt, kwargs):
        command, recorder, command_dir = self._new_command(
            "pi0_doubled",
            prompt,
            kwargs,
        )
        boundary = self._boundary()
        start_chunks = boundary.chunk_invocations
        start_state = self._state()
        try:
            return native(self.prim, prompt, **kwargs)
        except VLAChunkInterrupted as interrupted:
            current_interruption = interrupted.interruption
            self.event(
                "VLA_COLLISION_INTERRUPTED",
                command_id=command.command_id,
                interruption=current_interruption,
            )

        recovery, resumed_chunks = [], 0
        stop_reason = None
        max_chunks = int(kwargs.get("max_chunks", 20))
        while not (self.prim.env.episode_terminated or self.prim.env.episode_truncated):
            if current_interruption is not None:
                result = self._recover_doubled(
                    current_interruption, command, recorder, command_dir,
                    name=f"recovery_{len(recovery) + 1:02d}",
                )
                recovery.append(result)
                self.event("RECOVERY_TRANSACTION_FINISH", command_id=command.command_id,
                           transaction=len(recovery), result=result)
                if result.get("status") != "recovered":
                    stop_reason = result.get("reason")
                    break
                current_interruption = None
            if self.prim.env.episode_terminated or self.prim.env.episode_truncated:
                break
            if boundary.chunk_invocations - start_chunks >= max_chunks:
                stop_reason = "CHUNK_BUDGET_EXHAUSTED"
                break
            remaining = self._remaining_transaction_steps()
            if remaining <= 0:
                stop_reason = "RECOVERY_PHYSICAL_BUDGET_EXHAUSTED"
                break
            sentinel = object()
            previous_limit = getattr(self.prim.env, "_pyrua_max_chunk_actions", sentinel)
            self.prim.env._pyrua_max_chunk_actions = min(remaining, 3)
            if previous_limit is not sentinel and previous_limit is not None:
                self.prim.env._pyrua_max_chunk_actions = min(
                    self.prim.env._pyrua_max_chunk_actions, int(previous_limit)
                )
            try:
                resumed_chunks += 1
                self.event("VLA_RESUMED", command_id=command.command_id,
                           chunk=boundary.chunk_invocations - start_chunks + 1)
                with ProgramTape.recovery():
                    self.prim._vlm_chunk(prompt)
            except VLAChunkInterrupted as interrupted:
                current_interruption = interrupted.interruption
                self.event("VLA_RECONTACT", command_id=command.command_id,
                           interruption=current_interruption)
            finally:
                if previous_limit is sentinel:
                    del self.prim.env._pyrua_max_chunk_actions
                else:
                    self.prim.env._pyrua_max_chunk_actions = previous_limit

        success = bool(self.prim.env.episode_terminated)
        return dict(
            name="pi0_doubled", instruction=prompt, success=success, task_success=success,
            contact_skill_executed=boundary.chunk_invocations > start_chunks,
            chunks_used=boundary.chunk_invocations - start_chunks, max_chunks=max_chunks,
            libero_terminated=success,
            diagnostics=dict(mode="contact_skill_success_by_libero_terminated",
                             start_native_step=int(start_state["native_step"]),
                             final_native_step=int(self._state()["native_step"])),
            bridge_recovery=dict(
                status=("recovered" if recovery and all(r.get("status") == "recovered" for r in recovery)
                        else "failed" if recovery else "not_needed"),
                reason=stop_reason, vla_resumed=resumed_chunks > 0,
                returned_to_planner=True, transactions=recovery,
            ),
        )


_RUNTIMES = WeakKeyDictionary()
_INSTALLED = False


def runtime_for(prim):
    runtime = _RUNTIMES.get(prim)
    if runtime is None:
        from .bridge_contract import BridgeCollisionRuntime
        runtime = BridgeCollisionRuntime(prim)
        _RUNTIMES[prim] = runtime
    return runtime


def install(primitive_class=None):
    




    global _INSTALLED
    if _INSTALLED:
        return _RUNTIMES
    if primitive_class is None:
        from robots.libero.tools import LiberoPrimitives

        primitive_class = LiberoPrimitives
    if os.environ.get("AVOIDANCE_TASK_ENDPOINT", "1") != "1":
        return _RUNTIMES
    install_boundary(primitive_class)
    native_pick = primitive_class.pi0_pick
    native_doubled = primitive_class.pi0_doubled

    @wraps(native_pick)
    def pi0_pick(self, prompt, **kwargs):
        return runtime_for(self).pick(native_pick, prompt, kwargs)

    @wraps(native_doubled)
    def pi0_doubled(self, prompt, **kwargs):
        return runtime_for(self).doubled(native_doubled, prompt, kwargs)

    primitive_class.pi0_pick = pi0_pick
    primitive_class.pi0_doubled = pi0_doubled
    _INSTALLED = True
    return _RUNTIMES
