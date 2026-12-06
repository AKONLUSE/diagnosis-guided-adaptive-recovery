
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np

from avoidance.frames import Frame
from .conservative_envelope import FixedToolPlanningScene as InstancePlanningScene
from avoidance.vendor.collision_scene_3d import SceneState
from .common import write_json
from .obb_endpoint import (
    BoxGeometry,
    box_geometry,
    mask_box_scores,
    planning_signature,
)


@dataclass(frozen=True)
class TargetBinding:
    description: str
    role: str
    raw_id: str
    binding_id: str
    track_id: int | None
    geometry: BoxGeometry
    camera: str
    sam3_score: float | None
    coverage: float
    purity: float
    match_score: float
    capture_step: int
    capture_sha256: str | None = None

    def as_dict(self):
        return asdict(self)


@dataclass
class SceneCapture:
    frames: list
    scene: InstancePlanningScene
    bounds: tuple[np.ndarray, np.ndarray]
    table_z: float
    tool_pose: np.ndarray
    native_step: int
    artifact_dir: Path
    semantic_boxes: list | None = None
    semantic_views: np.ndarray | None = None
    semantic_pixels: np.ndarray | None = None

    @property
    def raw_boxes(self):
        return self.scene.geometry.raw_boxes if self.semantic_boxes is None else self.semantic_boxes

    @property
    def obstacle_boxes(self):
        return self.scene.geometry.boxes


class TargetResolutionError(RuntimeError):
    def __init__(self, reason: str, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


def frames_from_capture(raw: dict) -> list[Frame]:
    frames = []
    for item in raw.get("frames") or ():
        value = dict(item)
        frames.append(
            Frame(
                camera=str(value["camera"]),
                rgb=np.asarray(value["rgb"]),
                depth=np.asarray(value["depth"]),
                intrinsics=np.asarray(value["intrinsics"], float),
                t_base_cam=np.asarray(value["t_base_cam"], float),
                robot_self_mask=np.asarray(value["robot_self_mask"], bool),
            )
        )
    if not frames:
        raise TargetResolutionError("CAPTURE_EMPTY")
    return frames


def _camera_priority(frames: list[Frame]) -> list[int]:
    names = ("agentview", "frontview", "guardian_side_left", "guardian_side_right")
    order = []
    for name in names:
        order.extend(
            index for index, frame in enumerate(frames) if frame.camera == name
        )
    order.extend(index for index in range(len(frames)) if index not in order)
    return order


class TargetResolver:
    

    def __init__(
        self,
        out,
        *,
        sam3_client=None,
        state: SceneState | None = None,
        min_score: float = 0.2,
        min_coverage: float = 0.6,
        min_purity: float = 0.6,
        min_binding_margin: float = 0.1,
    ):
        self.out = Path(out)
        self.sam3_client = sam3_client
        self.state = state or SceneState()
        self.min_score = float(min_score)
        self.min_coverage = float(min_coverage)
        self.min_purity = float(min_purity)
        self.min_binding_margin = float(min_binding_margin)
        if (
            not 0.0 <= self.min_score <= 1.0
            or not 0.0 <= self.min_coverage <= 1.0
            or not 0.0 <= self.min_purity <= 1.0
            or self.min_binding_margin < 0
        ):
            raise ValueError("invalid target binding thresholds")
        self.last_capture: SceneCapture | None = None
        self.bindings: dict[str, TargetBinding] = {}

    @staticmethod
    def stable_track_id(capture: SceneCapture, raw_id: str):
        for box in capture.scene.geometry.boxes:
            if raw_id in tuple(getattr(box, "members", ())):
                return int(getattr(box, "track_id", 0)) or None
        return None

    def capture(self, prim, name: str) -> SceneCapture:
        client = prim.env._client
        before = client.call("env.avoidance_state", timeout_s=30)
        raw = client.call("env.avoidance_capture", timeout_s=120)
        after = client.call("env.avoidance_state", timeout_s=30)
        if before.get("session") != after.get("session"):
            raise TargetResolutionError("CAPTURE_SESSION_CHANGED")
        if int(before.get("native_step", -1)) != int(after.get("native_step", -2)):
            raise TargetResolutionError("CAPTURE_CHANGED_PHYSICS_STATE")
        frames = frames_from_capture(raw)
        bounds = tuple(np.asarray(raw["workspace"], float))
        tool_pose = np.asarray(raw["tool_pose"], float)
        start = tool_pose[:3, 3]
        
        
        goal = start + np.asarray([0.1, 0.0, 0.0])
        from .rgbd_payload import apply_capture, measured_signature, semantic_payload
        from .legacy_hold import observer_for
        holding = observer_for(prim).evidence(after).confirmed
        apply_capture(self.state,raw,after.get('session'),holding=holding)
        signature = measured_signature(self.state,holding=holding)
        scene = InstancePlanningScene(
            frames,
            bounds,
            signature,
            start,
            goal,
            table_z=float(raw["table_z"]),
            tool_pose=tool_pose,
            state=self.state,
        )
        artifact_dir = (
            self.out
            / f"{int(after['native_step']):05d}_{name}"
        )
        artifact_dir.mkdir(parents=True, exist_ok=False)
        for index, frame in enumerate(frames):
            prefix = artifact_dir / f"{index:02d}_{frame.camera}"
            imageio.imwrite(
                prefix.with_suffix(".png"),
                np.asarray(frame.rgb, dtype=np.uint8),
            )
            np.save(prefix.with_suffix(".depth.npy"), frame.depth)
            np.save(
                prefix.with_suffix(".robot_mask.npy"),
                np.asarray(frame.robot_self_mask, bool),
            )
            write_json(
                prefix.with_suffix(".camera.json"),
                dict(
                    camera=frame.camera,
                    intrinsics=np.asarray(frame.intrinsics, float),
                    t_base_cam=np.asarray(frame.t_base_cam, float),
                    width=int(frame.depth.shape[1]),
                    height=int(frame.depth.shape[0]),
                ),
            )
        write_json(
            artifact_dir / "raw_instances.json",
            [box.to_dict() for box in scene.geometry.raw_boxes],
        )
        write_json(
            artifact_dir / "scene_metadata.json",
            scene.metadata("over"),
        )
        result = SceneCapture(
            frames,
            scene,
            bounds,
            float(raw["table_z"]),
            tool_pose,
            int(after["native_step"]),
            artifact_dir,
        )
        result.semantic_boxes,result.semantic_views,result.semantic_pixels=semantic_payload(scene,frames,bounds,tool_pose)
        write_json(artifact_dir/'semantic_instances.json',[box.to_dict() for box in result.raw_boxes])
        write_json(artifact_dir/'payload_binding.json',getattr(self.state,'_rgbd_payload_binding',{}))
        self.last_capture = result
        return result

    def resolve(
        self,
        prim,
        description: str,
        *,
        role: str,
        name: str,
    ) -> TargetBinding:
        if role not in ("source", "receiver"):
            raise ValueError("binding role must be source or receiver")
        prompt = " ".join(str(description or "").strip().split())
        if not prompt:
            raise TargetResolutionError("SOURCE_UNRESOLVED")
        capture = self.capture(prim, name)
        if self.sam3_client is None:
            raise TargetResolutionError("TARGET_NOT_FOUND", reason="SAM3_UNAVAILABLE")
        attempts = []
        candidates_by_raw = {}
        for camera_index in _camera_priority(capture.frames):
            frame = capture.frames[camera_index]
            image_path = (
                capture.artifact_dir / f"{camera_index:02d}_{frame.camera}.png"
            )
            try:
                segmented = self.sam3_client.segment(
                    image_path,
                    text_prompt=prompt,
                    min_score=self.min_score,
                )
            except Exception as exc:
                attempts.append(
                    dict(
                        camera=frame.camera,
                        status="service_error",
                        error_type=type(exc).__name__,
                    )
                )
                continue
            if not segmented.found or segmented.mask is None:
                attempts.append(
                    dict(
                        camera=frame.camera,
                        status="not_found",
                        score=segmented.score,
                        reason=segmented.reason,
                    )
                )
                continue
            mask = np.asarray(segmented.mask, bool)
            mask_path = capture.artifact_dir / f"{camera_index:02d}_{frame.camera}_mask.png"
            imageio.imwrite(mask_path, (mask.astype(np.uint8) * 255))
            scores = mask_box_scores(
                views=(capture.scene.geometry.views if capture.semantic_views is None else capture.semantic_views),
                pixels=(capture.scene.geometry.pixels if capture.semantic_pixels is None else capture.semantic_pixels),
                raw_boxes=capture.raw_boxes,
                mask=mask,
                camera_index=camera_index,
            )
            rows = []
            for raw_id, score in scores.items():
                row = dict(
                    score,
                    camera=frame.camera,
                    sam3_score=segmented.score,
                )
                row["eligible"] = bool(
                    row["coverage"] >= self.min_coverage
                    and row["purity"] >= self.min_purity
                )
                rows.append(row)
                old = candidates_by_raw.get(raw_id)
                rank = (
                    float(row["score"]),
                    float(row["sam3_score"] or 0.0),
                )
                if old is None or rank > old["_rank"]:
                    candidates_by_raw[raw_id] = dict(row, _rank=rank)
            attempts.append(
                dict(
                    camera=frame.camera,
                    status="found",
                    score=segmented.score,
                    mask_path=str(mask_path),
                    candidates=sorted(rows, key=lambda item: -item["score"]),
                )
            )
        write_json(capture.artifact_dir / "segmentation_attempts.json", attempts)
        eligible = [
            row
            for row in candidates_by_raw.values()
            if row.get("eligible")
        ]
        eligible.sort(
            key=lambda item: (
                float(item["score"]),
                float(item["sam3_score"] or 0.0),
            ),
            reverse=True,
        )
        if not eligible:
            raise TargetResolutionError(
                "TARGET_NOT_FOUND",
                description=prompt,
                candidates=list(candidates_by_raw.values()),
            )
        winner = eligible[0]
        if (
            len(eligible) > 1
            and float(winner["score"]) - float(eligible[1]["score"])
            < self.min_binding_margin
        ):
            raise TargetResolutionError(
                "TARGET_AMBIGUOUS",
                description=prompt,
                candidates=eligible[:5],
            )
        raw = next(
            (
                box
                for box in capture.raw_boxes
                if str(getattr(box, "id", "")) == winner["raw_id"]
            ),
            None,
        )
        if raw is None:
            raise TargetResolutionError("TARGET_BINDING_LOST", raw_id=winner["raw_id"])
        track_id = self.stable_track_id(capture, str(winner["raw_id"]))
        binding_id = (
            f"track:{track_id}" if track_id is not None else f"raw:{winner['raw_id']}"
        )
        source_path = next(
            capture.artifact_dir.glob(f"*_{winner['camera']}.png"),
            capture.artifact_dir / f"{winner['camera']}.png",
        )
        import hashlib

        digest = (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_path.is_file()
            else None
        )
        geometry = replace(
            box_geometry(raw),
            track_id=track_id,
        )
        binding = TargetBinding(
            description=prompt,
            role=role,
            raw_id=str(winner["raw_id"]),
            binding_id=binding_id,
            track_id=track_id,
            geometry=geometry,
            camera=str(winner["camera"]),
            sam3_score=(
                None
                if winner.get("sam3_score") is None
                else float(winner["sam3_score"])
            ),
            coverage=float(winner["coverage"]),
            purity=float(winner["purity"]),
            match_score=float(winner["score"]),
            capture_step=capture.native_step,
            capture_sha256=digest,
        )
        self.bindings[binding.binding_id] = binding
        write_json(
            capture.artifact_dir / "target_binding.json",
            binding.as_dict(),
        )
        with (capture.artifact_dir / "binding_event.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        event="TARGET_BOUND",
                        monotonic_s=time.monotonic(),
                        binding=binding.as_dict(),
                    ),
                    default=str,
                )
                + "\n"
            )
        return binding
