
from __future__ import annotations

import zlib

import numpy as np

from avoidance.vendor.collision_scene_3d import (
    DEFAULT_CONFIG,
    OrientedBox,
    SceneGeometry,
)
from .obb_endpoint import BoxGeometry, ToolEnvelope


def _track_id(value: str) -> int:
    return int(zlib.crc32(str(value).encode("utf-8")) & 0x7FFFFFFF) or 1


def oriented_boxes_from_geometry(packet):
    boxes = []
    for index, item in enumerate(packet.get("obstacles") or ()):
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
            raise ValueError("INVALID_GT_GEOMETRY_OBB")
        identity = str(item.get("entity") or item.get("body") or f"O{index + 1}")
        boxes.append(
            OrientedBox(
                center,
                half,
                rotation,
                id=str(item.get("id") or f"O{index + 1}"),
                track_id=_track_id(identity + ":" + str(item.get("geom", ""))),
                members=(identity,),
            )
        )
    return boxes


def _points_eef(packet, *, holding):
    tool = np.asarray(packet.get("tool_points_eef") or [], float)
    payload = np.asarray(packet.get("payload_points_eef") or [], float)
    chunks = []
    if len(tool):
        chunks.append(tool)
    if holding and len(payload):
        chunks.append(payload)
    if not chunks:
        return np.empty((0, 3))
    return np.concatenate(chunks, axis=0)


def signature_from_geometry(packet, *, holding):
    
    points = _points_eef(packet, holding=holding)
    if not len(points) or (holding and not packet.get("payload_points_eef")):
        return dict(
            holding=bool(holding),
            foot=0.10 if not holding else 0.20,
            h=0.12 if not holding else 0.30,
            source="gt geometry unavailable; explicit conservative fallback",
            payload_local_points=[],
        )
    radius = float(np.linalg.norm(points, axis=1).max())
    down = float(max(0.005, -points[:, 2].min()))
    up = float(max(0.005, points[:, 2].max()))
    xy = points[:, :2]
    foot = float(max(0.01, 2.0 * np.max(np.abs(xy))))
    height = float(max(0.01, up + down))
    signature = dict(
        holding=bool(holding),
        foot=foot,
        h=height,
        source="gt_current_collision_geometry",
        payload_local_points=np.asarray(
            packet.get("payload_points_eef") or [], float
        ).tolist(),
        envelope=dict(
            radius=radius,
            xy_padding=radius,
            down=down,
            up=up,
        ),
    )
    pose = np.asarray(packet.get("tool_pose_world"), float)
    if (pose.shape == (4, 4) and np.isfinite(pose).all()
            and np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)):
        
        
        offsets = points @ pose[:3, :3].T
        signature['current_pose_world_envelope'] = dict(
            offset_min_xyz=offsets.min(0).tolist(),
            offset_max_xyz=offsets.max(0).tolist(),
            down=float(max(0., -offsets[:, 2].min())),
            up=float(max(0., offsets[:, 2].max())),
            xy_radius=float(np.linalg.norm(offsets[:, :2], axis=1).max()),
        )
    return signature


def scene_geometry_from_packet(packet, state):
    
    pose = np.asarray(packet["tool_pose_world"], float)
    hold = packet.get("hold") or {}
    payload_world = np.asarray(packet.get("payload_points_world") or [], float)
    if hold.get("confirmed") and len(payload_world):
        state.payload.bind(payload_world, pose)
    else:
        state.payload.clear()
    boxes = oriented_boxes_from_geometry(packet)
    return SceneGeometry(
        cloud=np.empty((0, 3)),
        views=np.empty(0, np.int16),
        pixels=np.empty((0, 2), int),
        boxes=boxes,
        payload=state.payload.box(pose),
        plane=np.asarray([0.0, 0.0, 1.0, -float(packet["table_z_m"])]),
        raw_count=len(boxes),
        removed_payload_points=int(
            len(packet.get("payload_points_world") or [])
            if hold.get("confirmed")
            else 0
        ),
        raw_boxes=list(boxes),
        consolidation=dict(source="gt_current_collision_geometry"),
    )


def tool_envelope_from_geometry(packet, *, holding):
    
    points = _points_eef(packet, holding=holding)
    if not len(points):
        return ToolEnvelope.from_planning_signature(
            signature_from_geometry(packet, holding=holding)
        )
    radius = float(np.linalg.norm(points, axis=1).max())
    return ToolEnvelope(
        vertices_eef=tuple(tuple(float(value) for value in row) for row in points),
        route_radius_m=radius,
        source="gt_current_collision_geometry",
    )


def target_geometry_from_box(box):
    return BoxGeometry(
        tuple(float(value) for value in box.center),
        tuple(float(value) for value in box.half),
        tuple(tuple(float(value) for value in row) for row in box.rotation),
        raw_id=str(box.id),
        track_id=int(box.track_id or 0),
    )


def geometry_packet_manifest(packet):
    return dict(
        schema=packet.get("schema"),
        source=packet.get("source"),
        native_step=packet.get("native_step"),
        sim_time_s=packet.get("sim_time_s"),
        frame=packet.get("frame"),
        units=packet.get("units"),
        obstacle_count=len(packet.get("obstacles") or ()),
        tool_point_count=len(packet.get("tool_points_eef") or ()),
        payload_point_count=len(packet.get("payload_points_world") or ()),
        hold_confirmed=bool((packet.get("hold") or {}).get("confirmed")),
    )
