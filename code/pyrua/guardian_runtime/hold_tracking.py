
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from guardian_runtime.local_target import semantic_instances
from recovery_agent.evidence_verifier import color_distance, color_signature, geometry, register_shape, sample_points


def _observe_attachment(frame, pose, reference, fit, folder, camera):
    self_mask = getattr(frame, 'robot_self_mask', None)
    if self_mask is None or np.shape(self_mask) != np.shape(frame.depth):
        return None
    sensor = SimpleNamespace(rgb=frame.rgb, depth=np.where(self_mask, np.nan, frame.depth),
                             intrinsics=frame.intrinsics, t_base_cam=frame.t_base_cam)
    masks = semantic_instances(sensor, reference['query'], pose['step'], folder, camera=camera)
    tool = np.asarray(pose['xyz'])
    recorded = reference['recorded']
    original = geometry(recorded['points'])
    signature = color_signature(recorded['colors'])
    matches = []
    for mask in masks:
        points = mask['clean_points']
        center = np.asarray(mask['clean_center'])
        if mask['score'] < .35 or color_distance(signature, color_signature(mask['clean_colors'])) > .35:
            continue
        
        if np.linalg.norm(center-original['center']) < .025:
            return None
        if (len(points) < 60 or mask['clean_z_min'] < fit['support']+.025
                or center[2] < original['center'][2]+.030
                or np.min(np.linalg.norm(points-tool, axis=1)) > .075):
            continue
        registered = register_shape(recorded['points'], points)
        if (registered is None or not registered['reliable'] or registered['residual_m'] > .010
                or min(registered['reference_coverage'], registered['current_coverage']) < .70):
            continue
        matches.append((registered, points, mask['clean_colors']))
    return matches[0] if len(matches)==1 else None


def verify_lift_track(reference, fit, views, current, frame, folder, *, camera='cam_high'):
    
    if not views or not reference['query']:
        return None
    tool = np.asarray(current['xyz'])
    rotation = np.asarray(current['rotation'])
    gap = current['gripper']['width_m']
    if not .003 < gap < .070:
        return None
    eligible = [(pose, sample) for pose, sample in views
                if current['step']-pose['step'] >= 4 and .035 <= np.linalg.norm(tool-pose['xyz']) <= .24
                and .003 < pose['gripper']['width_m'] < .070 and abs(gap-pose['gripper']['width_m']) <= .008]
    if not eligible:
        return None
    try:
        current_match = _observe_attachment(frame, current, reference, fit, folder/'current', camera)
        if current_match is None:
            return None
        final, points, colors = current_match
        end_cloud = sample_points((points-tool) @ rotation)
        end_offset = (final['center']-tool) @ rotation
        for pose, sample in reversed(eligible[-2:]):
            match = _observe_attachment(sample, pose, reference, fit,
                                        folder/f"witness_{pose['step']:05d}", camera)
            if match is None:
                continue
            prior, prior_points, _ = match
            if np.linalg.norm(final['center']-prior['center']) < .022:
                continue
            prior_rotation = np.asarray(pose['rotation'])
            offset = (prior['center']-pose['xyz']) @ prior_rotation
            residual = float(np.linalg.norm(end_offset-offset))
            if residual > .025:
                continue
            earlier = sample_points((prior_points-pose['xyz']) @ prior_rotation)
            distances = (cKDTree(earlier).query(end_cloud)[0], cKDTree(end_cloud).query(earlier)[0])
            errors = [float(np.quantile(d, .65)) for d in distances]
            if min(errors) > .008 or max(errors) > .020:
                continue
            transform = final['rotation']
            origin = final['reference_center']
            measured = (np.asarray(fit['center'])-origin) @ transform+final['center']
            corners = (np.asarray(fit['corners'])-origin) @ transform+final['center']
            updated = dict(fit, center=measured.tolist(), corners=corners.tolist(),
                           color=np.mean(colors, axis=0).tolist())
            return dict(verified=True, reason='POST_CLOSE_MOTION_HOLD_VERIFIED', camera=camera,
                        witness_step=pose['step'], native_step=current['step'],
                        center=measured.tolist(), tool=current['xyz'], rotation=current['rotation'],
                        following_error_m=residual, cloud_alignment_m=errors,
                        object_lift_m=float(measured[2]-fit['center'][2]),
                        fit=updated, fit_rotation=current['rotation'])
    except (OSError, RuntimeError, ValueError):
        
        return None
    return None

