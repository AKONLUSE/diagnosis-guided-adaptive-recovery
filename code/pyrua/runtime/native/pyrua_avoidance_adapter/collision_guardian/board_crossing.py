
from __future__ import annotations

import numpy as np


LEGACY_POLICY = 'whole-envelope-plane-v1'
FINITE_POLICY = 'finite-board-passage-v2'


def passage_evidence(points, tool_pose, candidate, size, clearance, policy):
    





    points = np.asarray(points, float)
    center = np.asarray(candidate['center'], float)
    normal = np.asarray(candidate['direction'], float)
    rotation = np.asarray(candidate['rotation'], float)
    half = np.asarray(candidate.get('size_m', size), float) / 2
    required = float(half[1] + clearance)
    result = dict(
        passage_policy=policy, passage_kind=None, passage_clear=False,
        minimum_forward_m=None, required_forward_m=required,
        tool_reference_forward_m=None, finite_edge_clearances_m=None,
    )
    if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
            or not np.isfinite(points).all()):
        return result
    normal = normal / np.linalg.norm(normal)
    result['minimum_forward_m'] = float(np.min((points - center) @ normal))
    if result['minimum_forward_m'] >= required:
        result.update(passage_clear=True, passage_kind='full_envelope_far_side')
        return result
    if policy != FINITE_POLICY:
        return result
    pose = np.asarray(tool_pose, float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return result
    result['tool_reference_forward_m'] = float((pose[:3, 3] - center) @ normal)
    local = (points - center) @ rotation
    
    
    margins = dict(
        above_top=float(local[:, 2].min() - half[2]),
        below_bottom=float(-half[2] - local[:, 2].max()),
        around_positive_edge=float(local[:, 0].min() - half[0]),
        around_negative_edge=float(-half[0] - local[:, 0].max()),
    )
    result['finite_edge_clearances_m'] = margins
    if result['tool_reference_forward_m'] < required:
        return result
    for kind, distance in margins.items():
        if distance >= clearance:
            result.update(passage_clear=True, passage_kind=kind)
            break
    return result
