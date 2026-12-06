




from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET

import numpy as np

from avoidance.frames import reprojection_error, triangulate


class RouteRejected(ValueError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason, self.details = reason, details


def overhead_xml(xml: str) -> str:
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    if world is None or root.find('.//camera[@name="guardian_topview"]') is not None:
        raise ValueError('expected fresh worldbody without guardian_topview')
    
    table = root.find('.//body[@name="main_table"]')
    if table is None:
        table = root.find('.//body[@name="table"]')
    center = np.zeros(3) if table is None else np.fromstring(table.get('pos', '0 0 0'), sep=' ')
    top = float(center[2])
    if table is not None:
        for geom in table.findall('geom'):
            size = np.fromstring(geom.get('size', ''), sep=' ')
            pos = np.fromstring(geom.get('pos', '0 0 0'), sep=' ')
            if len(size) == 3:
                top = max(top, float(center[2] + pos[2] + size[2]))
    ET.SubElement(world, 'camera', name='guardian_topview',
                  pos=f'{center[0]} {center[1]} {top + 1.3}', quat='1 0 0 0', fovy='60')
    return ET.tostring(root, encoding='unicode')


def projection(frame):
    return np.asarray(frame.intrinsics) @ np.linalg.inv(frame.t_base_cam)[:3]


def project(frame, xyz):
    p = np.linalg.inv(frame.t_base_cam) @ np.r_[xyz, 1.0]
    if p[2] <= 0:
        return None
    v = frame.intrinsics @ p[:3]
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def ray(frame, uv):
    t = np.asarray(frame.t_base_cam)
    direction = t[:3, :3] @ np.linalg.solve(frame.intrinsics, np.r_[uv, 1.0])
    return t[:3, 3].copy(), direction / np.linalg.norm(direction)


def normalized_points(reply, field):
    values = reply.get(field)
    if not isinstance(values, list) or not 1 <= len(values) <= 2:
        raise RouteRejected('INVALID_WAYPOINT_COUNT')
    out = []
    for i, item in enumerate(values):
        if not isinstance(item, dict) or item.get('id') != f'W{i+1}':
            raise RouteRejected('WAYPOINT_ID_MISMATCH')
        try:
            uv = np.array([item['u'], item['v']], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise RouteRejected('INVALID_PIXEL') from exc
        if not np.isfinite(uv).all() or np.any(uv < 0) or np.any(uv > 1):
            raise RouteRejected('PIXEL_OUT_OF_IMAGE')
        out.append((item['id'], uv))
    return out


def paired_waypoints(top, agent, top_reply, agent_reply, bounds, *, strict=True,
                     enforce_z_upper_bound=True):
    a, b = normalized_points(top_reply, 'waypoints_top'), normalized_points(agent_reply, 'waypoints_agent')
    if len(a) != len(b):
        raise RouteRejected('WAYPOINT_COUNT_MISMATCH')
    points, diagnostics = [], []
    for (name, uv_a), (other, uv_b) in zip(a, b):
        if name != other:
            raise RouteRejected('WAYPOINT_ID_MISMATCH')
        violations = []
        def note(reason, **details):
            if strict:
                raise RouteRejected(reason, **details)
            violations.append(dict(reason=reason, **details))
        uv_a = uv_a * np.array([top.rgb.shape[1]-1, top.rgb.shape[0]-1])
        uv_b = uv_b * np.array([agent.rgb.shape[1]-1, agent.rgb.shape[0]-1])
        oa, da = ray(top, uv_a)
        ob, db = ray(agent, uv_b)
        angle = math.degrees(math.acos(float(np.clip(abs(da @ db), 0, 1))))
        if angle < 10:
            note('PARALLEL_RAYS', angle_deg=angle)
        distances = np.linalg.lstsq(np.column_stack([da, -db]), ob-oa, rcond=None)[0]
        gap = float(np.linalg.norm(oa+distances[0]*da-ob-distances[1]*db))
        xyz = triangulate([(projection(top), uv_a), (projection(agent), uv_b)])
        
        if xyz is None or not np.isfinite(xyz).all():
            raise RouteRejected('DEGENERATE_TRIANGULATION')
        errors = [reprojection_error(projection(f), xyz, uv) for f, uv in [(top, uv_a), (agent, uv_b)]]
        if any(project(f, xyz) is None for f in [top, agent]) or np.any(distances <= 0):
            note('BEHIND_CAMERA')
        if gap > .015:
            note('RAY_RESIDUAL', residual_m=gap)
        if max(errors) > 4:
            note('REPROJECTION_ERROR', errors_px=errors)
        uncertainty = 0.
        for perturb in itertools.product((-3., 3.), repeat=4):
            p = triangulate([(projection(top), uv_a+perturb[:2]), (projection(agent), uv_b+perturb[2:])])
            if p is None or not np.isfinite(p).all():
                note('UNSTABLE_TRIANGULATION')
                uncertainty = None
                break
            uncertainty = max(uncertainty, float(np.linalg.norm(p-xyz)))
        if uncertainty is not None and uncertainty > .02:
            note('WAYPOINT_UNCERTAINTY', uncertainty_m=uncertainty)
        try:
            check_bounds(xyz, bounds, enforce_z_upper_bound=enforce_z_upper_bound)
        except RouteRejected as exc:
            note(exc.reason, **exc.details)
        points.append(xyz.tolist())
        diagnostics.append(dict(id=name, top_px=uv_a.tolist(), agent_px=uv_b.tolist(), xyz=xyz.tolist(),
                                ray_angle_deg=angle, ray_residual_m=gap, reprojection_px=errors,
                                uncertainty_m=uncertainty, violations=violations, enforced=strict))
    return points, diagnostics


def check_bounds(xyz, bounds, *, enforce_z_upper_bound=True):
    point=np.asarray(xyz)
    outside_lower=np.any(point<bounds[0])
    outside_xy=np.any(point[:2]>bounds[1][:2])
    outside_z_upper=enforce_z_upper_bound and point[2]>bounds[1][2]
    if outside_lower or outside_xy or outside_z_upper:
        raise RouteRejected('OUTSIDE_WORKSPACE', xyz=point.tolist())


def sample_route(points, spacing=.01):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or len(points) < 2:
        raise RouteRejected('INVALID_ROUTE')
    out = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(end-start)/spacing)))
        out.extend(start+(end-start)*j/n for j in range(1, n+1))
    return np.asarray(out)


def observed_cloud(frames, robot_points=None):
    clouds = []
    for f in frames:
        depth = np.asarray(f.depth, dtype=float)
        v, u = np.indices(depth.shape)
        use = np.isfinite(depth) & (depth > .01)
        self_mask = getattr(f, "robot_self_mask", None)
        if self_mask is not None:
            use &= ~self_mask
        use[1::2] = False
        use[:, 1::2] = False
        z = depth[use]
        pixels = np.stack([u[use], v[use], np.ones(len(z))])
        local = (np.linalg.solve(f.intrinsics, pixels)*z).T
        world = local @ f.t_base_cam[:3, :3].T + f.t_base_cam[:3, 3]
        clouds.append(world)
    return np.concatenate(clouds) if clouds else np.empty((0, 3))


def verify_retreat_escape(points, frames, bounds, radius=.025, *, enforce_z_upper_bound=True):
    




    from scipy.spatial import cKDTree
    samples=sample_route(points)
    for p in samples:
        check_bounds(p,bounds,enforce_z_upper_bound=enforce_z_upper_bound)
    cloud=observed_cloud(frames)
    if len(cloud)<20:
        raise RouteRejected('UNKNOWN_CLEARANCE')
    distance,_=cKDTree(cloud).query(samples)
    best=float(distance[0])
    for value in distance[1:]:
        if value<best-.005:
            raise RouteRejected('RETREAT_APPROACHES_OBSTACLE')
        best=max(best,float(value))
    verify_route(samples[-2:],frames,radius,bounds,
                 enforce_z_upper_bound=enforce_z_upper_bound)
    return dict(samples=len(samples),initial_clearance_m=float(distance[0]),
                final_clearance_m=float(distance[-1]))


def compact_held_component(cloud, center, signature):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    near = np.flatnonzero(np.linalg.norm(cloud-center, axis=1)<.12)
    if len(near)<15:
        return None
    local=cloud[near]
    pairs=cKDTree(local).query_pairs(.012,output_type='ndarray')
    graph=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(local),len(local)))
    _,labels=connected_components(graph,directed=False)
    foot=float(signature.get('foot',.07)); height=float(signature.get('h',.08))
    candidates=[]
    for label in np.unique(labels):
        indices=near[labels==label]; pts=cloud[indices]; span=np.ptp(pts,axis=0)
        if (len(pts)>=15 and max(span[:2])<=foot+.015 and span[2]<=height+.015
                and np.linalg.norm(np.mean(pts,axis=0)-center)<.09):
            candidates.append(indices)
    return candidates[0] if len(candidates)==1 else None


def tracked_held_offset(before_frames, before_eef, after_frames, after_eef, signature):
    before=observed_cloud(before_frames); after=observed_cloud(after_frames)
    old=compact_held_component(before,np.asarray(before_eef),signature)
    if old is None:
        raise RouteRejected('HOLD_MASK_UNCONFIRMED')
    offset=np.mean(before[old],axis=0)-before_eef
    new=compact_held_component(after,np.asarray(after_eef)+offset,signature)
    if new is None or np.linalg.norm(np.mean(after[new],axis=0)-after_eef-offset)>.015:
        raise RouteRejected('HOLD_MASK_UNCONFIRMED')
    if np.linalg.norm(np.asarray(after_eef)-before_eef)<.015:
        raise RouteRejected('INSUFFICIENT_HOLD_MOTION_EVIDENCE')
    return offset


def verify_route(points, frames, radius, bounds, robot_points=None, held_signature=None, held_offset=None,
                 *, enforce_z_upper_bound=True):
    from scipy.spatial import cKDTree
    samples = sample_route(points)
    for p in samples:
        check_bounds(p, bounds, enforce_z_upper_bound=enforce_z_upper_bound)
    cloud = observed_cloud(frames, robot_points)
    if len(cloud) < 20:
        raise RouteRejected('UNKNOWN_CLEARANCE')
    
    
    if held_signature and held_offset is not None:
        center=samples[0]+np.asarray(held_offset)
        indices=compact_held_component(cloud,center,held_signature)
        if indices is None or np.linalg.norm(np.mean(cloud[indices],axis=0)-center)>.015:
            raise RouteRejected('HOLD_MASK_UNCONFIRMED')
        keep=np.ones(len(cloud),dtype=bool); keep[indices]=False
        cloud=cloud[keep]
    if len(cloud)<20:
        raise RouteRejected('UNKNOWN_CLEARANCE')
    distances, _ = cKDTree(cloud).query(samples)
    for i, (p, distance) in enumerate(zip(samples, distances)):
        witnessed = False
        for f in frames:
            uv = project(f, p)
            if uv is None:
                continue
            u, v = map(lambda x: int(round(x)), uv)
            if not (0 <= u < f.rgb.shape[1] and 0 <= v < f.rgb.shape[0]):
                continue
            if getattr(f,"robot_self_mask",None) is not None and f.robot_self_mask[v,u]:
                continue
            dep = f.depth[max(0,v-2):v+3, max(0,u-2):u+3]
            valid = dep[np.isfinite(dep) & (dep > .01)]
            pc = np.linalg.inv(f.t_base_cam) @ np.r_[p, 1.]
            if len(valid) and pc[2] <= float(np.median(valid)) + .01:
                witnessed = True
        if not witnessed:
            raise RouteRejected('UNKNOWN_CLEARANCE', sample=i, xyz=p.tolist())
        if distance < radius:
            raise RouteRejected('OBSERVED_COLLISION', sample=i, xyz=p.tolist(), clearance_m=float(distance))
    return dict(samples=len(samples), min_observed_clearance_m=float(np.min(distances)), proxy_radius_m=radius)
