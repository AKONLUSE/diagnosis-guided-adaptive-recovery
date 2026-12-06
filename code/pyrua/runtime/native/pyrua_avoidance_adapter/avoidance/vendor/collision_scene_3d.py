




from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from itertools import product
import math

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class GeometryConfig:
    version: str = 'instances-v2'
    image_size: int = 512
    voxel_m: float = .002
    neighbor_m: float = .006
    normal_radius_m: float = .012
    normal_neighbors: int = 32
    plane_threshold_m: float = .003
    normal_angle_deg: float = 30.
    match_m: float = .003
    min_thickness_m: float = .002
    split_fraction: float = .10
    split_volume_reduction: float = .40
    split_depth: int = 2
    consolidate: bool = True
    fragment_max_extent_m: float = .020
    fragment_max_voxels: int = 20
    fragment_sliver_width_m: float = .004
    fragment_sliver_max_length_m: float = .12
    fragment_sliver_max_voxels: int = 40
    fragment_attach_m: float = .008
    fragment_growth_m: float = .004
    isolated_noise_max_points: int = 3
    safety_margin_m: float = .020
    movement_tolerance_m: float = .012
    surface_gap_m: float = .030
    rig_radius_m: float = .85
    rig_side_height_m: float = .35
    rig_rear_height_m: float = .12
    rig_target_height_m: float = .18
    rig_fovy_deg: float = 70.

    def __post_init__(self):
        positive = ('voxel_m', 'neighbor_m', 'normal_radius_m', 'plane_threshold_m',
                    'match_m', 'min_thickness_m', 'rig_radius_m','fragment_max_extent_m',
                    'fragment_sliver_width_m','fragment_attach_m','fragment_growth_m')
        if any(not np.isfinite(getattr(self, k)) or getattr(self, k) <= 0 for k in positive):
            raise ValueError('invalid geometry scale')
        if (self.image_size < 16 or self.normal_neighbors < 3 or not 0 < self.split_fraction < .5
                or self.split_depth < 0 or self.fragment_max_voxels < 1
                or self.fragment_sliver_max_voxels < 1 or self.isolated_noise_max_points < 0):
            raise ValueError('invalid geometry configuration')

    def to_dict(self):
        return asdict(self)


_CONFIG_PATH = Path(__file__).resolve().parent/'configs/collision_geometry_v2.json'
DEFAULT_CONFIG = GeometryConfig(**json.loads(_CONFIG_PATH.read_text())) if _CONFIG_PATH.is_file() else GeometryConfig()
SIGNS = np.array(list(product((-1., 1.), repeat=3)))


@dataclass
class OrientedBox:
    center: np.ndarray
    half: np.ndarray
    rotation: np.ndarray
    id: str = ''
    track_id: int = 0
    point_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int), repr=False)
    members: tuple = field(default_factory=tuple, repr=False)

    def corners(self):
        return (SIGNS * self.half) @ self.rotation.T + self.center

    def to_dict(self):
        corners = self.corners()
        return dict(id=self.id, track_id=self.track_id, center_xyz=self.center.tolist(),
                    half_extents_xyz=self.half.tolist(), rotation_world_from_box=self.rotation.tolist(),
                    min_xyz=corners.min(0).tolist(), max_xyz=corners.max(0).tolist())

    def distances(self, points):
        local = (np.asarray(points, float) - self.center) @ self.rotation
        return np.linalg.norm(np.maximum(np.abs(local) - self.half, 0), axis=-1)


def _canonical(rotation):
    r = np.asarray(rotation, float).copy()
    for i in (0, 1):
        k = np.argmax(np.abs(r[:, i]))
        if r[k, i] < 0:
            r[:, i] *= -1
    r[:, 2] = np.cross(r[:, 0], r[:, 1])
    return r


def _frame(normal, tangent):
    z = np.asarray(normal, float)
    z = z / max(np.linalg.norm(z), 1e-15)
    x = np.asarray(tangent, float) - z * np.dot(tangent, z)
    if np.linalg.norm(x) < 1e-8:
        return None
    x /= np.linalg.norm(x)
    return _canonical(np.column_stack((x, np.cross(z, x), z)))


def fit_obb(points, config=DEFAULT_CONFIG, *, refine=True, previous=None):
    




    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if not len(p):
        raise ValueError('cannot fit an empty point set')
    origin = p.mean(0)
    centered = p - origin
    _, _, vt = np.linalg.svd(centered if len(p) >= 3 else np.vstack((centered, np.zeros((3, 3)))),
                             full_matrices=False)
    pca = _canonical(vt.T)
    candidates = [pca, np.eye(3)]
    if previous is not None:
        candidates.insert(0, np.asarray(previous, float))
    search = centered
    if len(p) >= 4:
        try:
            
            if len(p) > 12000:
                _, unique = np.unique(np.floor(centered / config.voxel_m).astype(np.int64), axis=0,
                                      return_index=True)
                search = centered[unique]
            hull = ConvexHull(search)
            triangles = search[hull.simplices]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            areas = np.linalg.norm(normals, axis=1)
            seen = set()
            for i in np.argsort(-areas, kind='stable'):
                if areas[i] < 1e-12:
                    continue
                normal = normals[i] / areas[i]
                
                normal *= 1 if normal[np.argmax(abs(normal))] >= 0 else -1
                key = tuple(np.round(normal, 2))
                if key in seen:
                    continue
                seen.add(key)
                for j in range(3):
                    frame = _frame(normal, triangles[i, (j + 1) % 3] - triangles[i, j])
                    if frame is not None:
                        candidates.append(frame)
                if len(seen) >= 24:
                    break
            search = search[hull.vertices]
        except QhullError:
            
            uv = centered @ pca[:, :2]
            try:
                polygon = ConvexHull(uv)
                edge = uv[polygon.vertices] - np.roll(uv[polygon.vertices], 1, axis=0)
                for e in edge:
                    frame = _frame(pca[:, 2], pca[:, :2] @ e)
                    if frame is not None:
                        candidates.append(frame)
                search = centered[polygon.vertices]
            except QhullError:
                pass
    def measure(r):
        q = search @ r
        return float(np.prod(np.maximum(np.ptp(q, axis=0), config.min_thickness_m)))
    best = candidates[0]
    best_volume = measure(best)
    for r in candidates[1:]:
        volume = measure(r)
        if volume < best_volume * (1 - 1e-8):
            best, best_volume = r, volume
    if refine and len(p) > 2:
        for angle in (1., .25, .05):
            for _ in range(2):
                old = best_volume
                for axis in np.eye(3):
                    for sign in (-1, 1):
                        r = best @ Rotation.from_rotvec(axis * math.radians(angle) * sign).as_matrix()
                        volume = measure(r)
                        if volume < best_volume * (1 - 1e-8):
                            best, best_volume = r, volume
                if best_volume == old:
                    break
    best = _canonical(best)
    local = centered @ best
    lo, hi = local.min(0), local.max(0)
    return OrientedBox(origin + ((lo + hi) / 2) @ best.T,
                       np.maximum((hi - lo) / 2, config.min_thickness_m / 2), best)


def frame_cloud(frame):
    
    depth = np.asarray(frame.depth, float)
    mask = np.asarray(getattr(frame, 'robot_self_mask', np.zeros(depth.shape, bool)), bool)
    valid = np.isfinite(depth) & (depth > .01) & ~binary_dilation(mask, iterations=2)
    v, u = np.nonzero(valid)
    pixels = np.stack((u, v, np.ones(len(u))))
    local = (np.linalg.solve(frame.intrinsics, pixels) * depth[v, u]).T
    t = np.asarray(frame.t_base_cam, float)
    return local @ t[:3, :3].T + t[:3, 3], np.column_stack((v, u))


def fuse_frames(frames, bounds=None):
    points, views, pixels = [], [], []
    for i, frame in enumerate(frames):
        p, uv = frame_cloud(frame)
        if bounds is not None:
            use = ((p >= bounds[0]) & (p <= bounds[1])).all(1)
            p, uv = p[use], uv[use]
        points.append(p)
        views.append(np.full(len(p), i, np.int16))
        pixels.append(uv)
    return (np.concatenate(points) if points else np.empty((0, 3)),
            np.concatenate(views) if views else np.empty(0, np.int16),
            np.concatenate(pixels) if pixels else np.empty((0, 2), int))


def voxelize(points, voxel):
    keys = np.floor(np.asarray(points) / voxel).astype(np.int64)
    _, indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    
    counts = np.bincount(inverse)
    means = np.column_stack([np.bincount(inverse, weights=points[:, j]) / counts for j in range(3)])
    return means, inverse, indices


def support_plane(points, table_z, config=DEFAULT_CONFIG, observation=0):
    
    p = np.asarray(points)
    band = p[np.abs(p[:, 2] - table_z) < .025]
    default = np.array([0., 0., 1., -float(table_z)])
    if len(band) < 20:
        return default
    rng = np.random.default_rng(int(observation))
    if len(band) > 6000:
        band = band[rng.choice(len(band), 6000, replace=False)]
    best = np.empty(0, int)
    for _ in range(100):
        sample = band[rng.choice(len(band), 3, replace=False)]
        n = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if abs(n[2]) < math.cos(math.radians(10)):
            continue
        if n[2] < 0:
            n = -n
        d = -n @ sample[0]
        inside = np.flatnonzero(np.abs(band @ n + d) < config.plane_threshold_m)
        if len(inside) > len(best):
            best = inside
    if len(best) < 20:
        return default
    q = band[best]
    _, _, vt = np.linalg.svd(q - q.mean(0), full_matrices=False)
    n = vt[-1] * (1 if vt[-1, 2] >= 0 else -1)
    return np.r_[n, -n @ q.mean(0)]


def normals(points, config=DEFAULT_CONFIG):
    if not len(points):
        return np.empty((0, 3)), np.empty(0)
    tree = cKDTree(points)
    distance, near = tree.query(points, k=min(config.normal_neighbors, len(points)),
                                distance_upper_bound=config.normal_radius_m)
    if near.ndim == 1:
        near, distance = near[:, None], distance[:, None]
    good = np.isfinite(distance)
    indices = np.minimum(near, len(points) - 1)
    offsets = points[indices] - points[:, None]
    weights = good[..., None]
    count = np.maximum(good.sum(1), 1)
    mean = (offsets * weights).sum(1) / count[:, None]
    centered = (offsets - mean[:, None]) * weights
    cov = np.einsum('nki,nkj->nij', centered, centered) / count[:, None, None]
    eigen, vectors = np.linalg.eigh(cov)
    result = vectors[:, :, 0]
    result[good.sum(1) < 3] = 0
    return result, eigen[:, 0] / np.maximum(eigen.sum(1), 1e-15)


def _parts(points, pairs):
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels, kind='stable')
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def _visible_free(point, frames, config):
    for frame in frames:
        transform=np.asarray(frame.t_base_cam)
        pc=(point-transform[:3,3])@transform[:3,:3]
        if pc[2]<=.01:
            continue
        projected=np.asarray(frame.intrinsics)@pc
        u,v=np.rint(projected[:2]/projected[2]).astype(int)
        height,width=frame.depth.shape
        if not(0<=u<width and 0<=v<height):
            continue
        mask=getattr(frame,'robot_self_mask',None)
        if mask is not None and mask[v,u]:
            continue
        measured=frame.depth[v,u]
        if np.isfinite(measured) and measured>.01 and pc[2]<measured-config.match_m:
            return True
    return False


def _split(points, indices, config, depth=0, frames=()):
    box = fit_obb(points[indices], config, refine=False)
    if depth >= config.split_depth or len(indices) < 40:
        return [indices]
    p = points[indices]
    q = (p - box.center) @ box.rotation
    original = np.prod(2 * box.half)
    
    
    minimum = max(3, int(math.ceil(len(p) * config.split_fraction)))
    gaps_to_test = []
    for axis in range(3):
        order = np.argsort(q[:, axis], kind='stable')
        gaps = np.diff(q[order, axis])
        for k in np.argsort(-gaps, kind='stable')[:12]:
            if gaps[k] < config.voxel_m * .75 or k+1 < minimum or len(p)-k-1 < minimum:
                continue
            local = np.median(q, axis=0)
            local[axis] = (q[order[k], axis] + q[order[k+1], axis]) / 2
            gaps_to_test.append((float(gaps[k]), axis, int(k+1), order, local@box.rotation.T+box.center))
    for _, axis, k, order, probe in sorted(gaps_to_test,key=lambda item:-item[0]):
        if _visible_free(probe, frames, config):
            return (_split(points, indices[order[:k]], config, depth+1, frames) +
                    _split(points, indices[order[k:]], config, depth+1, frames))
    best = None
    best_cost = original * (1 - config.split_volume_reduction)
    minimum = max(3, int(math.ceil(len(p) * config.split_fraction)))
    for axis in range(3):
        order = np.argsort(q[:, axis], kind='stable')
        
        gaps = np.diff(q[order, axis])
        cuts = set(np.flatnonzero(gaps > config.voxel_m * 1.5).tolist())
        cuts.update(int(len(p) * f) - 1 for f in (.1, .2, .3, .4, .5, .6, .7, .8, .9))
        if len(cuts) > 24:
            cuts = set(sorted(cuts, key=lambda k: -gaps[max(0, min(k, len(gaps)-1))])[:24])
        for k in sorted(cuts):
            k += 1
            if k < minimum or len(p) - k < minimum:
                continue
            
            a, b = q[order[:k]], q[order[k:]]
            cost = np.prod(np.maximum(np.ptp(a, axis=0), config.min_thickness_m))
            cost += np.prod(np.maximum(np.ptp(b, axis=0), config.min_thickness_m))
            if cost < best_cost:
                best_cost, best = cost, (indices[order[:k]], indices[order[k:]])
    if best is None:
        return [indices]
    return _split(points, best[0], config, depth + 1, frames) + _split(points, best[1], config, depth + 1, frames)


def instance_groups(points, config=DEFAULT_CONFIG, frames=()):
    




    if not len(points):
        return []
    tree = cKDTree(points)
    pairs = tree.query_pairs(config.neighbor_m, output_type='ndarray')
    n, curvature = normals(points, config)
    if len(pairs):
        a, b = pairs[:, 0], pairs[:, 1]
        delta = points[b] - points[a]
        distance = np.linalg.norm(delta, axis=1)
        dot = np.abs(np.einsum('ij,ij->i', n[a], n[b]))
        sharp = dot < math.cos(math.radians(config.normal_angle_deg))
        
        
        normal_distance = np.maximum(abs(np.einsum('ij,ij->i', delta, n[a])),
                                     abs(np.einsum('ij,ij->i', delta, n[b])))
        across_gap = (~sharp) & (normal_distance > config.match_m)
        
        weak_corner = sharp & (distance > config.match_m * 1.5) & (np.maximum(curvature[a], curvature[b]) > .08)
        keep = ~(across_gap | weak_corner)
        pairs = pairs[keep]
    groups = _parts(points, pairs)
    
    
    
    labels = np.full(len(points), -1, int)
    large = {i for i, group in enumerate(groups) if len(group) >= 20}
    for i in large:
        labels[groups[i]] = i
    remaining = [i for i in range(len(groups)) if i not in large]
    for _ in range(3):
        known = np.flatnonzero(labels >= 0)
        if not len(known) or not remaining:
            break
        near_tree = cKDTree(points[known])
        changed = []
        for i in remaining:
            group = groups[i]
            distance, nearest = near_tree.query(points[group], distance_upper_bound=config.neighbor_m)
            valid = np.isfinite(distance)
            if not valid.any():
                continue
            a = group[valid]; b = known[nearest[valid]]
            delta = points[a] - points[b]
            aligned = abs(np.einsum('ij,ij->i', n[a], n[b])) >= math.cos(math.radians(config.normal_angle_deg))
            undefined = (np.linalg.norm(n[a], axis=1) < .5) | (np.linalg.norm(n[b], axis=1) < .5)
            coplanar = abs(np.einsum('ij,ij->i', delta, n[b])) <= config.voxel_m
            good = coplanar & (aligned | undefined)
            if good.any():
                candidates = np.flatnonzero(good)
                best = candidates[np.argmin(distance[valid][candidates])]
                labels[group] = labels[b[best]]
                changed.append(i)
        if not changed:
            break
        removed = set(changed)
        remaining = [i for i in remaining if i not in removed]
    merged = [np.flatnonzero(labels == i) for i in sorted(large)]
    groups = merged + [groups[i] for i in remaining]
    result = []
    for group in groups:
        result.extend(_split(points, group, config, frames=frames))
    return result


def _copy_box(box):
    return OrientedBox(box.center.copy(),box.half.copy(),box.rotation.copy(),id=box.id,
                       track_id=box.track_id,point_indices=box.point_indices.copy(),members=box.members)


def _merge_members(parent,child):
    parent.point_indices=np.union1d(parent.point_indices,child.point_indices)
    parent.members=tuple(sorted(set(parent.members+child.members)))


def _prune_contained(boxes):
    
    
    order=sorted(range(len(boxes)),key=lambda i:(-float(np.prod(boxes[i].half)),
                                                -len(boxes[i].point_indices),i))
    kept=[];removed=0
    for i in order:
        child=boxes[i]
        for parent in kept:
            local=(child.corners()-parent.center)@parent.rotation
            if np.all(abs(local)<=parent.half+1e-9):
                _merge_members(parent,child);removed+=1
                break
        else:
            kept.append(child)
    return kept,removed


def consolidate_boxes(boxes,cloud,views,config=DEFAULT_CONFIG,frames=()):
    





    working=[_copy_box(b) for b in boxes]
    stats=dict(input_boxes=len(boxes),contained_merges=0,attached_fragments=0,near_contained_merges=0,
               ignored_noise_boxes=0,ignored_noise_points=0,ignored_raw_ids=[])
    if not config.consolidate:
        stats['output_boxes']=len(working)
        return working,stats
    working,nested=_prune_contained(working);stats['contained_merges']+=nested
    support={}
    for box in working:
        points=cloud[box.point_indices]
        support[id(box)]=(len(np.unique(np.floor(points/config.voxel_m).astype(np.int64),axis=0))
                          if len(points) else 0)
    def fragment(box):
        extent=np.sort(2*box.half);count=support[id(box)]
        return ((extent[-1]<config.fragment_max_extent_m and count<config.fragment_max_voxels) or
                (extent[1]<=config.fragment_sliver_width_m and extent[-1]<=config.fragment_sliver_max_length_m
                 and count<config.fragment_sliver_max_voxels))
    parents=[box for box in working if not fragment(box)]
    fragments=[box for box in working if fragment(box)]
    
    anchors={id(box):_copy_box(box) for box in parents}
    trees={id(box):cKDTree(cloud[box.point_indices]) for box in parents if len(box.point_indices)}
    remaining=[]
    for child in sorted(fragments,key=lambda b:(-support[id(b)],tuple(b.center))):
        choices=[]
        for parent in parents:
            anchor=anchors[id(parent)]
            local=(child.corners()-anchor.center)@anchor.rotation
            if not np.all(abs(local)<=anchor.half+config.fragment_growth_m):
                continue
            
            
            
            if (len(np.unique(views[child.point_indices]))==1 and
                    np.max(anchor.distances(child.corners()))<=config.voxel_m):
                choices.append((0.,-float(np.prod(parent.half)),parent,'near-contained'))
                continue
            tree=trees.get(id(parent))
            if tree is None or not len(child.point_indices):
                continue
            child_points=cloud[child.point_indices]
            distance,nearest=tree.query(child_points)
            k=int(np.argmin(distance));gap=float(distance[k])
            if gap>config.fragment_attach_m:
                continue
            
            closest=tree.data[nearest[k]]
            if gap>config.voxel_m*.75 and _visible_free((child_points[k]+closest)/2,frames,config):
                continue
            choices.append((gap,-float(np.prod(parent.half)),parent,'surface'))
        if choices:
            choice=min(choices,key=lambda item:item[:2]);parent=choice[2]
            if choice[3]=='near-contained':stats['near_contained_merges']+=1
            
            local=(np.vstack((parent.corners(),child.corners()))-parent.center)@parent.rotation
            low,high=local.min(0),local.max(0)
            parent.center=parent.center+((low+high)/2)@parent.rotation.T
            parent.half=(high-low)/2
            _merge_members(parent,child);stats['attached_fragments']+=1
        else:
            
            
            single_view=(len(np.unique(views[child.point_indices]))<=1)
            if parents and len(child.point_indices)<=config.isolated_noise_max_points and single_view:
                stats['ignored_noise_boxes']+=1
                stats['ignored_noise_points']+=len(child.point_indices)
                stats['ignored_raw_ids'].extend(child.members)
            else:
                remaining.append(child)
    working,nested=_prune_contained(parents+remaining)
    stats['contained_merges']+=nested
    stats['output_boxes']=len(working)
    return working,stats


def segment_box_distance(start, end, box):
    




    a = (np.asarray(start, float) - box.center) @ box.rotation
    b = (np.asarray(end, float) - box.center) @ box.rotation
    delta = b - a
    breaks = [0., 1.]
    for i in range(3):
        if abs(delta[i]) > 1e-15:
            breaks.extend(float(t) for t in ((-box.half[i] - a[i]) / delta[i],
                                             (box.half[i] - a[i]) / delta[i]) if 0 < t < 1)
    breaks = sorted(set(breaks))
    candidates = list(breaks)
    for low, high in zip(breaks[:-1], breaks[1:]):
        mid = (low + high) / 2
        q = a + mid * delta
        active = abs(q) > box.half
        slope = delta[active]
        offset = a[active] - np.sign(q[active]) * box.half[active]
        denominator = float(slope @ slope)
        if denominator > 0:
            candidates.append(float(np.clip(-offset @ slope / denominator, low, high)))
    candidates = np.array(candidates)
    values = np.linalg.norm(np.maximum(abs(a + candidates[:, None] * delta) - box.half, 0), axis=1)
    k = int(np.argmin(values))
    return float(values[k]), float(candidates[k])


class PayloadTracker:
    
    def __init__(self, config=DEFAULT_CONFIG):
        self.config = config
        self.local_points = None
        self.local_box = None
        self.bound_pose = None
        self.candidate_points = None
        self.candidate_hits = None
        self.matched_points = 0

    def clear(self):
        self.local_points = self.local_box = self.bound_pose = None
        self.candidate_points = self.candidate_hits = None
        self.matched_points = 0

    def bind(self, points, tool_pose, candidates=None):
        p = np.asarray(points, float)
        pose = np.asarray(tool_pose, float)
        if not len(p):
            self.clear()
            return False
        self.local_points = (p - pose[:3, 3]) @ pose[:3, :3]
        self.local_points, _, _ = voxelize(self.local_points, self.config.voxel_m)
        self.local_box = fit_obb(self.local_points, self.config)
        self.bound_pose = pose.copy()
        candidate = p if candidates is None else np.asarray(candidates,float)
        self.candidate_points=voxelize((candidate-pose[:3,3])@pose[:3,:3],self.config.voxel_m)[0]
        self.candidate_hits=np.zeros(len(self.candidate_points),np.int16)
        return True

    def world_points(self, tool_pose):
        if self.local_points is None:
            return np.empty((0, 3))
        pose = np.asarray(tool_pose)
        return self.local_points @ pose[:3, :3].T + pose[:3, 3]

    def box(self, tool_pose):
        if self.local_box is None:
            return None
        pose = np.asarray(tool_pose)
        b = self.local_box
        return OrientedBox(b.center @ pose[:3, :3].T + pose[:3, 3], b.half.copy(),
                           pose[:3, :3] @ b.rotation, id='PAYLOAD')

    def update_and_mask(self, cloud, tool_pose):
        p = self.world_points(tool_pose)
        if not len(p) or not len(cloud):
            self.matched_points = 0
            return np.zeros(len(cloud), bool)
        tree = cKDTree(p)
        distance, near = tree.query(cloud)
        matched = distance <= self.config.match_m
        self.matched_points = int(matched.sum())
        if self.matched_points >= 15:
            source=p[near[matched]]
            target=cloud[matched]
            
            
            if len(source)>5000:
                source,target=source[::math.ceil(len(source)/5000)],target[::math.ceil(len(source)/5000)]
            a,b=source.mean(0),target.mean(0)
            u,_,vt=np.linalg.svd((source-a).T@(target-b))
            rotation=vt.T@u.T
            if np.linalg.det(rotation)<0:
                vt[-1]*=-1
                rotation=vt.T@u.T
            translation=b-a@rotation.T
            angle=Rotation.from_matrix(rotation).magnitude()
            shift=np.linalg.norm(p.mean(0)@rotation.T+translation-p.mean(0))
            if shift<self.config.match_m and angle<math.radians(5) and (shift>.0001 or angle>.001):
                pose=np.asarray(tool_pose)
                moved=p@rotation.T+translation
                self.local_points=(moved-pose[:3,3])@pose[:3,:3]
                if self.candidate_points is not None:
                    candidates=self.candidate_points@pose[:3,:3].T+pose[:3,3]
                    self.candidate_points=(candidates@rotation.T+translation-pose[:3,3])@pose[:3,:3]
                self.local_box.center=((self.local_box.center@pose[:3,:3].T+pose[:3,3])@rotation.T+
                                       translation-pose[:3,3])@pose[:3,:3]
                self.local_box.rotation=pose[:3,:3].T@rotation@pose[:3,:3]@self.local_box.rotation
                p=self.world_points(tool_pose)
        
        
        if (self.candidate_points is not None and self.bound_pose is not None and
                np.linalg.norm(np.asarray(tool_pose)[:3,3]-self.bound_pose[:3,3])>.015):
            pose=np.asarray(tool_pose)
            expected=self.candidate_points@pose[:3,:3].T+pose[:3,3]
            distance,_=cKDTree(cloud).query(expected)
            self.candidate_hits+=(distance<=self.config.match_m)
            accepted=self.candidate_hits>=2
            if accepted.any():
                added=self.candidate_points[accepted]
                self.local_points=voxelize(np.concatenate((self.local_points,added)),self.config.voxel_m)[0]
                self.local_box=fit_obb(self.local_points,self.config,previous=self.local_box.rotation)
                self.candidate_points=self.candidate_points[~accepted]
                self.candidate_hits=self.candidate_hits[~accepted]
                p=self.world_points(tool_pose)
        distance,_=cKDTree(p).query(cloud)
        matched=distance<=self.config.match_m
        self.matched_points=int(matched.sum())
        return matched

    def radius(self):
        if self.local_box is None:
            return 0.
        return float(np.linalg.norm(self.local_box.corners(), axis=1).max())

    def to_dict(self, tool_pose):
        b = self.box(tool_pose)
        return None if b is None else dict(**b.to_dict(), matched_points=self.matched_points,
                                          template_points=len(self.local_points))


@dataclass
class SceneState:
    payload: PayloadTracker = field(default_factory=PayloadTracker)
    previous_boxes: list = field(default_factory=list)
    previous_clouds: dict = field(default_factory=dict)
    next_track_id: int = 1
    observation: int = 0


@dataclass
class SceneGeometry:
    cloud: np.ndarray
    views: np.ndarray
    pixels: np.ndarray
    boxes: list
    payload: OrientedBox | None
    plane: np.ndarray
    raw_count: int
    removed_payload_points: int
    raw_boxes: list = field(default_factory=list)
    consolidation: dict = field(default_factory=dict)


def build_scene(frames, bounds, tool_pose, state=None, config=DEFAULT_CONFIG, table_z=0., crop_padding=.15):
    
    state = state if state is not None else SceneState(payload=PayloadTracker(config))
    state.observation += 1
    expanded = (np.asarray(bounds[0]) - crop_padding, np.asarray(bounds[1]) + crop_padding)
    cloud, views, pixels = fuse_frames(frames, expanded)
    raw_count = len(cloud)
    payload_mask = state.payload.update_and_mask(cloud, tool_pose)
    cloud, views, pixels = cloud[~payload_mask], views[~payload_mask], pixels[~payload_mask]
    plane = support_plane(cloud, table_z, config, state.observation)
    
    use = cloud @ plane[:3] + plane[3] > config.plane_threshold_m
    cloud, views, pixels = cloud[use], views[use], pixels[use]
    boxes = []
    if len(cloud):
        coarse, inverse, _ = voxelize(cloud, config.voxel_m)
        
        tree = cKDTree(coarse)
        count = tree.query_ball_point(coarse, config.neighbor_m, return_length=True)
        view_bits = np.zeros(len(coarse), np.uint64)
        np.bitwise_or.at(view_bits, inverse, np.left_shift(np.uint64(1), views.astype(np.uint64)))
        multi = (view_bits & (view_bits - np.uint64(1))) != 0
        keep = (count >= 3) | multi
        
        if not keep.any():
            keep[:] = True
        use = keep[inverse]
        cloud, views, pixels = cloud[use], views[use], pixels[use]
        coarse, inverse, _ = voxelize(cloud, config.voxel_m)
        groups = instance_groups(coarse, config, frames)
        raw_order = np.argsort(inverse, kind='stable')
        offsets = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(coarse)))]
        for group in groups:
            indices = np.concatenate([raw_order[offsets[j]:offsets[j+1]] for j in group])
            box = fit_obb(cloud[indices], config)
            box.point_indices = indices
            boxes.append(box)
    raw_boxes=[]
    for i,box in enumerate(boxes):
        box.members=(f'R{i+1}',)
        raw=_copy_box(box);raw.id=f'R{i+1}';raw_boxes.append(raw)
    boxes,consolidation=consolidate_boxes(boxes,cloud,views,config,frames)
    
    if boxes and state.previous_boxes:
        costs = np.array([[np.linalg.norm(b.center - old.center) for old in state.previous_boxes] for b in boxes])
        rows, cols = linear_sum_assignment(costs)
        for row, col in zip(rows, cols):
            if costs[row, col] < .06:
                old, b = state.previous_boxes[col], boxes[row]
                b.track_id = old.track_id
                historical = state.previous_clouds.get(b.track_id)
                if historical is not None and costs[row, col] < config.match_m:
                    
                    
                    if np.quantile(old.distances(cloud[b.point_indices]), .95) <= config.match_m:
                        combined = np.concatenate((cloud[b.point_indices], historical))
                        new = fit_obb(combined, config, previous=old.rotation)
                        new.track_id, new.point_indices = b.track_id, b.point_indices
                        new.members=b.members
                        boxes[row] = new
    if config.consolidate:
        boxes,nested=_prune_contained(boxes)
        consolidation['contained_merges']+=nested
        consolidation['output_boxes']=len(boxes)
    order = sorted(range(len(boxes)), key=lambda i: tuple(np.round(boxes[i].center, 6)))
    boxes = [boxes[i] for i in order]
    histories = {}
    for i, box in enumerate(boxes):
        box.id = f'O{i+1}'
        if not box.track_id:
            box.track_id = state.next_track_id
            state.next_track_id += 1
        current = cloud[box.point_indices]
        old = state.previous_clouds.get(box.track_id)
        if old is not None and len(old) and len(current) and np.linalg.norm(old.mean(0)-current.mean(0)) < config.match_m:
            current = np.concatenate((current, old))
        histories[box.track_id] = voxelize(current, config.voxel_m)[0] if len(current) else current
    state.previous_boxes, state.previous_clouds = boxes, histories
    return SceneGeometry(cloud, views, pixels, boxes, state.payload.box(tool_pose), plane,
                         raw_count, int(payload_mask.sum()),raw_boxes,consolidation)
