
from dataclasses import dataclass
import numpy as np


@dataclass
class Frame:
    camera: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    t_base_cam: np.ndarray
    robot_self_mask: np.ndarray

    @property
    def proj(self):
        return self.intrinsics @ np.linalg.inv(self.t_base_cam)[:3]


def triangulate(views):
    rows=[]
    for projection, (u,v) in views:
        if projection is None:continue
        rows.extend([u*projection[2]-projection[0],v*projection[2]-projection[1]])
    if len(rows)<4:return None
    _,_,vectors=np.linalg.svd(np.asarray(rows,float))
    point=vectors[-1]
    return None if abs(point[3])<1e-12 else point[:3]/point[3]


def reprojection_error(projection, point, uv):
    p = np.asarray(projection) @ np.r_[point, 1.]
    if abs(p[2])<1e-12:return float('inf')
    return float(np.linalg.norm(p[:2]/p[2]-uv))
