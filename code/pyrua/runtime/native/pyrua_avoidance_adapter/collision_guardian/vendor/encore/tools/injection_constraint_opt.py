
from __future__ import annotations
import numpy as np


def grow_feasible_boxes(tube,center,rotation,seed_size,maximum_size,*,valid=lambda size:True):
    




    seed=np.asarray(seed_size,float);maximum=np.maximum(seed,np.asarray(maximum_size,float))
    if seed.shape!=(3,) or not np.isfinite(maximum).all() or np.any(seed<=0):
        raise ValueError('INVALID_CONSTRUCTIVE_GROWTH_BOUNDS')
    def allowed(size):
        return not tube.intersects(center,rotation,size) and bool(valid(size))
    if not allowed(seed):return []
    results=[]
    for order in ((0,2,1),(2,0,1),(1,0,2)):
        size=seed.copy()
        for axis in order:
            upper=size.copy();upper[axis]=maximum[axis]
            if allowed(upper):size=upper;continue
            low,high=size[axis],maximum[axis]
            for _ in range(14):
                middle=(low+high)/2.;trial=size.copy();trial[axis]=middle
                if allowed(trial):low=middle
                else:high=middle
            size[axis]=low
        if not any(np.allclose(size,item['board_size_m'],atol=1e-5,rtol=0) for item in results):
            results.append(dict(center=np.asarray(center).tolist(),rotation=np.asarray(rotation).tolist(),
                board_size_m=size.tolist(),growth_order=list(order),
                feasibility_constraint='disjoint_from_executed_rrt_witness',
                feasible_scales_xyz=(size/maximum).tolist()))
    return sorted(results,key=lambda item:np.prod(item['board_size_m']),reverse=True)
