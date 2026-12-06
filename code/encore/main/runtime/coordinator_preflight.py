import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from importlib.metadata import version


def check_grasp_client():
    sys.path.insert(0, str(Path(os.environ['DIMURE_ENCORE_ROOT'])))
    import numpy as np
    from tools.gvla_grasp import GraspVlaGrasper
    if version('transforms3d') != '0.4.2':
        raise RuntimeError('coordinator requires transforms3d==0.4.2')
    client = object.__new__(GraspVlaGrasper)
    client._grip_closed = False
    client.robot = SimpleNamespace(
        obs={'robot0_eef_pos': np.array([.2, .3, .4]),
             'robot0_eef_quat': np.array([0., 0., 0., 1.])},
        env=SimpleNamespace(env=SimpleNamespace(robots=[SimpleNamespace(base_pos=np.zeros(3))])))
    proprio = client._proprio()
    if proprio.shape != (7,) or not np.isfinite(proprio).all():
        raise RuntimeError('invalid native GraspVLA proprioception')
    return dict(python=sys.executable, transforms3d=version('transforms3d'),
                proprio_shape=list(proprio.shape), finite=True)


if __name__ == '__main__':
    from official_runtime import check_runtime
    runtime = check_runtime()
    print(json.dumps(dict(check_grasp_client(), runtime=runtime)))
