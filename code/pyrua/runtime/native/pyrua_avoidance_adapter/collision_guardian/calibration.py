
from pathlib import Path
import numpy as np
from .common import read_json, write_json, digest


def fit(training, calibration, out):
    from .vendor.bridge.guardian_gmo_v2 import calibrate_consensus
    training, calibration = list(map(Path, training)), list(map(Path, calibration))
    if len(training) != 40 or len(calibration) != 20:
        raise ValueError('requires 40 training and 20 independent clean calibration episodes')
    all_paths = training + calibration
    if len({p.resolve() for p in all_paths}) != 60 or len({digest(p) for p in all_paths}) != 60:
        raise ValueError('training/calibration overlap or duplicate motor traces')
    groups, models = set(), set()
    for p in all_paths:
        meta = read_json(p.with_suffix('.meta.json'))
        if (meta.get('backend') != 'pyrua-rpent' or meta.get('clean') is not True or
                meta.get('recovery_enabled') is not False or meta.get('seed') in (51,52,53)):
            raise ValueError('normal-only PyRUA calibration must exclude evaluation seeds and recovery')
        group = meta.get('episode_group')
        if not group or group in groups:
            raise ValueError('episodes, not resets, must be independent')
        groups.add(group)
        models.add(meta['nominal_sha256'])
        with np.load(p, allow_pickle=False) as trace:
            if str(trace['nominal_sha256']) != meta['nominal_sha256']:
                raise ValueError('trace/model metadata differs')
    if len(models) != 1:
        raise ValueError('calibrate each distinct nominal robot model separately')
    training_seeds=tuple(sorted({read_json(p.with_suffix('.meta.json'))['seed'] for p in training}))
    calibration_seeds=tuple(sorted({read_json(p.with_suffix('.meta.json'))['seed'] for p in calibration}))
    result = calibrate_consensus(training,calibration,training_seeds=training_seeds,calibration_seeds=calibration_seeds)
    result.update(backend='pyrua-rpent', episode_groups=sorted(groups))
    write_json(out, result, exclusive=True)
    return result


def fit_directory(root, out):
    
    from collections import defaultdict
    groups = defaultdict(lambda: {'training': [], 'calibration': []})
    for meta_path in sorted(Path(root).rglob('motor_trace.meta.json')):
        meta = read_json(meta_path)
        seed = meta.get('seed')
        split = 'training' if seed in (0,1,2,54) else 'calibration' if seed in (55,56) else None
        if split:
            priority=(0,54,1,2) if split=='training' else (55,56)
            order=(priority.index(seed),int(meta.get('task',0)),meta.get('suite',''),str(meta_path))
            groups[meta['nominal_sha256']][split].append((order,meta_path.with_name('motor_trace.npz')))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    profiles = {}
    for nominal, splits in sorted(groups.items()):
        train=[p for _,p in sorted(splits['training'])]
        val=[p for _,p in sorted(splits['calibration'])]
        if len(train) < 40 or len(val) < 20:
            profiles[nominal] = dict(status='DATA_INSUFFICIENT', training=len(train), calibration=len(val))
            continue
        target = out/(nominal+'.json')
        fit(train[:40], val[:20], target)
        profiles[nominal] = dict(status='READY', path=str(target.resolve()),
                                training=list(map(str,train[:40])),calibration=list(map(str,val[:20])))
    write_json(out/'profiles.json', dict(schema='pyrua-gmo-profiles-v1',profiles=profiles),exclusive=True)
    return profiles
