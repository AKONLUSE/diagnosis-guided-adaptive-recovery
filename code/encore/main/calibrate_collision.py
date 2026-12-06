import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'runtime'))
from vendor.guardian_gmo_v2 import calibrate_consensus

SPLITS = {'object': ((0, 52, 53, 54), (55, 56)), 'spatial_goal': ((0, 54), (55,))}


def fit(manifest, suite):
    train_seeds, cal_seeds = SPLITS[suite]
    train, cal = manifest['training'], manifest['calibration']
    for records, seeds in ((train, train_seeds), (cal, cal_seeds)):
        if set(r['seed'] for r in records) != set(seeds):
            raise ValueError('the original training/calibration seed split is required')
    return calibrate_consensus([r['path'] for r in train], [r['path'] for r in cal],
                               training_seeds=train_seeds, calibration_seeds=cal_seeds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Manual GMO-v2 fitting; never collect or refit as a side effect of a run.')
    parser.add_argument('--suite', choices=SPLITS, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = fit(json.loads(args.manifest.read_text()), args.suite)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
