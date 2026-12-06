
from pathlib import Path
import argparse
import os
import sys
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Run the bundled three-suite benchmark in a fresh output directory.')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--prepare', action='store_true', help='write task and admission plans without starting simulation')
    args = parser.parse_args()
    out = (args.out or ROOT / 'runs' / time.strftime('three_suites_seed51_%Y%m%d_%H%M%S')).resolve()
    if (out / 'MANIFEST.json').exists():
        parser.error('output already contains a run; choose a fresh directory')
    env = dict(os.environ, COLLISION_BENCHMARK_OUT=str(out), PYTHONDONTWRITEBYTECODE='1')
    command = [sys.executable, '-B', str(ROOT / 'benchmark/run_matrix.py')]
    if args.prepare:
        command.append('--prepare')
    elif args.background:
        command.append('--background')
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
