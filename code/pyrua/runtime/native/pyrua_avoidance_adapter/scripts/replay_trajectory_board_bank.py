

import argparse
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import write_json, timestamp
from collision_guardian.jobs import RunLock, process_identity


def main():
    p = argparse.ArgumentParser(description='Project-owned online diagnostic replay of verified Object/Spatial/Goal boards.')
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', nargs='+')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--spatial-goal-calibration',type=Path,
                   help='existing matching native calibration for Spatial and Goal; fitted values are never changed')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--robosuite-root', type=Path)
    p.add_argument('--planner-env', type=Path, required=True)
    p.add_argument('--model', default='openai-chat:glm-5.3-flash')
    p.add_argument('--vla-endpoint'); p.add_argument('--sam3-endpoint')
    p.add_argument('--vla-checkpoint', type=Path); p.add_argument('--sam3-checkpoint', type=Path)
    p.add_argument('--background', action='store_true')
    args = p.parse_args()
    if not 1 <= args.workers <= 4:
        p.error('workers must be 1..4')
    from collision_guardian.gpu import physical_index
    physical_index(args.gpu)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.background:
        with (args.out / 'supervisor.log').open('x') as stream:
            proc = subprocess.Popen([args.python, '-B', str(Path(__file__).resolve()),
                                     *[x for x in sys.argv[1:] if x != '--background']],
                                    cwd=WORK, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        write_json(args.out / 'launch.json', dict(process=process_identity(proc.pid),
                   started_at=timestamp(), out=str(args.out.resolve())), exclusive=True)
        print('BACKGROUND_PID', proc.pid, 'OUT', args.out)
        return 0
    from collision_guardian.transport_pairing import run
    with RunLock(args.out / 'supervisor.lock'):
        return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
