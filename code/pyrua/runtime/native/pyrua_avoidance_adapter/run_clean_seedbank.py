

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys

from collision_guardian import batch
from collision_guardian.gpu import physical_index


class TerminationRequested(SystemExit):
    pass


def _request_termination(signum, frame):
    raise TerminationRequested(128+int(signum))


def parser():
    value = argparse.ArgumentParser(description='Plan and supervise the fixed GLM clean -> PyRUA collision seed bank.')
    value.add_argument(
        'action',
        choices=['plan', 'start', 'status', 'pause', 'resume',
                 '_supervise', '_clean-one', '_bank-one'])
    value.add_argument('--out', type=Path)
    value.add_argument('--workers', type=int, default=4)
    value.add_argument('--gpu', type=int, default=1)
    value.add_argument('--python', default=sys.executable)
    value.add_argument('--model', default='openai-chat:glm-5.3-flash')
    value.add_argument('--seeds', type=int, nargs='+', default=[51, 52, 53])
    value.add_argument('--disturbance-seeds', type=int, nargs='+',
                       default=[700, 701, 702])
    value.add_argument('--stages', nargs='+', choices=batch.STAGES)
    value.add_argument('--credential', type=Path,
                       default=Path('/disk/shepherd/PyRUA/.glmkey'))
    value.add_argument('--vla-endpoint')
    value.add_argument('--sam3-endpoint')
    value.add_argument('--require-existing-reference', action='store_true')
    value.add_argument('--retry-infra', action='store_true',
                       help='reopen one preserved attempt after a deterministic infrastructure fix')
    value.add_argument('--background', action='store_true')
    value.add_argument('--now', action='store_true')
    value.add_argument('--case-id')
    return value


def _out(args):
    if args.out is None:
        raise ValueError('--out is required')
    return args.out.resolve()


def main():
    signal.signal(signal.SIGTERM, _request_termination)
    signal.signal(signal.SIGINT, _request_termination)
    args = parser().parse_args()
    
    try:
        physical_index(args.gpu)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    if args.action == 'plan':
        if args.seeds != [51, 52, 53] or args.disturbance_seeds != [700, 701, 702]:
            raise ValueError('fixed plan requires seeds 51-53 and disturbances 700-702')
        result = batch.plan(_out(args), args)
        print(json.dumps(result, indent=2))
        return 0 if result['ok'] else 2
    if args.action == 'start':
        if args.seeds != [51, 52, 53] or args.disturbance_seeds != [700, 701, 702]:
            raise ValueError('fixed run requires seeds 51-53 and disturbances 700-702')
        if args.stages is None:
            args.stages = list(batch.STAGES)
        result = batch.start(_out(args), args)
        if isinstance(result, int):
            return result
        print(json.dumps(result, indent=2))
        return 0
    if args.action == 'status':
        print(json.dumps(batch.status(_out(args)), indent=2))
        return 0
    if args.action == 'pause':
        print(json.dumps(batch.pause(_out(args), now=args.now), indent=2))
        return 0
    if args.action == 'resume':
        result = batch.resume(_out(args), args)
        if isinstance(result, int):
            return result
        print(json.dumps(result, indent=2))
        return 0
    if args.action == '_supervise':
        return batch._supervise(_out(args))
    if args.action == '_clean-one':
        if not args.case_id:
            raise ValueError('--case-id is required')
        return batch._clean_one(_out(args), args.case_id)
    if args.action == '_bank-one':
        if not args.case_id:
            raise ValueError('--case-id is required')
        return batch._bank_one(_out(args), args.case_id)
    raise AssertionError(args.action)


if __name__ == '__main__':
    raise SystemExit(main())
