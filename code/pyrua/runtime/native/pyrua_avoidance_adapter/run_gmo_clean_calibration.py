

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from collision_guardian import calibration_collection as collection
from collision_guardian.gpu import physical_index


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description='Plan and supervise the fixed clean30 GMO calibration collection.')
    value.add_argument(
        "action",
        choices=[
            "plan", "continue", "start", "status", "reconcile", "terminate",
            "fit", "_fit", "_supervise",
        ],
    )
    value.add_argument("--out", type=Path)
    value.add_argument("--parent", type=Path)
    value.add_argument("--seed", type=int, default=54)
    value.add_argument("--workers", type=int, default=4)
    value.add_argument("--gpu", type=int, default=1)
    value.add_argument("--python", default=sys.executable)
    value.add_argument(
        "--robosuite-root",
        default=(
            "/disk/shepherd/experiments/pyrua_guardian_collision_port/"
            "runtime/robosuite141"
        ),
    )
    value.add_argument("--libero-root")
    value.add_argument("--planner-env", type=Path)
    value.add_argument(
        "--model",
        default="openai-chat:opencode-go/deepseek-v4.1-flash",
    )
    value.add_argument(
        "--vla-checkpoint",
        default="/disk/shepherd/.models/pi05-libero",
    )
    value.add_argument(
        "--sam3-checkpoint",
        default="/disk/shepherd/.models/sam3/sam3.pt",
    )
    value.add_argument("--vla-endpoint")
    value.add_argument("--sam3-endpoint")
    value.add_argument("--background", action="store_true")
    value.add_argument(
        "--protocol",
        default="pyrua-gmo-clean30-v1",
    )
    return value


def _out(args: argparse.Namespace) -> Path:
    if args.out is None:
        raise ValueError("--out is required")
    return args.out.resolve()


def main() -> int:
    args = parser().parse_args()
    try:
        physical_index(args.gpu)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.action == "plan":
        result = collection.plan_run(_out(args), args)
    elif args.action == "continue":
        if args.parent is None:
            raise ValueError("--parent is required for continue")
        result = collection.plan_continuation_run(
            _out(args), args.parent.resolve(), args
        )
    elif args.action == "start":
        result = collection.start_run(_out(args), args)
    elif args.action == "status":
        result = collection.status_run(_out(args))
    elif args.action == "reconcile":
        result = collection.reconcile_run_state(_out(args))
    elif args.action == "terminate":
        result = collection.terminate_run(_out(args))
    elif args.action in ("fit", "_fit"):
        from collision_guardian.calibration_fit import fit_run

        if args.action == "fit" and args.background:
            root = _out(args)
            log = root / "background/fit.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            import subprocess
            from collision_guardian.jobs import process_identity

            with log.open("a") as stream:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "_fit",
                        "--out",
                        str(root),
                        "--protocol",
                        args.protocol,
                    ],
                    cwd=Path(__file__).resolve().parent,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            result = dict(
                background=True,
                out=str(root),
                pid=process.pid,
                identity=process_identity(process.pid),
                log=str(log),
            )
        else:
            result = fit_run(
                _out(args),
                protocol=args.protocol,
                background=False,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("status") == "READY" else 2
    elif args.action == "_supervise":
        return collection.supervise_run(_out(args))
    else:
        raise AssertionError(args.action)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
