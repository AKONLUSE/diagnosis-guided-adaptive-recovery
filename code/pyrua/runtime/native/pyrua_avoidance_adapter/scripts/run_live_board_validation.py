

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

WORK = Path(__file__).resolve().parents[1]
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from collision_guardian.common import digest, read_json, timestamp, write_json
from collision_guardian.gpu import physical_index
from collision_guardian.jobs import run_process
from collision_guardian.launcher import Services, runtime_environment


def parser():
    value = argparse.ArgumentParser(description='Run project-owned live collision cases with shared VLA/SAM3 services.')
    value.add_argument("--out", type=Path, required=True)
    value.add_argument("--planner-env", type=Path, required=True)
    value.add_argument("--calibration", type=Path, required=True)
    value.add_argument("--robosuite-root", type=Path, required=True)
    value.add_argument("--suite", default="libero_object", choices=["libero_object", "libero_spatial", "libero_goal"])
    value.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    value.add_argument("--seed", type=int, default=51)
    value.add_argument("--disturbance-seed", type=int, default=700)
    value.add_argument("--gpu", type=int, default=1)
    value.add_argument("--workers", type=int, default=3)
    value.add_argument("--case-timeout", type=float, default=2400.0)
    value.add_argument("--python", default=sys.executable)
    value.add_argument("--model", default="openai-chat:glm-5.3-flash")
    value.add_argument("--vla-endpoint")
    value.add_argument("--sam3-endpoint")
    value.add_argument("--vla-checkpoint", type=Path, default=os.environ.get("PI05_CHECKPOINT_PATH"))
    value.add_argument("--sam3-checkpoint", type=Path, default=os.environ.get("SAM3_CHECKPOINT_PATH"))
    value.add_argument("--injection-config", type=Path, default=WORK / "collision_guardian/configs/live_step_v1.json")
    return value


def main():
    args = parser().parse_args()
    physical_index(args.gpu)
    if args.workers < 1 or any(t < 0 or t > 9 for t in args.tasks) or len(set(args.tasks)) != len(args.tasks):
        raise ValueError("invalid workers or tasks")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = runtime_environment(args)
    for dependency in reversed(env["PYTHONPATH"].split(os.pathsep)):
        if dependency and dependency not in sys.path:
            sys.path.insert(0, dependency)
    env.update(COLLISION_GPU_OWNER_DIR=str(root / "gpu_owners"),
               COLLISION_OWNED_GPU_PIDS=str(os.getpid()),
               AVOIDANCE_PLANNER_MODEL="deepseek-flash", AVOIDANCE_RECOVERY_CAP="1000")
    source = subprocess.check_output(["git", "-C", str(WORK.parent), "rev-parse", "HEAD"], text=True).strip()
    config_hash = digest(args.injection_config)
    write_json(root / "MANIFEST.json", dict(
        schema="pyrua-live-board-validation-v1", started_at=timestamp(), source_commit=source,
        repo=str(WORK.parent), physical_gpu=args.gpu, suite=args.suite, tasks=args.tasks,
        seed=args.seed, disturbance_seed=args.disturbance_seed, model=args.model,
        config=read_json(args.injection_config), config_sha256=config_hash,
        calibration=str(args.calibration.resolve()), calibration_sha256=digest(args.calibration),
    ))
    lock = threading.Lock()
    rows = {}

    def publish():
        values = [rows[t] for t in sorted(rows)]
        write_json(root / "SUMMARY.json", dict(
            updated_at=timestamp(), planned=len(args.tasks), completed=len(values), cases=values,
            successes=sum(r.get("official_success") is True for r in values),
            valid=sum(r.get("status") == "COMPLETE" for r in values),
            infrastructure_errors=sum(r.get("status") != "COMPLETE" for r in values),
            insertions=sum(r.get("inserted") is True for r in values),
            removals=sum(r.get("removed_after_crossing") is True for r in values),
        ))

    publish()
    from collision_guardian.cli import preflight
    check_args = SimpleNamespace(**vars(args), action="live", task=args.tasks[0],
                                 seeds=[args.seed], disturbance_seeds=[args.disturbance_seed])
    check = preflight(check_args, env)
    write_json(root / "preflight.json", check)
    if not check["ok"]:
        print(json.dumps(dict(status="PREFLIGHT_BLOCKED", errors=check["errors"])), flush=True)
        return 2
    with Services(args, env, root / "services") as services:
        services.ensure()
        services.probe()

        def run(task):
            if digest(args.injection_config) != config_hash:
                raise RuntimeError("INJECTION_CONFIG_CHANGED")
            out = root / "cases" / f"task{task:02d}"
            command = [args.python, "-B", str(WORK / "run_collision_suite.py"), "live",
                       "--gpu", str(args.gpu), "--python", args.python,
                       "--robosuite-root", str(args.robosuite_root), "--suite", args.suite,
                       "--task", str(task), "--seeds", str(args.seed),
                       "--disturbance-seeds", str(args.disturbance_seed),
                       "--planner-env", str(args.planner_env), "--model", args.model,
                       "--vla-endpoint", services.vla, "--sam3-endpoint", services.sam,
                       "--injection-mode", "live-step-v1", "--injection-config", str(args.injection_config),
                       "--collision-recovery", "--calibration", str(args.calibration), "--out", str(out)]
            (root / "logs").mkdir(exist_ok=True)
            with (root / "logs" / f"task{task:02d}.log").open("x") as log:
                process = run_process(command, cwd=WORK, env=services.env, stdout=log,
                                      timeout_s=args.case_timeout,
                                      on_start=lambda identity: write_json(root / "jobs" / f"task{task:02d}.json", dict(task=task, process=identity)))
            result_path = out / "case/live_result.json"
            if not result_path.is_file() and (out / "live_result.json").is_file():
                result_path = out / "live_result.json"
            result = read_json(result_path) if result_path.is_file() else {}
            evidence = result.get("evidence") or {}
            step_path = out / "case/evidence/live_step_summary.json"
            step = read_json(step_path) if step_path.is_file() else {}
            return dict(task=task, status="OUTER_TIMEOUT" if process["timed_out"] else result.get("status", "ERROR"),
                        returncode=process["returncode"], official_success=evidence.get("official_success"),
                        sim_steps=evidence.get("sim_steps"), inserted=step.get("inserted"),
                        insertion_step=step.get("insertion_step"), injection_status=step.get("status"),
                        removed_after_crossing=step.get("removed_after_crossing"),
                        removal_step=(step.get("removal") or {}).get("native_step"),
                        result_path=str(result_path))

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run, task): task for task in args.tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = dict(task=task, status="ERROR", error=f"{type(exc).__name__}: {exc}")
                with lock:
                    rows[task] = row
                    publish()
                print(json.dumps(row), flush=True)
    return int(any(r["status"] != "COMPLETE" for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(main())
