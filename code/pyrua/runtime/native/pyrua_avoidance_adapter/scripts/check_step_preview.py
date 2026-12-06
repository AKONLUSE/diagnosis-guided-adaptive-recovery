

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from collision_guardian.common import Case, write_json, timestamp
from collision_guardian.gpu import physical_index, environment
from collision_guardian.native import NativeConfig, NativeRobot
from collision_guardian.step_preview import StepPreview


def parser():
    value = argparse.ArgumentParser(description='Real native check for headless live-step-v1 preview isolation.')
    value.add_argument("--suite", default="libero_object")
    value.add_argument("--task", type=int, default=6)
    value.add_argument("--seed", type=int, default=51)
    value.add_argument("--gpu", type=int, default=1)
    value.add_argument(
        "--check",
        choices=["restore", "purity", "equivalence", "board", "timing"],
        default="purity",
    )
    value.add_argument("--samples", type=int, default=1)
    value.add_argument("--out", type=Path, required=True)
    return value


def main():
    args = parser().parse_args()
    physical_index(args.gpu)
    import os
    os.environ.update(environment(args.gpu))
    from collision_guardian.cli import catalog

    case, cfg = catalog(Case(args.suite, args.task, args.seed, 700))
    args.out.mkdir(parents=True, exist_ok=False)
    config_path = args.out / "config.json"
    write_json(config_path, cfg)
    robot = NativeRobot(NativeConfig.load(config_path), headless=True)
    preview = None
    result = dict(
        schema="pyrua-step-preview-check-v1",
        case=case.as_dict(),
        check=args.check,
        started_at=timestamp(),
        samples=[],
    )
    try:
        preview = StepPreview(robot, board_size=[0.05, 0.012, 0.17])
        actions = np.asarray([
            [0.1, 0.0, 0.0, 0.02, 0.0, 0.0, -1.0],
            [0.0, 0.1, 0.03, 0.0, 0.02, 0.0, -1.0],
            [-0.1, 0.0, 0.03, 0.0, 0.0, 0.02, 1.0],
            [0.0, -0.1, 0.0, -0.02, -0.02, -0.02, 1.0],
        ])
        for index in range(max(1, args.samples)):
            action = actions[index % len(actions)]
            snapshot = preview.capture()
            rollout = preview.rollout(action)
            preview.assert_main_unchanged(snapshot)
            row = dict(
                index=index,
                preview_start=rollout.start_eef,
                preview_end=rollout.end_eef,
                preview_substeps=len(rollout.substeps),
                preview_contacts=len(rollout.contacts),
                preview_compute_s=rollout.compute_s,
            )
            if args.check == "equivalence":
                before = robot.get_cartesian("arm").copy()
                robot.step_raw(action)
                actual = robot.get_cartesian("arm").copy()
                row["actual_end"] = actual.tolist()
                row["eef_error_m"] = float(
                    np.linalg.norm(actual - np.asarray(rollout.end_eef))
                )
                row["before"] = before.tolist()
                row['qpos_error'] = float(np.max(np.abs(
                    robot.env.env.sim.data.qpos - preview.robot.env.env.sim.data.qpos
                )))
                if row['eef_error_m'] > 1e-6 or row['qpos_error'] > 1e-7:
                    result['status'] = 'FAIL'
            if args.check == "board":
                eef = np.asarray(rollout.start_eef, float)
                board = dict(
                    center=(eef + np.asarray([0.03, 0.0, 0.0])).tolist(),
                    rotation=[
                        [0.0, -1.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                )
                board_rollout = preview.rollout(action, board=board)
                preview.assert_main_unchanged(snapshot)
                row["board_substeps"] = len(board_rollout.substeps)
                row["board_contacts"] = len(board_rollout.contacts)
                row["board_fixture_contacts"] = sum(
                    "encore_floating_board_fixture" in item["bodies"]
                    for item in board_rollout.contacts
                )
                if row["board_fixture_contacts"] == 0:
                    result["status"] = "FAIL"
            result["samples"].append(row)
        if result.get("status") != "FAIL":
            result["status"] = "PASS"
    except Exception as exc:
        result.update(
            status="FAIL",
            error_type=type(exc).__name__,
            error=str(exc)[:500],
        )
    finally:
        if preview is not None:
            preview.close()
        robot.shutdown()
        result["finished_at"] = timestamp()
        write_json(args.out / "STEP_PREVIEW_CHECK.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
