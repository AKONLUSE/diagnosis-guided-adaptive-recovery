

from __future__ import annotations

import math
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .common import digest, timestamp, write_json


def _integration_inputs(robot: Any) -> tuple[str, int, float]:
    data = robot.env.env.sim.data
    value = hashlib.sha256()
    for name in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
        value.update(np.asarray(getattr(data, name), dtype=float).tobytes())
    return value.hexdigest(), int(robot.sim_steps), float(data.time)


def feasible_directions(robot: Any, injector: Any) -> list[dict[str, Any]]:
    from .live_geometry import (
        board_height_margin,
        board_pose_at_horizon,
        board_workspace_margin,
        predicted_contact_time,
    )

    point = np.asarray(robot.get_cartesian("arm"), dtype=float)
    offsets = injector.geometry.tool_offsets(point, set())
    result = []
    for degrees in range(0, 360, 15):
        angle = math.radians(degrees)
        direction = np.asarray([math.cos(angle), math.sin(angle), 0.0])
        velocity = 0.35 * direction
        center, rotation, quat = board_pose_at_horizon(
            point,
            velocity,
            offsets,
            injector.config.board_size_m,
            0.25,
            injector.config.initial_clearance_m,
            board_z_offset_m=injector.config.board_z_offset_m,
        )
        height_margin = board_height_margin(
            center,
            injector.config.board_size_m,
            float(robot.table_z),
            injector.config.height_above_table_m,
        )
        if height_margin < 0.0:
            continue
        workspace_margin = board_workspace_margin(
            center,
            rotation,
            injector.config.board_size_m,
            robot.cfg.safety,
        )
        if workspace_margin < 0.0:
            continue
        if injector.protection.overlaps(
            center,
            rotation,
            injector.config.board_size_m,
        ):
            continue
        distances = injector.geometry.distances(center, rotation)
        clearance = (
            min(
                (value for _, _, value in distances),
                default=float("inf"),
            )
            - injector.config.initial_clearance_m
        )
        if clearance < 0.0:
            continue
        prediction = predicted_contact_time(
            offsets,
            velocity,
            point,
            center,
            rotation,
            injector.config.board_size_m,
        )
        contact_time = prediction["first_contact_time_s"]
        if (
            contact_time is None
            or contact_time > injector.config.contact_horizons_s[-1]
        ):
            continue
        result.append(
            dict(
                direction_xy=direction[:2].tolist(),
                angle_deg=degrees,
                predicted_first_contact_time_s=contact_time,
                height_margin_m=height_margin,
                workspace_margin_m=workspace_margin,
                geometry_clearance_margin_m=clearance,
                board_center_m=center.tolist(),
                board_quat_wxyz=quat.tolist(),
            )
        )
    result.sort(
        key=lambda value: (
            value["predicted_first_contact_time_s"],
            -min(
                value["height_margin_m"],
                value["workspace_margin_m"],
                value["geometry_clearance_margin_m"],
            ),
            value["angle_deg"],
        )
    )
    return result


def run(args: Any, env: dict[str, str]) -> dict[str, Any]:
    
    from .step_injection import load_injection_config

    configured = load_injection_config(args.injection_config)
    if configured.mode == "live-step-v1":
        return _run_step_preview(args, env, configured)
    from .cli import catalog, selected
    from .evaluator import EvidenceSession
    from .live_injection import LiveVelocityConfig
    from .native import NativeConfig, NativeRobot
    from .tape import TapeModel

    rows = selected(args)
    if len(rows) != 1:
        raise ValueError("LIVE_PHYSICS_CHECK_REQUIRES_EXACTLY_ONE_CASE")
    case, case_config = catalog(rows[0])
    injection = LiveVelocityConfig.load(args.injection_config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config_path = out / "case_config.json"
    write_json(config_path, case_config, exclusive=True)
    robot = NativeRobot(NativeConfig.load(config_path))
    evidence = None
    result: dict[str, Any] = {
        "schema": "pyrua-live-physics-check-v1",
        "scope": "real NativeRobot mechanism check; no model inference",
        "official_task_success_claimed": False,
        "case": case.as_dict(),
        "injection_config": str(args.injection_config.resolve()),
        "injection_config_sha256": digest(args.injection_config),
        "synthetic_action_z": float(args.live_action_z),
        "started_at": timestamp(),
    }
    try:
        robot.bind_primitives(model=TapeModel())
        evidence = EvidenceSession(robot, out / "evidence", live_config=injection)
        injector = evidence.session.injector
        before_query = _integration_inputs(robot)
        directions = feasible_directions(robot, injector)
        after_query = _integration_inputs(robot)
        result["candidate_query_side_effect_free"] = before_query == after_query
        result["feasible_directions"] = directions[:16]
        if not directions:
            result.update(
                status="FAIL",
                reason="NO_GEOMETRICALLY_FEASIBLE_MECHANISM_DIRECTION",
            )
        else:
            chosen = directions[0]
            direction = np.asarray(chosen["direction_xy"], dtype=float)
            action = np.r_[
                0.8 * direction,
                float(args.live_action_z),
                0.0,
                0.0,
                0.0,
                -1.0,
            ]
            steps = max(1, int(2.0 * robot.env.env.control_freq))
            for _ in range(steps):
                if robot.terminated:
                    break
                robot.step_raw(action)
            result["chosen_direction"] = chosen
            result["control_steps"] = steps
            result["sim_steps"] = robot.sim_steps
            summary = evidence.finish()
            evidence = None
            injection_result = summary.get("injection") or {}
            checks = {
                "placed": injection_result.get("placed") is True,
                "actual_contact": injection_result.get("actual_contact") is True,
                "finite_board": injection_result.get("board", {}).get("vertical")
                is True,
                "video_present": summary.get("video_status") == "PASS",
                "candidate_query_no_side_effects": result[
                    "candidate_query_side_effect_free"
                ],
            }
            result["checks"] = checks
            result["injection"] = injection_result
            result["status"] = "PASS" if all(checks.values()) else "FAIL"
            if result["status"] != "PASS":
                result["reason"] = [name for name, value in checks.items() if not value]
    except Exception as exc:
        result.update(
            status="ERROR",
            error_type=type(exc).__name__,
            error=str(exc)[:500],
        )
    finally:
        if evidence is not None:
            try:
                result["evidence_summary"] = evidence.finish()
            except Exception as exc:
                result["evidence_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        robot.shutdown()
        result["finished_at"] = timestamp()
        write_json(out / "LIVE_PHYSICS_CHECK.json", result)
    return result


def _run_step_preview(args, env, config):
    
    from .cli import catalog, selected
    from .native import NativeConfig, NativeRobot
    from .step_preview import StepPreview

    rows = selected(args)
    if len(rows) != 1:
        raise ValueError("LIVE_PHYSICS_CHECK_REQUIRES_EXACTLY_ONE_CASE")
    case, case_config = catalog(rows[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config_path = out / "case_config.json"
    write_json(config_path, case_config, exclusive=True)
    robot = NativeRobot(NativeConfig.load(config_path), headless=True)
    preview = None
    result = dict(
        schema="pyrua-live-step-physics-check-v1",
        case=case.as_dict(),
        injection_config=str(args.injection_config.resolve()),
        injection_config_sha256=digest(args.injection_config),
        started_at=timestamp(),
    )
    try:
        preview = StepPreview(
            robot,
            board_size=config.board_size_m,
        )
        action = np.asarray([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        snapshot = preview.capture()
        rollout = preview.rollout(action)
        preview.assert_main_unchanged(snapshot)
        before = robot.get_cartesian("arm").copy()
        robot.step_raw(action)
        actual = robot.get_cartesian("arm").copy()
        error = float(
            np.linalg.norm(actual - np.asarray(rollout.end_eef, float))
        )
        result.update(
            status="PASS" if error <= 1e-5 else "FAIL",
            checks=dict(
                main_unchanged=True,
                preview_substeps=len(rollout.substeps),
                preview_contacts=len(rollout.contacts),
                eef_error_m=error,
            ),
            before_eef=before.tolist(),
            actual_eef=actual.tolist(),
            preview_eef=rollout.end_eef,
        )
        if result["status"] != "PASS":
            result["reason"] = "PREVIEW_ACTUAL_EEF_MISMATCH"
    except Exception as exc:
        result.update(
            status="ERROR",
            error_type=type(exc).__name__,
            error=str(exc)[:500],
        )
    finally:
        if preview is not None:
            preview.close()
        robot.shutdown()
        result["finished_at"] = timestamp()
        write_json(out / "LIVE_STEP_PHYSICS_CHECK.json", result)
    return result
