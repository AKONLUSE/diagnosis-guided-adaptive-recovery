

from __future__ import annotations

from pathlib import Path
from typing import Any

from avoidance.config import DEFAULT_GMO_THRESHOLD

from .live_injection import LiveInjector, LiveVelocityConfig
from .common import read_json, write_json


class _StepEvidenceInjector:
    

    strict = False

    def __init__(self, runtime):
        self.runtime = runtime
        self.status = None

    @property
    def placed(self):
        return self.runtime.inserted

    @property
    def insertion_step(self):
        return self.runtime.insertion_step

    @property
    def first_contact_step(self):
        return self.runtime.first_contact_step

    @first_contact_step.setter
    def first_contact_step(self, value):
        self.runtime.first_contact_step = value

    def before_step(self, current):
        return None

    def summary(self):
        result = self.runtime.summary()
        if self.status is not None:
            result['status'] = self.status
        return result


DEFAULT_AVOIDANCE_CALIBRATIONS = {
    "libero_object": "/disk/shepherd/bridge_validated_code_20261020/runtime/calibrations/object.json",
    "libero_spatial": "/disk/shepherd/bridge_validated_code_20261020/runtime/calibrations/spatial_goal.json",
    "libero_goal": "/disk/shepherd/bridge_validated_code_20261020/runtime/calibrations/spatial_goal.json",
}


def live_child_environment(
    services_env: dict[str, str],
    config: dict[str, Any],
    *,
    guardian_recovery: bool,
    collision_recovery: bool = False,
    all_guardians: bool = False,
) -> dict[str, str]:
    
    if not isinstance(guardian_recovery, bool):
        raise TypeError("guardian_recovery must be bool")
    if not isinstance(collision_recovery, bool):
        raise TypeError("collision_recovery must be bool")
    if not isinstance(all_guardians, bool):
        raise TypeError("all_guardians must be bool")
    if all_guardians:
        guardian_recovery = collision_recovery = True
    if guardian_recovery and collision_recovery and not all_guardians:
        raise ValueError("guardian_recovery and collision_recovery are mutually exclusive")
    child_env = dict(
        services_env,
        GUARDIAN_ARM="1" if guardian_recovery else "0",
        AVOIDANCE_ARM="1" if collision_recovery else "0",
    )
    if guardian_recovery:
        table_z = float(config.get("table_z", 0.0))
        child_env["GUARDIAN_TABLE_Z"] = format(table_z, ".17g")
    else:
        child_env.pop("GUARDIAN_TABLE_Z", None)
    if collision_recovery:
        profile = str(
            config.get("_avoidance_calibration")
            or DEFAULT_AVOIDANCE_CALIBRATIONS[config["libero"]["suite"]]
        )
        if not Path(profile).is_file():
            raise FileNotFoundError(profile)
        child_env.update(
            AVOIDANCE_DETECTOR="gmo-v2",
            AVOIDANCE_PROFILE=profile,
            AVOIDANCE_CALIBRATION=profile,
            AVOIDANCE_CALIBRATION_SOURCE=profile,
            AVOIDANCE_GEOMETRY_SOURCE="rgbd",
            AVOIDANCE_ENDPOINT_TARGET_SOURCE="rgbd",
        )
        profile_doc = read_json(profile)
        if profile_doc.get("backend") == "pyrua-rpent":
            child_env.pop("PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION", None)
            child_env.pop("PYRUA_COLLISION_CALIBRATION_SOURCE", None)
            if profile_doc.get("development_only"):
                child_env["AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION"] = "1"
            else:
                child_env.pop("AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION", None)
        else:
            child_env["AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION"] = "1"
            child_env["PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION"] = "1"
            child_env["PYRUA_COLLISION_CALIBRATION_SOURCE"] = profile
        
        
        child_env["AVOIDANCE_GMO_THRESHOLD"] = str(DEFAULT_GMO_THRESHOLD)
        child_env.setdefault("AVOIDANCE_TASK_ENDPOINT", "1")
    else:
        for key in (
            "AVOIDANCE_DETECTOR",
            "AVOIDANCE_PROFILE",
            "AVOIDANCE_CALIBRATION",
            "AVOIDANCE_CALIBRATION_SOURCE",
            "AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION",
            "PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION",
            "PYRUA_COLLISION_CALIBRATION_SOURCE",
            "AVOIDANCE_GMO_THRESHOLD",
            "AVOIDANCE_ENDPOINT_TARGET_SOURCE",
            "AVOIDANCE_GEOMETRY_SOURCE",
        ):
            child_env.pop(key, None)
    return child_env


class LiveEvidenceRuntime:
    

    def __init__(
        self,
        robot: Any,
        out: str | Path,
        config: Any,
    ):
        from .vendor.encore.tools.floating_board_detection import DetectionRuntime

        self.out = Path(out)
        self.robot = robot
        self.config = config
        if getattr(config, "mode", None) == "live-step-v1":
            from .step_injection import StepInjectionRuntime

            self.runtime = DetectionRuntime(
                robot,
                self.out,
                injected=False,
                scenario=None,
                detector="xyz-v1",
                observe_only=True,
            )
            self.step_runtime = StepInjectionRuntime(
                robot,
                config,
                self.out,
                event=self.runtime.event,
            )
            self.injector = _StepEvidenceInjector(self.step_runtime)
            self.runtime.injector = self.injector
            self.runtime.injected = True
            self.runtime.live_injection = True
            self.runtime.recorder.injected = True
            self.runtime.event(
                "LIVE_STEP_EVIDENCE_BOUNDARY_ATTACHED",
                clean_runtime_bootstrap=True,
                injection_active=True,
                command_dependency=False,
            )
            robot.before_action = self.step_runtime.before_action
            robot.after_action = self.step_runtime.after_action
            return
        self.step_runtime = None
        self.runtime = DetectionRuntime(
            robot,
            self.out,
            injected=False,
            scenario=None,
            detector="xyz-v1",
            observe_only=True,
        )
        self.injector = LiveInjector(robot, config, self.out, self.runtime.event)
        self.runtime.injector = self.injector
        self.runtime.injected = True
        self.runtime.live_injection = True
        self.runtime.recorder.injected = True
        self.runtime.event(
            "LIVE_EVIDENCE_BOUNDARY_ATTACHED",
            clean_runtime_bootstrap=True,
            injection_active=True,
            command_dependency=False,
        )
        from .vendor.encore.tools.floating_board_detection import DirectionOnlyMonitor

        self.runtime.motion_monitor = lambda start, goal: DirectionOnlyMonitor(
            start, goal
        )
        self.runtime.detector_config = lambda: {
            "version": "live-velocity-v1-motion-only",
        }
        self.sim = robot.env.env.sim
        self._original_sim_step = self.sim.step
        self._sim_wrapped = True
        self._substep_checked = False
        self._original_record_step = self.runtime.record_step

        def record_step(initial: bool = False) -> None:
            self._original_record_step(initial=initial)
            if not self._substep_checked:
                self._record_live_contacts(
                    control_step=int(robot.sim_steps),
                    source="control_step_end",
                )
            self._substep_checked = False

        self.runtime.record_step = record_step

        def physics_step(*args: Any, **kwargs: Any) -> Any:
            result = self._original_sim_step(*args, **kwargs)
            if self.injector.placed:
                self._record_live_contacts(
                    control_step=int(robot.sim_steps) + 1,
                    source="physics_substep",
                )
                self._substep_checked = True
            return result

        self.sim.step = physics_step

    def _record_live_contacts(
        self,
        *,
        control_step: int,
        source: str,
    ) -> None:
        if not self.injector.placed:
            return
        from .vendor.encore.tools.floating_board_detours import scene_contacts

        contacts = [
            item
            for item in scene_contacts(self.robot, self.injector.held_bodies)
            if "encore_floating_board_fixture" in (item.get("bodies") or ())
        ]
        self.injector.observe_contacts(
            contacts,
            control_step=control_step,
            sim_time_s=float(self.sim.data.time),
            source=source,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.runtime, name)

    def finish(self) -> dict[str, Any]:
        if self.step_runtime is not None:
            step_summary = self.step_runtime.finish()
            result = self.runtime.finish()
            result["step_injection"] = step_summary
            return result
        if self._sim_wrapped:
            self.sim.step = self._original_sim_step
            self._sim_wrapped = False
        self.injector.finish()
        return self.runtime.finish()


def run_live_case(
    case: Any,
    config: dict[str, Any],
    out: str | Path,
    services: Any,
    injection_config: str | Path,
    *,
    guardian_recovery: bool = False,
    collision_recovery: bool = False,
    avoidance_calibration: str | Path | None = None,
    all_guardians: bool = False,
) -> dict[str, Any]:
    
    import os
    import subprocess
    from .common import digest, timestamp
    from .launcher import port
    from .vendor.encore.tools.floating_board_detection import read_rows

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    config_path = out / "config.json"
    write_json(config_path, config, exclusive=True)
    from .step_injection import load_injection_config
    live_config = load_injection_config(injection_config) if injection_config else None
    mode = live_config.mode if live_config is not None else "unified-disturbance-v1"
    if all_guardians:
        guardian_recovery = collision_recovery = True
    services.ensure()
    runtime_config = dict(config)
    runtime_config["_avoidance_calibration"] = (
        str(Path(avoidance_calibration).resolve()) if avoidance_calibration else None
    )
    child_env = live_child_environment(
        services.env,
        runtime_config,
        guardian_recovery=guardian_recovery,
        collision_recovery=collision_recovery,
        all_guardians=all_guardians,
    )
    if collision_recovery:
        child_env["AVOIDANCE_OUT"] = str((out / "collision_guardian").resolve())
        child_env["AVOIDANCE_ENDPOINT_OUT"] = str(
            (out / "collision_guardian" / "task_endpoint").resolve()
        )
        from .step_injection import load_injection_config
        injection = live_config
        if getattr(injection, "remove_after_crossing", False):
            child_env["AVOIDANCE_BOARD_REMOVE_AFTER_CROSSING"] = "1"
            child_env["AVOIDANCE_BOARD_CROSSING_CLEARANCE_M"] = str(injection.crossing_clearance_m)
        else:
            child_env.pop("AVOIDANCE_BOARD_REMOVE_AFTER_CROSSING", None)
            child_env.pop("AVOIDANCE_BOARD_CROSSING_CLEARANCE_M", None)
    port_number = port()
    environment_command = [
            services.args.python,
            "-m",
            "collision_guardian.env_server",
            "--config",
            str(config_path),
            "--out",
            str(out / "evidence"),
            "--gpu",
            str(services.args.gpu),
            "--port",
            str(port_number),
        ]
    if injection_config:
        environment_command += ["--injection-mode", mode, "--injection-config", str(Path(injection_config).resolve())]
    env_process = services.spawn(
        "live_env",
        environment_command,
        env=child_env,
    )
    endpoint = f"http://127.0.0.1:{port_number}"
    program = out / "execution_program.json"
    result: dict[str, Any] = {
        "schema": "pyrua-live-run-result-v1",
        "mode": mode,
        "case": case.as_dict(),
        "config": str(config_path.resolve()),
        "injection_config": str(Path(injection_config).resolve()) if injection_config else None,
        "injection_config_sha256": digest(injection_config) if injection_config else None,
        "recovery_mode": (
            "all-guardians" if all_guardians else "collision-guardian"
            if collision_recovery
            else "original-guardian"
            if guardian_recovery
            else "disabled"
        ),
        "avoidance_calibration": child_env.get("AVOIDANCE_PROFILE"),
        "status": "RUNNING",
        "started_at": timestamp(),
    }
    model = services.args.model or child_env.get("MODEL", "openai-chat:glm-5.3-flash")
    command = [
        services.args.python,
        "-m",
        "guardian_collision_rpent",
        "--record-program",
        str(program),
        "--env",
        "libero",
        "--libero-type",
        "standard",
        "--suite",
        case.suite,
        "--task",
        str(case.task),
        "--seed",
        str(case.seed),
        "--max-episode-steps",
        "10000",
        "--env-endpoint",
        endpoint,
        "--vla-endpoint",
        services.vla,
        "--sam3-endpoint",
        services.sam,
        "--planner",
        "api",
        "--model",
        model,
        "--base-url",
        child_env["OPENAI_BASE_URL"],
        "--max-turns",
        "40",
        "--max-tokens",
        "16384",
        "--output-dir",
        str(out / "agent"),
    ]
    try:
        services.wait(endpoint, env_process)
        if guardian_recovery:
            environment_file = out / "evidence" / ("live_environment.json" if live_config else "clean_environment.json")
            if environment_file.exists():
                child_env["GUARDIAN_TABLE_Z"] = str(read_json(environment_file)["table_z_m"])
            elif all_guardians:
                raise RuntimeError("UNIFIED_SUPPORT_HEIGHT_UNAVAILABLE")
        with (out / "agent_process.log").open("x") as log:
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parent.parent,
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        result["agent_returncode"] = completed.returncode
        result_path = out / "evidence" / "results.jsonl"
        if result_path.is_file():
            rows = read_rows(result_path)
            result["evidence"] = rows[-1] if rows else None
        result["status"] = (
            "COMPLETE"
            if completed.returncode == 0
            and isinstance(result.get("evidence"), dict)
            and result["evidence"].get("artifact_error") is None
            else "INCOMPLETE"
        )
    except Exception as exc:
        result.update(
            status="ERROR",
            error_type=type(exc).__name__,
            error=str(exc)[:500],
        )
    finally:
        if env_process.poll() is None:
            os.killpg(env_process.pid, 15)
            try:
                env_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(env_process.pid, 9)
                env_process.wait(timeout=5)
        result["finished_at"] = timestamp()
        write_json(out / "live_result.json", result)
    return result
