




from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

from .common import PACKAGE, Case, digest, identity, read_json, timestamp, write_json
from .jobs import (
    RunLock,
    append_jsonl,
    identity_alive,
    process_identity,
    terminate_identity,
)


PROTOCOL = "pyrua-gmo-clean30-v1"
SCHEMA = "pyrua-gmo-clean30-run-v1"
SUITE_ORDER = ("libero_spatial", "libero_object", "libero_goal")
FIXED_SPLIT = {
    "libero_spatial": {
        "fit": (0, 2, 3, 5, 6, 8, 9),
        "threshold": (1, 4, 7),
    },
    "libero_object": {
        "fit": (1, 2, 4, 5, 6, 7, 9),
        "threshold": (0, 3, 8),
    },
    "libero_goal": {
        "fit": (0, 1, 3, 4, 7, 8),
        "threshold": (2, 5, 6, 9),
    },
}
TERMINAL_JOB = {
    "CLEAN_SUCCEEDED",
    "CLEAN_TASK_FAILED",
    "CLEAN_INCOMPLETE",
    "INFRA_ERROR",
    "ARTIFACT_INVALID",
    "TIMEOUT",
}

CONTINUATION_SOURCE_ALLOWLIST = {
    "pyrua_avoidance_adapter/collision_guardian/calibration_collection.py",
    "pyrua_avoidance_adapter/collision_guardian/calibration_fit.py",
    "pyrua_avoidance_adapter/collision_guardian/tests/test_collection.py",
    "pyrua_avoidance_adapter/collision_guardian/tests/test_calibration_fit.py",
    "pyrua_avoidance_adapter/run_gmo_clean_calibration.py",
}
CONTINUATION_REFERENCE_FILES = (
    "motor_trace.npz",
    "motor_trace.meta.json",
    "gmo_nominal.xml",
    "calibration_contacts.jsonl",
    "calibration_contact_policy.json",
    "calibration_contact_summary.json",
    "COLLECTION_READY.json",
    "collection_finalization.json",
)


def case_id(suite: str, task: int, seed: int = 54) -> str:
    return f"{suite}__t{int(task):02d}__s{int(seed)}"


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def source_identity(package_root: Path | None = None) -> dict[str, Any]:
    
    from .generation import implementation_binding

    root = Path(package_root or PACKAGE.parents[1])
    status = _git(root, "status", "--porcelain")
    binding = implementation_binding()
    return dict(
        package_root=str(root.resolve()),
        adapter_root=str((root / "pyrua_avoidance_adapter").resolve()),
        source_commit=_git(root, "rev-parse", "HEAD"),
        source_dirty=bool(status),
        source_status=[row for row in status.splitlines() if row],
        implementation_binding=binding,
        implementation_sha256=binding["implementation_sha256"],
    )


def _libero_bddl_root(explicit: str | Path | None = None) -> Path:
    if explicit:
        root = Path(explicit).resolve()
    else:
        spec = importlib.util.find_spec("libero")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("LIBERO_PACKAGE_NOT_FOUND")
        root = Path(next(iter(spec.submodule_search_locations))) / "libero" / "bddl_files"
    if not root.is_dir():
        raise RuntimeError(f"LIBERO_BDDL_ROOT_NOT_FOUND:{root}")
    return root


def fixed_slots(bddl_root: str | Path | None = None, seed: int = 54) -> list[dict[str, Any]]:
    
    catalog = read_json(PACKAGE / "configs/task_catalog.json")
    root = _libero_bddl_root(bddl_root)
    rows: list[dict[str, Any]] = []
    for suite in SUITE_ORDER:
        suite_rows = [row for row in catalog if row.get("suite") == suite]
        if len(suite_rows) != 10:
            raise RuntimeError(f"TASK_CATALOG_COUNT_MISMATCH:{suite}")
        for task, row in enumerate(suite_rows):
            matches = sorted((root / suite).rglob(row["bddl"]))
            if len(matches) != 1:
                raise RuntimeError(
                    f"TASK_CATALOG_MAPPING_MISMATCH:{suite}:{task}:{row['bddl']}"
                )
            rows.append(
                dict(
                    case_id=case_id(suite, task, seed),
                    suite=suite,
                    task=task,
                    seed=int(seed),
                    episode_group=f"{suite}/task{task}/seed{seed}",
                    cell=row["cell"],
                    language=row["language"],
                    bddl=str(matches[0].resolve()),
                    split=(
                        "fit"
                        if task in FIXED_SPLIT[suite]["fit"]
                        else "threshold"
                    ),
                )
            )
    if len(rows) != 30 or len({row["case_id"] for row in rows}) != 30:
        raise RuntimeError("CLEAN30_MATRIX_INVALID")
    return rows


def split_document(slots: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, list[str]]] = {}
    for suite in SUITE_ORDER:
        groups[suite] = {"fit": [], "threshold": []}
        for slot in slots:
            if slot["suite"] == suite:
                groups[suite][slot["split"]].append(slot["case_id"])
    return dict(
        schema="pyrua-gmo-clean30-split-v1",
        protocol=PROTOCOL,
        fixed_before_results=True,
        fit_episode_count=20,
        threshold_episode_count=10,
        groups=groups,
        policy=(
            "threshold episodes select background thresholds only; they are "
            "not an independent generalization test"
        ),
    )


def collection_config(slot: dict[str, Any], *, horizon: int = 10000) -> dict[str, Any]:
    cfg = dict(
        libero=dict(
            suite=slot["suite"],
            task_id=int(slot["task"]),
            bddl_file=slot["bddl"],
            seed=int(slot["seed"]),
            episode=int(slot["seed"]),
            task_order_index=0,
            horizon=int(horizon),
            language=slot["language"],
            init_states_file=None,
            guardian_overhead=True,
            record_every=0,
        ),
        table_z=0.0,
        safety=dict(
            workspace_x=[-0.45, 0.45],
            workspace_y=[-0.45, 0.45],
            workspace_z=[-0.02, 1.30],
            guardian_enforce_workspace_upper_bound=False,
        ),
        episode_boundary_owner="worker",
        collection=dict(
            protocol=PROTOCOL,
            seed=int(slot["seed"]),
            episode_group=slot["episode_group"],
            split=slot["split"],
            collect_motor=True,
            injection_enabled=False,
            recovery_enabled=False,
            board_parked=True,
        ),
        dependencies={},
    )
    if os.environ.get("LIBERO_ROBOT_BASE"):
        cfg["libero"]["robots"] = [os.environ["LIBERO_ROBOT_BASE"]]
    return cfg


def _attempt_dir(reference_root: Path, slot: dict[str, Any]) -> Path:
    return (
        Path(reference_root)
        / slot["suite"]
        / f"t{int(slot['task']):02d}"
        / f"s{int(slot['seed'])}"
        / "attempt_001"
    )


def _progress_path(attempt: Path) -> Path:
    return Path(attempt) / "reference" / "collection_progress.json"


class StateStore:
    

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.lock = threading.RLock()

    @contextmanager
    def _locked(self):
        with self.lock:
            value = read_json(self.path) if self.path.is_file() else {}
            yield value
            value["updated_at"] = timestamp()
            write_json(self.path, value)

    def update(self, **values: Any) -> dict[str, Any]:
        with self._locked() as state:
            state.update(values)
            return dict(state)

    def update_slot(self, slot_id: str, **values: Any) -> dict[str, Any]:
        with self._locked() as state:
            state.setdefault("slots", {}).setdefault(slot_id, {}).update(values)
            state["slots"][slot_id]["updated_at"] = timestamp()
            return dict(state["slots"][slot_id])

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return read_json(self.path) if self.path.is_file() else {}


class ContactAuditor:
    

    POLICY = dict(
        schema="pyrua-gmo-contact-annotation-policy-v2",
        anomaly_pre_padding_s=0.010,
        anomaly_post_padding_s=0.250,
        force_threshold_n=0.1,
        boundary="after_physics_substep",
        notes=(
            "GT contacts are offline labels only and never feed the online GMO "
            "observer or alarm."
        ),
    )

    def __init__(
        self,
        robot: Any,
        path: str | Path,
        *,
        flush_every: int = 200,
    ):
        self.robot = robot
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("a")
        self.flush_every = max(1, int(flush_every))
        self.samples = 0
        self.contacts = 0
        self._last_time = None
        self._closed = False
        self._class_counts: dict[str, int] = {}
        self._last_flush = time.monotonic()
        self._prepare_identity()
        write_json(
            self.path.with_name("calibration_contact_policy.json"),
            self.POLICY,
        )

    def _prepare_identity(self) -> None:
        inner = self.robot.env.env
        model = inner.sim.model
        self._model = model
        self._movable = {
            int(model.jnt_bodyid[index])
            for index in range(int(model.njnt))
            if int(model.jnt_type[index]) == 0
        }
        self._object_entities = {
            int(body): str(name)
            for name, body in getattr(inner, "obj_body_id", {}).items()
        }
        goal = (getattr(inner, "parsed_problem", None) or {}).get(
            "goal_state", []
        )
        from .gt_state import goal_entities

        self._source_entities = goal_entities(goal, "source")

    def _ancestors(self, body: int):
        while body > 0:
            yield body
            parent = int(self._model.body_parentid[body])
            if parent == body:
                break
            body = parent

    def _entity(self, body: int) -> str | None:
        for parent in self._ancestors(body):
            if parent in self._object_entities:
                return self._object_entities[parent]
        return None

    def _root(self, body: int) -> int | None:
        return next(
            (parent for parent in self._ancestors(body) if parent in self._movable),
            None,
        )

    def _classify(
        self,
        names: list[str],
        bodies: list[int],
        held: set[int],
    ) -> str:
        robot = [name.startswith(("robot0", "gripper0")) for name in names]
        gripper = [name.startswith("gripper0") for name in names]
        if all(robot):
            return "gripper_internal" if all(gripper) else "arm_self"
        if any(robot) and not all(robot):
            robot_index = robot.index(True)
            other = bodies[1 - robot_index]
            root = self._root(other)
            entity = self._entity(other)
            if gripper[robot_index] and entity in self._source_entities:
                return "gripper_target"
            if not gripper[robot_index]:
                return "arm_scene"
            if root is not None and root in held:
                return "held_scene_contact"
            return "gripper_scene"
        return "unknown"

    def observe(self) -> None:
        if self._closed:
            return
        import mujoco

        sim = self.robot.env.env.sim
        model, data = sim.model, sim.data
        now = float(data.time)
        if self._last_time is not None and now <= self._last_time + 1e-12:
            return
        self._last_time = now
        self.samples += 1
        from .gt_state import grasp_state

        held_names = set(grasp_state(self.robot).get("bodies") or ())
        held = {
            int(model.body_name2id(name))
            for name in held_names
            if model.body_name2id(name) >= 0
        }
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            if int(contact.efc_address) < 0:
                continue
            geom_ids = [int(contact.geom1), int(contact.geom2)]
            bodies = [int(model.geom_bodyid[geom]) for geom in geom_ids]
            names = [model.body(body).name or "world" for body in bodies]
            relevant = (
                any(name.startswith(("robot0", "gripper0")) for name in names)
                or any(self._root(body) in held for body in bodies)
            )
            if not relevant:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model._model, data._data, index, force)
            category = self._classify(names, bodies, held)
            row = dict(
                schema="pyrua-gmo-contact-v1",
                sim_time_s=now,
                control_step=int(getattr(self.robot, "sim_steps", 0)),
                contact_index=index,
                boundary="after_physics_substep",
                bodies=names,
                body_ids=bodies,
                geom_ids=geom_ids,
                geom_names=[
                    model.geom(geom).name or "" for geom in geom_ids
                ],
                distance_m=float(contact.dist),
                force_n=abs(float(force[0])),
                contact_class=category,
                held_bodies=sorted(held_names),
            )
            self._stream.write(
                json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
            )
            self.contacts += 1
            self._class_counts[category] = self._class_counts.get(category, 0) + 1
            if self.contacts % self.flush_every == 0:
                self._flush()
        if time.monotonic() - self._last_flush >= 0.25:
            self._flush()

    def _flush(self) -> None:
        if self._closed:
            return
        self._stream.flush()
        self._last_flush = time.monotonic()

    def close(self) -> dict[str, Any]:
        if not self._closed:
            self._stream.flush()
            os.fsync(self._stream.fileno())
            self._stream.close()
            self._closed = True
        summary = dict(
            schema="pyrua-gmo-contact-audit-summary-v1",
            samples=self.samples,
            contact_rows=self.contacts,
            class_counts=dict(sorted(self._class_counts.items())),
            policy_sha256=identity(self.POLICY),
        )
        write_json(self.path.with_name("calibration_contact_summary.json"), summary)
        return summary


class CollectionFinalizer:
    

    def __init__(
        self,
        *,
        robot: Any,
        out: str | Path,
        cfg: Any,
        motor: Any,
        auditor: ContactAuditor,
        protocol: str,
        source_commit: str,
        implementation_sha256: str,
    ):
        self.robot = robot
        self.out = Path(out)
        self.cfg = cfg
        self.motor = motor
        self.auditor = auditor
        self.protocol = protocol
        self.source_commit = source_commit
        self.implementation_sha256 = implementation_sha256
        self._lock = threading.RLock()
        self._motor_result = None
        self._result = None
        self._complete = False
        self._invalidated = False
        self._progress_count = 0

    @staticmethod
    def _value(value: Any, key: str) -> Any:
        if isinstance(value, dict):
            return value[key]
        return getattr(value, key)

    def progress(self, sample: dict[str, Any]) -> None:
        count = int(sample.get("sample_count", 0))
        if count == self._progress_count and self._result is None:
            return
        self._progress_count = count
        write_json(
            self.out / "collection_progress.json",
            dict(
                schema="pyrua-gmo-collection-progress-v1",
                status=("RUNNING" if self._result is None else
                        "COMPLETE" if self._complete else "PARTIAL"),
                sample_count=count,
                sim_steps=int(getattr(self.robot, "sim_steps", 0)),
                sim_time_s=float(sample.get("sim_time_s", 0.0)),
                heartbeat=timestamp(),
            ),
        )

    def _inspect_trace(self) -> dict[str, Any]:
        path = self.out / "motor_trace.npz"
        if not path.is_file():
            return dict(valid=False, reason="MOTOR_TRACE_MISSING", samples=0)
        try:
            with np.load(path, allow_pickle=False) as trace:
                required = ("time_s", "q", "dq", "torque_nm", "residual_nm", "phase")
                missing = [name for name in required if name not in trace]
                if missing:
                    return dict(
                        valid=False,
                        reason="MOTOR_TRACE_ARRAYS_MISSING:" + ",".join(missing),
                        samples=0,
                    )
                residual = np.asarray(trace["residual_nm"])
                arrays = {
                    name: np.asarray(trace[name])
                    for name in ("time_s", "q", "dq", "torque_nm", "phase")
                }
                count = int(arrays["time_s"].size)
                finite = bool(
                    np.isfinite(residual).all()
                    and all(
                        np.isfinite(arrays[name]).all()
                        for name in ("time_s", "q", "dq", "torque_nm")
                    )
                )
                dimensions = bool(
                    residual.ndim == 2
                    and residual.shape[0] == count
                    and residual.shape[1] == 7
                    and arrays["q"].ndim == 2
                    and arrays["q"].shape[0] == count
                    and arrays["dq"].shape == arrays["q"].shape
                    and arrays["torque_nm"].ndim == 2
                    and arrays["torque_nm"].shape == residual.shape
                    and arrays["phase"].shape == (count,)
                )
                return dict(
                    valid=bool(count > 0 and finite and dimensions),
                    reason=None if count > 0 and finite and dimensions else (
                        "MOTOR_TRACE_NONFINITE"
                        if not finite
                        else "MOTOR_TRACE_DIMENSIONS"
                        if not dimensions
                        else "MOTOR_TRACE_EMPTY"
                    ),
                    samples=count,
                )
        except Exception as exc:
            return dict(
                valid=False,
                reason=f"MOTOR_TRACE_INVALID:{type(exc).__name__}:{str(exc)[:160]}",
                samples=0,
            )

    def finalize(
        self,
        *,
        complete: bool,
        reason: str | None = None,
        invalidate: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self._invalidated:
                return dict(self._result)
            if self._result is not None and invalidate and not complete:
                
                
                
                meta = dict(self._result, collection_complete=False,
                            collection_status="PARTIAL", data_usable=False,
                            partial_reason=reason, finalized_at=timestamp())
                self._result, self._complete = meta, False
                self._invalidated = True
                write_json(self.out / "motor_trace.meta.json", meta)
                write_json(self.out / "collection_finalization.json", dict(
                    schema="pyrua-gmo-collection-finalization-v1",
                    complete=False, data_usable=False, reason=reason,
                    finalized_at=meta["finalized_at"],
                ))
                (self.out / "COLLECTION_READY.json").unlink(missing_ok=True)
                progress = _read_progress(self.out / "collection_progress.json") or {}
                write_json(self.out / "collection_progress.json", dict(
                    progress, status="PARTIAL", heartbeat=timestamp(),
                ))
                return dict(meta)
            if self._result is not None and (self._complete or not complete):
                return dict(self._result)
            if self._motor_result is None:
                self._motor_result = self.motor.close()
            contact_summary = self.auditor.close()
            trace = self._inspect_trace()
            nominal_sha = str(self._motor_result["nominal_sha256"])
            data_usable = bool(complete and trace["valid"])
            self._complete = bool(complete)
            libero = self._value(self.cfg, "libero")
            suite = self._value(libero, "suite")
            task = int(self._value(libero, "task_id"))
            seed = int(self._value(libero, "seed"))
            meta = dict(
                schema="pyrua-gmo-collection-v2",
                backend="pyrua-rpent",
                protocol=self.protocol,
                suite=suite,
                task=task,
                seed=seed,
                episode_group=f"{suite}/task{task}/seed{seed}",
                clean=True,
                injection_enabled=False,
                legacy_recovery_enabled=False,
                collision_recovery_enabled=False,
                recovery_enabled=False,
                board_parked=True,
                active_events=0,
                collection_complete=bool(complete),
                collection_status="COMPLETE" if complete else "PARTIAL",
                partial_reason=reason,
                nominal_sha256=nominal_sha,
                nominal_xml_file="gmo_nominal.xml",
                source_commit=self.source_commit,
                implementation_sha256=self.implementation_sha256,
                sample_boundary="after_controller_before_physics",
                contact_audit_boundary="after_physics_substep",
                sample_count=int(trace["samples"]),
                trace_validation=trace,
                contact_summary=contact_summary,
                data_usable=data_usable,
                finalized_at=timestamp(),
            )
            write_json(self.out / "motor_trace.meta.json", meta)
            self._result = meta
            self._invalidated = bool(invalidate and not complete)
            self.progress(
                dict(
                    sample_count=int(trace["samples"]),
                    sim_time_s=float(getattr(self.robot.env.env.sim.data, "time", 0.0)),
                )
            )
            write_json(
                self.out / "collection_finalization.json",
                dict(
                    schema="pyrua-gmo-collection-finalization-v1",
                    complete=bool(complete),
                    data_usable=data_usable,
                    reason=reason,
                    finalized_at=meta["finalized_at"],
                ),
            )
            if data_usable:
                write_json(
                    self.out / "COLLECTION_READY.json",
                    dict(
                        schema="pyrua-gmo-collection-ready-v1",
                        motor_trace="motor_trace.npz",
                        motor_trace_sha256=digest(self.out / "motor_trace.npz"),
                        meta_sha256=digest(self.out / "motor_trace.meta.json"),
                        nominal_sha256=nominal_sha,
                        sample_count=int(trace["samples"]),
                        protocol=self.protocol,
                        published_at=timestamp(),
                    ),
                )
            return dict(meta)


def plan_run(run_root: str | Path, args: argparse.Namespace) -> dict[str, Any]:
    
    from .gpu import physical_index

    run_root = Path(run_root).resolve()
    physical_index(args.gpu)
    if int(args.seed) != 54:
        raise ValueError("clean30 protocol requires seed 54")
    if int(args.workers) != 4:
        raise ValueError("clean30 protocol requires four workers")
    if run_root.exists():
        raise FileExistsError(f"run directory already exists: {run_root}")
    slots = fixed_slots(getattr(args, "libero_root", None), seed=int(args.seed))
    source = source_identity()
    if source["source_dirty"]:
        raise RuntimeError(
            "COLLECTION_SOURCE_TREE_DIRTY; commit P0a before planning"
        )
    run_root.mkdir(parents=True)
    (run_root / "background").mkdir()
    (run_root / "profiles").mkdir()
    split = split_document(slots)
    write_json(run_root / "split.json", split)
    manifest = dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        created_at=timestamp(),
        run_root=str(run_root),
        source=source,
        seed=int(args.seed),
        workers=int(args.workers),
        max_environments=int(args.workers),
        physical_gpu=int(args.gpu),
        gpu_zero_reserved=True,
        horizon=10000,
        agent_max_turns=40,
        episode_timeout_s=2400,
        max_retries=0,
        
        
        python=str(Path(args.python).absolute()),
        robosuite_root=str(Path(args.robosuite_root).resolve()),
        planner_env=(
            str(Path(args.planner_env).resolve())
            if getattr(args, "planner_env", None)
            else None
        ),
        model=args.model,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        vla_endpoint=args.vla_endpoint,
        sam3_endpoint=args.sam3_endpoint,
        vla_checkpoint=str(Path(args.vla_checkpoint).resolve()),
        sam3_checkpoint=str(Path(args.sam3_checkpoint).resolve()),
        split_sha256=digest(run_root / "split.json"),
        slots=slots,
        credential_values_recorded=False,
        environment_values_recorded=False,
    )
    write_json(run_root / "manifest.json", manifest)
    state = dict(
        schema="pyrua-gmo-clean30-state-v1",
        status="PLANNED",
        created_at=timestamp(),
        updated_at=timestamp(),
        planned=len(slots),
        completed=0,
        data_usable=0,
        active=[],
        supervisor=None,
        services=None,
        slots={
            slot["case_id"]: dict(
                state="PENDING",
                suite=slot["suite"],
                task=slot["task"],
                seed=slot["seed"],
                split=slot["split"],
                attempt_dir=str(
                    _attempt_dir(run_root / "clean_references", slot)
                ),
                progress_path=str(
                    _progress_path(
                        _attempt_dir(run_root / "clean_references", slot)
                    )
                ),
            )
            for slot in slots
        },
    )
    write_json(run_root / "state.json", state)
    return dict(
        ok=True,
        out=str(run_root),
        planned=len(slots),
        fit=sum(slot["split"] == "fit" for slot in slots),
        threshold=sum(slot["split"] == "threshold" for slot in slots),
        source_commit=source["source_commit"],
        implementation_sha256=source["implementation_sha256"],
        simulation_started=False,
        gpu_probe_performed=False,
        model_request_performed=False,
    )


def _continuation_source_change_allowed(
    parent_commit: str, current: dict[str, Any]
) -> tuple[bool, list[str]]:
    commit = str(current["source_commit"])
    if parent_commit == commit:
        return True, []
    root = Path(current["package_root"])
    check = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", parent_commit, commit],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        return False, []
    changed = [
        row
        for row in _git(root, "diff", "--name-only", parent_commit, commit).splitlines()
        if row
    ]
    return changed and set(changed).issubset(CONTINUATION_SOURCE_ALLOWLIST), changed


def _validate_continuation_parent(
    parent_root: Path,
    parent_manifest: dict[str, Any],
    parent_state: dict[str, Any],
    current_source: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, str]]:
    if parent_manifest.get("protocol") != PROTOCOL:
        raise RuntimeError("CONTINUATION_PARENT_PROTOCOL_MISMATCH")
    if parent_manifest.get("schema") != SCHEMA:
        raise RuntimeError("CONTINUATION_PARENT_SCHEMA_MISMATCH")
    if parent_state.get("status") != "COMPLETE":
        raise RuntimeError("CONTINUATION_PARENT_NOT_COMPLETE")
    if identity_alive(parent_state.get("supervisor")):
        raise RuntimeError("CONTINUATION_PARENT_SUPERVISOR_ACTIVE")
    done = read_json(parent_root / "COLLECTION_DONE.json")
    if done.get("completed") != 30 or done.get("status") != "COMPLETE":
        raise RuntimeError("CONTINUATION_PARENT_DONE_CONTRACT_INVALID")
    if digest(parent_root / "split.json") != parent_manifest.get("split_sha256"):
        raise RuntimeError("CONTINUATION_PARENT_SPLIT_CHANGED")
    allowed, changed = _continuation_source_change_allowed(
        str(parent_manifest["source"]["source_commit"]), current_source
    )
    if not allowed:
        raise RuntimeError("CONTINUATION_SOURCE_CHANGE_NOT_ALLOWED")

    inherited: list[str] = []
    retry: list[str] = []
    provenance: dict[str, str] = {}
    for slot in parent_manifest["slots"]:
        slot_id = slot["case_id"]
        row = (parent_state.get("slots") or {}).get(slot_id)
        if row is None or row.get("state") not in TERMINAL_JOB:
            raise RuntimeError("CONTINUATION_PARENT_SLOT_NOT_TERMINAL:" + slot_id)
        if row.get("data_usable"):
            reference = Path(row.get("reference") or "")
            if not reference.is_dir():
                raise RuntimeError("CONTINUATION_REFERENCE_MISSING:" + slot_id)
            meta = read_json(reference / "motor_trace.meta.json")
            ready = read_json(reference / "COLLECTION_READY.json")
            if not (
                meta.get("protocol") == PROTOCOL
                and meta.get("backend") == "pyrua-rpent"
                and meta.get("clean") is True
                and meta.get("collection_complete") is True
                and meta.get("data_usable") is True
                and meta.get("suite") == slot["suite"]
                and int(meta.get("task", -1)) == int(slot["task"])
                and int(meta.get("seed", -1)) == int(slot["seed"])
                and meta.get("source_commit")
                == parent_manifest["source"]["source_commit"]
            ):
                raise RuntimeError("CONTINUATION_METADATA_MISMATCH:" + slot_id)
            if digest(reference / "motor_trace.npz") != ready.get(
                "motor_trace_sha256"
            ) or digest(reference / "motor_trace.meta.json") != ready.get(
                "meta_sha256"
            ):
                raise RuntimeError("CONTINUATION_ARTIFACT_HASH_MISMATCH:" + slot_id)
            if digest(reference / "gmo_nominal.xml") != meta.get("nominal_sha256"):
                raise RuntimeError("CONTINUATION_NOMINAL_HASH_MISMATCH:" + slot_id)
            if not (reference / "calibration_contacts.jsonl").is_file():
                raise RuntimeError("CONTINUATION_CONTACT_AUDIT_MISSING:" + slot_id)
            from .clean_validation import infra_evidence, is_infrastructure_error

            if is_infrastructure_error(infra_evidence(reference.parent)):
                raise RuntimeError("CONTINUATION_INHERITED_INFRA_ERROR:" + slot_id)
            inherited.append(slot_id)
            provenance[slot_id] = str(reference.resolve())
        elif row.get("state") == "INFRA_ERROR":
            retry.append(slot_id)
        else:
            raise RuntimeError(
                "CONTINUATION_ONLY_INFRA_ERROR_MAY_BE_RETRIED:" + slot_id
            )
    if len(inherited) + len(retry) != 30 or not retry:
        raise RuntimeError("CONTINUATION_PARENT_SLOT_CONTRACT_INVALID")
    return inherited, retry, provenance


def _copy_continuation_reference(
    source_reference: Path, destination_reference: Path, slot_id: str
) -> dict[str, str]:
    destination_reference.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    for name in CONTINUATION_REFERENCE_FILES:
        source = source_reference / name
        if not source.is_file():
            raise RuntimeError("CONTINUATION_REQUIRED_FILE_MISSING:" + slot_id + ":" + name)
        destination = destination_reference / name
        shutil.copyfile(source, destination)
        if digest(source) != digest(destination):
            raise RuntimeError("CONTINUATION_COPY_HASH_MISMATCH:" + slot_id + ":" + name)
        hashes[name] = digest(destination)
    return hashes


def plan_continuation_run(
    run_root: str | Path,
    parent_root: str | Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    
    from .gpu import physical_index

    run_root = Path(run_root).resolve()
    parent_root = Path(parent_root).resolve()
    physical_index(args.gpu)
    if int(args.seed) != 54:
        raise ValueError("clean30 protocol requires seed 54")
    if int(args.workers) != 4:
        raise ValueError("clean30 protocol requires four workers")
    if run_root.exists():
        raise FileExistsError(f"continuation directory already exists: {run_root}")

    parent_manifest = read_json(parent_root / "manifest.json")
    parent_state = read_json(parent_root / "state.json")
    current_source = source_identity()
    if current_source["source_dirty"]:
        raise RuntimeError("COLLECTION_SOURCE_TREE_DIRTY; commit continuation support first")
    inherited_ids, retry_ids, parent_references = _validate_continuation_parent(
        parent_root, parent_manifest, parent_state, current_source
    )
    compatibility = (
        "seed",
        "model",
        "planner_env",
        "python",
        "robosuite_root",
        "vla_checkpoint",
        "sam3_checkpoint",
    )
    for key in compatibility:
        parent_value = parent_manifest.get(key)
        value = (
            str(Path(getattr(args, key)).absolute())
            if key == "python"
            else str(Path(getattr(args, key)).resolve())
            if key in (
                "planner_env",
                "robosuite_root",
                "vla_checkpoint",
                "sam3_checkpoint",
            )
            else getattr(args, key)
        )
        if parent_value != value:
            raise RuntimeError("CONTINUATION_IDENTITY_MISMATCH:" + key)
    if parent_manifest.get("base_url") != os.environ.get("OPENAI_BASE_URL"):
        raise RuntimeError("CONTINUATION_BASE_URL_MISMATCH")

    slots = fixed_slots(getattr(args, "libero_root", None), seed=int(args.seed))
    parent_by_id = {row["case_id"]: row for row in parent_manifest["slots"]}
    for slot in slots:
        parent = parent_by_id[slot["case_id"]]
        comparable = ("suite", "task", "seed", "cell", "language", "split")
        if any(slot[key] != parent[key] for key in comparable):
            raise RuntimeError("CONTINUATION_SLOT_PLAN_MISMATCH:" + slot["case_id"])
        if digest(slot["bddl"]) != digest(parent["bddl"]):
            raise RuntimeError("CONTINUATION_BDDL_HASH_MISMATCH:" + slot["case_id"])

    run_root.mkdir(parents=True)
    (run_root / "background").mkdir()
    (run_root / "profiles").mkdir()
    shutil.copyfile(parent_root / "split.json", run_root / "split.json")
    source_change = _continuation_source_change_allowed(
        str(parent_manifest["source"]["source_commit"]), current_source
    )
    manifest = dict(
        schema=SCHEMA,
        protocol=PROTOCOL,
        created_at=timestamp(),
        run_root=str(run_root),
        source=current_source,
        seed=int(args.seed),
        workers=int(args.workers),
        max_environments=int(args.workers),
        physical_gpu=int(args.gpu),
        gpu_zero_reserved=True,
        horizon=10000,
        agent_max_turns=40,
        episode_timeout_s=2400,
        max_retries=0,
        python=str(Path(args.python).absolute()),
        robosuite_root=str(Path(args.robosuite_root).resolve()),
        planner_env=(
            str(Path(args.planner_env).resolve())
            if getattr(args, "planner_env", None)
            else None
        ),
        model=args.model,
        base_url=os.environ.get("OPENAI_BASE_URL"),
        vla_endpoint=args.vla_endpoint,
        sam3_endpoint=args.sam3_endpoint,
        vla_checkpoint=str(Path(args.vla_checkpoint).resolve()),
        sam3_checkpoint=str(Path(args.sam3_checkpoint).resolve()),
        split_sha256=digest(run_root / "split.json"),
        slots=slots,
        credential_values_recorded=False,
        environment_values_recorded=False,
        continuation=dict(
            schema="pyrua-gmo-clean30-continuation-v1",
            parent_run_root=str(parent_root),
            parent_manifest_sha256=digest(parent_root / "manifest.json"),
            parent_state_sha256=digest(parent_root / "state.json"),
            parent_split_sha256=digest(parent_root / "split.json"),
            parent_collection_done_sha256=digest(parent_root / "COLLECTION_DONE.json"),
            parent_source=parent_manifest["source"],
            inherited_case_ids=sorted(inherited_ids),
            retry_case_ids=sorted(retry_ids),
            source_change_allowed=True,
            source_change_files=source_change[1],
            policy="inherit every data_usable slot; retry only INFRA_ERROR slots",
        ),
    )
    write_json(run_root / "manifest.json", manifest)

    state_slots: dict[str, dict[str, Any]] = {}
    artifact_provenance: dict[str, dict[str, Any]] = {}
    inherited_set = set(inherited_ids)
    for slot in slots:
        slot_id = slot["case_id"]
        attempt = _attempt_dir(run_root / "clean_references", slot)
        base = dict(
            state="PENDING",
            suite=slot["suite"],
            task=slot["task"],
            seed=slot["seed"],
            split=slot["split"],
            attempt_dir=str(attempt),
            progress_path=str(_progress_path(attempt)),
        )
        if slot_id in inherited_set:
            parent_row = parent_state["slots"][slot_id]
            source_reference = Path(parent_references[slot_id])
            copied = _copy_continuation_reference(
                source_reference, attempt / "reference", slot_id
            )
            if (source_reference.parent / "clean_result.json").is_file():
                shutil.copyfile(
                    source_reference.parent / "clean_result.json",
                    attempt / "clean_result.json",
                )
            copied_attempt_files = {}
            agent_log = source_reference.parent / "agent_process.log"
            if agent_log.is_file():
                shutil.copyfile(agent_log, attempt / "agent_process.log")
                copied_attempt_files["agent_process.log"] = digest(
                    attempt / "agent_process.log"
                )
            child_reference = attempt / "reference"
            base.update(
                state=parent_row["state"],
                inherited_at=timestamp(),
                inherited_parent_attempt=str(source_reference.parent.resolve()),
                inherited_parent_reference=str(source_reference.resolve()),
                reference=str(child_reference),
                pointer=parent_row.get("pointer"),
                benchmark_success=parent_row.get("benchmark_success"),
                collection_complete=True,
                data_usable=True,
                sample_count=parent_row.get("sample_count"),
                nominal_sha256=parent_row.get("nominal_sha256"),
            )
            artifact_provenance[slot_id] = dict(
                parent_reference=str(source_reference.resolve()),
                copied_files=copied,
                copied_attempt_files=copied_attempt_files,
            )
        state_slots[slot_id] = base

    state = dict(
        schema="pyrua-gmo-clean30-state-v1",
        status="PLANNED",
        created_at=timestamp(),
        updated_at=timestamp(),
        planned=len(slots),
        completed=len(inherited_ids),
        data_usable=len(inherited_ids),
        active=[],
        supervisor=None,
        services=None,
        slots=state_slots,
        continuation=manifest["continuation"],
    )
    write_json(run_root / "state.json", state)
    write_json(
        run_root / "CONTINUATION_ARTIFACT_PROVENANCE.json",
        dict(
            schema="pyrua-gmo-clean30-continuation-artifacts-v1",
            parent_run_root=str(parent_root),
            slots=artifact_provenance,
        ),
    )
    return dict(
        ok=True,
        out=str(run_root),
        parent=str(parent_root),
        planned=len(slots),
        inherited=len(inherited_ids),
        retry=sorted(retry_ids),
        source_commit=current_source["source_commit"],
        parent_source_commit=parent_manifest["source"]["source_commit"],
        implementation_sha256=current_source["implementation_sha256"],
        simulation_started=False,
        gpu_probe_performed=False,
        model_request_performed=False,
    )


def _verify_planned_source(run_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    current = source_identity(Path(manifest["source"]["package_root"]))
    if current["source_dirty"]:
        raise RuntimeError("COLLECTION_SOURCE_TREE_DIRTY")
    if current["source_commit"] != manifest["source"]["source_commit"]:
        raise RuntimeError("COLLECTION_SOURCE_COMMIT_CHANGED")
    if current["implementation_sha256"] != manifest["source"]["implementation_sha256"]:
        raise RuntimeError("COLLECTION_IMPLEMENTATION_CHANGED")
    if Path(manifest["source"]["adapter_root"]).resolve() != PACKAGE.parent.resolve():
        raise RuntimeError("COLLECTION_MUST_RUN_FROM_PINNED_WORKTREE")
    if digest(run_root / "split.json") != manifest["split_sha256"]:
        raise RuntimeError("COLLECTION_SPLIT_CHANGED")
    return current


def _service_args(manifest: dict[str, Any]) -> argparse.Namespace:
    return argparse.Namespace(
        action="record",
        python=manifest["python"],
        gpu=int(manifest["physical_gpu"]),
        planner_env=manifest.get("planner_env"),
        robosuite_root=manifest["robosuite_root"],
        vla_endpoint=manifest.get("vla_endpoint"),
        sam3_endpoint=manifest.get("sam3_endpoint"),
        vla_checkpoint=manifest["vla_checkpoint"],
        sam3_checkpoint=manifest["sam3_checkpoint"],
        model=manifest["model"],
    )


def _supervisor_environment(
    manifest: dict[str, Any],
    *,
    verify_gpu: bool,
) -> dict[str, str]:
    from .launcher import runtime_environment

    env = runtime_environment(
        _service_args(manifest),
        verify_gpu=verify_gpu,
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            manifest["robosuite_root"],
            manifest["source"]["adapter_root"],
            manifest["source"]["package_root"] + "/rpent",
            manifest["source"]["package_root"] + "/vendor",
        ]
    )
    env["PYRUA_COLLISION_EXPECTED_IMPLEMENTATION"] = manifest["source"][
        "implementation_sha256"
    ]
    env["PYRUA_COLLECTION_PROTOCOL"] = manifest["protocol"]
    env["PYRUA_COLLECTION_SOURCE_COMMIT"] = manifest["source"]["source_commit"]
    env["COLLISION_GPU_OWNER_DIR"] = str(
        Path(manifest["run_root"]) / "background/gpu_owners"
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["GUARDIAN_ARM"] = "0"
    env["AVOIDANCE_ARM"] = "0"
    for key in list(env):
        if key.startswith("DISTURB_") or key.startswith("AVOIDANCE_"):
            env.pop(key)
    if not env.get("OPENAI_API_KEY") or not env.get("OPENAI_BASE_URL"):
        raise RuntimeError("PROJECT_PLANNER_ENV_REQUIRED")
    return env


def start_run(
    run_root: str | Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    manifest = read_json(run_root / "manifest.json")
    _verify_planned_source(run_root, manifest)
    state = read_json(run_root / "state.json")
    supervisor = state.get("supervisor")
    if identity_alive(supervisor):
        raise RuntimeError("COLLECTION_SUPERVISOR_ALREADY_RUNNING")
    if state.get("status") not in ("PLANNED", "STARTING"):
        raise RuntimeError("COLLECTION_RUN_NOT_STARTABLE:" + str(state.get("status")))
    if not args.background:
        return supervise_run(run_root)
    _supervisor_environment(manifest, verify_gpu=True)
    env = dict(os.environ)
    env.update(
        _supervisor_environment(manifest, verify_gpu=False)
    )
    log_path = run_root / "background/supervisor.log"
    with log_path.open("a") as log:
        process = subprocess.Popen(
            [
                manifest["python"],
                str(Path(manifest["source"]["adapter_root"]) / "run_gmo_clean_calibration.py"),
                "_supervise",
                "--out",
                str(run_root),
            ],
            cwd=manifest["source"]["adapter_root"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    process_identity_value = process_identity(process.pid)
    write_json(run_root / "background/supervisor.pid.json", process_identity_value)
    StateStore(run_root / "state.json").update(
        status="STARTING",
        supervisor=process_identity_value,
    )
    return dict(
        background=True,
        out=str(run_root),
        supervisor=process_identity_value,
        log=str(log_path),
        status_command=(
            f"{manifest['python']} -B "
            f"{Path(manifest['source']['adapter_root']) / 'run_gmo_clean_calibration.py'} "
            f"status --out {run_root}"
        ),
    )


def _read_progress(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _refresh_running_progress(store: StateStore) -> dict[str, Any]:
    state = store.snapshot()
    updates = {}
    for slot_id, row in (state.get("slots") or {}).items():
        if row.get("state") != "RUNNING":
            continue
        progress = _read_progress(row.get("progress_path", ""))
        if progress:
            updates[slot_id] = progress
    if updates:
        with store._locked() as current:
            for slot_id, progress in updates.items():
                current["slots"][slot_id].update(
                    sample_count=progress.get("sample_count"),
                    sim_steps=progress.get("sim_steps"),
                    sim_time_s=progress.get("sim_time_s"),
                    heartbeat=progress.get("heartbeat"),
                )
    return store.snapshot()


def _summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    slots = state.get("slots") or {}
    terminal = [
        row for row in slots.values() if row.get("state") in TERMINAL_JOB
    ]
    active = [
        slot_id for slot_id, row in slots.items() if row.get("state") == "RUNNING"
    ]
    return dict(
        planned=len(slots),
        completed=len(terminal),
        remaining=len(slots) - len(terminal),
        data_usable=sum(bool(row.get("data_usable")) for row in slots.values()),
        active=sorted(active),
        active_sim_steps={
            slot_id: slots[slot_id].get("sim_steps") for slot_id in active
        },
        active_sample_count={
            slot_id: slots[slot_id].get("sample_count") for slot_id in active
        },
    )


def _artifact_overlay(row: dict[str, Any]) -> dict[str, Any]:
    
    reference = Path(row.get("reference") or "")
    if not reference.is_dir():
        attempt = Path(row.get("attempt_dir") or "")
        reference = attempt / "reference"
    meta_path = reference / "motor_trace.meta.json"
    if not meta_path.is_file():
        return {}
    try:
        meta = read_json(meta_path)
    except (OSError, ValueError):
        return {}
    from .clean_validation import infra_evidence, is_infrastructure_error
    interrupted = is_infrastructure_error(infra_evidence(reference.parent))
    return dict(
        collection_complete=bool(meta.get("collection_complete")) and not interrupted,
        data_usable=bool(meta.get("data_usable")) and not interrupted,
        sample_count=meta.get("sample_count"),
        nominal_sha256=meta.get("nominal_sha256"),
    )


def reconcile_run_state(run_root: str | Path) -> dict[str, Any]:
    
    run_root = Path(run_root).resolve()
    store = StateStore(run_root / "state.json")
    state = store.snapshot()
    for slot_id, row in (state.get("slots") or {}).items():
        overlay = _artifact_overlay(row)
        if overlay:
            store.update_slot(slot_id, **overlay)
    state = store.snapshot()
    summary = _summarize_state(state)
    store.update(**summary)
    return dict(state=state, summary=summary)


def _run_slot(
    run_root: Path,
    manifest: dict[str, Any],
    services: Any,
    store: StateStore,
    slot: dict[str, Any],
) -> dict[str, Any]:
    from .launcher import record_clean

    slot_id = slot["case_id"]
    attempt = _attempt_dir(run_root / "clean_references", slot)
    store.update_slot(
        slot_id,
        state="RUNNING",
        started_at=timestamp(),
        attempt_dir=str(attempt),
        progress_path=str(_progress_path(attempt)),
    )
    append_jsonl(
        run_root / "background/events.jsonl",
        dict(
            event="COLLECTION_STARTED",
            timestamp=timestamp(),
            case_id=slot_id,
            attempt_dir=str(attempt),
        ),
    )

    def process_callback(kind: str, value: dict[str, Any] | None, path: str | None = None):
        values = {kind: value}
        if path:
            values["attempt_dir"] = path
            values["progress_path"] = str(_progress_path(Path(path)))
        store.update_slot(slot_id, **values)

    case = Case(
        slot["suite"],
        int(slot["task"]),
        int(slot["seed"]),
        0,
        slot["cell"],
    )
    try:
        reference = record_clean(
            case,
            collection_config(slot, horizon=int(manifest["horizon"])),
            run_root / "clean_references",
            services,
            timeout_s=float(manifest["episode_timeout_s"]),
            max_retries=0,
            collect_motor=True,
            collection_protocol=manifest["protocol"],
            process_callback=process_callback,
        )
        pointer_path = Path(reference)
        if pointer_path.suffix == ".json":
            pointer = read_json(pointer_path)
            reference_dir = Path(pointer.get("reference", ""))
        else:
            reference_dir = pointer_path
            pointer = read_json(pointer_path.parent / "reference.json")
        meta_path = reference_dir / "motor_trace.meta.json"
        meta = read_json(meta_path) if meta_path.is_file() else {}
        from .clean_validation import infra_evidence, is_infrastructure_error
        interrupted = is_infrastructure_error(infra_evidence(reference_dir.parent))
        values = dict(
            state=pointer.get("status", "ARTIFACT_INVALID"),
            finished_at=timestamp(),
            reference=str(reference_dir),
            pointer=str(pointer_path.resolve()),
            benchmark_success=pointer.get("official_result", {}).get(
                "benchmark_success"
            )
            if isinstance(pointer.get("official_result"), dict)
            else None,
            collection_complete=bool(meta.get("collection_complete")) and not interrupted,
            data_usable=bool(meta.get("data_usable")) and not interrupted,
            sample_count=meta.get("sample_count"),
            nominal_sha256=meta.get("nominal_sha256"),
        )
        store.update_slot(slot_id, **values)
        append_jsonl(
            run_root / "background/events.jsonl",
            dict(
                event=(
                    "COLLECTION_SAMPLE_PROGRESS"
                    if values["data_usable"]
                    else "COLLECTION_PARTIAL"
                ),
                timestamp=timestamp(),
                case_id=slot_id,
                status=values["state"],
                sample_count=values["sample_count"],
            ),
        )
        return values
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        values = dict(
            state="INFRA_ERROR",
            finished_at=timestamp(),
            error=f"{type(exc).__name__}: {str(exc)[:500]}",
            data_usable=False,
        )
        store.update_slot(slot_id, **values)
        append_jsonl(
            run_root / "background/events.jsonl",
            dict(
                event="COLLECTION_PARTIAL",
                timestamp=timestamp(),
                case_id=slot_id,
                error=values["error"],
            ),
        )
        return values


def _heartbeat_loop(
    store: StateStore,
    stop: threading.Event,
    *,
    interval_s: float = 15.0,
) -> None:
    while not stop.wait(interval_s):
        try:
            state = _refresh_running_progress(store)
            store.update(**_summarize_state(state), heartbeat=timestamp())
        except Exception as exc:
            append_jsonl(
                Path(store.path).parent / "background/events.jsonl",
                dict(
                    event="HEARTBEAT_ERROR",
                    timestamp=timestamp(),
                    error=f"{type(exc).__name__}: {str(exc)[:300]}",
                ),
            )


def supervise_run(run_root: str | Path) -> int:
    
    run_root = Path(run_root).resolve()
    manifest = read_json(run_root / "manifest.json")
    _verify_planned_source(run_root, manifest)
    env = _supervisor_environment(manifest, verify_gpu=True)
    os.environ.update(env)
    store = StateStore(run_root / "state.json")
    stop = threading.Event()

    def request_stop(signum, frame):
        stop.set()
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    with RunLock(run_root / "background/supervisor.lock"):
        supervisor = process_identity(os.getpid())
        store.update(status="RUNNING", supervisor=supervisor, heartbeat=timestamp())
        write_json(run_root / "background/supervisor.pid.json", supervisor)
        heartbeat = threading.Thread(
            target=_heartbeat_loop,
            args=(store, stop),
            name="gmo-clean30-heartbeat",
            daemon=True,
        )
        heartbeat.start()
        services = None
        try:
            from .launcher import Services

            service_args = _service_args(manifest)
            services = Services(
                service_args,
                env,
                run_root / "background/services",
            ).ensure()
            services.probe()
            store.update(
                services=dict(
                    owner=os.getpid(),
                    vla=services.vla,
                    sam3=services.sam,
                    endpoints_recorded=True,
                ),
                started_at=timestamp(),
            )
            pending = [
                slot
                for slot in manifest["slots"]
                if store.snapshot()["slots"][slot["case_id"]].get("state")
                == "PENDING"
            ]
            with ThreadPoolExecutor(
                max_workers=int(manifest["workers"]),
                thread_name_prefix="gmo-clean30",
            ) as executor:
                futures = {
                    executor.submit(
                        _run_slot,
                        run_root,
                        manifest,
                        services,
                        store,
                        slot,
                    ): slot
                    for slot in pending
                }
                for future in futures:
                    future.result()
            state = _refresh_running_progress(store)
            summary = _summarize_state(state)
            final_status = (
                "COMPLETE"
                if summary["completed"] == summary["planned"]
                else "INCOMPLETE"
            )
            store.update(status=final_status, **summary, finished_at=timestamp())
            done = dict(
                schema="pyrua-gmo-clean30-collection-done-v1",
                status=final_status,
                completed_at=timestamp(),
                source_commit=manifest["source"]["source_commit"],
                implementation_sha256=manifest["source"]["implementation_sha256"],
                **summary,
                slots={
                    slot_id: dict(
                        state=row.get("state"),
                        data_usable=bool(row.get("data_usable")),
                        sample_count=row.get("sample_count"),
                        reference=row.get("reference"),
                        pointer=row.get("pointer"),
                    )
                    for slot_id, row in state["slots"].items()
                },
            )
            write_json(run_root / "COLLECTION_DONE.json", done)
            return 0
        except BaseException as exc:
            store.update(
                status="INFRA_ERROR",
                error=f"{type(exc).__name__}: {str(exc)[:500]}",
                finished_at=timestamp(),
            )
            raise
        finally:
            stop.set()
            if services is not None:
                services.close()


def status_run(run_root: str | Path) -> dict[str, Any]:
    
    run_root = Path(run_root).resolve()
    manifest = read_json(run_root / "manifest.json")
    store = StateStore(run_root / "state.json")
    state = _refresh_running_progress(store)
    for row in (state.get("slots") or {}).values():
        row.update(_artifact_overlay(row))
    summary = _summarize_state(state)
    supervisor = state.get("supervisor")
    alive = identity_alive(supervisor)
    result = dict(
        schema="pyrua-gmo-clean30-status-v1",
        out=str(run_root),
        protocol=manifest["protocol"],
        source_commit=manifest["source"]["source_commit"],
        implementation_sha256=manifest["source"]["implementation_sha256"],
        status=state.get("status"),
        supervisor=supervisor,
        supervisor_alive=alive,
        services=state.get("services"),
        **summary,
        slots=state.get("slots"),
    )
    if state.get("status") in ("RUNNING", "STARTING") and not alive:
        result["warning"] = "SUPERVISOR_NOT_ALIVE_FOR_ACTIVE_RUN"
    return result


def terminate_run(run_root: str | Path, *, grace_s: float = 30.0) -> dict[str, Any]:
    run_root = Path(run_root).resolve()
    state = read_json(run_root / "state.json")
    supervisor = state.get("supervisor")
    if not identity_alive(supervisor):
        return dict(terminated=False, reason="SUPERVISOR_NOT_ALIVE")
    terminate_identity(supervisor, grace_s=grace_s)
    return dict(terminated=True, supervisor=supervisor)
