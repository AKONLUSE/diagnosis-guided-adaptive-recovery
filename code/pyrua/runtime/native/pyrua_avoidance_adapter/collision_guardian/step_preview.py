
from __future__ import annotations

from dataclasses import dataclass
import copy
import random
import time
from typing import Any

import numpy as np

from .common import read_json
from .gt_state import geometry_state
from .native import NativeRobot
from .vendor.encore.tools.floating_board_detours import (
    controller_snapshot,
    restore_controllers,
)
from .vendor.encore.tools.private_sim_state import (
    capture_integration_state,
    restore_integration_state,
)


@dataclass
class PreviewSnapshot:
    integration: np.ndarray
    controller: dict
    observation: dict
    sim_steps: int
    grip: float
    board: dict
    native_timestep: int
    native_cur_time: float
    native_done: bool
    rng_numpy: Any
    rng_python: Any
    robot_flags: dict
    collision_history: list
    monitor_state: dict | None


@dataclass
class StepRollout:
    start_eef: list[float]
    end_eef: list[float]
    start_payload: list[float] | None
    end_payload: list[float] | None
    substeps: list[dict]
    contacts: list[dict]
    maximum_penetration_m: float
    compute_s: float
    board: dict | None
    task_success: bool
    terminated: bool
    start_tool_rotation: list | None = None
    end_tool_rotation: list | None = None
    subject_kind: str | None = None
    start_subject: list | None = None
    end_subject: list | None = None

    def as_dict(self):
        return dict(
            start_eef=self.start_eef,
            end_eef=self.end_eef,
            start_payload=self.start_payload,
            end_payload=self.end_payload,
            substeps=self.substeps,
            contacts=self.contacts,
            maximum_penetration_m=self.maximum_penetration_m,
            compute_s=self.compute_s,
            board=self.board,
            task_success=self.task_success,
            terminated=self.terminated,
            start_tool_rotation=self.start_tool_rotation,
            end_tool_rotation=self.end_tool_rotation,
            subject_kind=self.subject_kind,
            start_subject=self.start_subject,
            end_subject=self.end_subject,
        )


def _board_state(robot):
    from .vendor.encore.tools.floating_board_scenarios import BODY

    sim = robot.env.env.sim
    body = int(sim.model.body_name2id(BODY))
    mocap = int(sim.model.body_mocapid[body])
    geom = int(sim.model.geom_name2id("encore_floating_board_geom"))
    return dict(
        mocap_pos=np.asarray(sim.data.mocap_pos[mocap], float).copy(),
        mocap_quat=np.asarray(sim.data.mocap_quat[mocap], float).copy(),
        geom_size=np.asarray(sim.model.geom_size[geom], float).copy(),
        geom_aabb=np.asarray(sim.model.geom_aabb[geom], float).copy(),
        geom_rbound=float(sim.model.geom_rbound[geom]),
        geom_contype=int(sim.model.geom_contype[geom]),
        geom_conaffinity=int(sim.model.geom_conaffinity[geom]),
    )


def _capture(robot) -> PreviewSnapshot:
    sim = robot.env.env.sim
    return PreviewSnapshot(
        integration=capture_integration_state(sim).copy(),
        controller=controller_snapshot(robot),
        observation={
            name: copy.deepcopy(value)
            for name, value in robot.obs.items()
            if isinstance(value, (np.ndarray, np.generic, int, float, bool, str))
        },
        sim_steps=int(robot.sim_steps),
        grip=float(robot._grip_cmd),
        board=_board_state(robot),
        native_timestep=int(robot.env.env.timestep),
        native_cur_time=float(robot.env.env.cur_time),
        native_done=bool(robot.env.env.done),
        rng_numpy=np.random.get_state(),
        rng_python=random.getstate(),
        robot_flags={name: copy.deepcopy(getattr(robot, name, None)) for name in (
            "task_success", "terminated", "termination_reason", "first_success_step",
        )},
        collision_history=copy.deepcopy(list(getattr(robot, "_collision_history", ()))),
        monitor_state=(copy.deepcopy(robot._avoidance_monitor.packet())
                       if getattr(robot, "_avoidance_monitor", None) is not None else None),
    )


def _restore(robot, snapshot: PreviewSnapshot) -> None:
    from .vendor.encore.tools.floating_board_scenarios import BODY

    inner = robot.env.env
    sim = inner.sim
    inner.timestep = int(snapshot.native_timestep)
    inner.cur_time = float(snapshot.native_cur_time)
    inner.done = bool(snapshot.native_done)
    body = int(sim.model.body_name2id(BODY))
    geom = int(sim.model.geom_name2id("encore_floating_board_geom"))
    mocap = int(sim.model.body_mocapid[body])
    sim.data.mocap_pos[mocap] = snapshot.board["mocap_pos"]
    sim.data.mocap_quat[mocap] = snapshot.board["mocap_quat"]
    sim.model.geom_size[geom] = snapshot.board["geom_size"]
    sim.model.geom_aabb[geom] = snapshot.board["geom_aabb"]
    sim.model.geom_rbound[geom] = snapshot.board["geom_rbound"]
    sim.model.geom_contype[geom] = snapshot.board["geom_contype"]
    sim.model.geom_conaffinity[geom] = snapshot.board["geom_conaffinity"]
    restore_integration_state(sim, snapshot.integration)
    robot.sim_steps = int(snapshot.sim_steps)
    robot._grip_cmd = float(snapshot.grip)
    for name, value in snapshot.robot_flags.items():
        setattr(robot, name, copy.deepcopy(value))
    restore_controllers(robot, snapshot.controller)
    
    
    restore_integration_state(sim, snapshot.integration)
    robot.obs = copy.deepcopy(snapshot.observation)
    np.random.set_state(snapshot.rng_numpy)
    random.setstate(snapshot.rng_python)
    if hasattr(robot, "_collision_history"):
        robot._collision_history.clear()
        robot._collision_history.extend(copy.deepcopy(snapshot.collision_history))


def _same_state(first, second):
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(_same_state(first[k], second[k]) for k in first)
    if isinstance(first, (tuple, list)) and isinstance(second, (tuple, list)):
        return len(first) == len(second) and all(_same_state(a, b) for a, b in zip(first, second))
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        a, b = np.asarray(first), np.asarray(second)
        return bool(np.array_equal(a, b, equal_nan=True) if a.dtype.kind in 'fc' and b.dtype.kind in 'fc'
                    else np.array_equal(a, b))
    if isinstance(first, (float, np.floating)) and isinstance(second, (float, np.floating)):
        return bool(first == second or (np.isnan(first) and np.isnan(second)))
    return first == second


def _contact_rows(robot):
    import mujoco

    sim = robot.env.env.sim
    model, data = sim.model, sim.data
    rows = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        if int(contact.efc_address) < 0:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model._model, data._data, index, force)
        bodies = [
            model.body(int(model.geom_bodyid[int(contact.geom1)])).name or "world",
            model.body(int(model.geom_bodyid[int(contact.geom2)])).name or "world",
        ]
        rows.append(
            dict(
                sim_time_s=float(data.time),
                bodies=bodies,
                geom_ids=[int(contact.geom1), int(contact.geom2)],
                distance_m=float(contact.dist),
                force_n=abs(float(force[0])),
            )
        )
    return rows


class StepPreview:
    

    def __init__(self, robot, *, board_size=None):
        self.main_robot = robot
        self.board_size = np.asarray(
            board_size or [0.05, 0.012, 0.17],
            float,
        )
        numpy_state = np.random.get_state()
        python_state = random.getstate()
        try:
            self.robot = NativeRobot(robot.cfg, headless=True)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
        self._original_step = self.robot.env.env.sim.step
        self._original_step2 = self.robot.env.env.sim.step2
        self._active = False
        self._last_time = None
        self._substeps = []
        self._contacts = []
        self._max_penetration = 0.0

        def record_physics():
            data = self.robot.env.env.sim.data
            now = float(data.time)
            if self._last_time is not None and now <= self._last_time + 1e-12:
                return
            self._last_time = now
            if self._active:
                self._substeps.append(
                    dict(
                        sim_time_s=now,
                        eef=self.robot.get_cartesian("arm").tolist(),
                        qpos=np.asarray(data.qpos, float).copy().tolist(),
                    )
                )
                rows = _contact_rows(self.robot)
                self._contacts.extend(rows)
                if rows:
                    self._max_penetration = max(
                        self._max_penetration,
                        max(max(0.0, -float(row["distance_m"])) for row in rows),
                    )

        def step(*args, **kwargs):
            result = self._original_step(*args, **kwargs)
            record_physics()
            return result

        def step2(*args, **kwargs):
            result = self._original_step2(*args, **kwargs)
            record_physics()
            return result

        self.robot.env.env.sim.step = step
        self.robot.env.env.sim.step2 = step2

    def capture(self):
        return _capture(self.main_robot)

    def restore(self, snapshot: PreviewSnapshot):
        _restore(self.robot, snapshot)

    def rollout(self, action, *, board=None, payload_bodies=None, subject=None):
        started = time.perf_counter()
        snapshot = self.capture()
        self.restore(snapshot)
        if board is not None:
            center = np.asarray(board["center"], float)
            rotation = np.asarray(board["rotation"], float)
            self._pin_board(center, rotation, size=board.get("size_m"))
        before_geometry = geometry_state(self.robot, payload_bodies=payload_bodies)
        tracked_bodies = (before_geometry["hold"]["bodies"]
                          if payload_bodies is None else payload_bodies)
        before_eef = np.asarray(
            before_geometry["tool_pose_world"], float
        )[:3, 3].copy()
        before_payload = (
            np.mean(
                np.asarray(before_geometry["payload_points_world"], float),
                axis=0,
            ).tolist()
            if before_geometry.get("payload_points_world")
            else None
        )
        subject_kind = str((subject or {}).get("kind") or "payload")
        before_subject = (
            before_eef.tolist() if subject_kind == "tool" else before_payload
        )
        self._substeps = []
        self._contacts = []
        self._max_penetration = 0.0
        self._last_time = None
        self._active = True
        try:
            self.robot.step_raw(action)
            after_geometry = geometry_state(
                self.robot, payload_bodies=tracked_bodies,
            )
            after_eef = np.asarray(
                after_geometry["tool_pose_world"], float
            )[:3, 3].copy()
            after_payload = (
                np.mean(
                    np.asarray(after_geometry["payload_points_world"], float),
                    axis=0,
                ).tolist()
                if after_geometry.get("payload_points_world")
                else None
            )
            after_subject = (
                after_eef.tolist() if subject_kind == "tool" else after_payload
            )
            result = StepRollout(
                start_eef=before_eef.tolist(),
                end_eef=after_eef.tolist(),
                start_payload=before_payload,
                end_payload=after_payload,
                substeps=list(self._substeps),
                contacts=list(self._contacts),
                maximum_penetration_m=float(self._max_penetration),
                compute_s=time.perf_counter() - started,
                board=None if board is None else dict(board),
                task_success=bool(self.robot.task_success),
                terminated=bool(self.robot.terminated),
                start_tool_rotation=np.asarray(before_geometry['tool_pose_world'])[:3, :3].tolist(),
                end_tool_rotation=np.asarray(after_geometry['tool_pose_world'])[:3, :3].tolist(),
                subject_kind=subject_kind,
                start_subject=before_subject,
                end_subject=after_subject,
            )
            return result
        finally:
            self._active = False
            
            np.random.set_state(snapshot.rng_numpy)
            random.setstate(snapshot.rng_python)

    def _pin_board(self, center, rotation, *, size=None):
        from .live_geometry import ReadonlyBoardGeometry
        from .vendor.encore.tools.floating_board_scenarios import BODY

        geometry = ReadonlyBoardGeometry(
            self.robot, self.board_size if size is None else size
        )
        
        from scipy.spatial.transform import Rotation

        quat_xyzw = Rotation.from_matrix(rotation).as_quat()
        quat_wxyz = np.r_[quat_xyzw[3], quat_xyzw[:3]]
        geometry.pin(center, quat_wxyz)

    def assert_main_unchanged(self, snapshot: PreviewSnapshot):
        current = _capture(self.main_robot)
        if not np.array_equal(current.integration, snapshot.integration):
            raise RuntimeError("PREVIEW_MAIN_INTEGRATION_CHANGED")
        if current.sim_steps != snapshot.sim_steps:
            raise RuntimeError("PREVIEW_MAIN_NATIVE_STEP_CHANGED")
        if current.grip != snapshot.grip:
            raise RuntimeError("PREVIEW_MAIN_GRIPPER_CHANGED")
        for key in ("mocap_pos", "mocap_quat", "geom_size", "geom_aabb", "geom_rbound"):
            if not np.array_equal(current.board[key], snapshot.board[key]):
                raise RuntimeError("PREVIEW_MAIN_BOARD_CHANGED:" + key)
        for name in ("controller", "observation", "robot_flags", "collision_history", "monitor_state",
                     "native_timestep", "native_cur_time", "native_done", "rng_numpy", "rng_python"):
            if not _same_state(getattr(current, name), getattr(snapshot, name)):
                raise RuntimeError("PREVIEW_MAIN_STATE_CHANGED:" + name)

    def close(self):
        try:
            self.robot.env.env.sim.step = self._original_step
            self.robot.env.env.sim.step2 = self._original_step2
        finally:
            self.robot.shutdown()
