
from __future__ import annotations

import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path

import numpy as np


GEOMETRY_PATH = Path(__file__).resolve().parents[1] / "configs/transport_jam_obj_alphabet_soup.json"
SPATIAL_GEOMETRY_PATH = Path(__file__).resolve().parents[1] / "configs/transport_jam_spatial_bowl.json"
SPATIAL_CELLS = (
    "spa_bowl_cookie_box", "spa_bowl_next_to_ramekin", "spa_bowl_on_cookie_box",
    "spa_bowl_on_ramekin", "spa_bowl_table_center",
)
TARGET = "alphabet_soup_1_main"
BODY = "encore_transport_jam_fixture"
BOARD = "encore_transport_jam_board"
BDDL = "pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
CONTACT_FORCE_N = 0.1
PARK_POSITION = np.array([0.0, 0.0, -5.0])


def load_geometry(path: Path = GEOMETRY_PATH) -> dict:
    geometry = json.loads(Path(path).read_text())
    if geometry.get("schema") != "encore-transport-jam-route-v2" or not (
        (geometry.get("bddl") == BDDL and geometry.get("target_body", TARGET) == TARGET)
        or (Path(path).resolve() == SPATIAL_GEOMETRY_PATH.resolve()
            and geometry.get("bddl") == "libero_spatial"
            and geometry.get("target_body") == "akita_black_bowl_1_main")
    ):
        raise ValueError("transport_jam requires a calibrated soup or Spatial bowl configuration")
    for key, count in (("board_size_m", 3), ("board_rgba", 4)):
        values = geometry.get(key)
        if not isinstance(values, list) or len(values) != count or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) for value in values
        ):
            raise ValueError(f"invalid transport_jam geometry {key}")
    width, thickness, height = geometry["board_size_m"]
    if not (0.10 <= width <= 0.60 and 0.005 <= thickness <= 0.05 and 0.10 <= height <= 0.60):
        raise ValueError("invalid transport_jam board dimensions")
    if not all(0 <= v <= 1 for v in geometry["board_rgba"]) or geometry["board_rgba"][3] != 1:
        raise ValueError("transport_jam board must be opaque")
    limits = {
        "min_transport_xy_m": (0.10, 1.0), "max_transport_dz_m": (0.0, 0.20),
        "endpoint_clearance_m": (0.04, 0.20), "min_current_clearance_m": (0.04, 0.20),
        "inject_progress_fraction": (0.0, 0.30), "board_base_clearance_m": (0.0, 0.02),
    }
    for key, (lo, hi) in limits.items():
        value = geometry.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not lo <= value <= hi):
            raise ValueError(f"invalid transport_jam geometry {key}")
    fractions = geometry.get("placement_fractions")
    if (not isinstance(fractions, list) or not fractions or any(
            not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
            or not geometry["inject_progress_fraction"] < v < 0.95 for v in fractions)):
        raise ValueError("invalid transport_jam placement_fractions")
    return geometry


def geometry_for_bddl(bddl: str | Path) -> tuple[dict, Path]:
    
    from collision_guardian.vendor.encore.tools.run_libero_hdf5_multi import stock_bddls

    path = Path(bddl).resolve()
    if path == stock_bddls()["obj_alphabet_soup"].resolve():
        return load_geometry(), GEOMETRY_PATH
    for cell in SPATIAL_CELLS:
        if path == stock_bddls()[cell].resolve():
            return load_geometry(SPATIAL_GEOMETRY_PATH), SPATIAL_GEOMETRY_PATH
    raise ValueError("transport_jam supports only the stock soup and five selected Spatial bowl BDDLs")


def _board_distance(point, placement, size) -> float:
    
    delta = np.asarray(point, float) - placement["center"]
    c, s = math.cos(placement["yaw"]), math.sin(placement["yaw"])
    local = np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1], delta[2]])
    return float(np.linalg.norm(np.maximum(np.abs(local) - np.asarray(size) / 2, 0)))


def route_placements(points, geometry: dict, table_z: float = 0.0) -> list[dict]:
    




    route = np.asarray(points, float)
    if route.ndim != 2 or route.shape[1] != 3 or len(route) < 2 or not np.isfinite(route).all():
        raise ValueError("transport_jam route must contain finite XYZ points")
    segments = np.diff(route, axis=0)
    lengths = np.linalg.norm(segments[:, :2], axis=1)
    total = float(lengths.sum())
    if total < geometry["min_transport_xy_m"] or np.ptp(route[:, 2]) > geometry["max_transport_dz_m"]:
        return []
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    size = geometry["board_size_m"]
    base = float(table_z) + geometry["board_base_clearance_m"]
    candidates = []
    for fraction in geometry["placement_fractions"]:
        distance = total * fraction
        index = min(int(np.searchsorted(cumulative[1:], distance, side="right")), len(lengths) - 1)
        if lengths[index] < 1e-9:
            continue
        alpha = (distance - cumulative[index]) / lengths[index]
        point = route[index] + alpha * segments[index]
        if not base + 0.02 < point[2] < base + size[2] - 0.02:
            continue
        direction = segments[index, :2] / lengths[index]
        lateral = np.array([-direction[1], direction[0]])
        yaw = math.atan2(lateral[1], lateral[0])
        placement = dict(
            center=np.array([point[0], point[1], base + size[2] / 2]),
            quat=np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]),
            fraction=float(fraction), yaw=yaw, route_point=point,
        )
        if min(_board_distance(p, placement, size) for p in (route[0], route[-1])) < geometry["endpoint_clearance_m"]:
            continue
        candidates.append(placement)
    return candidates


def fixture_xml(xml: str, geometry: dict) -> str:
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    if world is None or root.find(f".//body[@name='{BODY}']") is not None:
        raise ValueError("transport_jam requires one fresh MJCF worldbody")
    
    
    body = ET.SubElement(world, "body", {"name": BODY, "mocap": "true", "pos": "0 0 -5"})

    def vector(values):
        return " ".join(f"{float(value):.8f}" for value in values)

    ET.SubElement(body, "geom", {
        "name": BOARD, "type": "box", "size": vector(np.asarray(geometry["board_size_m"]) / 2),
        "rgba": vector(geometry["board_rgba"]), "group": "1",
        "contype": "1", "conaffinity": "1",
    })
    return ET.tostring(root, encoding="unicode")


class TransportJamDisturbance:
    def __init__(self, robot, seed: int, out_dir: Path, episode: int, geometry: dict) -> None:
        self.robot, self.out, self.episode = robot, Path(out_dir), episode
        self.kind = "transport_jam"
        self.geometry = geometry
        self.target = geometry.get("target_body", TARGET)
        self.step = 0
        self.errors = 0
        self.fired = False
        self.jam_confirmed = False
        self.slipped = False
        self.active = False
        self.transport_seen = False
        self.grouped_transport = False
        self.placed = False
        self.placement = None
        self.placement_failed = False
        self.pre_transport_contacts = 0
        self.trace = deque(maxlen=10)
        self.initial_target = self._target_xyz()
        model = self._sim().model
        self.fixture_geoms = {int(model.geom_name2id(BOARD))}
        self.mocap_id = int(model.body_mocapid[model.body_name2id(BODY)])
        if (any(i < 0 or int(model.geom_group[i]) != 1 for i in self.fixture_geoms)
                or self.mocap_id < 0):
            raise ValueError("transport_jam requires a compiled, visible mocap board")
        self._record("armed", kind="transport_jam", seed=seed,
                     geometry_sha256=hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest(),
                     target_body=self.target,
                     fixture_geoms=sorted(self.fixture_geoms), render_group=1,
                     board_size_m=geometry["board_size_m"], parked_xyz_m=PARK_POSITION.tolist())
        if self._contacts():
            self.pre_transport_contacts += 1
            self._record("pre_transport_contact", phase="initial_state")

    def _sim(self):
        return self.robot.env.env.sim

    def _target_xyz(self):
        sim = self._sim()
        return np.asarray(sim.data.body_xpos[sim.model.body_name2id(self.target)], float).copy()

    def _holding(self):
        hand = np.asarray(self.robot.get_cartesian("arm"), float)
        target = self._target_xyz()
        grip = self.robot.get_gripper("arm")
        
        
        
        grip_evidence = (grip["width_m"] > 0.0025 if self.target == "akita_black_bowl_1_main"
                         else grip["effort"] > 1.0)
        return bool(self.robot._grip_cmd > 0 and grip_evidence
                    and target[2] > self.initial_target[2] + 0.05
                    and float(np.linalg.norm(target - hand)) < 0.11)

    def _record(self, event, **fields):
        sim = self._sim()
        sim_time = getattr(sim.data, "time", None)
        row = dict(event=event, episode=self.episode, step=self.step,
                   sim_steps=int(getattr(self.robot, "sim_steps", self.step)),
                   sim_time_s=(None if sim_time is None else float(sim_time)),
                   t=round(time.time(), 6), **fields)
        with (self.out / "disturbance.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def before_move(self, xyz, arm):
        if self.grouped_transport:
            return
        self.before_path([xyz], arm, route_source="cartesian_command")

    def before_transport(self, goal, arm):
        if self.grouped_transport or self.transport_seen:
            return
        self.before_path([goal], arm, route_source="guardian_transport")
        self.grouped_transport = self.transport_seen

    def before_path(self, points, arm, *, route_source="waypoint_command"):
        if self.transport_seen or not self._holding():
            return
        start = np.asarray(self.robot.get_cartesian(arm), float)
        route = np.vstack([start, np.asarray(points, float).reshape(-1, 3)])
        lengths = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
        if lengths.sum() < self.geometry["min_transport_xy_m"] or np.ptp(route[:, 2]) > self.geometry["max_transport_dz_m"]:
            return
        self.transport_seen = True
        self.route = route
        self.route_source = route_source
        self.route_length = float(lengths.sum())
        self.goal = route[-1].copy()
        self.candidates = route_placements(route, self.geometry, getattr(self.robot, "table_z", 0.0))
        self.trace.clear()
        self._record("transport_start", eef=np.round(start, 5).tolist(),
                     goal=np.round(self.goal, 5).tolist(), held_target=self.target,
                     route_source=route_source, route_points_xyz_m=route.tolist(),
                     route_length_xy_m=round(self.route_length, 5))
        if not self.candidates:
            self.placement_failed = True
            self._record("placement_unavailable", reason="no board placement clears the route endpoints and height")
            return
        self.active = True

    def _path_distance(self, point) -> float:
        best = (float("inf"), 0.0)
        cumulative = 0.0
        for start, goal in zip(self.route[:-1], self.route[1:]):
            delta = goal[:2] - start[:2]
            length = float(np.linalg.norm(delta))
            if length < 1e-9:
                continue
            alpha = float(np.clip(np.dot(np.asarray(point)[:2] - start[:2], delta) / length**2, 0, 1))
            separation = float(np.linalg.norm(np.asarray(point)[:2] - (start[:2] + alpha * delta)))
            if separation < best[0]:
                best = (separation, cumulative + alpha * length)
            cumulative += length
        return best[1]

    def _pin(self, center, quat):
        sim = self._sim()
        sim.data.mocap_pos[self.mocap_id] = center
        sim.data.mocap_quat[self.mocap_id] = quat
        sim.forward()

    def _overlaps(self):
        
        import mujoco

        sim = self._sim()
        model, data = sim.model, sim.data
        bodies = set()
        for contact in data.contact[:data.ncon]:
            geoms = (int(contact.geom1), int(contact.geom2))
            if len(self.fixture_geoms.intersection(geoms)) != 1 or float(contact.dist) > 0:
                continue
            other = geoms[0] if geoms[1] in self.fixture_geoms else geoms[1]
            bodies.add(model.body(int(model.geom_bodyid[other])).name)
        
        
        for board in self.fixture_geoms:
            for other in range(model.ngeom):
                if other in self.fixture_geoms:
                    continue
                if not (int(model.geom_contype[board]) & int(model.geom_conaffinity[other])
                        or int(model.geom_contype[other]) & int(model.geom_conaffinity[board])):
                    continue
                if mujoco.mj_geomDistance(model._model, data._data, board, other, 0.01, None) < 0:
                    bodies.add(model.body(int(model.geom_bodyid[other])).name)
        return sorted(bodies)

    def before_step(self):
        if not self.active or self.placed or self.placement_failed:
            return
        hand = np.asarray(self.robot.get_cartesian("arm"), float)
        if self._path_distance(hand) / self.route_length < self.geometry["inject_progress_fraction"]:
            return
        if not self._holding():
            self.placement_failed = True
            self._record("placement_unavailable", reason="target no longer held before injection")
            return
        for placement in self.candidates:
            if _board_distance(hand, placement, self.geometry["board_size_m"]) < self.geometry["min_current_clearance_m"]:
                continue
            try:
                self._pin(placement["center"], placement["quat"])
                overlaps = self._overlaps()
            except Exception:
                
                
                self._pin(PARK_POSITION, [1.0, 0.0, 0.0, 0.0])
                raise
            if overlaps:
                self._pin(PARK_POSITION, [1.0, 0.0, 0.0, 0.0])
                self._record("placement_rejected", route_fraction=placement["fraction"], overlapping_bodies=overlaps)
                continue
            self.placed, self.placement = True, placement
            fields = dict(
                board_center_xyz_m=placement["center"].tolist(),
                board_size_m=self.geometry["board_size_m"], board_quat_wxyz=placement["quat"].tolist(),
                board_yaw_rad=placement["yaw"], route_fraction=placement["fraction"],
                route_point_xyz_m=placement["route_point"].tolist(),
                route_start_xyz_m=self.route[0].tolist(), route_goal_xyz_m=self.goal.tolist(),
                route_source=self.route_source, render_group=1,
                actual_inject_progress_fraction=self._path_distance(hand) / self.route_length,
            )
            fields["placement_sha256"] = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
            self._record("obstacle_placed", **fields)
            return
        self.placement_failed = True
        self._record("placement_unavailable", reason="all route candidates overlap or are too close to the current hand")

    def _contacts(self):
        import mujoco  

        sim = self._sim()
        model, data = sim.model, sim.data
        forces = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            geoms = (int(contact.geom1), int(contact.geom2))
            if int(contact.efc_address) < 0 or len(self.fixture_geoms.intersection(geoms)) != 1:
                continue
            other = geoms[0] if geoms[1] in self.fixture_geoms else geoms[1]
            name = model.body(int(model.geom_bodyid[other])).name
            if self.target != name and not name.startswith(("robot0", "gripper0")):
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(model._model, data._data, index, force)
            if abs(float(force[0])) >= CONTACT_FORCE_N:
                forces.append((name, round(abs(float(force[0])), 4)))
        return forces

    def after_step(self):
        if not self.active:
            if not self.transport_seen and self._contacts():
                self.pre_transport_contacts += 1
                if self.pre_transport_contacts == 1:
                    self._record("pre_transport_contact", phase="before_first_transport")
            return
        hand = np.asarray(self.robot.get_cartesian("arm"), float)
        holding = self._holding()
        forces = self._contacts()
        distance = float(np.linalg.norm(self.goal - hand))
        self.trace.append((hand.copy(), bool(forces), holding))
        if self.placed and forces and not self.fired and holding:
            self.fired = True
            self._record("transport_jam", obj=self.target, contacts=forces, eef=np.round(hand, 5).tolist(),
                         target=np.round(self._target_xyz(), 5).tolist(), residual=round(distance, 5))
        if self.fired and not holding and not self.slipped:
            self.slipped = True
            self._record("slipped", eef=np.round(hand, 5).tolist())
        progress = (self._path_distance(self.trace[-1][0]) - self._path_distance(self.trace[0][0])
                    if len(self.trace) == 10 else None)
        self._record("transport_trace", eef=np.round(hand, 5).tolist(),
                     target=np.round(self._target_xyz(), 5).tolist(),
                     residual=round(distance, 5), contacts=forces, holding=holding,
                     progress_10_m=None if progress is None else round(progress, 5))
        if (not self.jam_confirmed and not self.slipped and self.fired and len(self.trace) == 10
                and distance > 0.03 and progress is not None and progress < 0.01
                and sum(contact for _, contact, _ in self.trace) >= 3
                and all(held for _, _, held in self.trace)):
            self.jam_confirmed = True
            self._record("jam_confirmed", residual=round(distance, 5),
                         progress_10_m=round(progress, 5))

    def after_move(self):
        if self.active and not self.grouped_transport:
            self.active = False
            self._record("transport_end", residual=round(float(self.robot.last_move_residual), 5))

    def after_transport(self):
        if not self.grouped_transport:
            return
        self.grouped_transport = False
        if self.active:
            self.active = False
            residual = float(np.linalg.norm(self.goal - self.robot.get_cartesian("arm")))
            self._record("transport_end", residual=round(residual, 5))

    def finish(self):
        self.after_transport()
        status = ("injector_error" if self.errors else "pre_transport_contact" if self.pre_transport_contacts
                  else "jam_confirmed" if self.jam_confirmed
                  else "slipped" if self.slipped else "contact_only" if self.fired
                  else "no_contact" if self.placed
                  else "placement_unavailable" if self.transport_seen else "not_applicable")
        self._record("summary", kind="transport_jam", status=status,
                     fired=self.fired, jam_confirmed=self.jam_confirmed,
                     placed=self.placed, visible_group=1,
                     pre_transport_contacts=self.pre_transport_contacts,
                     errors=self.errors)

    @classmethod
    def install(cls, robot, seed: int, out_dir: Path, episode: int, geometry: dict):
        disturbance = cls(robot, seed, out_dir, episode, geometry)
        original = robot._step_env

        def step(delta_pos, delta_rot=None):
            try:
                disturbance.before_step()
            except Exception as exc:
                disturbance.errors += 1
                disturbance._record("injector_error", error=repr(exc)[:200])
                disturbance.active = False
            result = original(delta_pos, delta_rot)
            if not robot.terminated:
                disturbance.step += 1
                try:
                    disturbance.after_step()
                except Exception as exc:
                    disturbance.errors += 1
                    disturbance._record("injector_error", error=repr(exc)[:200])
                    disturbance.active = False
            return result

        robot._step_env = step
        return disturbance
