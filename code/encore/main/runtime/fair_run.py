from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from budget_config import budget_from_environment,environment_horizon
from phase_budget import EpisodeStepBudget
from pilot_telemetry import PilotTelemetry
from disturbance_errors import InvalidDisturbance

ROOT = Path(os.environ['DIMURE_ENCORE_ROOT'])
sys.path.insert(0, str(ROOT))

DEBUG_SEEDS = set(range(51, 66))
EVAL_SEEDS = list(range(1, 51))

FORBIDDEN_TOKENS = re.compile(
    r"(gt_pose|gt_trace|gt_joints|\b_sim\b|env\.sim|sim\.data|body_xpos|"
    r"site_xpos|geom_xpos|\.bddl|bddl_files|init_states|pruned_init|h5py|"
    r"\.hdf5|api\.robot|self\.robot\b|check_success|OffScreenRenderEnv)")

def _reads_done(src: str) -> bool:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return True
    return any(isinstance(n, ast.Attribute) and n.attr == "done"
               for n in ast.walk(tree))



def _send(conn: socket.socket, obj: dict, arrays: list[np.ndarray] | None = None) -> None:
    arrays = arrays or []
    obj = dict(obj)
    obj["arrays"] = [{"shape": list(a.shape), "dtype": str(a.dtype)} for a in arrays]
    head = json.dumps(obj).encode()
    conn.sendall(struct.pack(">I", len(head)) + head)
    for a in arrays:
        conn.sendall(np.ascontiguousarray(a).tobytes())


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("program process closed the connection")
        buf += chunk
    return buf


def _recv(conn: socket.socket) -> dict:
    (n,) = struct.unpack(">I", _recv_exact(conn, 4))
    obj = json.loads(_recv_exact(conn, n))
    for spec in obj.get("arrays", []):
        _recv_exact(conn, int(np.prod(spec["shape"]) or 1) * np.dtype(spec["dtype"]).itemsize)
    return obj



def scan_program(path: Path, split: str) -> None:
    src = path.read_text()
    hits = sorted({m.group(0) for m in FORBIDDEN_TOKENS.finditer(src)})
    if hits:
        raise SystemExit(f"[fair] REFUSED: {path} contains forbidden tokens {hits}")
    if split == "eval":
        if _reads_done(src):
            raise SystemExit("[fair] REFUSED: eval programs may not read "
                             "api.done (LIBERO terminates on success, so the "
                             "termination flag is an indirect success signal)")
        prov = _provenance(src)
        if prov is None:
            raise SystemExit(
                "[fair] REFUSED: eval requires a top-level PROVENANCE dict "
                "({CONST: {'source': ..., 'allowed': True}}) in the program")
        bad = [k for k, v in prov.items()
               if not (isinstance(v, dict) and v.get("allowed") is True and v.get("source"))]
        if bad:
            raise SystemExit(f"[fair] REFUSED: PROVENANCE entries not allowed/sourced: {bad}")


def _provenance(src: str):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PROVENANCE":
                    try:
                        return ast.literal_eval(node.value)
                    except Exception:
                        return None
    return None



def make_robot(args, episode: int):
    from official_runtime import check_runtime
    check_runtime()
    if os.environ.get('GD_BOUNDED_VLA') == '1':
        from coordinator_preflight import check_grasp_client
        check_grasp_client()
    if getattr(args, "rig", False) or getattr(args, "twin", False):
        from heron.config import HeronConfig
        from heron.robot.rig_fair import RigRobot

        cfg = HeronConfig.load(args.config)
        card = None
        if args.cards and args.card:
            sys.path.insert(0, str(ROOT))
            from tools.rig_protocol import load_card

            card = load_card(args.cards, args.card)
        robot = RigRobot(cfg, episode=episode, card=card,
                         language=args.language or "",
                         max_commands=int(getattr(args, "max_commands", 400)),
                         backend="twin" if getattr(args, "twin", False) else "real",
                         scene=getattr(args, "scene", "") or None)
        robot.start_recording(1)
        return robot

    if args.robosuite:
        from heron.robot.robosuite_env import RobosuiteRobot

        robot = RobosuiteRobot(args.robosuite, episode,
                               horizon=int(args.horizon or 500))
        if args.language:
            robot.task_language = args.language
        robot.start_recording(8)
        return robot

    from heron.config import HeronConfig
    from heron.robot.libero import LiberoRobot

    cfg = HeronConfig.load(args.config)
    cfg.libero.bddl_file = args.bddl
    cfg.libero.language = args.language or None
    cfg.libero.init_states_file = args.init_states or None
    if args.seed_episodes:
        cfg.libero.init_states_file = None
        cfg.libero.seed = episode
    cfg.libero.episode = episode
    cfg.libero.horizon = environment_horizon(args.horizon)
    from collision_rpc import enabled as collision_enabled
    board = None
    if getattr(args, 'disturb', '') == 'board_insert':
        from board_insert import load_spec
        board = load_spec(args.board_spec)
    if collision_enabled() or board is not None:
        robot = LiberoRobot(cfg, collision_cameras=collision_enabled(),
                            board_size=board['size_m'] if board is not None else None)
        robot.cfg = cfg
    else:
        robot = LiberoRobot(cfg)
    if os.environ.get("FAIR_VIZ_DIR"):
        import importlib.util as _ilu
        _dvpath = Path(args.program).parent / "diagnosis.py"
        if _dvpath.is_file():
            _spec = _ilu.spec_from_file_location("diag_viz_mod", str(_dvpath))
            _dv = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_dv)
            os.environ["DIAG_VIZ_DIR"] = os.environ["FAIR_VIZ_DIR"]
            _orig_cap = robot.capture
            _dn = [0]

            def _capviz(cam):
                fr = _orig_cap(cam)
                _dn[0] += 1
                try:
                    _tz, _cands = _dv.clusters_from_frame(fr, "decision")
                    _dv._VIZ_N = _dn[0]
                    _dv._viz_save(fr, "decision", cam, _tz, _cands, prefix="D")
                except Exception as e:
                    print("[viz-hook]", repr(e)[:120])
                return fr

            robot.capture = _capviz

            _every = int(os.environ.get("FAIR_VIZ_EVERY_N", "0") or 0)
            if _every:
                _orig_step = robot._step_env
                _sc = [0]

                _gtf = open(os.environ["FAIR_VIZ_DIR"] + "/gt_trace.txt", "a")

                def _stepviz(delta_pos, delta_rot=None):
                    r = _orig_step(delta_pos, delta_rot)
                    _sc[0] += 1
                    if _sc[0] % _every == 0 and not robot.terminated:
                        try:
                            _sim = robot.env.env.sim
                            for _b in range(_sim.model.nbody):
                                _nm = _sim.model.body(_b).name
                                if "soup" in _nm or "butter" in _nm or "basket" in _nm:
                                    _p = _sim.data.body_xpos[_b]
                                    _gtf.write("%d %s %.3f %.3f %.3f\n" % (robot.sim_steps, _nm, _p[0], _p[1], _p[2]))
                            _gtf.flush()
                            fr = _orig_cap("cam_high")
                            _tz2, _cands2 = _dv.clusters_from_frame(fr, "s%d" % robot.sim_steps)
                            _dv._VIZ_N = robot.sim_steps
                            _dv._viz_save(fr, "s%d" % robot.sim_steps, "cam_high",
                                          _tz2, _cands2, prefix="S")
                        except Exception as e:
                            print("[viz-step]", repr(e)[:120])
                    return r

                robot._step_env = _stepviz
    robot._gvla_bddl = str(args.bddl)
    if board is not None:
        from board_insert import install as install_board
        try:
            install_board(robot, board, args.out)
        except Exception:
            robot.shutdown()
            raise
    elif getattr(args, "disturb", ""):
        from mild_injector_ext import FairDisturbance
        try:
            FairDisturbance.install(robot, args.disturb,
                                    seed=int(args.disturb_seed) + episode,
                                    out_dir=Path(args.out))
        except Exception:
            robot.shutdown()
            raise
    if any(k in os.environ for k in ('GD_NATIVE_HORIZON', 'GD_HORIZON',
                                     'GD_TOTAL_HORIZON', 'GD_LLM_EXTRA_STEPS',
                                     'GD_LLM_FINAL_ENABLED')):
        robot._episode_step_budget = EpisodeStepBudget(
            robot, budget_from_environment(native_default=int(args.horizon or 1000)))
    from terminal_guard import install_terminal_guard
    install_terminal_guard(robot)
    if collision_enabled():
        from collision_rpc import install
        try:
            install(robot, args.out)
        except Exception:
            robot.shutdown()
            raise
    return robot



def serve_episode(robot, conn: socket.socket, log_path: Path, deadline: float) -> dict:
    camera_map_keys = list(robot.cameras)
    planner_calls = 0
    agent_calls = 0
    agent_state = {}
    segment_calls = 0
    log = log_path.open("a")
    telemetry = getattr(robot, '_pilot_telemetry', None)
    if telemetry is not None:
        telemetry.start(robot)
    collision = getattr(robot, '_collision_monitor', None)
    if collision is not None:collision.deadline = deadline
    _send(conn, {"op": "hello", "cameras": camera_map_keys,
                 **({'collision_enabled': True} if collision is not None else {}),
                 "arms": list(getattr(robot, "arms", []) or []),
                 "instruction": robot.task_language,
                 "protocol": "fair-v1.1 (api.done = episode termination only; "
                             "no runtime success signal)"})
    end: dict = {}
    while True:
        conn.settimeout(max(1.0, deadline - time.time()))
        try:
            req = _recv(conn)
        except (ConnectionError, socket.timeout) as e:
            end = {"error": f"{type(e).__name__}: {e}"}
            break
        op = req.get("op")
        arm = req.get("arm", "arm")
        rep: dict = {}
        arrays: list[np.ndarray] = []
        try:
            if op in ('capture', 'ground', 'vqa', 'sam', 'sam3', 'agent_segment'):
                if req.get('camera', 'cam_high') not in camera_map_keys:
                    raise ValueError('camera is not exposed to the program')
            if op == "end":
                end = {"note": req.get("note", ""), "error": req.get("error")}
                try:
                    _send(conn, {"ok": True})
                except Exception:
                    pass
                break
            elif op.startswith('collision_'):
                from collision_rpc import dispatch
                rep.update(dispatch(robot, req))
            elif op == "capture":
                cam = str(req["camera"])
                if cam not in camera_map_keys:
                    raise ValueError(f"unknown camera {cam!r} (have {camera_map_keys})")
                f = robot.capture(cam)
                depth = getattr(f, "depth", None)
                if depth is None:
                    rgb_hw = np.asarray(f.rgb).shape[:2]
                    depth = np.full(rgb_hw, np.nan, dtype=np.float32)
                intr = getattr(f, "intrinsics", None)
                t_bc = getattr(f, "t_base_cam", None)
                arrays = [np.asarray(f.rgb),
                          np.asarray(depth, dtype=np.float32),
                          np.asarray(intr if intr is not None else np.zeros((3, 3)), float),
                          np.asarray(t_bc if t_bc is not None else np.zeros((4, 4)), float)]
                for name in ("h_pixel_world", "proj"):
                    v = getattr(f, name, None)
                    if v is not None:
                        rep[name] = np.asarray(v, float).tolist()
                pz = getattr(f, "plane_z", None)
                if pz is not None:
                    rep["plane_z"] = float(pz)
            elif op == "ground":
                rep["hit"] = robot.ground(str(req.get("query", "")),
                                          str(req.get("camera", "cam_high")))
            elif op == "vqa":
                rep["result"] = robot.vqa(str(req.get("question", "")),
                                          str(req.get("camera", "cam_high")))
            elif op == "eef":
                rep["xyz"] = [float(v) for v in robot.get_cartesian(arm)]
            elif op == "tool_rotation":
                arrays = [np.asarray(robot.get_tool_rotation(arm), float)]
            elif op == "gripper":
                rep.update(robot.get_gripper(arm))
            elif op == "steps":
                rep["steps"] = int(robot.sim_steps)
            elif op == 'agent_enter_llm':
                budget = getattr(robot, '_episode_step_budget', None)
                if budget is None:
                    raise ValueError('coordinator has no configured online physical budget')
                from collision_rpc import require_handoff_boundary, transfer
                require_handoff_boundary(robot)
                rep['physical_budget'] = budget.enter_llm()
                transfer(robot)
            elif op == 'agent_segment':
                if segment_calls>=160:raise ValueError('160 segmentation calls per episode limit')
                segment_calls+=1
                from agent_perception import segment
                rep['segmentation'],arrays=segment(robot,req['query'],req.get('camera','cam_high'),
                        log_path.parent/('segment_call_%03d'%segment_calls),point_uv=req.get('point_uv'))
            elif op == 'agent_segment_reference':
                import base64, io
                from PIL import Image
                from types import SimpleNamespace
                from agent_perception import segment_frame
                if segment_calls>=160:raise ValueError('160 segmentation calls per episode limit')
                segment_calls+=1
                raw=base64.b64decode(req['frame_npz_b64'])
                with np.load(io.BytesIO(raw),allow_pickle=False) as stored:
                    f=SimpleNamespace(**{k:stored[k] for k in ('rgb','depth','intrinsics','t_base_cam')})
                rep['segmentation'],arrays=segment_frame(f,req['query'],'cam_high',req['reference_step'],
                    log_path.parent/('segment_call_%03d'%segment_calls),point_uv=req.get('point_uv'))
            elif op == "agent_plan":
                from agent_contract import MAX_ROUNDS
                if robot.terminated:
                    rep['planning'] = dict(call_attempted=False,native_stream_stopped=True,error='native stream terminated')
                elif agent_calls >= MAX_ROUNDS:
                    rep['planning'] = dict(call_attempted=False,error='agent round limit')
                else:
                    agent_calls += 1
                    from agent_rpc import request_agent
                    rep['planning'] = request_agent(robot,req,agent_state,
                        log_path.parent / ('agent_round_%02d' % agent_calls))
            elif op == 'agent_feedback':
                if agent_calls < 1: raise ValueError('no active agent round')
                (log_path.parent / ('agent_round_%02d' % agent_calls) / 'execution.json').write_text(
                    json.dumps(req['feedback'],indent=2,allow_nan=False))
                rep['recorded'] = True
            elif op == "recovery_plan":
                if robot.terminated:
                    rep["planning"] = {"call_attempted": False, "error": "native stream terminated"}
                elif planner_calls >= 1:
                    rep["planning"] = {"call_attempted": False, "error": "one planner call per episode"}
                else:
                    planner_calls += 1
                    from planner_rpc import request_plan
                    rep["planning"] = request_plan(req["scene"], log_path.parent / ("planner_call_%02d" % planner_calls))
            elif op == "graspvla":
                try:
                    from tools.gvla_grasp import GraspVlaGrasper
                    from bounded_rpc import bounded_grasp
                    rep.update(bounded_grasp(robot,req,GraspVlaGrasper))
                except InvalidDisturbance:
                    raise
                except Exception as e:
                    if collision is not None:
                        from collision_guardian import CollisionInterrupted, PhysicalLimit
                        if isinstance(e, (CollisionInterrupted, PhysicalLimit)):raise
                    rep["held"] = False
                    rep["error"] = repr(e)[:200]
            elif op == "proprio":
                obs = robot.obs
                rep["proprio"] = {
                    k: [round(float(v), 5) for v in np.atleast_1d(obs[k])]
                    for k in ("robot0_joint_pos", "robot0_joint_vel", "robot0_eef_pos",
                               "robot0_eef_quat", "robot0_gripper_qpos", "robot0_gripper_qvel")
                    if k in obs}
            elif op == 'agent_checked_move':
                from checked_motion import checked_move
                rep['motion'] = checked_move(robot, req['xyz'], req.get('rotation'),
                                             req.get('seconds', .6), arm,req.get('control'))
            elif op == "move":
                xyz = np.asarray(req["xyz"], float)
                rot = req.get("rotation")
                if rot is None:
                    robot.move_cartesian(arm, xyz, seconds=float(req.get("seconds", 2.0)))
                else:
                    robot.move_pose(arm, xyz, rotation=np.asarray(rot, float),
                                    seconds=float(req.get("seconds", 3.0)))
                rep["residual"] = robot.last_move_residual
            elif op == "drag" and hasattr(robot, "drag"):
                robot.drag(arm, np.asarray(req["xyz"], float),
                           seconds=float(req.get("seconds", 2.0)))
                rep["residual"] = robot.last_move_residual
            elif op == "move_path":
                pts = [np.asarray(p, float) for p in req["points"]]
                rot = req.get("rotation")
                robot.move_path(
                    arm, pts,
                    rotation=(None if rot is None else np.asarray(rot, float)),
                    seconds=float(req.get("seconds", 4.0)))
                rep["residual"] = robot.last_move_residual
            elif op == "sam3" and hasattr(robot, "sam3"):
                import base64 as _b64
                hits = robot.sam3(str(req["query"]), req.get("camera", "cam_high"))
                rep["results"] = [
                    {"mask_b64": _b64.b64encode(np.packbits(h["mask"])).decode(),
                     "shape": list(h["mask"].shape),
                     "box": h["box"], "score": h["score"]} for h in hits]
            elif op == "sam" and hasattr(robot, "sam"):
                rep["candidates"] = robot.sam(
                    str(req.get("camera", "cam_high")),
                    box=req.get("box"), point=req.get("point"),
                    mode=str(req.get("mode", "propose")),
                    max_masks=int(req.get("max_masks", 24)))
            elif op == "pick_at" and hasattr(robot, "pick_at"):
                rep.update(robot.pick_at(arm, req["xyz"],
                                         hover_m=float(req.get("hover_m", 0.08))))
            elif op == "place_at" and hasattr(robot, "place_at"):
                rep.update(robot.place_at(arm, req["xyz"],
                                          hover_m=float(req.get("hover_m", 0.12))))
            elif op == "grip":
                robot.set_gripper(arm, float(req["width_m"]))
            elif op == "settle":
                robot.settle(min(float(req.get("seconds", 0.5)), 10.0))
            elif op == "act":
                if not hasattr(robot, "step_raw"):
                    rep["error"] = "act unsupported on this backend"
                else:
                    d = np.asarray(req["delta"], float)
                    if d.shape not in ((7,), (14,)):
                        rep["error"] = f"act: bad delta shape {d.shape}"
                    else:
                        robot.step_raw(d)
            elif op == "log":
                log.write(json.dumps({"t": time.time(), "msg": str(req.get("msg", ""))}) + "\n")
                log.flush()
            else:
                raise ValueError(f"unknown op {op!r}")
        except InvalidDisturbance:
            raise
        except Exception as e:
            special = None
            if collision is not None:
                from collision_rpc import interrupted_reply
                special = interrupted_reply(robot, e)
            rep = special if special is not None else {"error": f"{type(e).__name__}: {e}"}
            arrays = []
        pose = getattr(robot, '_pose_injector', None)
        if pose is not None and pose.pose_invalid is not None:
            raise InvalidDisturbance(pose.finish_pose('INVALID_DISTURBANCE'))
        if collision is not None and op in ('move', 'move_path', 'drag', 'grip', 'settle',
                                             'act', 'graspvla', 'pick_at', 'place_at', 'agent_checked_move'):
            rep.update(collision.metadata())
        rep["done"] = bool(robot.terminated)
        try:
            _send(conn, rep, arrays)
        except (BrokenPipeError, ConnectionError):
            end = {"error": "program process died mid-reply"}
            break
        if time.time() > deadline:
            end = {"error": "episode wall-clock budget exhausted"}
            break
    log.close()
    return end


def run_episode(args, ep: int, out: Path) -> dict:
    rec = {"episode": ep, "program": str(args.program), "t0": time.time()}
    telemetry = PilotTelemetry()
    args._pilot_telemetry = telemetry
    tmp_root = Path(args.tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix=f"fair_ep{ep}_", dir=tmp_root))
    sock_path = str(sandbox / "api.sock")
    robot, proc, srv = None, None, None
    try:
        robot = make_robot(args, ep)
        robot._pilot_telemetry = telemetry
        telemetry.initialized(robot)
        if args.gt_dir:
            gt = Path(args.gt_dir)
            gt.mkdir(parents=True, exist_ok=True)
            os.chmod(gt, 0o700)
            if os.environ.get('DIMURE_PAPER_AUDIT') == '1':robot._gt_every = 1
            robot.start_gt_trace(gt / f"gt_trace_ep{ep}.jsonl")
            if os.environ.get('DIMURE_PAPER_AUDIT') == '1':
                (gt / f"clock_ep{ep}.json").write_text(json.dumps(dict(
                    gt_wall_origin=robot._gt_t0, sim_steps=robot.sim_steps, stride=1,
                    sim_time_s=float(robot.env.env.sim.data.time),
                    source='coordinator_private', control_hz=20)))
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)
        srv.settimeout(60.0)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(sandbox), "TMPDIR": str(sandbox)}
        env.update({k: v for k, v in os.environ.items() if k.startswith("GD_")})
        with (out / f"program_ep{ep}.stderr").open("w") as errf:
            proc = subprocess.Popen(
                [sys.executable, "-I", str(ROOT / "tools/fair_client.py"),
                 sock_path, str(args.program), str(sandbox)],
                cwd=str(sandbox), env=env, stdout=errf, stderr=errf)
            conn, _ = srv.accept()
            deadline = time.time() + float(args.ep_timeout)
            end = serve_episode(robot, conn, out / f"program_ep{ep}.log", deadline)
            telemetry.mark('program_end', robot)
            if hasattr(robot, '_board_injector'):
                robot._board_injector.stop()
            conn.close()
            proc.wait(timeout=30)
        physical_budget = getattr(robot, '_episode_step_budget', None)
        if physical_budget is not None:
            rec['program_end_physical_budget'] = physical_budget.snapshot()
        before_settle = int(robot.sim_steps)
        telemetry.mark('coordinator_settle_start', robot)
        if hasattr(robot, '_collision_monitor'):
            robot._collision_monitor.agent_owns_control = True
        robot.settle(1.0)
        telemetry.mark('coordinator_settle_end', robot)
        telemetry.finish_online(robot)
        if physical_budget is not None:
            rec['physical_budget'] = physical_budget.snapshot()
            rec['coordinator_settle_steps'] = int(robot.sim_steps) - before_settle
        if os.environ.get("FAIR_POSE_AUDIT"):
            try:
                _sim = robot.env.env.sim if hasattr(robot.env, "env") else robot.env.sim
                _bodies = {}
                for _b in range(_sim.model.nbody):
                    _nm = _sim.model.body(_b).name
                    if _nm and not _nm.startswith("world"):
                        _p = _sim.data.body_xpos[_b]
                        _bodies[_nm] = [round(float(_p[0]), 4),
                                        round(float(_p[1]), 4),
                                        round(float(_p[2]), 4)]
                (out / f"gt_bodies_ep{ep}.json").write_text(json.dumps(_bodies))
            except Exception as _e:
                print("[fair] pose audit failed: %r" % (_e,))
        rec.update({"benchmark_success": bool(robot.task_success),
                    "note": str(end.get("note", ""))[:200],
                    "sim_steps": robot.sim_steps})
        if end.get("error"):
            rec["program_error"] = str(end["error"])[:400]
    except Exception as e:
        rec.update({"benchmark_success": False,
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-1200:]})
        if isinstance(e, InvalidDisturbance):
            rec['pose_change'] = e.summary
    finally:
        if robot is not None and hasattr(robot, '_pose_injector'):
            rec['pose_change'] = robot._pose_injector.finish_pose()
            if not rec['pose_change']['valid']:
                rec.update(benchmark_success=False, error=rec['pose_change']['error'])
        if robot is not None and hasattr(robot, '_board_injector'):
            robot._board_injector.stop('EPISODE_INTERRUPTED')
            rec['board_insert'] = robot._board_injector.summary()
        if 'online_end' not in telemetry.events:
            telemetry.finish_online(robot, completed=False,
                                    interruption_reason=rec.get('error', 'online completion missing'))
        if proc is not None and proc.poll() is None:
            proc.kill()
        if srv is not None:
            srv.close()
        if robot is not None:
            telemetry.media_started('gif_save')
            try:
                tag = ("" if getattr(args, "rig", False)
                       else ("_ok" if rec.get("benchmark_success") else "_fail"))
                robot.save_gif(out / f"ep{ep}{tag}.gif")
            except Exception:
                pass
            finally:
                telemetry.media_finished('gif_save')
            try:
                robot.shutdown()
            except Exception:
                pass
        rec['pilot_telemetry'] = telemetry.snapshot()
        try:
            (out / f'pilot_telemetry_ep{ep}.json').write_text(
                json.dumps(rec['pilot_telemetry'], indent=2, allow_nan=False))
        except Exception as e:
            rec['pilot_telemetry_write_error'] = f'{type(e).__name__}: {e}'[:400]
        if getattr(args, '_pilot_telemetry', None) is telemetry:
            del args._pilot_telemetry
        shutil.rmtree(sandbox, ignore_errors=True)
    rec["duration_s"] = round(time.time() - rec.pop("t0"), 1)
    return rec



def cmd_program(args) -> int:
    eps = ([int(x) for x in args.episode_list.split(",") if x.strip()]
           if args.episode_list else [])
    if args.split == "debug":
        illegal = sorted(set(eps) - DEBUG_SEEDS)
        if not eps or illegal:
            raise SystemExit(f"[fair] debug split runs only seeds 51-65 "
                             f"(got {illegal or 'nothing'})")
    elif args.split == "eval":
        if eps and eps != EVAL_SEEDS:
            raise SystemExit("[fair] eval split runs EXACTLY seeds 1-50 "
                             "(omit --episode-list or pass the full band)")
        eps = EVAL_SEEDS

    args.program = str(Path(args.program).resolve())
    scan_program(Path(args.program), args.split)

    final_out = Path(args.out)
    if final_out.exists():
        raise SystemExit(f"[fair] {final_out} already exists — an eval/debug dir "
                         f"is written once, never appended")
    out = (final_out.parent / f".{final_out.name}.staging"
           if args.split == "eval" else final_out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if args.split == "eval":
        os.chmod(out, 0o700)
    shutil.copy(args.program, out / "program_archived.py")

    results = out / "results.jsonl"
    n_succ = 0
    for ep in eps:
        rec = run_episode(args, ep, out)
        n_succ += bool(rec.get("benchmark_success"))
        with results.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if args.split == "eval":
            print(f"[fair-eval] ep{ep} done ({eps.index(ep) + 1}/{len(eps)})", flush=True)
        else:
            shown = ("pending-judge" if getattr(args, "rig", False)
                     else rec.get("benchmark_success"))
            print(f"[fair] ep{ep}: success={shown} "
                  f"{rec.get('program_error', rec.get('error', ''))}", flush=True)

    if args.split == "eval":
        out.rename(final_out)
        print(f"[fair-eval] PUBLISHED {final_out}: {n_succ}/{len(eps)}", flush=True)
    else:
        print(f"[fair] {final_out}: {n_succ}/{len(eps)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='Information-fair harness for c2: run a policy program against LIBERO with',
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("program")
    p.add_argument("--config", default=str(ROOT / "configs/libero.yaml"))
    p.add_argument("--bddl", default="")
    p.add_argument("--twin", action="store_true",
                   help="run against the MuJoCo twin of the rig instead of the "
                        "hardware: same URDF, same kinematics module, same "
                        "calibration, same fair API — so one policy program "
                        "runs unchanged in both and the reality gap becomes a "
                        "readable diff")
    p.add_argument("--scene", default="",
                   help="MuJoCo scene xml for --twin (default: the rig scene)")
    p.add_argument("--rig", action="store_true",
                   help="run on the physical Trossen rig (protocol v1.3)")
    p.add_argument("--cards", default="", help="pose-card directory (rig)")
    p.add_argument("--card", default="", help="pose card id for this trial (rig)")
    p.add_argument("--max-commands", type=int, default=400,
                   help="per-episode motion-command budget on the rig")
    p.add_argument("--robosuite", default="",
                   help="robomimic hdf5 path (optionally ::EnvOverride): run "
                        "robosuite instead of LIBERO; episode = env seed")
    p.add_argument("--init-states", default="")
    p.add_argument("--language", default="",
                   help="the intent sentence served to api.instruction() "
                        "(re-authored cells: the coordinator sets this)")
    p.add_argument("--seed-episodes", action="store_true",
                   help="episode number IS the env seed (ASPIRE protocol)")
    p.add_argument("--horizon", type=int, default=0)
    p.add_argument("--program", required=True)
    p.add_argument("--split", required=True, choices=["debug", "eval"],
                   help="debug = seeds 51-65 only; eval = seeds 1-50, blind")
    p.add_argument("--episode-list", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--gt-dir", default="",
                   help="coordinator-PRIVATE dir for gt traces (offline judging); "
                        "never point this inside an agent-visible namespace")
    p.add_argument("--ep-timeout", type=float, default=900.0,
                   help="wall-clock budget per episode (s)")
    p.add_argument("--disturb", default="",
                   help="online disturbance type (tools/disturb_fair.py)")
    p.add_argument("--disturb-seed", type=int, default=0)
    p.add_argument('--board-spec', help='coordinator-private fixed board JSON; used only by board_insert')
    p.add_argument("--tmp-root", default="/mnt/data/YifanKang/tmp",
                   help="sandbox root (NOT /tmp: the cluster / is ~99%% full)")
    args = ap.parse_args()
    if not args.bddl and not args.robosuite:
        ap.error("one of --bddl or --robosuite is required")
    return cmd_program(args)


if __name__ == "__main__":
    raise SystemExit(main())
