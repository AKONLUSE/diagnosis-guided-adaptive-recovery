
import json
from pathlib import Path
from collections import Counter
import numpy as np
from collision_guardian.vendor.bridge_halfway import SCHEMA,digest_scene
from collision_guardian.common import digest as sha256
ROOT=Path(__file__).resolve().parent/"encore"
ENCORE=ROOT
SIZES=([.20,.012,.16],[.12,.010,.10],[.08,.008,.08])
def resolve_bddl(path): return Path(path)
def construct(slot,source,plan,*,encore_root=ENCORE):
    from collision_guardian.native import NativeConfig as HeronConfig
    from collision_guardian.native import NativeRobot as LiberoRobot
    from collision_guardian.vendor.encore.tools.collision_scenarios import restore_snapshot
    from collision_guardian.vendor.encore.tools.floating_board_detection import read_rows
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import (GeometryValidator,board_rotation,fixture_xml,
        motion_candidates,PARK,SIZE_M)
    from collision_guardian.vendor.encore.tools.task_preserving_injection import physical_model_signature

    suite,cell,seed_text,dist_text=slot.split('/')
    seed,dist=int(seed_text),int(dist_text)
    original=Path(source['last_attempt'])
    reference=original/'reference'
    snapshot=original/'private_initial_snapshot.json'
    bddl=resolve_bddl(plan['bddl'])
    encore_root=Path(encore_root)
    cfg=HeronConfig.load(str(encore_root/'configs/guardian_collision_deepseek.yaml'))
    cfg.libero.bddl_file=str(bddl)
    cfg.libero.seed=cfg.libero.episode=seed
    cfg.libero.init_states_file=None
    cfg.libero.guardian_overhead=True
    cfg.libero.record_every=0
    cfg.libero.horizon=10000
    robot=LiberoRobot(cfg,xml_processor=fixture_xml)
    counts=Counter()
    try:
        restore_snapshot(robot,snapshot)
        validator=GeometryValidator(robot)
        trace=read_rows(reference/'reference_steps.jsonl')
        commands={r['command_id']:r for r in read_rows(reference/'commands.jsonl')}
        candidates=motion_candidates(trace,commands)
        candidates=[c for c in candidates if .35<=float(c['arc'][c['local']]/c['total'])<=.5]
        candidates.sort(key=lambda c:(abs(float(c['arc'][c['local']]/c['total'])-.5),
                                      -float(c['total']),c['index']))
        with np.load(reference/'private_reference_states.npz',allow_pickle=False) as arrays:
            for size in SIZES:
                validator.resize(size)
                for candidate in candidates:
                    intercept=trace[candidate['index']]
                    normal=np.asarray(candidate['normal'],float).copy()
                    center=np.asarray(intercept['eef'],float)
                    command=commands[intercept['command_id']]
                    movement=np.asarray(command['goal'],float)-np.asarray(command['start'],float)
                    if np.linalg.norm(movement)<1e-8 or float(normal@movement/np.linalg.norm(movement))<.42:
                        counts['DIRECTION_MISMATCH']+=1
                        continue
                    if not validator.check_center(center):
                        counts['SCENE_BOUNDARY']+=1
                        continue
                    _,quat=board_rotation(normal)
                    rows=sorted(candidate['earlier'],key=lambda index:
                        abs(float(candidate['arc'][int(index)]/candidate['total'])-.20))
                    for earlier in rows:
                        earlier=int(earlier)
                        row=trace[candidate['indices'][earlier]]
                        validator.restore_step(arrays,row['state_index'])
                        p=np.asarray(row['eef'],float)
                        ahead=float((center-p)@normal)
                        required=(validator.tool_ahead(p,normal,row['carried_bodies'])
                                  -SIZE_M[1]/2+size[1]/2)
                        if ahead<required:
                            counts['FORWARD_CLEARANCE']+=1
                            continue
                        validator.pin(center,quat)
                        try:
                            overlaps=validator.overlaps()
                            if overlaps:
                                counts['LIVE_GEOMETRY_OVERLAP']+=1
                                continue
                            goal_hits=validator.goal_overlaps(commands[row['command_id']]['goal'],p,
                                row['carried_bodies'],commands[row['command_id']]['rotation'])
                            if goal_hits:
                                counts['GOAL_VOLUME_BLOCKED']+=1
                                continue
                        finally:
                            validator.pin(PARK,[1.,0.,0.,0.])
                        fraction=float(candidate['arc'][candidate['local']]/candidate['total'])
                        initial=json.loads(snapshot.read_text())
                        scene=dict(schema=SCHEMA,status='EXPLORATORY_READY',suite=suite,
                            task=cell,episode=seed,master_seed=dist,center=center.tolist(),
                            normal=normal.tolist(),quat_wxyz=quat.tolist(),board_size_m=list(size),
                            initial_fingerprint=initial['fingerprint'],
                            snapshot_sha256=sha256(snapshot),bddl_sha256=sha256(bddl),
                            program_sha256=json.loads((reference/'private_program_metadata.json').read_text())['program_sha256'],
                            reference_trace_sha256=sha256(reference/'reference_steps.jsonl'),
                            reference_path=str(reference),
                            physical_model_sha256=physical_model_signature(validator.sim.model),
                            sampling_policy=dict(mode='bridge-halfway-uncertified',
                                                 target_intercept_fraction=.5,
                                                 full_task_certificate=False),
                            reference=dict(command_id=row['command_id'],
                                command_step=row['command_step'],sim_steps=row['sim_steps'],
                                eef=p.tolist(),goal=commands[row['command_id']]['goal'],
                                carried_bodies=row['carried_bodies'],
                                activation_fraction=float(candidate['arc'][earlier]/candidate['total']),
                                intercept_fraction=fraction,
                                intercept_step=intercept['sim_steps']))
                        scene['sha256']=digest_scene(scene)
                        return scene,counts
        return None,counts
    finally:
        robot.shutdown()

