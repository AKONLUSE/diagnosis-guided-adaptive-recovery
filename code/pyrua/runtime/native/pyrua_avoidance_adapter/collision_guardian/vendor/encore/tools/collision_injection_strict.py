





from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np

from collision_guardian.vendor.encore.tools.floating_board_detection import read_rows,write_json
from collision_guardian.vendor.encore.tools.task_preserving_injection import (digest_file,physical_model_signature,
    sample_certified_scenario,certified_scene_valid,ShadowRejected,candidate_specs)
from collision_guardian.vendor.encore.tools.collision_video_quality import (validate_quality_manifest,
    MAX_REPEAT_CHANNEL_DIFFERENCE,MAX_REPEAT_MEAN_DIFFERENCE)

SCHEMA='encore-task-preserving-obstacle-v2'
CANDIDATE_SCHEMA='encore-private-injection-candidate-v2'
CERTIFICATE_SCHEMA='encore-original-failure-task-certificate-v2'
POLICY=dict(mode='task-preserving-v2',variable_board_size=True,
    original_program_failure_required=True,no_detector_interruption=True,
    native_task_success_required=True,video_content_required=True,
    full_arm_physics_audit=True,actual_activation_state_binding=True,
    verified_detour_required=True,witness_rollouts=True,task_completion_required=True,
    goal_space_protection=True,private_injector_privilege=True,online_detector_privilege=False)


def load(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}


def geometry_identity(scene):
    data={key:scene[key] for key in ('board_size_m','center','quat_wxyz','normal','reference')}
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()



def _goal_access_valid(scene,clean=None):
    from collision_guardian.vendor.encore.tools.injection_goal_access import scene_goal_access_valid
    return scene_goal_access_valid(scene,clean)


def candidate_payload_valid(scene):
    try:
        size=np.asarray(scene['board_size_m'],float)
        quat=np.asarray(scene['quat_wxyz'],float)
        normal=np.asarray(scene['normal'],float)
        return bool(scene.get('schema')==CANDIDATE_SCHEMA and scene.get('status')=='CANDIDATE' and
            size.shape==(3,) and np.isfinite(size).all() and np.all(size>0) and
            quat.shape==(4,) and np.isfinite(quat).all() and np.isclose(np.linalg.norm(quat),1.) and
            normal.shape==(3,) and np.isclose(np.linalg.norm(normal),1.) and
            geometry_identity(scene)==scene['private_geometry_sha256'] and
            len(scene['certification']['physical_model_sha256'])==64 and
            _goal_access_valid(scene,scene.get('private_clean_reference')))
    except (KeyError,ValueError,TypeError):return False


def activation_state(robot,context,offset):
    from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state
    from collision_guardian.vendor.encore.tools.floating_board_detours import controller_snapshot
    sim=robot.env.env.sim
    names=('agentview_image','guardian_topview_image')
    arrays={name:np.ascontiguousarray(robot.obs[name]) for name in names}
    images={name:hashlib.sha256(image.tobytes()).hexdigest() for name,image in arrays.items()}
    pixels={name:dict(shape=list(image.shape),dtype=str(image.dtype),
        rgb_zlib_base64=base64.b64encode(zlib.compress(image.tobytes())).decode('ascii'))
        for name,image in arrays.items()}
    cache=controller_snapshot(robot)
    for key in ('__observables__','__observation__','__obs_cache__'):
        cache[key]={name:value for name,value in cache.get(key,{}).items() if
            (name.startswith('robot0_') and 'image' not in name and 'depth' not in name) or
            name in ('agentview_image','agentview_depth','guardian_topview_image','guardian_topview_depth')}
    motion={key:context.get(key) for key in ('command_id','source','start','goal','rotation','seconds','gripper_command','step_start')}
    return dict(schema='encore-strict-activation-state-v1',sim_steps=robot.sim_steps,
        time_s=float(sim.data.time),integration_state=capture_integration_state(sim).tolist(),
        controller_state=cache,camera_observation_sha256=images,camera_observation_pixels=pixels,
        context=motion,command_step=int(offset),physical_model_sha256=physical_model_signature(sim.model))


def _close(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_close(a[key],b[key]) for key in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(_close(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool) and not isinstance(b,bool):
        return bool(np.isclose(a,b,atol=1e-7,rtol=0.,equal_nan=False))
    return a==b


def camera_activation_binding(expected,actual):
    
    hashes=expected.get('camera_observation_sha256',{})
    other=actual.get('camera_observation_sha256',{})
    if not hashes or hashes.keys()!=other.keys():
        return dict(matched=False,reason='CAMERA_OBSERVATION_KEYS_MISMATCH')
    metrics=[]
    try:
        for name,digest in hashes.items():
            if digest==other[name]:
                metrics.append(dict(camera=name,exact=True))
                continue
            images=[]
            for state,expected_hash in ((expected,digest),(actual,other[name])):
                packed=state['camera_observation_pixels'][name]
                shape=tuple(packed['shape'])
                if packed['dtype']!='uint8' or len(shape)!=3 or shape[2]!=3 or np.prod(shape)>16*1024*1024:
                    raise ValueError('INVALID_CAMERA_PIXEL_SHAPE')
                raw=zlib.decompress(base64.b64decode(packed['rgb_zlib_base64'],validate=True))
                if hashlib.sha256(raw).hexdigest()!=expected_hash:
                    raise ValueError('CAMERA_PIXEL_HASH_MISMATCH')
                images.append(np.frombuffer(raw,np.uint8).reshape(shape))
            if images[0].shape!=images[1].shape:raise ValueError('CAMERA_PIXEL_SHAPE_MISMATCH')
            difference=np.abs(images[0].astype(np.int16)-images[1].astype(np.int16))
            metric=dict(camera=name,exact=False,maximum_difference=int(difference.max()),
                mean_absolute_difference=float(difference.mean()),changed_channels=int(np.count_nonzero(difference)))
            metrics.append(metric)
            if (metric['maximum_difference']>MAX_REPEAT_CHANNEL_DIFFERENCE or
                    metric['mean_absolute_difference']>MAX_REPEAT_MEAN_DIFFERENCE):
                return dict(matched=False,reason='CAMERA_OBSERVATION_CONTENT_MISMATCH',cameras=metrics)
    except (KeyError,ValueError,TypeError,zlib.error) as exc:
        return dict(matched=False,reason='CAMERA_PIXEL_COMPARISON_UNAVAILABLE',detail=str(exc),cameras=metrics)
    return dict(matched=True,cameras=metrics,max_channel_difference=MAX_REPEAT_CHANNEL_DIFFERENCE,
                max_mean_channel_difference=MAX_REPEAT_MEAN_DIFFERENCE)


def validate_activation_binding(scene,actual):
    expected=load(Path(scene['certification']['control_folder'])/'private_activation_state.json')
    if not expected:return dict(matched=False,reason='MISSING_CERTIFIED_ACTIVATION_STATE')
    fields=('sim_steps','time_s','integration_state','controller_state','context','command_step',
            'physical_model_sha256')
    failed=[name for name in fields if not _close(expected.get(name),actual.get(name))]
    cameras=camera_activation_binding(expected,actual)
    if not cameras['matched']:failed.append('camera_observation_sha256')
    return dict(matched=not failed,failed_fields=failed,camera_comparison=cameras,
                certified_state_sha256=digest_file(Path(scene['certification']['control_folder'])/'private_activation_state.json'))


def reference_program_metadata(clean):
    clean=Path(clean)
    data=load(clean/'private_program_metadata.json')
    if not data:
        
        commands=[clean.parent/name for name in ('clean_command.json','reference_command.json')]
        command=next((load(path) for path in commands if path.is_file()),None)
        if isinstance(command,list):
            def argument(name,default=None):
                return command[command.index(name)+1] if name in command else default
            data=dict(schema='encore-private-program-reference-v1',seed=int(argument('--episode-list')),
                program=argument('--program'),bddl=argument('--bddl'),config=argument('--config'),
                snapshot=argument('--collision-snapshot-save') or argument('--collision-snapshot-load'),
                language=argument('--language',''),horizon=int(argument('--horizon',4000)),episode_timeout_s=float(argument('--ep-timeout',1200)))
            for name in ('program','bddl','config','snapshot'):
                data[name+'_sha256']=digest_file(data[name])
    for name in ('program','bddl','config','snapshot'):
        if not data.get(name) or not Path(data[name]).is_file() or digest_file(data[name])!=data.get(name+'_sha256'):
            raise ValueError('MISSING_OR_CHANGED_PRIVATE_PROGRAM_REFERENCE:'+name)
    return data


def original_program_failure(folder,clean,*,require_failed_native=True):
    
    folder,clean=Path(folder),Path(clean)
    rows=read_rows(folder/'results.jsonl') if (folder/'results.jsonl').is_file() else []
    result=rows[-1] if rows else {}
    diagnostic=load(folder/'diagnostic_summary.json')
    events=read_rows(folder/'events.jsonl') if (folder/'events.jsonl').is_file() else []
    if result.get('benchmark_success') is True:
        return dict(verified=False,reason='ORIGINAL_PROGRAM_SUCCEEDED')
    if result.get('benchmark_success') is not False or result.get('program_returncode')!=0:
        return dict(verified=False,reason='ORIGINAL_PROGRAM_DID_NOT_FINISH_NORMALLY')
    if any(result.get(key) for key in ('error','program_error','artifact_error','video_error')):
        return dict(verified=False,reason='ORIGINAL_PROGRAM_EXECUTION_ERROR')
    if (diagnostic.get('observe_only') is not True or diagnostic.get('status')!='PROGRAM_ENDED' or
            any(event['event'] in ('DETECTED_STOP','GUARDIAN_COLLISION_TRIGGER','RECOVERY_MOTION_STALL') for event in events) or
            any(diagnostic.get('services_called',{}).values())):
        return dict(verified=False,reason='ORIGINAL_PROGRAM_WAS_INTERRUPTED')
    if not validate_quality_manifest(folder):
        return dict(verified=False,reason='ORIGINAL_CONTROL_VIDEO_CONTENT_INVALID')
    inserted=[event for event in events if event['event']=='BOARD_INSERTED']
    if len(inserted)!=1 or inserted[0].get('insertion_penetrations'):
        return dict(verified=False,reason='ORIGINAL_CONTROL_INJECTION_INVALID')
    if not (folder/'private_activation_state.json').is_file():
        return dict(verified=False,reason='ORIGINAL_ACTIVATION_STATE_MISSING')
    contacts=read_rows(folder/'private_contacts.jsonl')
    clean_commands=read_rows(clean/'commands.jsonl')
    blocked=[]
    for command in read_rows(folder/'commands.jsonl'):
        goal=np.asarray(command['goal'])
        residual=float(np.linalg.norm(goal-command['actual_end']))
        matches=[row for row in clean_commands if np.linalg.norm(goal-np.asarray(row['goal']))<.005]
        if not matches:continue
        clean_residual=min(float(np.linalg.norm(np.asarray(row['goal'])-row['actual_end'])) for row in matches)
        support=[row for row in contacts if row['command_id']==command['command_id'] and row['moving_board_contacts']]
        native_status=command.get('native_motion_report',{}).get('status')
        if residual>max(.03,clean_residual+.02) and support and native_status in ('not_converged','stalled','terminated'):
            blocked.append(dict(command_id=command['command_id'],goal=goal.tolist(),residual_m=residual,
                clean_residual_m=clean_residual,first_contact_step=support[0]['sim_steps'],
                last_contact_step=support[-1]['sim_steps'],native_report=command.get('native_motion_report',{})))
    if not blocked and require_failed_native:return dict(verified=False,reason='NO_BOARD_SUPPORTED_FAILED_NATIVE_COMMAND')
    physical=any(row.get('moving_board_contacts') for row in contacts)
    micro=folder/'private_contact_micro.npz'
    if not physical and micro.is_file():
        with np.load(micro,allow_pickle=False) as archive:
            physical=bool(np.any(archive['board_force_n']>=.1))
    if not physical:return dict(verified=False,reason='NO_PHYSICAL_BOARD_CONTACT_EVIDENCE')
    return dict(verified=True,reason=None,original_program_success=False,
        original_program_returncode=0,uninterrupted=True,blocked_commands=blocked,
        final_sim_steps=result['sim_steps'])


def run_original_control(scene,trial,metadata,clean,*,policy=None,require_failed_native=True):
    candidate=copy.deepcopy(scene)
    candidate.update(schema=CANDIDATE_SCHEMA,status='CANDIDATE',sampling_policy=dict(POLICY if policy is None else policy),
                     private_clean_reference=str(Path(clean).resolve()))
    candidate.pop('sha256',None)
    candidate['private_geometry_sha256']=geometry_identity(candidate)
    candidate['sha256']=hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest()
    candidate_file=Path(trial)/'private_candidate.json'
    write_json(candidate_file,candidate)
    folder=Path(trial)/'original_program_control'
    from collision_guardian.evaluator import run_private_control
    timing=run_private_control(metadata,candidate_file,folder)
    verdict=original_program_failure(folder,clean,require_failed_native=require_failed_native) if timing['returncode']==0 else dict(
        verified=False,reason='ORIGINAL_CONTROL_PROCESS_FAILURE',returncode=timing['returncode'])
    verdict.update(control_folder=str(folder.resolve()),timing=timing)
    write_json(Path(trial)/'original_program_verdict.json',verdict)
    return verdict



def original_control_binding(scene,folder,clean):
    
    folder,clean=Path(folder),Path(clean)
    try:
        candidate=load(folder.parent/'private_candidate.json')
        if not candidate_payload_valid(candidate) or geometry_identity(candidate)!=geometry_identity(scene):
            return dict(matched=False,reason='ORIGINAL_CONTROL_CANDIDATE_MISMATCH')
        inserted=[row for row in read_rows(folder/'events.jsonl') if row['event']=='BOARD_INSERTED']
        if len(inserted)!=1:
            return dict(matched=False,reason='ORIGINAL_CONTROL_INSERTION_COUNT')
        event=inserted[0]
        expected={key:scene[key] for key in ('center','quat_wxyz','normal','board_size_m')}
        expected.update(command_id=scene['reference']['command_id'],
            command_step=scene['reference']['command_step'],sim_steps=scene['reference']['sim_steps'])
        failed=[key for key,value in expected.items() if not _close(event.get(key),value)]
        if failed:return dict(matched=False,reason='ORIGINAL_CONTROL_GEOMETRY_OR_TIMING_MISMATCH',fields=failed)
        reference=reference_program_metadata(clean)
        executed=reference_program_metadata(folder)
        keys=('program_sha256','bddl_sha256','config_sha256','snapshot_sha256',
              'seed','language','horizon','episode_timeout_s')
        failed=[key for key in keys if not _close(reference.get(key),executed.get(key))]
        if failed:return dict(matched=False,reason='ORIGINAL_CONTROL_PROGRAM_INPUT_MISMATCH',fields=failed)
        initial=load(folder/'initial_pair.json').get('fingerprint')
        if not initial or initial!=load(clean/'initial_pair.json').get('fingerprint'):
            return dict(matched=False,reason='ORIGINAL_CONTROL_INITIAL_STATE_MISMATCH')
        if initial!=scene['certification']['initial_fingerprint']:
            return dict(matched=False,reason='ORIGINAL_CONTROL_CERTIFIED_INITIAL_STATE_MISMATCH')
        actual=load(folder/'private_activation_state.json')
        if (actual.get('sim_steps')!=scene['reference']['sim_steps'] or
                actual.get('command_step')!=scene['reference']['command_step'] or
                actual.get('physical_model_sha256')!=scene['certification']['physical_model_sha256']):
            return dict(matched=False,reason='ORIGINAL_CONTROL_ACTIVATION_MISMATCH')
        return dict(matched=True,geometry_sha256=geometry_identity(scene),initial_fingerprint=initial)
    except (KeyError,OSError,TypeError,ValueError) as exc:
        return dict(matched=False,reason='ORIGINAL_CONTROL_BINDING_UNAVAILABLE',detail=str(exc))


def strict_scene_valid(scene,*,verify_artifacts=False):
    if scene.get('schema')=='encore-task-preserving-obstacle-v3':
        from collision_guardian.vendor.encore.tools.task_preserving_rrt import constructive_scene_valid
        return constructive_scene_valid(scene,verify_artifacts=verify_artifacts)
    try:
        proof=scene['certification']
        if (scene.get('schema')!=SCHEMA or scene.get('status')!='READY' or proof.get('schema')!=CERTIFICATE_SCHEMA or
                proof.get('geometry_sha256')!=geometry_identity(scene) or proof.get('original_program_failure') is not True or
                proof.get('no_detector_interruption') is not True or proof.get('video_content_valid') is not True):
            return False
        native=load(proof['native_scene_file'])
        if (not certified_scene_valid(native,verify_artifacts=verify_artifacts) or
                geometry_identity(native)!=geometry_identity(scene) or
                not validate_quality_manifest(Path(native['certification']['evidence_file']).parent)):
            return False
        verdict=original_program_failure(proof['control_folder'],proof['clean_reference'])
        if not verdict['verified']:return False
        if not original_control_binding(scene,proof['control_folder'],proof['clean_reference'])['matched']:return False
        metadata=reference_program_metadata(proof['clean_reference'])
        if metadata['program_sha256']!=proof['original_program_sha256']:return False
        if verify_artifacts:
            for name,expected in {**proof['source_sha256'],**proof['artifacts']}.items():
                if not Path(name).is_file() or digest_file(name)!=expected:return False
        return True
    except (KeyError,OSError,ValueError,TypeError):return False


def strict_candidate_specs(verifier,rng):
    
    
    bank=((.09,.008,.08),(.06,.008,.06),(.04,.006,.04),
          (.12,.010,.12),(.16,.010,.12),(.20,.012,.16))
    prototypes=[];seen=set()
    for spec in candidate_specs(verifier.trace,verifier.commands,rng,
                                geometry=verifier.geometry,arrays=verifier.arrays):
        key=(spec['command_id'],spec['activation_index'],spec['intercept_index'],tuple(spec['center']))
        if key not in seen:
            seen.add(key);prototypes.append(spec)
    for round_index in range(len(bank)):
        for index,spec in enumerate(prototypes):
            size=bank[(index+round_index)%3] if round_index<3 else bank[round_index]
            yield dict(spec,board_size_m=list(size))


def sample_strict_scenario(robot,clean,suite,task,episode,master=700,*,output=None,max_trials=64):
    clean=Path(clean)
    try:metadata=reference_program_metadata(clean)
    except ValueError as exc:
        return dict(schema=SCHEMA,status='INJECTION_FAILED',reason=str(exc),candidates_checked=0,
                    sampling_policy=dict(POLICY),suite=suite,task=task,episode=episode)
    if not validate_quality_manifest(clean):
        return dict(schema=SCHEMA,status='INJECTION_FAILED',reason='CLEAN_VIDEO_CONTENT_INVALID',candidates_checked=0,
                    sampling_policy=dict(POLICY),suite=suite,task=task,episode=episode)
    def filter_candidate(verifier,spec):
        try:return verifier.probe_original_motion(spec)
        except ShadowRejected as exc:return dict(verified=False,reason=exc.reason,details=exc.details)
    def accept(scene,trial,proof):
        if not validate_quality_manifest(trial):return dict(verified=False,reason='NATIVE_WITNESS_VIDEO_INVALID')
        return run_original_control(scene,trial,metadata,clean)
    native=sample_certified_scenario(robot,clean,suite,task,episode,master,output=output,max_trials=max_trials,
        candidate_filter=filter_candidate,candidate_acceptor=accept,candidate_source=strict_candidate_specs,
        protect_reference_postures=False)
    if native['status']!='READY':
        native.update(schema=SCHEMA,sampling_policy=dict(POLICY),reason='NO_STRICT_CERTIFIED_CANDIDATE')
        return native
    folder=Path(native['certification']['evidence_file']).parent
    native_file=folder/'native_scene.v1.json'
    write_json(native_file,native)
    scene=copy.deepcopy(native);scene.update(schema=SCHEMA,sampling_policy=dict(POLICY))
    original=native['strict_control'];base=native['certification']
    artifacts=dict(base['artifacts'])
    artifacts[str(native_file.resolve())]=digest_file(native_file)
    for path in Path(original['control_folder']).rglob('*'):
        if path.is_file():artifacts[str(path.resolve())]=digest_file(path)
    for name in ('private_candidate.json','original_program_command.json','original_program_verdict.json'):
        path=folder/name
        artifacts[str(path.resolve())]=digest_file(path)
    source=dict(base['source_sha256'])
    for key in ('program','bddl','config','snapshot'):source[metadata[key]]=metadata[key+'_sha256']
    for name in ('collision_injection_strict.py','collision_video_quality.py','task_preserving_injection.py',
                 'floating_board_scenarios.py','floating_board_detection.py','floating_board_detours.py','fair_run.py'):
        path=Path(__file__).resolve().parent/name
        source[str(path)]=digest_file(path)
    scene['certification']=dict(base,schema=CERTIFICATE_SCHEMA,geometry_sha256=geometry_identity(scene),
        native_scene_file=str(native_file.resolve()),control_folder=original['control_folder'],
        clean_reference=str(clean.resolve()),original_program_sha256=metadata['program_sha256'],
        original_program_failure=True,no_detector_interruption=True,video_content_valid=True,
        source_sha256=source,artifacts=artifacts)
    scene.pop('sha256',None)
    scene['sha256']=hashlib.sha256(json.dumps(scene,sort_keys=True).encode()).hexdigest()
    if not strict_scene_valid(scene,verify_artifacts=True):raise RuntimeError('STRICT_CERTIFICATE_AUDIT_FAILED')
    return scene


def render_strict_report(out,manifest):
    out=Path(out);entries=list(manifest['cases'].values())
    done=sum(entry['status']=='COMPLETE' for entry in entries)
    verified=sum(bool(entry.get('strict_verified')) for entry in entries)
    constructive=manifest.get('sampling_policy',{}).get('mode')=='task-preserving-v3'
    witness_rule=('独立 RRT 路线先执行完成任务，随后依据其全动态扫掠空间约束障碍生成；固定动作重放仍完成任务。'
        if constructive else '失败命令有真实板接触和原生未到点支持；私有替代路线完成官方任务。')
    lines=['# 严格障碍注入：原程序失败、替代路线成功、视频内容正确','',
        f"状态：{manifest['status']}；已结束 {done}/{len(entries)} 场景；完整验收 {verified} 场景。",'',
        '每个接受场景都要求：clean官方成功；同初态、同障碍的原冻结程序在无检测中断时完整执行且官方失败；',
        witness_rule+' 原程序须有真实板接触；两路视频通过源画面重复、视角区分、逐帧内容及完整解码检查。',
        '原程序成功、检测器提前停止、运行/服务错误、没有接触支持的任务失败，以及视频异常，都不能作为有效注入。',
        '报警只记录，不中断原程序。未找到合格场景保留在计划分母，不自动退回历史生成方法。',
        ('v3 可接受所有命令到点但官方任务失败；没有未到点硬门槛。有限搜索失败不表示没有可行路线。' if constructive else 'v2 要求失败命令未到点。'),
        ('本轮还要求当前及后续目标的工具/持物 XY 足迹竖直通道无障碍覆盖；水平板不能放在 G 上方/下方，倾斜板也检查完整投影。'
            if manifest.get('sampling_policy',{}).get('goal_access_constraint_required') else '历史版本未要求目标竖直通道，不追认为新规则合格。'), '',
        '|套件|任务|seed|场景|原程序无中断失败|替代路线成功|视频内容|目标通道|完整验收|原因|',
        '|---|---|---:|---|---|---|---|---|---|---|']
    for entry in entries:
        verdict=entry.get('injected',{}).get('strict_verdict') or {}
        lines.append(f"|{entry['suite']}|{entry['task']}|{entry['seed']}|{entry.get('scenario_status',entry['status'])}|"
            f"{verdict.get('verified','—')}|{entry.get('task_certified','—')}|{entry.get('video_content_pass','—')}|{entry.get('goal_access_verified','—')}|{entry.get('strict_verified','—')}|"
            f"{entry.get('scenario_reason') or verdict.get('reason') or entry.get('injected',{}).get('reason') or '—'}|")
    lines+=['','## 边界','',
        '这是LIBERO中保存的模型、状态、控制器与指定恢复协议下的执行证据。证明至少一条路线可完成任务，不保证任意Agent输出成功。',
        '私有认证可读取真值，但其路线和真值不进入Agent或在线检测器。冻结程序、FairApi和低层控制律不修改。',
        '视频按每个实际控制步生成；画面重绘若重试，只发生在同一冻结物理状态并写入逐帧记录，不删掉控制步。', '',
        '[视频索引](VIDEOS.md) · [逐场景CSV](RESULTS.csv) · [完整manifest](manifest.json) · [指标](METRICS.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
