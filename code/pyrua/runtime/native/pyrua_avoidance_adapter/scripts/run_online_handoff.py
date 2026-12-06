

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import digest, read_json, timestamp, write_json
from collision_guardian.jobs import append_jsonl, process_identity, identity_alive, read_jsonl, run_process, terminate_identity
from collision_guardian.launcher import Services, port, runtime_environment
from collision_guardian.live_runner import live_child_environment


def prepare_case(args, task, case):
    
    scene = None
    if args.scene_root is not None:
        original = args.scene_root/'cases'/f'{args.suite}__t{task:02d}__s{args.seed}'/'scene.json'
        scene = read_json(original)
        for name in ('config', 'snapshot'):
            if digest(scene['source'][name]) != scene['source'][name+'_sha256']:
                raise ValueError('INITIAL_SOURCE_CHANGED:'+name)
        config = read_json(scene['source']['config'])
        if (config['libero']['suite'], config['libero']['task_id'], config['libero']['seed']) != (args.suite, task, args.seed):
            raise ValueError('TASK_SEED_SOURCE_MISMATCH')
    else:
        from collision_guardian.cli import catalog
        from collision_guardian.common import Case
        _, config = catalog(Case(args.suite, task, args.seed, 700))
    if args.board_policy == 'ab-midpoint-v1':
        config['object_trajectory_reference'] = True
        env_args = ['--board-policy', args.board_policy]
    elif args.board_policy == 'clean':
        env_args = []
    elif args.board_policy == 'unified':
        from collision_guardian.unified_disturbances import task_binding
        from libero.libero.envs.bddl_utils import robosuite_parse_problem
        parsed = robosuite_parse_problem(config['libero']['bddl_file'])
        binding = task_binding(parsed, args.disturbance_kind, args.disturbance_seed,
                               suite=args.suite, task=task, bddl_file=config['libero']['bddl_file'])
        if not binding['applicable']:
            raise ValueError(binding['reason'])
        config['unified_disturbance'] = binding
        env_args = []
    else:
        scene_path = case/'scene.json'
        write_json(scene_path, scene, exclusive=True)
        env_args = ['--scenario', str(scene_path)]
    if scene is not None:
        env_args += ['--initial-snapshot', scene['source']['snapshot']]
        write_json(case/'initial_source.json', {k: v for k, v in scene['source'].items()
                   if k in ('config', 'config_sha256', 'snapshot', 'snapshot_sha256')}, exclusive=True)
    write_json(case/'config.json', config, exclusive=True)
    return config, env_args


def progress_markdown(value, manifest):
    rows = {r['task']: r for r in value['rows']}
    valid = [r for r in rows.values() if r.get('status') == 'COMPLETE'
             and isinstance(r.get('official_success'), bool) and not r.get('artifact_error') and not r.get('agent_errors')]
    lines = ['# 原生在线实验进度', '',
             f"更新时间：{value['updated_at']}；状态：**{value['status']}**。", '',
             f"{manifest['suite']} · seed {manifest['seed']} · {manifest['arm']} · "
             f"GPU{manifest['physical_gpu']} · {manifest['workers']} workers · {manifest['model']}。", '',
             f"已结束 {len(rows)}/{value['planned']}；有效结果 {len(valid)}；"
             f"官方成功 {sum(r['official_success'] for r in valid)}/{len(valid)}；"
             f"运行异常 {len(rows)-len(valid)}。", '',
             f"插板策略：`{manifest['board_policy']}`；源码：`{manifest['source_commit'][:7]}`。", '',
             '| 任务 | 状态 / 官方结果 | 步数 | 插板阶段 | 插板 | 真实接触 | 接触后停滞 | 恢复次数 | 板高 / 下方空隙 | 未插原因 / 错误 |',
             '|---|---|---:|---|---|---|---|---:|---|---|']
    for task in manifest['tasks']:
        row = rows.get(task)
        active = value['active'].get(str(task), {})
        injection = (row or {}).get('injection') or active.get('insertion') or {}
        inserted = injection.get('placed', active.get('inserted', False))
        contact = (injection.get('first_contact_step') is not None or
                   active.get('moving_board_contact_substeps', 0) > 0)
        if row is None:
            label = '运行中' if active else '待运行'
        elif row not in valid:
            label = '运行异常'
        else:
            label = '成功' if row['official_success'] else '失败'
        center, size = injection.get('center'), injection.get('board_size_m')
        gap = injection.get('bottom_table_gap_m')
        geometry = (f"{size[2]*100:.1f}cm / {gap*100:.1f}cm" if size and gap is not None else '—')
        kind = (injection.get('stall_evidence') or {}).get('motion_kind')
        block_label = ('观察到（'+{'upward':'抬升','downward':'下降','horizontal':'水平'}.get(kind, '方向见证据')+'）'
                       if injection.get('stall_observed') else '未观察到')
        reason = (injection.get('reason') or (row or {}).get('error') or
                  (row or {}).get('artifact_error') or '—')
        phase = {'PRE_GRASP':'抓取前','POST_GRASP':'持物后'}.get(injection.get('phase'),'—')
        if injection.get('status') == 'SKIPPED':
            phase = '距离过近，跳过'
        lines.append(f"| task{task} | {label} | {(row or {}).get('sim_steps','—')} | "
                     f"{phase} | {'已插' if inserted else '未插'} | {'有' if contact else '无'} | {block_label} | "
                     f"{(row or active).get('recovery_count','—')} | {geometry} | {reason} |")
    lines += ['', '插入成功、物理接触和官方任务成功分别统计。GT 仅供私有插板与审计使用：抓取前要求空手，持物后要求确认抓住目标物；Guardian 使用原有传感器输入。', '',
              '同 seed 使用同一阶段、XY 和连线垂直板面。板宽20cm、厚3mm，下沿尽量到桌面上方1cm，上沿到当前 TCP 上方7cm，比 v7 向上增加5cm；仅为避免穿模裁剪边缘。', '',
              '后台每 20 秒更新；每 5 分钟保存进度快照。当前校准沿用探索性配置，本轮不是正式 benchmark 认证结果。']
    return '\n'.join(lines)+'\n'


def child_environment(env, config, arm, *, all_guardians=False):
    if arm not in ('guardian', 'control'):
        raise ValueError('unknown experiment arm')
    combined = all_guardians and arm == 'guardian'
    return live_child_environment(env, config, guardian_recovery=combined,
                                  collision_recovery=arm == 'guardian',
                                  all_guardians=combined)


def validate_control(case):
    
    environment_path = case/'evidence/live_environment.json'
    if not environment_path.exists():
        environment_path = case/'evidence/clean_environment.json'
    environment = read_json(environment_path)
    disabled = ('original_guardian_enabled', 'collision_recovery_enabled',
                'all_guardians_enabled', 'avoidance_worker_installed',
                'chunk_collision_interruption_enabled')
    flags = {name: environment.get(name) for name in disabled}
    if (any(value is not False for value in flags.values()) or
            environment.get('guardian_arm') != '0' or environment.get('avoidance_arm') != '0'):
        raise RuntimeError('CONTROL_HAS_GUARDIAN_ENABLED')
    events = read_jsonl(case/'tool_events.jsonl')
    armed = {'COLLISION_GUARDIAN_ARMED', 'GUARDIAN_RECOVERY_ARMED',
             'BRIDGE_COLLISION_CONTRACT_ARMED'}
    if (any(row.get('event') in armed for row in events) or
            read_jsonl(case/'collision/avoidance.jsonl')):
        raise RuntimeError('CONTROL_HAS_GUARDIAN_EVENTS')
    return dict(status='PASS', disabled_flags=flags, recovery_events=0)


def analyze(case):
    events = read_jsonl(case/'tool_events.jsonl')
    board_events = [r for r in read_jsonl(case/'evidence/events.jsonl')
                    if r.get('event') == 'BOARD_INSERTED']
    contacts = read_jsonl(case/'evidence/board_substeps.jsonl')
    recoveries = [r for r in read_jsonl(case/'collision/avoidance.jsonl')
                  if r.get('event') == 'AVOIDANCE_FINISH']
    begins = [r for r in read_jsonl(case/'collision/avoidance.jsonl')
              if r.get('event') == 'AVOIDANCE_BEGIN']
    insertion_stamp = board_events[0]['monotonic_s'] if board_events else float('inf')
    handoffs = []
    for recovery in recoveries:
        
        stamp = recovery.get('monotonic_s', recovery.get('t_monotonic_s'))
        if stamp is None:
            handoffs.append(dict(recovery=recovery, correlation='NEEDS_NATIVE_STEP_JOIN'))
            continue
        later = [r for r in events if r.get('monotonic_s', 0) >= stamp]
        returned = next((r for r in later if r['event'] == 'TOOL_RETURNED'), None)
        after = [r for r in later if returned and r['monotonic_s'] > returned['monotonic_s']]
        next_call = next((r for r in after if r['event'] == 'TOOL_CALL' and r['name'] != 'segment'), None)
        requests = [r for r in after if r['event'] == 'MAIN_MODEL_REQUEST' and
                    (not next_call or r['monotonic_s'] < next_call['monotonic_s'])]
        handoffs.append(dict(recovery=recovery, parent_tool_return=returned,
                             requests_before_next_motion=requests, next_motion=next_call,
                             fresh_model_request_before_motion=bool(requests)))
    result = dict(inserted=bool(board_events),
                  recoveries_started_before_insertion=sum(r['monotonic_s'] < insertion_stamp for r in begins),
                  insertion=board_events[0] if board_events else None,
                  physical_board_contact_substeps=len(contacts),
                  moving_board_contact_substeps=sum(any(c.get('moving') for c in r.get('contacts', [])) for r in contacts),
                  main_requests=sum(r['event'] == 'MAIN_MODEL_REQUEST' for r in events),
                  main_responses=sum(r['event'] == 'MAIN_MODEL_RESPONSE' for r in events),
                  main_errors=[r for r in events if r['event'] == 'MAIN_MODEL_ERROR'],
                  latest_event=events[-1] if events else None, handoffs=handoffs,
                  recovery_count=len(recoveries))
    write_json(case/'handoff_analysis.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description='Real online fixed-board diagnostic, with unmodified native planner decisions.')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scene-root', type=Path)
    p.add_argument('--board-policy', choices=('fixed-reference', 'ab-midpoint-v1', 'unified', 'clean'), default='fixed-reference')
    p.add_argument('--disturbance-kind', choices=('target_xy_offset', 'target_tipover', 'grasp_slip', 'retrieve'))
    p.add_argument('--disturbance-seed', type=int, default=700)
    p.add_argument('--suite', choices=('libero_spatial', 'libero_object', 'libero_goal'), default='libero_spatial')
    p.add_argument('--seed', type=int, default=51)
    p.add_argument('--planner-env', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--robosuite-root', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--tasks', type=int, nargs='+', default=[0, 2])
    p.add_argument('--arm', choices=('guardian', 'control'), default='guardian')
    p.add_argument('--model', default='openai-chat:glm-5.3-flash')
    p.add_argument('--all-guardians', action='store_true', help='also enable original Guardian recovery')
    p.add_argument('--episode-walltime', type=float, default=2400.)
    p.add_argument('--vla-endpoint')
    p.add_argument('--sam3-endpoint')
    p.add_argument('--vla-checkpoint', type=Path, required=True)
    p.add_argument('--sam3-checkpoint', type=Path, required=True)
    p.add_argument('--background', action='store_true')
    p.add_argument('--after-run', type=Path)
    a = p.parse_args()
    from collision_guardian.gpu import physical_index
    physical_index(a.gpu)
    if not 1 <= a.workers <= 4:
        raise ValueError('Expected one to four workers')
    if (a.board_policy == 'unified') != bool(a.disturbance_kind):
        p.error('--disturbance-kind requires --board-policy unified')
    if a.board_policy == 'unified' and a.scene_root is not None:
        p.error('unified disturbance requires a native seeded reset')
    if a.board_policy == 'clean' and a.scene_root is not None:
        p.error('clean mode requires a native seeded reset')
    if a.board_policy == 'fixed-reference' and a.scene_root is None:
        p.error('--scene-root is required for fixed-reference boards')
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if a.background:
        command=[a.python,'-B',str(Path(__file__).resolve()),
                 *[x for x in sys.argv[1:] if x!='--background']]
        with (root/'supervisor.log').open('x') as log:
            process=subprocess.Popen(command,cwd=WORK,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(root/'launch.json',dict(pid=process.pid,started_at=timestamp()),exclusive=True)
        print('BACKGROUND_PID',process.pid,flush=True)
        return
    if a.after_run is not None:
        queued_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip()
        while True:
            predecessor=read_json(a.after_run/'state.json')
            write_json(root/'queue.json',dict(status='WAITING_FOR_PREVIOUS',
                predecessor=str(a.after_run),predecessor_status=predecessor['status'],
                arm=a.arm, tasks=a.tasks, suite=a.suite, seed=a.seed, workers=a.workers, physical_gpu=a.gpu,
                source_commit=queued_revision,
                updated_at=timestamp()))
            if predecessor['status']!='RUNNING':
                if predecessor['status']!='COMPLETE':
                    raise RuntimeError('PREDECESSOR_NOT_COMPLETE')
                break
            previous_manifest=a.after_run/'MANIFEST.json'
            if previous_manifest.exists() and not identity_alive(read_json(previous_manifest).get('supervisor')):
                raise RuntimeError('PREDECESSOR_SUPERVISOR_STOPPED_WITHOUT_FINAL_STATE')
            time.sleep(20)
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip()!=queued_revision:
            raise RuntimeError('QUEUED_SOURCE_REVISION_CHANGED')
    if (root/'MANIFEST.json').exists():
        raise ValueError('RUN_ALREADY_EXISTS')
    env = runtime_environment(a)
    for dependency in reversed(env['PYTHONPATH'].split(os.pathsep)):
        if dependency and dependency not in sys.path:
            sys.path.insert(0, dependency)
    env.update(COLLISION_API_BASE=env['OPENAI_BASE_URL'],
               COLLISION_API_KEY=env['OPENAI_API_KEY'],
               COLLISION_PLANNER_MODEL=env.get('COLLISION_PLANNER_MODEL') or a.model.removeprefix('openai-chat:'),
               RPENT_MODEL_REASONING_EFFORT=env.get('RPENT_MODEL_REASONING_EFFORT', 'low'),
               AVOIDANCE_RECOVERY_CAP='1000',
               PYRUA_TRACE_PLANNER_REQUESTS='1',
               COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'),
               COLLISION_OWNED_GPU_PIDS=str(os.getpid()))
    from collision_guardian.glm_transport import metadata as glm_http_metadata
    from avoidance.retreat import ORIGIN_RETREAT_POLICY, RetreatConfig
    
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WORK, text=True).strip()
    manifest = dict(
        schema='pyrua-real-online-handoff-v1', source_commit=revision, repo=str(WORK.parent),
        main_policy='native-rpent-api-online-no-program-replay',
        arm=a.arm, original_guardian_enabled=a.all_guardians and a.arm == 'guardian',
        all_guardians_enabled=a.all_guardians and a.arm == 'guardian',
        holding_source='legacy_guardian', episode_walltime_s=a.episode_walltime,
        collision_guardian_enabled=a.arm == 'guardian',
        predecessor=None if a.after_run is None else str(a.after_run.resolve()),
        physical_gpu=a.gpu, workers=a.workers, tasks=a.tasks, suite=a.suite, seed=a.seed,
        formal_benchmark=False, model=a.model, reasoning_effort=env['RPENT_MODEL_REASONING_EFFORT'],
        collision_model=env['COLLISION_PLANNER_MODEL'],
        board_policy=a.board_policy,
        disturbance_kind=a.disturbance_kind,
        disturbance_seed=a.disturbance_seed if a.disturbance_kind else None,
        insertion_contract=('none' if a.board_policy == 'clean' else
                            'task-bound native disturbance after physics and before success check'
                            if a.board_policy == 'unified' else 'two-phase; post-midpoint-source-goal-first; else-pre-midpoint-initial-EEF-source; midpoint-goal-distance>half-head-width+2cm; fixed-segment-normal; private-GT-stage; table+1cm-to-tcp+7cm-height; no-penetration; no-effectiveness-gate; no-preview'
                            if a.board_policy == 'ab-midpoint-v1' else
                            'first-GT-grasp; bounded-frozen-pool; clearance>=10mm; PROGRAM-only'),
        collision_recovery_contract='bridge-original-goal-or-native-vla-v1',
        retreat_policy=ORIGIN_RETREAT_POLICY if a.arm == 'guardian' else None,
        retreat_minimum_actual_m=RetreatConfig().minimum_projected(True) if a.arm == 'guardian' else None,
        main_max_tokens=16384, collision_max_tokens=8192, collision_timeout_s=120,
        glm_http_transport=glm_http_metadata() if 'glm' in a.model else None,
        deepseek_http_transport=('deepseek-x25519-connect8-read120-retry2-v1'
                                 if 'deepseek' in a.model else None),
        calibration=str(a.calibration) if a.arm == 'guardian' else None,
        calibration_sha256=digest(a.calibration) if a.arm == 'guardian' else None,
        started_at=timestamp(), supervisor=process_identity(os.getpid()))
    write_json(root/'MANIFEST.json', manifest, exclusive=True)
    rows = {}
    lock = threading.RLock()
    done = threading.Event()

    def publish(status='RUNNING', report=False):
        with lock:
            active = {}
            for task in a.tasks:
                case = root/'cases'/f'task{task:02d}'
                if case.exists():
                    try:
                        info = analyze(case)
                    except json.JSONDecodeError:
                        continue  
                    active[str(task)] = dict(main_requests=info['main_requests'],
                        main_responses=info['main_responses'], main_errors=info['main_errors'],
                        recovery_count=info['recovery_count'], latest_event=info['latest_event'],
                        inserted=info['inserted'], insertion=info['insertion'],
                        recoveries_started_before_insertion=info['recoveries_started_before_insertion'],
                        physical_board_contact_substeps=info['physical_board_contact_substeps'],
                        moving_board_contact_substeps=info['moving_board_contact_substeps'])
            value = dict(status=status, updated_at=timestamp(), planned=len(a.tasks),
                         rows=list(rows.values()), active=active)
            write_json(root/'state.json', value)
            for name in ('PROGRESS.md', 'REPORT.md'):
                pending = root/(name+'.pending')
                pending.write_text(progress_markdown(value, manifest))
                pending.replace(root/name)
            if report:
                append_jsonl(root/'progress_5min.jsonl', value)

    def monitor():
        previous = 0
        while not done.wait(20):
            report = time.monotonic()-previous >= 300
            publish(report=report)
            if report:
                previous = time.monotonic()

    publish(report=True)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        with Services(a, env, root/'services') as services:
            services.ensure()

            def run(task):
                case = root/'cases'/f'task{task:02d}'
                case.mkdir(parents=True, exist_ok=False)
                config, injection_args = prepare_case(a, task, case)
                runtime_config = dict(config, _avoidance_calibration=str(a.calibration.resolve()))
                child = child_environment(services.env, runtime_config, a.arm,
                                          all_guardians=a.all_guardians)
                child.update(AVOIDANCE_OUT=str(case/'collision'),
                             AVOIDANCE_ENDPOINT_OUT=str(case/'collision/task_endpoint'),
                             PYRUA_GLM_HTTP_LOG=str(case/'glm_http.jsonl'),
                             HF_HUB_OFFLINE='1')
                child['PYRUA_DEEPSEEK_HTTP_LOG'] = str(case/'deepseek_http.jsonl')
                number = port()
                endpoint = f'http://127.0.0.1:{number}'
                worker = services.spawn(f'env_task{task:02d}', [a.python, '-B', '-m',
                    'collision_guardian.env_server', '--config', str(case/'config.json'),
                    '--out', str(case/'evidence'), *injection_args, '--gpu', str(a.gpu),
                    '--port', str(number)], env=child)
                identity = process_identity(worker.pid)
                result = dict(task=task, status='STARTING', official_success=None)
                try:
                    services.wait(endpoint, worker)
                    if a.all_guardians and a.arm == 'guardian':
                        environment_file = case/'evidence/live_environment.json'
                        if not environment_file.exists():
                            environment_file = case/'evidence/clean_environment.json'
                        environment = read_json(environment_file)
                        child['GUARDIAN_TABLE_Z'] = str(environment['table_z_m'])
                    write_json(case/'guardian_switches.json', dict(
                        GUARDIAN_ARM=child['GUARDIAN_ARM'],
                        AVOIDANCE_ARM=child['AVOIDANCE_ARM'],
                        support_table_z=child.get('GUARDIAN_TABLE_Z'),
                        holding_source='legacy_guardian'))
                    if a.arm == 'control':
                        result['control_validation'] = validate_control(case)
                    command = [a.python, '-B', '-m', 'guardian_collision_rpent',
                        '--record-program', str(case/'execution_program.json'),
                        '--env', 'libero', '--libero-type', 'standard',
                        '--suite', a.suite, '--task', str(task), '--seed', str(a.seed),
                        '--max-episode-steps', '10000', '--env-endpoint', endpoint,
                        '--vla-endpoint', services.vla, '--sam3-endpoint', services.sam,
                        '--planner', 'api', '--model', a.model,
                        '--base-url', child['OPENAI_BASE_URL'], '--max-turns', '40',
                        '--max-tokens', '16384', '--output-dir', str(case/'agent')]
                    with (case/'agent_process.log').open('x') as log:
                        process = run_process(command, cwd=WORK, env=child, stdout=log,
                            timeout_s=a.episode_walltime, on_start=lambda value: write_json(case/'agent_job.json', value))
                    official = read_jsonl(case/'evidence/results.jsonl')
                    analysis = analyze(case)
                    import re
                    agent_errors = re.findall(r'\[agent\] error:\s*([^\n]+)',
                                              (case/'agent_process.log').read_text(errors='replace'))
                    if a.arm == 'control':
                        result['control_validation'] = validate_control(case)
                    evidence = official[-1] if official else {}
                    result.update(status='TIMEOUT' if process['timed_out'] else
                        'COMPLETE' if process['returncode'] == 0 and official and not analysis['main_errors'] and not agent_errors else 'ERROR',
                        process=process, official_success=evidence.get('official_success'),
                        sim_steps=evidence.get('sim_steps'), injection=evidence.get('injection'),
                        artifact_error=evidence.get('artifact_error'), agent_errors=agent_errors,
                        main_requests=analysis['main_requests'], main_responses=analysis['main_responses'],
                        recovery_count=analysis['recovery_count'])
                    result['recoveries_started_before_insertion']=analysis['recoveries_started_before_insertion']
                except Exception as exc:
                    result.update(status='ERROR', error_type=type(exc).__name__, error=str(exc)[:200])
                finally:
                    terminate_identity(identity)
                    worker.wait(timeout=15)
                from collision_guardian.terminal_result import apply_terminal_execution
                result = apply_terminal_execution(case, result)
                write_json(case/'result.json', result)
                return result

            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                futures = {pool.submit(run, t): t for t in a.tasks}
                for future in as_completed(futures):
                    t = futures[future]
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = dict(task=t, status='ERROR', error_type=type(exc).__name__)
                    with lock:
                        rows[t] = row
                    publish(report=True)
    finally:
        done.set()
        thread.join(timeout=25)
        publish(status='COMPLETE' if len(rows) == len(a.tasks) else 'INTERRUPTED', report=True)


if __name__ == '__main__':
    main()
