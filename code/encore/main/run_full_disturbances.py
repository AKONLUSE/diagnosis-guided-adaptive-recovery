import argparse
from collections import Counter
from datetime import datetime
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from zoneinfo import ZoneInfo

from board_contract import digest
from budget_config import full_budget_settings
from run_board_insert import select_cases

ROOT = Path(__file__).resolve().parents[1]


def full_cases():
    plan = json.loads((ROOT/'main/PILOT_PLAN.json').read_text())
    rows = {}
    for episode in plan['episodes']:
        if episode['arm'] != 'full':
            continue
        row = dict(episode['manifest_row'])
        row['bddl'] = str(ROOT/'dependencies/bddl'/Path(*Path(row['bddl']).parts[-2:]))
        if row['id'] in rows:
            raise ValueError('duplicate Full case')
        rows[row['id']] = row
    for row in select_cases([51, 52, 53]):
        if row['id'] in rows:
            raise ValueError('duplicate board case')
        rows[row['id']] = row
    if len(rows) != 1071 or {r['seed'] for r in rows.values()} != {51, 52, 53}:
        raise ValueError('expected 1071 cases across seeds 51, 52, 53')
    return sorted(rows.values(), key=lambda r: (r['cell'], r['seed'], r['kind'] != 'clean', r['kind']))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def read_progress(path):
    result = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            result[row['id']] = row
    return result


def failed(row):
    return bool('benchmark_success' not in row or row.get('error') or row.get('program_error') or
                row.get('infra_error') or row.get('returncode'))


def status(out, config, state, pid, returncode=None):
    progress = read_progress(out/'jobs/full/progress.jsonl')
    by_kind = {}
    for kind, scheduled in config['counts'].items():
        rows = [r for r in progress.values() if r['kind'] == kind]
        errors = sum(failed(r) for r in rows)
        by_kind[kind] = dict(scheduled=scheduled, completed=len(rows), valid=len(rows)-errors,
            successes=sum(bool(r.get('benchmark_success')) and not failed(r) for r in rows), errors=errors)
    now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    active = 0
    if pid:
        import psutil
        try:
            for child in psutil.Process(pid).children(recursive=True):
                try:
                    if any(a.endswith('/run_recorded.py') for a in child.cmdline()):
                        active += 1
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
    value = dict(state=state, updated_at=now, supervisor_pid=os.getpid(), runner_pid=pid,
        returncode=returncode, workers=config['workers'], active_workers=active,
        scheduled=config['scheduled'], completed=len(progress),
        successes=sum(v['successes'] for v in by_kind.values()),
        errors=sum(v['errors'] for v in by_kind.values()), by_kind=by_kind,
        source_commit=config['source_commit'], model=config['model'], collision='on', gpu=config['gpu'])
    write_json(out/'STATUS.json', value)
    lines = ['# DiMuRe Full 三 seeds 全干扰', '',
        f"状态：**{state}**；更新时间：{now}（北京时间）。",
        f"完成 {value['completed']}/{value['scheduled']}；任务成功 {value['successes']}；运行错误 {value['errors']}。",
        f"Workers：{config['workers']}，当前活动 {active}；物理 GPU {config['gpu']}；DeepSeek：{config['model']}；collision：on。",
        f"固定源码提交：`{config['source_commit']}`。后台 supervisor PID：{os.getpid()}。", '',
        '| 干扰 | 预定 | 完成 | 有效 | 任务成功 | 错误 |', '|---|---:|---:|---:|---:|---:|']
    for kind, values in by_kind.items():
        lines.append('| '+kind+' | '+' | '.join(str(values[k]) for k in ('scheduled','completed','valid','successes','errors'))+' |')
    board = [r.get('board_insert', {}) for r in progress.values() if r['kind'] == 'board_insert']
    lines.extend(['', f"插板：已记录 {len(board)} 回合；实际插入 {sum(bool(b.get('inserted')) for b in board)}；发生接触 {sum(bool(b.get('contact_seen')) for b in board)}。",
        '未完成、启动错误和未插板回合均保留，不将它们写成避障成功。', '',
        '详细回合、录像和日志：`jobs/full/`。完整任务结束后写入 `COMPLETE.json`；失败则写入 `FAILED.json`。'])
    pending = out/'STATUS.md.tmp'
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(out/'STATUS.md')
    return value


def owned_services(folder):
    if folder is None:
        return []
    import psutil
    result = []
    for path in Path(folder).glob('*.json'):
        record = json.loads(path.read_text())
        if 'create_time' not in record:
            continue
        try:
            process = psutil.Process(record['pid'])
            if process.create_time() == record['create_time'] and process.cmdline() == record['command']:
                result.append(process)
        except psutil.Error:
            pass
    return result


def terminate_tree(process):
    import psutil
    try:
        processes = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        processes = []
    for child in reversed(processes):
        try:
            child.terminate()
        except psutil.Error:
            pass
    process.terminate()
    _, alive = psutil.wait_procs(processes, timeout=10)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def supervise(out):
    config = json.loads((out/'RUN.json').read_text())
    env = dict(os.environ)
    code = out/'code'
    data = Path(config['libero_data'])
    if config.get('runtime_pythonpath'):
        raise RuntimeError('external runtime_pythonpath is unsupported; use the locked environment')
    env.update(DIMURE_ENCORE_ROOT=str(code/'dependencies/encore'), DIMURE_POSE_ROOT=str(code/'dependencies/pose'),
        DIMURE_OUTPUT_ROOT=str(out/'jobs'), DIMURE_LIBERO_SOURCE=str(code/'dependencies/libero_python'),
        DIMURE_LIBERO_ASSETS=str(data/'assets'), LIBERO_CONFIG_PATH=str(out/'libero_config'),
        DIMURE_GRASP_CALIBRATION=str(code/'dependencies/gvla/universal_camera_geometry_20261010.json'),
        DIMURE_SAM3_URL=config['sam3_url'], LLM_FINAL_PLANNER_MODEL=config['model'],
        DIMURE_RUNTIME_PYTHONPATH=config.get('runtime_pythonpath') or '',
        DIMURE_POLICY_PYTHON=config.get('policy_python') or '',
        CUDA_VISIBLE_DEVICES=str(config['gpu']), MUJOCO_EGL_DEVICE_ID=str(config['gpu']), MUJOCO_GL='egl',
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH'] = os.pathsep.join(str(code/p) for p in
        ('dependencies/pose', 'dependencies/encore', 'dependencies/libero_python'))
    services = owned_services(config.get('services_dir'))
    stop = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda number, frame: stop.append(number))
    runner = None
    state = 'STARTING'
    code_value = None
    try:
        with tempfile.TemporaryDirectory(prefix='dimure-full-', dir='/tmp') as rpc:
            env['DIMURE_RPC_TMP'] = rpc
            budget = config.get('physical_budget') or dict(native_horizon=1000,llm_extra_steps=400)
            command = [sys.executable, '-B', str(code/'main/run_suite.py'), '--arm', 'bridge', '--planner', 'on',
                '--collision', 'on', '--concurrency', str(config['workers']), '--gpu', str(config['gpu']),
                '--native-horizon', str(budget['native_horizon']), '--llm-extra-steps', str(budget['llm_extra_steps']),
                '--tag', 'full', '--manifest', str(out/'manifest.json')]
            with (out/'runner.log').open('x') as log:
                runner = subprocess.Popen(command, env=env, cwd=code, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                state = 'RUNNING'
                while runner.poll() is None:
                    status(out, config, state, runner.pid)
                    if stop or any(not s.is_running() or s.status() == 'zombie' for s in services):
                        state = 'INTERRUPTED' if stop else 'SERVICE_FAILED'
                        terminate_tree(runner)
                        break
                    time.sleep(5)
                code_value = runner.wait()
        progress = read_progress(out/'jobs/full/progress.jsonl')
        if state == 'RUNNING':
            state = 'COMPLETE' if code_value == 0 and len(progress) == config['scheduled'] else 'FAILED'
        final = status(out, config, state, None, code_value)
        write_json(out/('COMPLETE.json' if state == 'COMPLETE' else 'FAILED.json'), final)
        return int(state != 'COMPLETE')
    except Exception as exc:
        if runner is not None and runner.poll() is None:
            terminate_tree(runner)
        final = status(out, config, 'FAILED', None, code_value)
        final['supervisor_error'] = type(exc).__name__+': '+str(exc)
        write_json(out/'FAILED.json', final)
        raise
    finally:
        for service in owned_services(config.get('services_dir')):
            try:
                service.terminate()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser(description='Pinned Full benchmark: three seeds, all original disturbances plus fixed boards.')
    p.add_argument('--check', action='store_true')
    p.add_argument('--background', action='store_true')
    p.add_argument('--supervise', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--native-horizon', type=int, default=None)
    p.add_argument('--llm-extra-steps', type=int, default=400)
    p.add_argument('--libero-data', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--api-key-file', type=Path)
    p.add_argument('--base-url', default='https://api.deepseek.com')
    p.add_argument('--sam3-url', default='http://127.0.0.1:52545')
    p.add_argument('--services-dir', type=Path, help='owned services with PID, create_time and exact command')
    p.add_argument('--runtime-pythonpath', type=Path, help='optional isolated coordinator dependency directory')
    p.add_argument('--policy-python', type=Path, help='optional neutral path alias of this same Python environment for guarded policy imports')
    args = p.parse_args()
    if args.gpu < 0 or args.workers < 1:
        p.error('choose a nonnegative GPU index and a positive worker count')
    if args.supervise:
        return supervise(args.out.resolve())
    try:
        physical_budget = full_budget_settings(args.native_horizon, args.llm_extra_steps, enabled=True)
    except ValueError as exc:
        p.error(str(exc))
    rows = full_cases()
    counts = dict(sorted(Counter(r['kind'] for r in rows).items()))
    if args.check:
        print(json.dumps(dict(scheduled=len(rows), workers=args.workers, counts=counts,
                              physical_budget=physical_budget), indent=2))
        return 0
    if not args.background or args.out is None or args.libero_data is None:
        p.error('use --check or --background --out PATH --libero-data PATH')
    if not all((args.libero_data/name).is_dir() for name in ('assets','init_files')):
        p.error('LIBERO assets and init_files are required')
    if args.runtime_pythonpath is not None and not args.runtime_pythonpath.is_dir():
        p.error('--runtime-pythonpath must be an existing dependency directory')
    if args.runtime_pythonpath is not None:
        p.error('--runtime-pythonpath is unsupported; use the locked official environment')
    from runtime.official_runtime import check_runtime
    check_runtime(ROOT)
    if args.policy_python is not None and (not args.policy_python.is_file() or
            args.policy_python.parent.parent.resolve() != Path(sys.prefix).resolve()):
        p.error('--policy-python must alias the same Python environment')
    env = dict(os.environ)
    env['OPENAI_BASE_URL'] = args.base_url
    if args.api_key_file:
        env['OPENAI_API_KEY'] = args.api_key_file.read_text().strip()
    if not env.get('OPENAI_API_KEY'):
        p.error('DeepSeek credential required')
    dependency_env = dict(env)
    subprocess.run([sys.executable, '-B', '-c', 'import zmq, httpx, numpy'], env=dependency_env, check=True)
    subprocess.run([sys.executable, '-B', '-c',
        "import sys; sys.path[:0]=['main/system','main','dependencies/encore']; "
        "from tools.fair_client import _install_guard; _install_guard('/tmp/dimure-import-check'); "
        "import encore_agent"], cwd=ROOT, env=dependency_env, check=True)
    if args.services_dir is not None:
        records = list(args.services_dir.glob('*.json'))
        if len(records) != 2 or len(owned_services(args.services_dir)) != 2:
            p.error('both registered SAM3 and GraspVLA processes must be alive')
    subprocess.run(['git','diff','--exit-code','HEAD','--quiet'], cwd=ROOT, check=True)
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    gpu = subprocess.check_output(['nvidia-smi','--id='+str(args.gpu),
        '--query-gpu=index,uuid','--format=csv,noheader'], text=True).strip()
    if int(gpu.split(',')[0]) != args.gpu:
        p.error('physical GPU identity mismatch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    code = out/'code'
    code.mkdir()
    archive = subprocess.check_output(['git','archive',commit], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(code, filter='data')
    for row in rows:
        row['bddl'] = str(code/'dependencies/bddl'/Path(*Path(row['bddl']).parts[-2:]))
    write_json(out/'manifest.json', rows)
    config = dict(source_commit=commit, python=sys.executable, model='deepseek-flash', collision='on', gpu=args.gpu,
        physical_gpu=gpu, workers=args.workers, scheduled=len(rows), counts=counts, physical_budget=physical_budget,
        libero_data=str(args.libero_data.resolve()), sam3_url=args.sam3_url,
        services_dir=str(args.services_dir.resolve()) if args.services_dir else None,
        runtime_pythonpath=str(args.runtime_pythonpath.resolve()) if args.runtime_pythonpath else None,
        policy_python=str(args.policy_python.absolute()) if args.policy_python else None,
        manifest_sha256=digest(out/'manifest.json'))
    write_json(out/'RUN.json', config)
    (out/'libero_config').mkdir()
    write_json(out/'libero_config/config.yaml', dict(benchmark_root=config['libero_data'],
        assets=str(args.libero_data.resolve()/'assets'), init_states=str(args.libero_data.resolve()/'init_files'),
        bddl_files=str(code/'dependencies/bddl'), datasets=str(args.libero_data.resolve()/'datasets')))
    command = [sys.executable,'-B',str(code/'main/run_full_disturbances.py'),'--supervise','--out',str(out)]
    with (out/'supervisor.log').open('x') as log:
        process = subprocess.Popen(command, env=env, cwd=code, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(out/'LAUNCH.json', dict(supervisor_pid=process.pid, source_commit=commit,
                                     scheduled=len(rows), workers=args.workers))
    print(json.dumps(dict(pid=process.pid, status=str(out/'STATUS.md'), scheduled=len(rows), workers=args.workers)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
