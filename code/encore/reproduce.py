import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
ARMS = ('original', 'l1', 'l2', 'local', 'full')
PROTOCOL = 'mild_disturb_dofaddr_collisionrollback_v2_20261031'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jobs():
    result = []
    for directory in ('main', 'ablation'):
        code = ROOT / directory
        plan = read(code / 'PILOT_PLAN.json')
        assert plan['injection_protocol']['id'] == PROTOCOL
        by_tag = defaultdict(list)
        for ep in plan['episodes']:
            by_tag[ep['tag']].append(ep['manifest_row'])
        for item in plan['runs']:
            path = code / 'manifests' / item['manifest'].split('/manifests/', 1)[1]
            rows = read(path)
            assert rows == by_tag[item['tag']] and len(rows) == item['scheduled']
            for row in rows:
                assert (code / 'programs' / row['cell'] / 'program.py').is_file()
            result.append((code, item, rows))
    return result


def bddl(row):
    return (ROOT / 'dependencies' / 'bddl' / Path(row['bddl'])).resolve()


def check(suites):
    counts = Counter()
    identities = set()
    for _, item, rows in suites:
        assert item['physical_budget']['native_horizon'] == 1000
        assert item['physical_budget']['llm_extra_steps'] == (400 if item['arm'] == 'full' else 0)
        for row in rows:
            key = (item['arm'], row['id'])
            assert key not in identities
            identities.add(key)
            counts[item['arm']] += 1
    assert counts == dict(original=981, local=981, full=981, l1=801, l2=801)
    print(json.dumps(dict(jobs=len(suites), cases_by_arm=counts)))


def make_command(code, item, manifest, gpu, collision="auto"):
    budget = item['physical_budget']
    command = [sys.executable, '-B', str(code / 'run_suite.py'),
               '--arm', item['runner_arm'], '--planner', item['planner'],
               '--native-horizon', str(budget['native_horizon']),
               '--llm-extra-steps', str(budget['llm_extra_steps']),
               '--memory', 'on', '--concurrency', '1', '--gpu', gpu,
               '--tag', item['tag'], '--manifest', str(manifest)]
    if code.name=='main':command.extend(['--collision',collision])
    if 'ablation_layer' in item:
        command.extend(['--ablation-layer', item['ablation_layer']])
    return command


def execute(entry, gpu, out, rpc, sam3_url, libero_data, collision="auto"):
    code, item, rows = entry
    tag = item['tag']
    manifest = out / 'manifests' / (tag + '.json')
    manifest.write_text(json.dumps([dict(r, bddl=str(bddl(r))) for r in rows], indent=2), encoding='utf-8')
    env = dict(os.environ, DIMURE_ENCORE_ROOT=str(ROOT / 'dependencies' / 'encore'),
               DIMURE_POSE_ROOT=str(ROOT / 'dependencies' / 'pose'),
               DIMURE_OUTPUT_ROOT=str(out / 'jobs'), DIMURE_RPC_TMP=str(rpc),
               DIMURE_GRASP_CALIBRATION=str(ROOT / 'dependencies' / 'gvla' / 'universal_camera_geometry_20261010.json'),
               DIMURE_LIBERO_SOURCE=str(ROOT / 'dependencies' / 'libero_python'),
               DIMURE_LIBERO_ASSETS=str(libero_data / 'assets'),
               LIBERO_CONFIG_PATH=str(out / 'libero_config'), PYTHONDONTWRITEBYTECODE='1')
    if sam3_url:
        env['DIMURE_SAM3_URL'] = sam3_url
    command = make_command(code, item, manifest, gpu, collision)
    with (out / 'logs' / (tag + '.log')).open('x') as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    summary = read(out / 'jobs' / tag / 'SUMMARY.json')
    if summary['errors'] or {r['id'] for r in summary['results']} != {r['id'] for r in rows}:
        raise RuntimeError(f'{tag} has incomplete results or evaluator errors. See {out / "logs" / (tag+".log")}')
    print(f'{tag} {summary["successes"]}/{len(rows)}', flush=True)
    return item['arm'], summary['results']


def report(results, out):
    groups = defaultdict(lambda: [0, 0])
    for arm, rows in results:
        for row in rows:
            kind = row['kind']
            panels = ['all', 'clean' if kind == 'clean' else 'disturbed']
            if kind not in ('clean', 'receptacle_relocate_06'):
                panels.append('paper_801_subset')
            for panel in panels:
                group = groups[arm, panel]
                group[0] += int(row['benchmark_success'])
                group[1] += 1
    value = [dict(arm=arm, panel=panel, successes=k, scheduled=n, rate=k/n)
             for (arm,panel),(k,n) in sorted(groups.items())]
    (out / 'SUMMARY.json').write_text(json.dumps(value, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Run the frozen DiMuRe Encore plans on a Linux host.')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='verify the frozen schedules and program files offline')
    mode.add_argument('--dry-run', action='store_true', help='show selected suites without starting them')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--arm', choices=(*ARMS,'all'), default='all')
    parser.add_argument('--job', help='select one exact historical suite tag')
    parser.add_argument('--gpus', default='1', help='physical CUDA/EGL indices')
    parser.add_argument('--collision', choices=('auto','on','off'), default='auto')
    parser.add_argument('--sam3-url', help='override the archived loopback endpoint for the selected GPUs')
    parser.add_argument('--libero-data', type=Path, help='folder containing LIBERO assets/ and init_files/')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    suites = jobs()
    if args.check:
        check(suites)
        return
    selected = [x for x in suites if (args.arm == 'all' or x[1]['arm'] == args.arm)
                and (not args.job or x[1]['tag'] == args.job)]
    if not selected:
        parser.error('no matching suite tag/arm')
    selected.sort(key=lambda x: (x[0].name == 'ablation', x[1]['stage'], x[1]['arm'] == 'full'))
    if args.dry_run:
        print(json.dumps(dict(jobs=[x[1]['tag'] for x in selected],
                              scheduled=sum(len(x[2]) for x in selected)), indent=2))
        return
    if not sys.platform.startswith('linux') or args.out is None:
        parser.error('--run requires Linux with CUDA/EGL and a fresh --out directory')
    from main.runtime.official_runtime import check_runtime
    check_runtime(ROOT)
    gpus = args.gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not gpu.isascii() or not gpu.isdecimal() for gpu in gpus):
        parser.error('--gpus must contain distinct physical GPU indices')
    if any(item['planner'] == 'on' for _, item, _ in selected):
        if not all(os.environ.get(k) for k in ('OPENAI_BASE_URL','OPENAI_API_KEY')):
            parser.error('Full requires OPENAI_BASE_URL and OPENAI_API_KEY in the local environment')
        if os.environ.setdefault('LLM_FINAL_PLANNER_MODEL','deepseek-flash').removeprefix('openai-chat:') != 'deepseek-flash':
            parser.error('the frozen Full configuration uses deepseek-flash')
        if not args.sam3_url and not set(gpus).issubset({'0','1'}):
            parser.error('supply --sam3-url for GPUs beyond the archived GPU 0/1 ports')
    if args.libero_data is None:
        parser.error('--libero-data is required for simulation')
    libero_data = args.libero_data.resolve()
    if not all((libero_data / name).is_dir() for name in ('assets', 'init_files')):
        parser.error('--libero-data must contain assets/ and init_files/')
    missing = sorted({bddl(row) for _, _, rows in selected for row in rows if not bddl(row).is_file()})
    if missing:
        parser.error(f'LIBERO task descriptions are missing under dependencies/bddl (first missing file: {missing[0]})')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'manifests').mkdir()
    (out / 'logs').mkdir()
    libero_config = out / 'libero_config'
    libero_config.mkdir()
    (libero_config / 'config.yaml').write_text(json.dumps(dict(
        benchmark_root=str(libero_data), bddl_files=str(ROOT / 'dependencies' / 'bddl'),
        assets=str(libero_data / 'assets'), init_states=str(libero_data / 'init_files'),
        datasets=str(libero_data / 'datasets')), indent=2), encoding='utf-8')
    completed = []
    with tempfile.TemporaryDirectory(prefix='dimure-', dir='/tmp') as rpc, ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        groups = defaultdict(list)
        for entry in selected:
            code, item, _ = entry
            groups[(code.name,item['stage'],item['arm'] == 'full')].append(entry)
        for batch in groups.values():
            for offset in range(0, len(batch), len(gpus)):
                futures = [pool.submit(execute, job, gpu, out, rpc, args.sam3_url, libero_data, args.collision)
                           for job, gpu in zip(batch[offset:offset+len(gpus)], gpus)]
                completed.extend(f.result() for f in futures)
    report(completed, out)


if __name__ == '__main__':
    main()
