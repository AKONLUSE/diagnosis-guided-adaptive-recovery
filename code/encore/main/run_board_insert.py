import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from board_contract import clean_cases, digest, load_bank
from budget_config import full_budget_settings

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT/'main/benchmark_inputs/board_insert.json'


def select_cases(seeds, cells=None):
    bank, clean = load_bank(BANK, ROOT), clean_cases(ROOT)
    known = {row['cell'] for row in clean.values()}
    if cells is not None and (not cells or set(cells)-known):
        raise ValueError('unknown/empty task selection')
    if not seeds or set(seeds)-{51, 52, 53} or len(set(seeds)) != len(seeds):
        raise ValueError('select distinct seeds from 51, 52, 53')
    rows = []
    for key, row in sorted(clean.items()):
        if row['seed'] in seeds and (cells is None or row['cell'] in cells):
            rows.append(dict(row, id=f"board_insert__{row['cell']}__s{row['seed']}",
                             kind='board_insert', board=bank[key]))
    return rows


def summarize(rows, result):
    actual = {r['id']: r for r in result.get('results', [])}
    selected = [actual.get(row['id'], {}) for row in rows]
    def error(row):
        return (not row or 'benchmark_success' not in row or row.get('error') or
                row.get('program_error') or row.get('infra_error') or row.get('returncode'))
    def board(row):
        return row.get('board_insert', {})
    return dict(scheduled=len(rows), completed=sum(bool(r) and not error(r) for r in selected),
        task_successes=sum(bool(r.get('benchmark_success')) and not error(r) for r in selected),
        inserted=sum(bool(board(r).get('inserted')) for r in selected),
        not_inserted=sum(not board(r).get('inserted', False) for r in selected),
        contact_cases=sum(bool(board(r).get('contact_seen')) for r in selected),
        injector_errors=sum(board(r).get('status') == 'ERROR' for r in selected),
        errors=sum(bool(error(r)) for r in selected),
        task_successes_after_contact=sum(bool(r.get('benchmark_success')) and not error(r)
                                        and bool(board(r).get('contact_seen')) for r in selected))


def pair_checks(out, rows):
    checks = []
    for row in rows:
        dirs = [out/'jobs'/('board_'+mode)/row['id'] for mode in ('off', 'on')]
        initials, summaries = [], []
        for directory in dirs:
            path = directory/'board_initial_state.json'
            initials.append(json.loads(path.read_text()) if path.is_file() else None)
            path = directory/'board_summary.json'
            summaries.append(json.loads(path.read_text()) if path.is_file() else None)
        both = all(x is not None for x in initials)
        inserted = all(x and x.get('inserted') for x in summaries)
        checks.append(dict(id=row['id'], initial_state_match=(initials[0] == initials[1]) if both else None,
            both_inserted=bool(inserted), insert_step_match=(summaries[0]['actual_insert_step'] ==
                summaries[1]['actual_insert_step']) if inserted else None,
            contact_seen=[x.get('contact_seen') if x else None for x in summaries]))
    return checks


def main():
    p = argparse.ArgumentParser(description='Uniform board experiments using the existing Full runner.')
    action = p.add_mutually_exclusive_group(required=True)
    for name in ('check', 'dry-run', 'run'):
        action.add_argument('--'+name, action='store_true')
    p.add_argument('--seeds', nargs='+', type=int, default=[51, 52, 53])
    p.add_argument('--cells', nargs='+')
    p.add_argument('--modes', nargs='+', choices=('off', 'on'), default=['off', 'on'])
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--native-horizon', type=int, default=None)
    p.add_argument('--llm-extra-steps', type=int, default=400)
    p.add_argument('--libero-data', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--api-key-file', type=Path)
    p.add_argument('--base-url')
    p.add_argument('--sam3-url')
    p.add_argument('--robosuite-source', type=Path)
    args = p.parse_args()
    if args.gpu < 0:
        p.error('choose a nonnegative GPU index')
    if len(set(args.modes)) != len(args.modes):
        p.error('duplicate modes')
    try:
        physical_budget = full_budget_settings(args.native_horizon, args.llm_extra_steps, enabled=True)
    except ValueError as exc:
        p.error(str(exc))
    try:
        rows = select_cases(args.seeds, args.cells)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    schedule = dict(bank_sha256=digest(BANK), cases=len(rows), modes=args.modes,
                    physical_budget=physical_budget,
                    scheduled=len(rows)*len(args.modes), seeds=args.seeds, cells=sorted({r['cell'] for r in rows}))
    if not args.run:
        if args.dry_run:
            schedule['case_ids'] = [r['id'] for r in rows]
        print(json.dumps(schedule, indent=2))
        return 0
    if args.out is None or args.libero_data is None:
        p.error('--run requires --out and --libero-data')
    if args.robosuite_source:
        p.error('--robosuite-source is unsupported; use the locked official environment')
    missing = sorted({row['bddl'] for row in rows if not Path(row['bddl']).is_file()})
    if missing:
        p.error(f'LIBERO task descriptions are missing under dependencies/bddl (first missing file: {missing[0]})')
    from runtime.official_runtime import check_runtime
    check_runtime(ROOT)
    data = args.libero_data.resolve()
    if not all((data/name).is_dir() for name in ('assets', 'init_files')):
        p.error('--libero-data must contain assets/ and init_files/')
    env = dict(os.environ)
    if args.api_key_file:
        env['OPENAI_API_KEY'] = args.api_key_file.read_text().strip()
    if args.base_url:
        env['OPENAI_BASE_URL'] = args.base_url
    if not all(env.get(k) for k in ('OPENAI_BASE_URL', 'OPENAI_API_KEY')):
        p.error('Full gateway and credential are required for both modes')
    gpu = subprocess.run(['nvidia-smi', '--id='+str(args.gpu),
        '--query-gpu=index,uuid,memory.used,memory.total', '--format=csv,noheader'],
        check=True, capture_output=True, text=True).stdout.strip()
    if int(gpu.split(',')[0]) != args.gpu:
        p.error('physical GPU identity mismatch')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = out/'libero_config'
    config.mkdir()
    (config/'config.yaml').write_text(json.dumps(dict(benchmark_root=str(data),
        bddl_files=str(ROOT/'dependencies/bddl'), assets=str(data/'assets'),
        init_states=str(data/'init_files'), datasets=str(data/'datasets'))))
    env.update(DIMURE_ENCORE_ROOT=str(ROOT/'dependencies/encore'),
        DIMURE_POSE_ROOT=str(ROOT/'dependencies/pose'), DIMURE_OUTPUT_ROOT=str(out/'jobs'),
        DIMURE_LIBERO_SOURCE=str(ROOT/'dependencies/libero_python'), DIMURE_LIBERO_ASSETS=str(data/'assets'),
        LIBERO_CONFIG_PATH=str(config), LLM_FINAL_PLANNER_MODEL='deepseek-flash',
        DIMURE_GRASP_CALIBRATION=str(ROOT/'dependencies/gvla/universal_camera_geometry_20261010.json'),
        PYTHONDONTWRITEBYTECODE='1', MUJOCO_GL='egl', CUDA_VISIBLE_DEVICES=str(args.gpu),
        MUJOCO_EGL_DEVICE_ID=str(args.gpu))
    if args.sam3_url:
        env['DIMURE_SAM3_URL'] = args.sam3_url
    (out/'schedule.json').write_text(json.dumps(dict(schedule, gpu=gpu, rows=rows), indent=2)+'\n')
    manifest = out/'board_manifest.json'
    manifest.write_text(json.dumps(rows, indent=2)+'\n')
    reports = []
    with tempfile.TemporaryDirectory(prefix='dimure-board-', dir='/tmp') as rpc:
        env['DIMURE_RPC_TMP'] = rpc
        for mode in args.modes:
            command = [sys.executable, '-B', str(ROOT/'main/run_suite.py'), '--arm', 'bridge',
                '--planner', 'on', '--collision', mode, '--concurrency', '1', '--gpu', str(args.gpu),
                '--native-horizon', str(physical_budget['native_horizon']),
                '--llm-extra-steps', str(physical_budget['llm_extra_steps']),
                '--tag', 'board_'+mode, '--manifest', str(manifest)]
            with (out/(mode+'.log')).open('x') as log:
                code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            summary_path = out/'jobs'/('board_'+mode)/'SUMMARY.json'
            result = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            report = dict(collision=mode, returncode=code, **summarize(rows, result))
            reports.append(report)
            (out/'SUMMARY.json').write_text(json.dumps(dict(modes=reports,
                pairs=pair_checks(out, rows)), indent=2)+'\n')
            print(json.dumps(report), flush=True)
    return int(any(r['returncode'] or r['errors'] or r['injector_errors'] for r in reports))


if __name__ == '__main__':
    raise SystemExit(main())
