import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description='Run one fixed clean case per suite, paired Full collision off/on (no injection).')
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--libero-data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--api-key-file', type=Path)
    p.add_argument('--base-url', help='the same gateway is used by Full and collision')
    p.add_argument('--sam3-url')
    p.add_argument('--robosuite-source',type=Path,help='optional compatible installed robosuite source root')
    p.add_argument('--modes', nargs='+', choices=('off','on'), default=['off','on'])
    args = p.parse_args()
    if args.gpu < 0:
        p.error('choose a nonnegative GPU index')
    if args.robosuite_source:
        p.error('--robosuite-source is unsupported; use the locked official environment')
    from runtime.official_runtime import check_runtime
    check_runtime(ROOT)
    env = dict(os.environ)
    if args.api_key_file:env['OPENAI_API_KEY'] = args.api_key_file.read_text().strip()
    if args.base_url:env['OPENAI_BASE_URL'] = args.base_url
    if not all(env.get(k) for k in ('OPENAI_BASE_URL','OPENAI_API_KEY')):
        p.error('Full gateway and credential are required')
    out = args.out.resolve();out.mkdir(parents=True, exist_ok=False)
    config = out/'libero_config';config.mkdir()
    data = args.libero_data.resolve()
    (config/'config.yaml').write_text(json.dumps(dict(benchmark_root=str(data),
        bddl_files=str(ROOT/'dependencies/bddl'), assets=str(data/'assets'),
        init_states=str(data/'init_files'), datasets=str(data/'datasets'))))
    env.update(DIMURE_ENCORE_ROOT=str(ROOT/'dependencies/encore'),
        DIMURE_POSE_ROOT=str(ROOT/'dependencies/pose'),DIMURE_OUTPUT_ROOT=str(out/'jobs'),
        DIMURE_RPC_TMP='' ,DIMURE_LIBERO_SOURCE=str(ROOT/'dependencies/libero_python'),
        DIMURE_LIBERO_ASSETS=str(data/'assets'),LIBERO_CONFIG_PATH=str(config),
        DIMURE_GRASP_CALIBRATION=str(ROOT/'dependencies/gvla/universal_camera_geometry_20261010.json'),
        LLM_FINAL_PLANNER_MODEL='deepseek-flash',PYTHONDONTWRITEBYTECODE='1',
        MUJOCO_GL='egl',CUDA_VISIBLE_DEVICES=str(args.gpu),MUJOCO_EGL_DEVICE_ID=str(args.gpu))
    if args.sam3_url:env['DIMURE_SAM3_URL']=args.sam3_url
    plan = json.loads((ROOT/'main/PILOT_PLAN.json').read_text())
    selected={}
    for episode in plan['episodes']:
        row=episode['manifest_row'];suite=Path(row['bddl']).parent.name
        if row['kind']=='clean' and suite not in selected:
            selected[suite]=dict(row,bddl=str(ROOT/'dependencies/bddl'/suite/Path(row['bddl']).name))
    if set(selected)!= {'libero_object','libero_spatial','libero_goal'}:
        raise ValueError('expected exactly three benchmark suites')
    manifest=out/'clean_manifest.json';manifest.write_text(json.dumps(list(selected.values()),indent=2))
    results=[]
    with tempfile.TemporaryDirectory(prefix='dimure-collision-',dir='/tmp') as rpc:
        env['DIMURE_RPC_TMP']=rpc
        for mode in args.modes:
            command=[sys.executable,'-B',str(ROOT/'main/run_suite.py'),'--arm','bridge','--planner','on',
                     '--collision',mode,'--clean','--concurrency','1','--gpu',str(args.gpu),
                     '--tag','clean_'+mode,'--manifest',str(manifest)]
            with (out/f'{mode}.log').open('x') as log:
                code=subprocess.call(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            summary=out/'jobs'/('clean_'+mode)/'SUMMARY.json'
            results.append(dict(collision=mode,returncode=code,
                                summary=json.loads(summary.read_text()) if summary.is_file() else None))
            (out/'PAIRED_SUMMARY.json').write_text(json.dumps(results,indent=2))
            print(mode,'finished',flush=True)


if __name__=='__main__':main()
