
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import imageio.v2 as imageio

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/media/dist4T_2/smbu/harness_libero_repro_20260731')
WORK=Path('/media/dist4T_2/smbu/pyrua_goal_repro_20261020')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--fixture-tag',required=True)
    args=parser.parse_args()
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1')
    unit=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p','test_*.py'],
                        cwd=ROOT,env=env,capture_output=True,text=True)
    (ROOT/'results/unit_final.log').write_text(unit.stdout+unit.stderr)
    match=re.search(r'Ran (\d+) tests',unit.stderr)
    checks=[]
    for name in ['guardian_rpent.py','disturb_rpent.py','run_one.sh']:
        a=ROOT/'reference/pyrua'/name;b=WORK/name
        checks.append(dict(file=str(b),byte_equal=a.read_bytes()==b.read_bytes()))
    for name in ['tools.py','env_client.py','env_server.py','toolkit.py']:
        a=ROOT/'reference/pyrua'/name;b=BASE/'rpent/robots/libero'/name
        checks.append(dict(file=str(b),byte_equal=a.read_bytes()==b.read_bytes()))
    a=ROOT/'reference/pyrua/venv.py';b=BASE/'.venv/lib/python3.10/site-packages/rlinf/envs/libero/venv.py'
    checks.append(dict(file=str(b),byte_equal=a.read_bytes()==b.read_bytes()))
    donor=ROOT/'reference/bridge/system/diagnostic_core.py'
    checks.append(dict(file='shared diagnostic core',byte_equal=donor.read_bytes()==(ROOT/'avoidance/diagnostic_core.py').read_bytes()))
    active=list((ROOT/'avoidance').rglob('*.py'))+list((ROOT/'runtime').glob('*.py'))+[ROOT/'guardian_avoidance_rpent.py']
    prohibited=[]
    for file in active:
        tree=ast.parse(file.read_text())
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in ['vla_takeover','pi05_components']:
                prohibited.append(dict(file=str(file),function=node.name))
            if isinstance(node,ast.Import) and any(alias.name=='hashlib' for alias in node.names):
                prohibited.append(dict(file=str(file),imported='hashlib'))
    case=ROOT/'results'/args.fixture_tag
    result=json.loads((case/'trajectory/SUMMARY.json').read_text())
    reader=imageio.get_reader(result['video']['path'])
    try:frames=reader.count_frames();fps=float(reader.get_meta_data()['fps'])
    finally:reader.close()
    video_ok=frames==result['physical_steps']==result['video']['n_frames'] and fps==20
    source_matches=[]
    for file in (case/'source').rglob('*'):
        if file.is_file():
            target=ROOT/file.relative_to(case/'source')
            source_matches.append(dict(file=str(file.relative_to(case/'source')),
                                       equal=target.is_file() and file.read_bytes()==target.read_bytes()))
    shell=subprocess.run(['bash','-n',str(ROOT/'run_one.sh')],capture_output=True,text=True)
    code_ok=unit.returncode==0 and shell.returncode==0 and all(x['byte_equal'] for x in checks) and not prohibited
    fixture_ok=result['status']=='PASS' and result.get('synthetic_alarm_fixture') is True and result['shared_diagnoser'] is True
    status='PASS' if code_ok and fixture_ok and video_ok and all(x['equal'] for x in source_matches) else 'FAIL'
    audit=dict(status=status,scope='code and native-interface adaptation only',
        real_collision_benchmark_completed=False,formal_pyrua_gmo_calibration_completed=False,
        synthetic_alarm_fixture=True,unit_tests=int(match.group(1)) if match else None,
        unit_returncode=unit.returncode,shell_returncode=shell.returncode,
        old_sources=checks,source_snapshot_matches=source_matches,prohibited_active_features=prohibited,
        video=dict(decoded_frames=frames,fps=fps,physical_steps=result['physical_steps'],ok=video_ok),
        fixture_result=str(case/'trajectory/SUMMARY.json'),checksums_computed=False)
    (ROOT/'results/DELIVERY_AUDIT.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(dict(status=status,unit_tests=audit['unit_tests'],source_checks=len(checks),
                         source_snapshot_checks=len(source_matches),prohibited=prohibited,video=audit['video']),indent=2))


if __name__=='__main__':main()
