
import argparse
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import shutil
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/media/dist4T_2/smbu/harness_libero_repro_20260731')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--task',type=int,default=6)
    parser.add_argument('--detector',choices=['collect','motion'],default='collect')
    parser.add_argument('--with-guardian',action='store_true')
    parser.add_argument('--alarm-fixture',action='store_true')
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in ('.','..'):
        raise ValueError('plain new tag required')
    out=ROOT/'results'/args.tag
    out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'source'
    for directory in ['avoidance','runtime','scripts','reference/pyrua']:
        for source in (ROOT/directory).rglob('*.py'):
            if '__pycache__' in source.parts:continue
            target=snapshot/source.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
    for name in ['guardian_avoidance_rpent.py','run_battery.py','run_one.sh']:
        shutil.copy2(ROOT/name,snapshot/name)
    (out/'SOURCE_INVENTORY.json').write_text(json.dumps([
        dict(path=str(p.relative_to(snapshot)),bytes=p.stat().st_size)
        for p in snapshot.rglob('*') if p.is_file()],indent=2))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env=dict(os.environ,PYTHONPATH=str(ROOT/'runtime')+':'+str(ROOT)+':'+str(BASE/'rpent'),
        RPENT_REPO_ROOT=str(BASE/'rpent'),AVOIDANCE_ARM='1',GUARDIAN_ARM='1' if args.with_guardian else '0',
        AVOIDANCE_DETECTOR=args.detector,AVOIDANCE_OUT=str(out/'worker'),DISTURB_KIND='',
        AVOIDANCE_EPISODE_ID=args.tag,
        MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',ROBOT_PLATFORM='LIBERO',LIBERO_TYPE='standard',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1')
    python=str(BASE/'.venv/bin/python')
    command=[python,'-B','-m','runtime.env_server','--suite','libero_goal','--task',str(args.task),
             '--seed','0','--max-episode-steps','10000','--host','127.0.0.1','--port',str(port),
             '--cuda-device',str(args.gpu)]
    code=1
    with (out/'env_server.log').open('w') as log:
        server=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(180):
                if server.poll() is not None:
                    raise RuntimeError('native environment server exited; see '+str(out/'env_server.log'))
                try:
                    with socket.create_connection(('127.0.0.1',port),timeout=.3):break
                except OSError:
                    time.sleep(1)
            else:raise RuntimeError('native environment startup timeout')
            with (out/'client.log').open('w') as client_log:
                client_command=[python,'-B',str(ROOT/'scripts/rpc_smoke.py'),
                    '--endpoint','http://127.0.0.1:'+str(port),'--out',str(out/'trajectory'),
                    '--task',str(args.task),'--detector',args.detector]
                if args.with_guardian:client_command+=['--with-guardian']
                if args.alarm_fixture:client_command+=['--alarm-fixture']
                call=subprocess.run(client_command,cwd=ROOT,env=env,
                    stdout=client_log,stderr=subprocess.STDOUT,timeout=240)
                code=call.returncode
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
            try:server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL);server.wait()
    (out/'exit_code.txt').write_text(str(code)+'\n')
    print('RPC_SMOKE',args.tag,'exit',code,flush=True)
    for name in ['client.log','env_server.log']:
        print(name,'\n'+'\n'.join((out/name).read_text(errors='replace').splitlines()[-30:]),flush=True)
    raise SystemExit(code)


if __name__=='__main__':main()
