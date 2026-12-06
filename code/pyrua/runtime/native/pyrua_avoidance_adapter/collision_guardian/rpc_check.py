
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time
import numpy as np
from .common import read_json,write_json
from .rpc import make_rpc_client
from .tape import ProgramTape


def run(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));number=sock.getsockname()[1]
    with (out/'worker.log').open('x') as log:
        proc=subprocess.Popen([sys.executable,'-m','collision_guardian.env_server','--config',str(config),
            '--out',str(out/'reference'),'--gpu','1','--port',str(number),'--collect'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
        client=make_rpc_client(f'http://127.0.0.1:{number}')
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError('RPC_WORKER_EXITED')
                try:
                    client.call('healthz',timeout_s=1.)
                    break
                except Exception:time.sleep(.5)
            else:raise RuntimeError('RPC_WORKER_TIMEOUT')
            from robots.libero.env_client import LiberoEnvClient
            from robots.libero.tools import LiberoPrimitives
            from guardian_collision_rpent import ToolEventWriter, install_recording
            cfg=read_json(config)['libero']
            env=LiberoEnvClient(client,expected_meta=dict(suite=cfg['suite'],task=cfg['task_id'],
                seed=cfg['seed'],max_episode_steps=10000))
            tape=ProgramTape()
            install_recording(tape, ToolEventWriter(out/'tool_events.jsonl'))
            class FixedModel:
                def predict_action_batch(self,obs,mode='eval'):
                    return np.zeros((5,7),dtype=np.float32),{}
            prim=LiberoPrimitives(env,FixedModel(),None);prim.reset()
            before=client.call('env.elapsed_steps')
            move=prim.move_to((prim._last_obs_eef_pos+[0.,0.,.025]).tolist(),max_steps=10)
            mid=client.call('env.elapsed_steps')
            pick=prim.pi0_pick('fixture only',max_chunks=1)
            after=client.call('env.elapsed_steps')
            program=out/'program.json';tape.save(program)
            result=client.call('env.record_finish',kwargs={'program':str(program)},timeout_s=180)
            checks=dict(native_move_advanced=mid>before,chunk_exactly_five_steps=after-mid==5,
                main_vla_output_recorded=len(tape.data['commands'][1]['vla_chunks'])==1,
                current_sensor_pick_failure=pick['success'] is False,
                source_video_validated=result['video_status']=='PASS',
                metadata_written=(out/'reference/private_program_metadata.json').is_file(),
                clean_motor_trace_written=(out/'reference/motor_trace.npz').is_file())
            summary=dict(scope='real HTTP worker, synthetic VLA; no task success claim',checks=checks,
                control_steps=after,status='PASS' if all(checks.values()) else 'FAIL')
            write_json(out/'RPC_CHECK.json',summary)
            print(json.dumps(summary,indent=2),flush=True)
            if summary['status']!='PASS':raise RuntimeError('RPC_INTERFACE_CHECK_FAILED')
            return summary
        finally:
            if proc.poll() is None:
                try:client.call('shutdown',timeout_s=2.)
                except Exception:proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.config,args.out)
