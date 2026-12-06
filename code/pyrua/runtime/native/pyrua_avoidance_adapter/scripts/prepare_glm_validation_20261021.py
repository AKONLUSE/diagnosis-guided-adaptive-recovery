
from datetime import datetime
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time


ROOT = Path('/media/dist4T_2/smbu/pyrua_avoidance_adapter_20261021')
BASE = Path('/media/dist4T_2/smbu/harness_libero_repro_20260731')
campaign = ROOT / 'results' / ('glm_validation_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
campaign.mkdir()
code = campaign / 'code'
shutil.copytree(ROOT, code, ignore=shutil.ignore_patterns(
    'results', 'release', '__pycache__', '*.pyc', '*.zip', '*.log', '*.env'))

source_files = []
for copied in sorted(code.rglob('*')):
    if copied.is_file():
        original = ROOT / copied.relative_to(code)
        if original.read_bytes() != copied.read_bytes():
            raise RuntimeError('source snapshot mismatch: ' + str(copied))
        source_files.append(str(copied.relative_to(code)))

entries = json.loads((code / 'configs' / 'battery_manifest.json').read_text())
by_id = {row['id']: row for row in entries}
clean = dict(by_id['grasp_slip@held__goal_t8__s0'])
clean.update(id='clean__goal_t8__s0', kind='', trigger='clean', target='', receiver='')
schedule = [clean, by_id['grasp_slip@held__goal_t8__s0'],
            by_id['target_tipover@approach__goal_t9__s0']]
(campaign / 'manifest.json').write_text(json.dumps(schedule, indent=2))
metadata = dict(
    purpose='Current-source GLM API/native-task adaptation smoke, not a full benchmark',
    source_root=str(ROOT), code_snapshot=str(code), source_files=source_files,
    source_copy_equal=True, source_modified=False,
    model='openai-chat:glm-5.3-flash', detector='motion',
    guardian_arm=True, avoidance_arm=True,
    physical_horizon=10000, max_turns=40,
    formal_gmo_calibration=False,
    tests=schedule,
)
(campaign / 'CAMPAIGN.json').write_text(json.dumps(metadata, indent=2))


env_code = 'set -a; source "$1"; source "$2"; env -0'
loaded = subprocess.run(['bash', '-c', env_code, 'load',
                         str(BASE / 'env_libero10.sh'),
                         str(BASE / 'planner_api.env')],
                        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
env = dict(os.environ)
for chunk in loaded.stdout.split(b'\0'):
    if b'=' in chunk:
        key, value = chunk.split(b'=', 1)
        env[key.decode()] = value.decode()
env.update(HTTP_PROXY='http://127.0.0.1:7890', HTTPS_PROXY='http://127.0.0.1:7890',
           http_proxy='http://127.0.0.1:7890', https_proxy='http://127.0.0.1:7890',
           NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')

probe = '''import json,os,time,urllib.request,urllib.error
out=os.environ['GLM_PROBE_OUT']
body={'model':'glm-5.3-flash','messages':[{'role':'user','content':'Reply with OK.'}],'max_tokens':1024,'stream':False}
request=urllib.request.Request(os.environ['OPENAI_BASE_URL'].rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ['OPENAI_API_KEY']})
start=time.monotonic()
try:
 with urllib.request.urlopen(request,timeout=120) as response:
  value=json.load(response)
 result={'status':'PASS','http_status':response.status,'model':value.get('model'),'wall_s':round(time.monotonic()-start,2),'finish_reason':value.get('choices',[{}])[0].get('finish_reason'),'usage':value.get('usage')}
except urllib.error.HTTPError as exc:
 result={'status':'FAIL','http_status':exc.code,'wall_s':round(time.monotonic()-start,2),'error_body':exc.read().decode(errors='replace')[:700]}
except Exception as exc:
 result={'status':'FAIL','error_type':type(exc).__name__,'detail':str(exc)[:400],'wall_s':round(time.monotonic()-start,2)}
open(out,'w').write(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
raise SystemExit(0 if result['status']=='PASS' else 1)
'''
env['GLM_PROBE_OUT'] = str(campaign / 'API_PROBE.json')
print('CAMPAIGN=' + str(campaign), flush=True)
result = subprocess.run([str(BASE / '.venv/bin/python'), '-c', probe], env=env)
if result.returncode:
    raise SystemExit(result.returncode)

env.update(PLANNER_ENV=str(BASE / 'planner_api.env'),
           MODEL='openai-chat:glm-5.3-flash', USE_PROXY='1',
           AVOIDANCE_DETECTOR='motion', GUARDIAN_ARM='1', AVOIDANCE_ARM='1',
           TZ='Asia/Hong_Kong', PYTHONDONTWRITEBYTECODE='1')
tag = campaign.name
with (campaign / 'campaign.log').open('x') as output:
    process = subprocess.Popen(
        [str(BASE / '.venv/bin/python'), str(code / 'run_battery.py'),
         str(campaign / 'manifest.json'), tag],
        cwd=code, env=env, stdin=subprocess.DEVNULL,
        stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
(campaign / 'pid.json').write_text(json.dumps(dict(pid=process.pid, command='run_battery.py',
    code=str(code), summary=str(code / 'results' / ('battery_' + tag + '.jsonl'))), indent=2))
time.sleep(1)
print(json.dumps(dict(status='LAUNCHED', pid=process.pid, campaign=str(campaign))), flush=True)
