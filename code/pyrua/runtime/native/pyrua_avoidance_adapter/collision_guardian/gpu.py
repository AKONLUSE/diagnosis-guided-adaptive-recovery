
import json
import os
from pathlib import Path
import subprocess
import tempfile


def physical_index(value):
    text = str(value)
    if not text.isdecimal() or (int(text) == 0 and os.environ.get('PYRUA_SMOKE_ALLOW_GPU0') != '1'):
        raise ValueError('physical GPU must be >=1; GPU 0 is reserved')
    return int(text)


def _start_ticks(pid):
    try:
        return Path(f'/proc/{int(pid)}/stat').read_text().split()[21]
    except (FileNotFoundError, PermissionError, ValueError, IndexError):
        return None


def claim_gpu_pid(pid, root=None):
    
    value = root if root is not None else os.environ.get('COLLISION_GPU_OWNER_DIR')
    if not value:
        return None
    root = Path(value)
    root.mkdir(parents=True, exist_ok=True)
    start = _start_ticks(pid)
    if start is None:
        return None
    path = root/f'{int(pid)}.json'
    descriptor, name = tempfile.mkstemp(dir=root, prefix=path.name+'.',
                                        suffix='.pending')
    pending = Path(name)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(dict(pid=int(pid), start_ticks=start), stream)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def registered_gpu_pids(root=None):
    value = root if root is not None else os.environ.get('COLLISION_GPU_OWNER_DIR')
    if not value:
        return set()
    root = Path(value)
    if not root.is_dir():
        return set()
    values = set()
    for path in root.glob('*.json'):
        try:
            row = json.loads(path.read_text())
            pid = int(row['pid'])
            if _start_ticks(pid) == str(row['start_ticks']):
                values.add(pid)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return values


def environment(gpu=1, *, verify=True, environ=None):
    env = dict(os.environ if environ is None else environ)
    for key in ('CUDA_VISIBLE_DEVICES', 'MUJOCO_EGL_DEVICE_ID'):
        if env.get(key):
            for value in env[key].split(','):
                physical_index(value)
    selected = physical_index(gpu)
    if verify:
        row = subprocess.check_output(['nvidia-smi', '-i', str(selected),
            '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True).strip().split(',')
        if len(row) != 3 or int(row[0]) != selected:
            raise RuntimeError('PHYSICAL_GPU_VERIFICATION_FAILED')
        if int(row[2]) > 512:
            
            owners = {int(v) for v in env.get('COLLISION_OWNED_GPU_PIDS', '').split(',') if v.isdecimal()}
            owners.update(registered_gpu_pids(env.get('COLLISION_GPU_OWNER_DIR')))
            active = subprocess.check_output(['nvidia-smi', '-i', str(selected),
                '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
            pids = {int(v.strip()) for v in active.splitlines() if v.strip().isdecimal()}
            shared = {int(v) for v in env.get('PYRUA_SMOKE_SHARED_GPU_PIDS', '').split(',') if v.isdecimal()}
            if not pids or not pids <= (owners | shared):
                raise RuntimeError('PHYSICAL_GPU_OCCUPIED; no GPU 0 fallback')
    env.update(CUDA_VISIBLE_DEVICES=str(selected), MUJOCO_EGL_DEVICE_ID=str(selected),
               MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl', PYTHONDONTWRITEBYTECODE='1',
               LIBERO_TYPE='standard', ROBOT_PLATFORM='LIBERO')
    return env
