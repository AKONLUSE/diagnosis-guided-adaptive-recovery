
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Callable
from zoneinfo import ZoneInfo

from .common import read_json, timestamp, write_json


def _now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def append_jsonl(path, row):
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(row, default=str, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def write_jsonl(path, rows):
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    with pending.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, default=str, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pid_start_ticks(pid):
    
    try:
        stat = Path(f'/proc/{int(pid)}/stat').read_text().split()
    except (FileNotFoundError, PermissionError, ValueError):
        return None
    
    return stat[21] if len(stat) > 21 else None


def process_identity(pid):
    pid = int(pid)
    start = pid_start_ticks(pid)
    if start is None:
        return None
    return dict(pid=pid, start_ticks=start, pgid=os.getpgid(pid),
                recorded_at=timestamp())


def identity_alive(identity):
    if not identity:
        return False
    try:
        return pid_start_ticks(identity['pid']) == str(identity['start_ticks'])
    except (KeyError, TypeError, ValueError):
        return False


def terminate_identity(identity, *, grace_s=10):
    
    if not identity_alive(identity):
        return False
    pid = int(identity['pid'])
    try:
        os.killpg(int(identity.get('pgid', pid)), signal.SIGTERM)
    except ProcessLookupError:
        return False
    deadline = time.monotonic() + max(0., float(grace_s))
    while time.monotonic() < deadline:
        if not identity_alive(identity):
            return True
        time.sleep(.1)
    if identity_alive(identity):
        try:
            os.killpg(int(identity.get('pgid', pid)), signal.SIGKILL)
        except ProcessLookupError:
            pass
    return True


def run_process(command, *, cwd=None, env=None, stdout=None, timeout_s=None,
                on_start=None):
    
    process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                               stdout=stdout, stderr=subprocess.STDOUT,
                               start_new_session=True)
    identity = process_identity(process.pid)
    if on_start is not None:
        on_start(identity)
    timed_out = False
    try:
        process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        if identity is not None:
            terminate_identity(identity)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=15)
    except BaseException:
        if identity is not None:
            terminate_identity(identity)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise
    return dict(returncode=process.returncode, timed_out=timed_out,
                identity=identity)


class RunLock:
    

    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open('a+')
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            raise RuntimeError('SUPERVISOR_ALREADY_RUNNING')
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps(process_identity(os.getpid())) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
        self.stream = stream
        return self

    def release(self):
        if self.stream is not None:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *unused):
        self.release()


class EnvironmentLease:
    

    def __init__(self, root, limit=4):
        self.root = Path(root)
        self.limit = int(limit)
        if self.limit < 1:
            raise ValueError('environment lease limit must be positive')
        self.root.mkdir(parents=True, exist_ok=True)
        self.stream = None
        self.index = None

    @contextmanager
    def acquire(self, *, poll_s=.5, timeout_s=None):
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        while True:
            for index in range(self.limit):
                path = self.root/f'environment_{index}.lock'
                stream = path.open('a+')
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close()
                    continue
                stream.seek(0)
                stream.truncate()
                stream.write(json.dumps(dict(pid=os.getpid(),
                    start_ticks=pid_start_ticks(os.getpid()), acquired_at=_now()))+'\n')
                stream.flush()
                self.stream, self.index = stream, index
                break
            if self.stream is not None:
                break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('ENVIRONMENT_LEASE_TIMEOUT')
            time.sleep(max(.01, float(poll_s)))
        try:
            yield self.index
        finally:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None
            self.index = None


def pause_path(state_root):
    return Path(state_root)/'PAUSED'


def pause_requested(state_root):
    return pause_path(state_root).is_file()


def request_pause(state_root, *, mode='boundary', identity=None):
    write_json(pause_path(state_root), dict(mode=mode, requested_at=_now(),
                                            requested_by=os.getpid(),
                                            supervisor=identity))


def clear_pause(state_root):
    pause_path(state_root).unlink(missing_ok=True)


def update_progress(state_root, **values):
    path = Path(state_root)/'progress.json'
    previous = read_json(path) if path.is_file() else {}
    previous.update(values)
    previous['heartbeat'] = _now()
    write_json(path, previous)
    return previous


def job_path(state_root, case_id):
    return Path(state_root)/'jobs'/f'{case_id}.json'


def update_job(state_root, case_id, **values):
    path = job_path(state_root, case_id)
    row = read_json(path) if path.is_file() else dict(case_id=case_id)
    row.update(values)
    row['updated_at'] = _now()
    write_json(path, row)
    return row


def start_heartbeat(state_root, snapshot: Callable[[], dict], *, stop_event,
                    interval_s=30, progress_log_s=600):
    
    import threading

    def loop():
        next_progress_log = time.monotonic()+progress_log_s
        while not stop_event.wait(interval_s):
            try:
                update_progress(state_root, **snapshot())
            except Exception as exc:
                append_jsonl(Path(state_root)/'events.jsonl', dict(
                    event='HEARTBEAT_ERROR', timestamp=_now(),
                    error=f'{type(exc).__name__}: {exc}'[:300]))
            if time.monotonic() >= next_progress_log:
                try:
                    row = snapshot()
                    row.update(event='PROGRESS_10MIN', timestamp=_now())
                    append_jsonl(Path(state_root)/'progress_10min.jsonl', row)
                except Exception as exc:
                    append_jsonl(Path(state_root)/'events.jsonl', dict(
                        event='PROGRESS_LOG_ERROR', timestamp=_now(),
                        error=f'{type(exc).__name__}: {exc}'[:300]))
                next_progress_log = time.monotonic()+progress_log_s

    thread = threading.Thread(target=loop, name='seedbank-heartbeat', daemon=True)
    thread.start()
    return thread
