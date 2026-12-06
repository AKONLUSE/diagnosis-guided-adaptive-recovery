

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlsplit

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import read_json, timestamp, write_json
from collision_guardian.jobs import process_identity


def read(path):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


class Catalog:
    def __init__(self, root, prefix=None):
        self.root, self.prefix = root, prefix

    def runs(self):
        roots = [p for p in self.root.parent.glob(self.prefix+'*') if p.is_dir()] if self.prefix else [self.root]
        return sorted(roots, key=lambda p: p.stat().st_mtime)

    def entries(self):
        result = {}
        for root in self.runs():
            for stage in ('smoke_spatial', 'smoke_goal', 'guardian', 'control'):
                state = read(root/stage/'state.json')
                rows = {r['task']: r for r in state.get('rows', [])}
                for case in sorted((root/stage/'cases').glob('task*')):
                    task = int(case.name[4:])
                    row = rows.get(task) or read(case/'result.json')
                    evidence = case/'evidence'
                    image = evidence/'live_frame.jpg'
                    source = '原生控制步画面'
                    if not image.exists():
                        images = list((case/'agent/images_cam').glob('*.png'))
                        image = max(images, key=lambda p: p.stat().st_mtime) if images else None
                        source = '工具调用截图'
                    video = evidence/'raw_dual.mp4'
                    ready = (evidence/'video_validation.json').exists() and video.exists()
                    key = f'{root.name}/{stage}/{case.name}'
                    result[key] = dict(key=key, run=root.name, stage=stage, task=task,
                        status=row.get('status', 'RUNNING' if state.get('status') == 'RUNNING' else 'STOPPED'),
                        official_success=row.get('official_success'),
                        inserted=(row.get('injection') or {}).get('placed'),
                        frame_source=source, frame_time=image.stat().st_mtime if image else None,
                        frame_meta=read(evidence/'live_frame.json'),
                        image=image, video=video if ready else None)
        return result

    def status(self):
        entries = self.entries()
        runs = self.runs()
        latest = runs[-1] if runs else self.root
        pipeline = read(latest/'pipeline.json')
        safe = [{k: v for k, v in entry.items() if k not in ('image', 'video')}
                | {'video_ready': entry['video'] is not None} for entry in entries.values()]
        return dict(updated_at=timestamp(), pipeline_status=pipeline.get('status', 'UNKNOWN'),
                    pipeline_stage=pipeline.get('stage'), error=pipeline.get('error'), cases=safe)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def bytes(self, data, kind):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlsplit(self.path)
        try:
            if parsed.path == '/':
                self.bytes((WORK/'scripts/experiment_video.html').read_bytes(), 'text/html; charset=utf-8')
                return
            if parsed.path == '/api/status':
                self.bytes(json.dumps(self.server.catalog.status(), ensure_ascii=False).encode(), 'application/json; charset=utf-8')
                return
            key = parse_qs(parsed.query).get('case', [''])[0]
            entry = self.server.catalog.entries().get(key)
            if entry is None:
                self.send_error(404)
                return
            if parsed.path == '/frame' and entry['image'] is not None:
                self.bytes(entry['image'].read_bytes(), 'image/jpeg' if entry['image'].suffix == '.jpg' else 'image/png')
                return
            if parsed.path == '/stream':
                self.stream(key)
                return
            if parsed.path == '/video' and entry['video'] is not None:
                self.video(entry['video'])
                return
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def stream(self, key):
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        last = None
        while True:
            entry = self.server.catalog.entries().get(key)
            if entry is None:
                return
            path = entry['image']
            stamp = path.stat().st_mtime_ns if path else None
            if path is not None and stamp != last:
                data = path.read_bytes()
                kind = b'image/jpeg' if path.suffix == '.jpg' else b'image/png'
                self.wfile.write(b'--frame\r\nContent-Type: '+kind+b'\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n')
                self.wfile.flush()
                last = stamp
            if entry['status'] != 'RUNNING':
                self.wfile.write(b'--frame--\r\n')
                return
            time.sleep(.2)

    def video(self, path):
        length = path.stat().st_size
        start, end = 0, length-1
        header = self.headers.get('Range')
        if header:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
            if match is None or not any(match.groups()):
                self.send_error(416)
                return
            a, b = match.groups()
            if a:
                start, end = int(a), min(int(b), end) if b else end
            else:
                start = max(0, length-int(b))
            if start > end or start >= length:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{length}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
        self.send_response(206 if header else 200)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end-start+1))
        if header:
            self.send_header('Content-Range', f'bytes {start}-{end}/{length}')
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start)
            remaining = end-start+1
            while remaining:
                data = stream.read(min(remaining, 65536))
                if not data:
                    return
                self.wfile.write(data)
                remaining -= len(data)


def main():
    parser = argparse.ArgumentParser(description='Loopback-only live evidence viewer; reads artifacts and never calls the robot.')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--follow-prefix')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    preview = args.root/'video_preview'
    preview.mkdir(parents=True, exist_ok=True)
    if args.background:
        with (preview/'live_server.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                *[v for v in sys.argv[1:] if v != '--background']], cwd=WORK,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print('VIDEO_SERVER_PID', proc.pid, flush=True)
        return
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    server.catalog = Catalog(args.root.resolve(), args.follow_prefix)
    url = f'http://127.0.0.1:{server.server_port}/'
    write_json(preview/'live_server.json', dict(process=process_identity(os.getpid()), url=url,
               root=str(args.root.resolve()), follow_prefix=args.follow_prefix, started_at=timestamp()))
    (preview/'LIVE.md').write_text('# 实验视频入口\n\n[打开自动更新播放器]('+url+')\n\n'
        '页面区分实时画面和已结束录像；运行时复用已有双视角帧，不额外推进仿真或调用模型。'
        '没有活动实验时显示最后画面及完整录像，不将旧画面标成直播。\n\n[离线录像播放器](player.html)\n')
    print('LIVE_VIDEO_URL', url, flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
