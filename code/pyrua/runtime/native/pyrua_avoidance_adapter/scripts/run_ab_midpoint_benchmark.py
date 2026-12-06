

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import read_json, timestamp, write_json
from collision_guardian.jobs import process_identity


def read(path):
    return read_json(path) if path.exists() else {}


def valid(row):
    return (row.get('status') == 'COMPLETE' and not row.get('artifact_error')
            and not row.get('agent_errors') and isinstance(row.get('official_success'), bool))


def stages():
    return [
        ('guardian', 'libero_spatial', list(range(10)), 51, 'guardian', 4),
        ('control', 'libero_spatial', list(range(10)), 51, 'control', 4),
    ]


def publish(root, status, stage, revision, error=None):
    states = {name: read(root/name/'state.json') for name, *_ in stages()}
    lines = ['# AB 中点插板：实现与实验进度', '',
             f'更新时间：{timestamp()}；状态：**{status}**；当前阶段：**{stage}**。', '',
             f'固定源码：`{revision}`；物理 GPU 1；最多 4 workers；GLM Flash low。', '',
             '板宽20cm、厚3mm；下沿尽量到桌面上方1cm，上沿到当前 TCP 上方7cm，仅为避免穿模裁剪边缘。优先在持物搬运时插入：A→B 中点到两端均大于 EEF 半宽+2cm 时使用，私有 GT 确认持有目标物后触发；搬运空间不足时才考虑初始 EEF→A 中点，该中点离 B 也必须大于同一阈值，两者均不满足则跳过。沿用原有距离条件，只调整优先级。板面始终垂直于选定连线，生成后固定。', '',
             'GT 仅供插板与私有审计使用；Guardian 避障逻辑、运动 API、代理配置保持原版本。所有测试使用新在线 planner/VLA，无程序或动作回放。', '',
             '| 阶段 | 状态 | 已结束 | 有效官方成功 | 已插 / 真实接触 / 停滞观察 | 报告 |',
             '|---|---|---:|---|---|---|']
    for name, _, tasks, _, _, _ in stages():
        state = states[name]
        rows = state.get('rows', [])
        good = [row for row in rows if valid(row)]
        placed = sum(bool((row.get('injection') or {}).get('placed')) for row in rows)
        contacts = sum((row.get('injection') or {}).get('first_contact_step') is not None for row in rows)
        blocked = sum((row.get('injection') or {}).get('stall_observed') is True for row in rows)
        lines.append(f"| {name} | {state.get('status', '待运行')} | {len(rows)}/{len(tasks)} | "
                     f"{sum(row['official_success'] for row in good)}/{len(good)} | {placed} / {contacts} / {blocked} | "
                     f"[逐任务报告]({name}/PROGRESS.md) |")
    if error:
        lines += ['', '**停止原因：** '+error]
    lines += ['', '阶段由私有 GT 判断：抓取前空手、持物后确认抓住目标物。到选定中点截面前2cm内尝试插入，先保证无穿模，再观察真实接触、反向作用力、停滞及任务结果；效果不作插入门槛。']
    lines += ['', '两组使用同一任务、seed、初始状态、阶段、XY 与固定连线法向；高度随各自触发时状态确定。沿用探索性 GMO 校准，本轮不标为正式认证 benchmark。', '',
              '插入、真实接触、恢复和官方成功分别报告；运行异常不算任务失败。每 20 秒后台更新，阶段报告每 5 分钟保留快照。', '',
              '[Guardian/control 逐任务对比](COMPARISON.md)']
    comparisons = ['# Spatial 10×seed51：Guardian / control', '',
                   '固定相同阶段、XY、连线垂直板面与位置触发规则；板高随触发时状态确定。下表为官方结果，不等同于避障成功率。', '',
                   '| 任务 | Guardian | control | 插入 G/C | 接触 G/C | 板中心 Z G/C（m） |',
                   '|---|---|---|---|---|---|']
    g = {r['task']: r for r in states['guardian'].get('rows', [])}
    c = {r['task']: r for r in states['control'].get('rows', [])}
    def label(row):
        return '待定' if row is None else '运行异常' if not valid(row) else '成功' if row['official_success'] else '失败'
    for task in range(10):
        a, b = g.get(task), c.get(task)
        ia, ib = (a or {}).get('injection') or {}, (b or {}).get('injection') or {}
        def z(inj):
            return f"{inj['center'][2]:.3f}" if inj.get('center') else '—'
        comparisons.append(f"| task{task} | {label(a)} | {label(b)} | "
                           f"{'有' if ia.get('placed') else '—'}/{'有' if ib.get('placed') else '—'} | "
                           f"{'有' if ia.get('first_contact_step') is not None else '—'}/{'有' if ib.get('first_contact_step') is not None else '—'} | {z(ia)}/{z(ib)} |")
    for name, content in [('PROGRESS.md', lines), ('COMPARISON.md', comparisons)]:
        pending = root/(name+'.pending')
        pending.write_text('\n'.join(content)+'\n')
        pending.replace(root/name)
    write_json(root/'pipeline.json', dict(status=status, stage=stage, source_commit=revision,
               updated_at=timestamp(), error=error, supervisor=process_identity(os.getpid())))


def main():
    parser = argparse.ArgumentParser(description='Detached, version-pinned Spatial 10xseed51 Guardian/control comparison.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--planner-env', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--robosuite-root', type=Path, required=True)
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.background:
        if (root/'launch.json').exists():
            raise ValueError('PIPELINE_ALREADY_EXISTS')
        with (root/'supervisor.log').open('x') as log:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
                    *[v for v in sys.argv[1:] if v != '--background']], cwd=WORK,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(root/'launch.json', dict(supervisor=process_identity(proc.pid), started_at=timestamp()), exclusive=True)
        print('BACKGROUND_PID', proc.pid, flush=True)
        return
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WORK, text=True).strip()
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=WORK, text=True).strip():
        raise RuntimeError('SOURCE_MUST_BE_COMMITTED')
    write_json(root/'MANIFEST.json', dict(source_commit=revision, repo=str(WORK.parent),
               stages=stages(), physical_gpu=1, max_workers=4, formal_benchmark=False,
               main_policy='fresh-native-online-no-program-replay'), exclusive=True)
    common = ['--planner-env', str(args.planner_env), '--calibration', str(args.calibration),
              '--robosuite-root', str(args.robosuite_root), '--gpu', '1',
              '--board-policy', 'ab-midpoint-v1',
              '--vla-checkpoint', '/disk/shepherd/.models/pi05-libero',
              '--sam3-checkpoint', '/disk/shepherd/.models/sam3/sam3.pt']
    for name, suite, tasks, seed, arm, workers in stages():
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WORK, text=True).strip() != revision:
            publish(root, 'ERROR', name, revision, '固定源码版本发生变化，停止启动后续阶段')
            return
        command = [sys.executable, '-B', str(WORK/'scripts/run_online_handoff.py'),
                   '--out', str(root/name), '--suite', suite, '--tasks', *map(str, tasks),
                   '--seed', str(seed), '--arm', arm, '--workers', str(workers), *common]
        publish(root, 'RUNNING', name, revision)
        with (root/(name+'.log')).open('x') as log:
            proc = subprocess.Popen(command, cwd=WORK, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write_json(root/(name+'_job.json'), dict(process=process_identity(proc.pid), command=command), exclusive=True)
            while proc.poll() is None:
                publish(root, 'RUNNING', name, revision)
                time.sleep(20)
        state = read(root/name/'state.json')
        if proc.returncode != 0 or state.get('status') != 'COMPLETE':
            publish(root, 'ERROR', name, revision, '阶段运行异常；见该阶段报告及日志')
            return
    publish(root, 'COMPLETE', 'finished', revision)


if __name__ == '__main__':
    main()
