
from pathlib import Path
from types import SimpleNamespace
import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import run_paired as bridge
from collision_guardian.common import write_json, timestamp
from collision_guardian.launcher import Services, runtime_environment
from collision_guardian.jobs import process_identity

CODE = Path(__file__).resolve().parent


async def probe_model(env, root, model_name):
    if not model_name.removeprefix('openai-chat:').startswith('deepseek'):
        return await bridge.probe_glm(env, root)
    import io
    from PIL import Image
    from pydantic_ai import Agent, BinaryContent
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.models.openai import OpenAIChatModel
    from collision_guardian.deepseek_transport import install_main_transport
    install_main_transport()
    os.environ['PYRUA_DEEPSEEK_HTTP_LOG'] = str(root/'deepseek_preflight_http.jsonl')
    calls = []
    thinking = env.get('RPENT_DEEPSEEK_THINKING', 'disabled')
    effort = 'none' if thinking == 'disabled' else env.get('RPENT_MODEL_REASONING_EFFORT', 'low')
    image = io.BytesIO()
    Image.new('RGB', (64, 64), (240, 0, 0)).save(image, format='PNG')
    async with OpenAIProvider(base_url=env['OPENAI_BASE_URL'], api_key=env['OPENAI_API_KEY']) as provider:
        model = OpenAIChatModel(model_name.removeprefix('openai-chat:'), provider=provider)
        agent = Agent(model, model_settings=dict(max_tokens=2048,
            openai_reasoning_effort=effort, extra_body=dict(thinking=dict(type=thinking))),
            system_prompt='Inspect the image, call readiness with its dominant color, then reply OK.')
        @agent.tool_plain
        def readiness(color: str) -> str:
            calls.append(color)
            return 'ready'
        result = await agent.run(['Perform the image readiness check.',
                                 BinaryContent(data=image.getvalue(), media_type='image/png')])
        response = await provider.client.chat.completions.create(
            model=model_name.removeprefix('openai-chat:'),
            messages=[dict(role='user', content='Return a JSON object with ready set to true.')],
            max_tokens=2048, response_format=dict(type='json_object'), reasoning_effort=effort,
            extra_body=dict(thinking=dict(type=thinking)))
        structured = json.loads(response.choices[0].message.content)
        reasoning_tokens = (response.usage.completion_tokens_details.reasoning_tokens
            if response.usage and response.usage.completion_tokens_details else 0)
        if thinking == 'disabled' and (reasoning_tokens or (response.choices[0].message.model_extra or {}).get('reasoning_content')):
            raise RuntimeError('DEEPSEEK_THINKING_DISABLED_NOT_HONORED')
    if not calls or not any('red' in c.lower() for c in calls) or not result.output or structured.get('ready') is not True:
        raise RuntimeError('DEEPSEEK_VISION_TOOL_PREFLIGHT_FAILED')
    write_json(root/'deepseek_preflight.json', dict(status='PASS', model=model_name,
        vision=True, tool_calls=len(calls), continuation=True, collision_json=True,
        thinking=thinking,reasoning_effort=effort,reasoning_tokens=reasoning_tokens))


def source_hashes():
    names = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=CODE
    ).split(b'\0')
    files = {}
    for name in names:
        if not name:
            continue
        rel = Path(os.fsdecode(name))
        if rel.parts[0] in ('private', 'runs', 'results') or rel.suffix not in (
                '.py', '.json', '.yaml', '.yml', '.md', '.sh'):
            continue
        path = CODE / rel
        if path.is_file():
            files[str(rel)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def main():
    parser = argparse.ArgumentParser(description='Run a Spatial subset with both Guardians through the project launcher.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tasks', type=int, nargs='+', default=[0, 2, 3, 4, 7])
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--planner-env', type=Path, default=CODE/'private/deepseek.env')
    parser.add_argument('--model', default='openai-chat:deepseek-flash')
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or any(t not in range(10) for t in args.tasks):
        parser.error('tasks must be unique Spatial task numbers 0..9')
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'MANIFEST.json').exists():
        parser.error('choose a fresh output directory')
    if args.background:
        command = [bridge.PYTHON, '-B', str(Path(__file__).resolve()), '--out', str(root),
                   '--tasks', *map(str, args.tasks), '--workers', str(args.workers),
                   '--planner-env', str(args.planner_env.resolve()), '--model', args.model]
        with (root/'supervisor.log').open('x') as log:
            process = subprocess.Popen(command, cwd=CODE, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(root/'launch.json', process_identity(process.pid))
        print('BACKGROUND_PID', process.pid, flush=True)
        print('REPORT', root/'PROGRESS.md', flush=True)
        return

    before = source_hashes()
    write_json(root/'source_before.json', before)
    manifest = dict(status='STARTING', started_at=timestamp(), suite='libero_spatial',
        tasks=args.tasks, seed=51, planned_runs=len(args.tasks), workers=args.workers,
        original_guardian_enabled=True, collision_guardian_enabled=True,
        holding_source='legacy_guardian', physical_gpu=1, horizon=10000,
        recovery_cap=1000, completion_reserve=150, episode_walltime_s=3600,
        model=args.model, collision_model=args.model.removeprefix('openai-chat:'), formal_benchmark=False,
        supervisor=process_identity(os.getpid()), services_shared=True)
    write_json(root/'MANIFEST.json', manifest, exclusive=True)
    stage = {'value': '检查模型与共享服务'}
    stop = threading.Event()
    def publish():
        report = root/'guardian/REPORT.md'
        header = ['# Spatial 五任务：全部 Guardian', '',
            f'更新时间：{timestamp()}；状态：**{stage["value"]}**。', '',
            f'任务：{args.tasks}；seed51；共{len(args.tasks)}回合；物理GPU1；原Guardian与Collision均开启。',
            '持物判断统一使用原Guardian；10000原生步、1000恢复步上限、150完成预留、每回合3600秒。',
            f'主planner：{args.model}；Collision同用DeepSeek；π0.5与SAM3共享服务；新Agent实现保持原样。',
            '本轮为固定任务小实验，不与旧版结果合并。', '']
        if report.exists():
            header.append(report.read_text())
        else:
            header += ['|任务|状态|', '|---|---|', *[f'|{t}|待运行|' for t in args.tasks]]
        pending = root/'PROGRESS.md.pending'
        pending.write_text('\n'.join(header)+'\n')
        pending.replace(root/'PROGRESS.md')
    def monitor():
        while not stop.wait(20):
            publish()
    publish()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        bridge.PLANNER_ENV = args.planner_env.resolve()
        service_args = SimpleNamespace(gpu=1, planner_env=bridge.PLANNER_ENV,
            robosuite_root=bridge.ROBOSUITE, python=bridge.PYTHON,
            vla_endpoint=None, sam3_endpoint=None,
            vla_checkpoint=Path('/disk/shepherd/.models/pi05-libero'),
            sam3_checkpoint=Path('/disk/shepherd/.models/sam3/sam3.pt'))
        env = runtime_environment(service_args)
        env.update(COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'),
                   COLLISION_OWNED_GPU_PIDS=str(os.getpid()), HF_HUB_OFFLINE='1')
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
            if key in env:
                os.environ[key] = env[key]
        asyncio.run(probe_model(env, root, args.model))
        stage['value'] = '加载并验证π0.5与SAM3'
        with Services(service_args, env, root/'services') as services:
            services.ensure()
            services.probe()
            for key in ('COLLISION_GPU_OWNER_DIR', 'COLLISION_OWNED_GPU_PIDS',
                        'CUDA_VISIBLE_DEVICES', 'MUJOCO_EGL_DEVICE_ID',
                        'MUJOCO_GL', 'PYOPENGL_PLATFORM', 'HF_HUB_OFFLINE'):
                if key in services.env:
                    os.environ[key] = services.env[key]
            stage['value'] = 'RUNNING'
            arm_args = SimpleNamespace(out=root/'guardian', arm='guardian', tasks=args.tasks,
                workers=args.workers, all_guardians=True, episode_walltime=3600,
                model=args.model,
                vla_endpoint=services.vla, sam3_endpoint=services.sam)
            bridge.arm_main(arm_args)
        state = json.loads((root/'guardian/state.json').read_text())
        rows = state.get('rows', [])
        valid = [r for r in rows if r.get('status') == 'COMPLETE'
                 and isinstance(r.get('official_success'), bool)
                 and not r.get('artifact_error') and not r.get('agent_errors')]
        manifest.update(valid_runs=len(valid), official_successes=sum(r['official_success'] for r in valid),
                        invalid_runs=len(rows)-len(valid))
        manifest['status'] = ('COMPLETE' if len(valid) == len(args.tasks) else
                              'COMPLETE_WITH_ERRORS' if len(rows) == len(args.tasks) else 'INCOMPLETE')
        bridge.TASKS, bridge.ARMS = args.tasks, ('guardian',)
        bridge.export_completed_gifs(root)
    except BaseException as exc:
        manifest.update(status='ERROR', error_type=type(exc).__name__)
        write_json(root/'coordinator_error.json', dict(error_type=type(exc).__name__,
            message=str(exc)[:300] if isinstance(exc, RuntimeError) else None))
        raise
    finally:
        stop.set()
        thread.join(timeout=25)
        after = source_hashes()
        changed = [name for name in before.keys() | after.keys() if before.get(name) != after.get(name)]
        write_json(root/'source_after.json', after)
        write_json(root/'source_check.json', dict(changed_files=changed))
        manifest.update(finished_at=timestamp(), changed_source_files=changed)
        write_json(root/'MANIFEST.json', manifest)
        stage['value'] = manifest['status']
        publish()


if __name__ == '__main__':
    main()
