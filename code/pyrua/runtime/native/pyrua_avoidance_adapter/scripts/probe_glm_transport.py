

from __future__ import annotations
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import time

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK), str(WORK.parent/'rpent'), str(WORK.parent/'vendor')]
from collision_guardian.common import digest, timestamp, write_json
from collision_guardian.glm_transport import install_main_transport, metadata


def main():
    parser = argparse.ArgumentParser(description='API-only preflight through production GLM transports; no simulator or GPU.')
    parser.add_argument('--planner-env', type=Path, required=True)
    parser.add_argument('--prompt', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    from dotenv import dotenv_values
    cfg = dotenv_values(args.planner_env)
    os.environ.update(OPENAI_BASE_URL=cfg['OPENAI_BASE_URL'],
        OPENAI_API_KEY=cfg['OPENAI_API_KEY'], COLLISION_API_BASE=cfg['OPENAI_BASE_URL'],
        COLLISION_API_KEY=cfg['OPENAI_API_KEY'], COLLISION_PLANNER_MODEL='glm-5.3-flash',
        PYRUA_GLM_HTTP_LOG=str(root/'glm_http.jsonl'))
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
        if cfg.get(key) is not None:
            os.environ[key] = cfg[key]
    manifest = dict(schema='pyrua-glm-http-preflight-v1', transport=metadata(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip(),
        prompt=str(args.prompt.resolve()), prompt_sha256=digest(args.prompt),
        scope='API transport only; no robot or task-success evaluation', started_at=timestamp())
    write_json(root/'MANIFEST.json', manifest, exclusive=True)
    rows = []
    try:
        write_json(root/'state.json', dict(status='RUNNING_MAIN', updated_at=timestamp()))
        install_main_transport()

        async def query_main():
            from pydantic_ai.providers.openai import OpenAIProvider
            provider = OpenAIProvider(base_url=cfg['OPENAI_BASE_URL'], api_key=cfg['OPENAI_API_KEY'])
            async with provider:
                result = await provider.client.chat.completions.create(model='glm-5.3-flash',
                    messages=[dict(role='user', content='Reply OK.')],
                    reasoning_effort='low', max_tokens=16)
                return dict(role='main', status='PASS',
                    has_choices=bool(result.choices), connect_timeout_s=provider.client.timeout.connect,
                    read_timeout_s=provider.client.timeout.read, max_retries=provider.client.max_retries)

        started = time.monotonic()
        main_row = asyncio.run(query_main())
        main_row['elapsed_s'] = round(time.monotonic()-started, 3)
        rows.append(main_row)
        print(json.dumps(main_row), flush=True)
        write_json(root/'state.json', dict(status='RUNNING_COLLISION', rows=rows, updated_at=timestamp()))
        from avoidance.planner import Planner
        planner = object.__new__(Planner)
        planner.out = root/'collision'
        planner.out.mkdir()
        started = time.monotonic()
        response = planner._query(args.prompt.read_text())
        write_json(root/'collision_response.json', response, exclusive=True)
        collision_row = dict(role='collision', status='PASS',
            elapsed_s=round(time.monotonic()-started, 3),
            response_keys=list(response), waypoint_count=len(response.get('waypoints_world', [])))
        rows.append(collision_row)
        print(json.dumps(collision_row), flush=True)
        result = dict(status='PASS', rows=rows, transport=metadata(), updated_at=timestamp())
        write_json(root/'RESULT.json', result, exclusive=True)
        write_json(root/'state.json', dict(result, status='COMPLETE'))
    except BaseException as exc:
        
        failure = dict(status='ERROR', error_type=type(exc).__name__, rows=rows, updated_at=timestamp())
        write_json(root/'RESULT.json', failure, exclusive=True)
        write_json(root/'state.json', failure)
        print(json.dumps(failure), flush=True)
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()
