

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys
import time

ROOT = Path(os.environ.get('BRIDGE_ENCORE_ROOT','/disk/shepherd/encore'))
sys.path.insert(0, str(ROOT))


def glm_stream_body(model, prompt, frames):
    text = prompt + '\n\nAnswer with JSON only, matching this JSON schema exactly:\n{"type": "object"}'
    content = [{'type': 'image_url',
                'image_url': {'url': f'data:image/png;base64,{model._png_b64(frame)}'}}
               for frame in frames]
    content.append({'type': 'text', 'text': text})
    max_tokens = model.cfg.models.max_output_tokens
    if not frames:
        max_tokens = max(8192, max_tokens or 0)
    return {'model': model.model, 'messages': [{'role': 'user', 'content': content}],
            'max_tokens': max_tokens,
            'response_format': {'type': 'json_object'}, 'stream': True,
            'reasoning_effort': 'low'}


def collect_visible_sse(lines, on_delta=None):
    
    visible = []
    finish_reason = None
    completed = False
    size = 0
    for line in lines:
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            completed = True
            break
        try:
            event = json.loads(data)
        except ValueError as exc:
            raise RuntimeError('VISION_STREAM_INVALID_EVENT') from exc
        if not isinstance(event, dict) or event.get('error'):
            raise RuntimeError('VISION_STREAM_PROVIDER_ERROR')
        for choice in event.get('choices') or []:
            finish_reason = choice.get('finish_reason') or finish_reason
            delta = choice.get('delta') or {}
            text = delta.get('content')
            reasoning = delta.get('reasoning_content')
            if on_delta is not None:
                on_delta(len(reasoning) if isinstance(reasoning, str) else 0,
                         len(text) if isinstance(text, str) else 0, finish_reason)
            if isinstance(text, str) and text:
                size += len(text)
                if size > 65536:
                    raise RuntimeError('VISION_STREAM_TOO_LARGE')
                visible.append(text)
    if not completed:
        raise RuntimeError('VISION_STREAM_INCOMPLETE')
    if finish_reason == 'length':
        raise RuntimeError('VISION_RESPONSE_TRUNCATED')
    if finish_reason != 'stop':
        raise RuntimeError('VISION_STREAM_UNEXPECTED_FINISH')
    if not visible:
        raise RuntimeError('VISION_EMPTY_RESPONSE')
    return ''.join(visible)


def call_glm_stream(model, prompt, frames, telemetry_path=None):
    import httpx

    started = time.monotonic()
    telemetry = dict(phase='starting',attempt=0,reasoning_chars=0,visible_chars=0,
                     events=0,finish_reason=None)
    last_write = started

    def write_telemetry(phase):
        nonlocal last_write
        if telemetry_path is None:
            return
        telemetry.update(phase=phase,elapsed_s=round(time.monotonic()-started,2))
        target = Path(telemetry_path)
        staged = target.with_suffix('.tmp')
        staged.write_text(json.dumps(telemetry)+'\n')
        staged.replace(target)
        last_write = time.monotonic()

    def count_delta(reasoning_chars,visible_chars,finish_reason):
        telemetry['events'] += 1
        telemetry['reasoning_chars'] += reasoning_chars
        telemetry['visible_chars'] += visible_chars
        telemetry['finish_reason'] = finish_reason
        if finish_reason is not None or time.monotonic()-last_write>=2:
            write_telemetry('streaming')

    for retry in range(3):
        telemetry['attempt'] = retry+1
        write_telemetry('connecting')
        try:
            with model._http.stream('POST', '/chat/completions',
                                    json=glm_stream_body(model, prompt, frames)) as response:
                telemetry['http_status'] = response.status_code
                write_telemetry('streaming')
                if response.status_code != 200:
                    raise RuntimeError(f'{response.status_code} {response.read().decode("utf-8", errors="replace")[:500]}')
                text = collect_visible_sse(response.iter_lines(), count_delta)
                write_telemetry('complete')
                return text, retry
        except httpx.ConnectError as exc:
            message = str(exc).lower()
            if 'certificate verify failed' in message and 'hostname mismatch' in message:
                if retry < 2:
                    write_telemetry('tls_hostname_retry')
                    time.sleep(.25 * (retry + 1))
                    continue
                write_telemetry('tls_hostname_failed')
                raise RuntimeError('VISION_TLS_HOSTNAME_MISMATCH') from exc
            write_telemetry('connection_failed')
            raise RuntimeError(f'{type(exc).__name__}: {exc}') from exc
        except httpx.HTTPError as exc:
            write_telemetry('http_failed')
            raise RuntimeError(f'{type(exc).__name__}: {exc}') from exc


def call_deepseek_no_thinking(model,prompt,frames,usage_path=None):
    import httpx

    if frames:
        raise RuntimeError('DEEPSEEK_REQUIRES_TEXT_ONLY')
    body=dict(model=model.model,messages=[dict(role='user',content=prompt)],
              thinking=dict(type='disabled'),response_format=dict(type='json_object'),
              max_tokens=model.cfg.models.max_output_tokens,stream=False)
    started_monotonic=time.monotonic();started_wall=time.time()
    response=None
    try:
        response=model._http.post('/chat/completions',json=body)
    except httpx.HTTPError as exc:
        raise RuntimeError(f'{type(exc).__name__}: {exc}') from exc
    finally:
        if usage_path is not None:
            finished=time.monotonic()
            Path(usage_path).with_name('http_timing.json').write_text(json.dumps(dict(
                started_monotonic_s=started_monotonic,finished_monotonic_s=finished,
                started_wall_s=started_wall,finished_wall_s=time.time(),elapsed_s=finished-started_monotonic,
                http_status=getattr(response,'status_code',None),
                scope='HTTP round trip including provider processing; not pure inference'))+'\n')
    if response.status_code!=200:
        raise RuntimeError(f'{response.status_code} {response.text[:500]}')
    try:
        data=response.json()
        choice=data['choices'][0]
        message=choice['message']
        text=message['content']
    except (KeyError,IndexError,TypeError,ValueError) as exc:
        raise RuntimeError('VISION_RESPONSE_SCHEMA') from exc
    usage=data.get('usage') or {}
    counts={key:usage[key] for key in ('prompt_tokens','completion_tokens','total_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens')
            if isinstance(usage.get(key),int)}
    if usage_path is not None:
        Path(usage_path).write_text(json.dumps(dict(usage=counts,provider_usage=usage,
            finish_reason=choice.get('finish_reason'),thinking_disabled=True,served_model=data.get('model')))+'\n')
    if message.get('reasoning_content'):
        raise RuntimeError('DEEPSEEK_THINKING_NOT_DISABLED')
    if choice.get('finish_reason')=='length':
        raise RuntimeError('VISION_RESPONSE_TRUNCATED')
    if choice.get('finish_reason')!='stop':
        raise RuntimeError('VISION_RESPONSE_INCOMPLETE')
    if not isinstance(text,str) or not text.strip():
        raise RuntimeError('VISION_EMPTY_RESPONSE')
    usage=data.get('usage') or {}
    details=usage.get('completion_tokens_details') or {}
    if details.get('reasoning_tokens',0)>0:
        raise RuntimeError('DEEPSEEK_THINKING_NOT_DISABLED')
    counts={key:usage[key] for key in ('prompt_tokens','completion_tokens','total_tokens')
            if isinstance(usage.get(key),int)}
    return text,counts


def run(request,telemetry_path=None):
    from heron.config import HeronConfig
    from heron.orchestrator.gemini import GeminiOrchestrator
    from avoidance.frames import Frame
    from PIL import Image
    import numpy as np

    cfg = HeronConfig.load(request['config'])
    cfg.budgets.llm_timeout_s = (45 if cfg.models.er_model=='deepseek-flash' else
                                  150 if not request.get('images') else 90)
    key_name = cfg.models.api_key_env or 'GEMINI_API_KEY'
    if not os.environ.get(key_name):
        return dict(ok=False, error='VISION_CREDENTIAL_UNAVAILABLE', model=cfg.models.er_model)
    
    
    cfg.models.live = False
    model = GeminiOrchestrator(cfg, lambda text: None)
    model.lens = lambda frame: type("Uncropped", (), {"rgb": frame.rgb})()
    frames = [Frame(camera=item['name'], rgb=np.asarray(Image.open(item['path']).convert('RGB')))
              for item in request.get('images', [])]
    tls_retries = 0
    usage = None
    try:
        if cfg.models.api_format == 'openai' and cfg.models.er_model == 'glm-5.3-flash':
            text, tls_retries = call_glm_stream(model, request['prompt'], frames,
                                                telemetry_path=telemetry_path)
        elif cfg.models.api_format == 'openai' and cfg.models.er_model == 'deepseek-flash':
            text, usage = call_deepseek_no_thinking(model, request['prompt'], frames,
                usage_path=Path(telemetry_path).parent/'usage.json' if telemetry_path else None)
        else:
            text = model._call('repair', request['prompt'], frames, 'high',
                               schema={'type': 'object'}, retries=1)
    finally:
        if model._http is not None:
            model._http.close()
    try:
        raw = text.strip()
        if raw.startswith('```'):
            raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
        result = json.loads(raw)
    except (ValueError, TypeError):
        failed=dict(ok=False,error='INVALID_AGENT_JSON',raw=text,model=cfg.models.er_model)
        if usage is not None:failed['usage']=usage
        return failed
    output=dict(ok=True,result=result,raw=text,model=cfg.models.er_model,
                tls_retries=tls_retries)
    if usage is not None:
        output['usage']=usage
    return output


def service_error(exc):
    
    message=str(exc)
    known_stream_errors = {'VISION_STREAM_INCOMPLETE', 'VISION_RESPONSE_TRUNCATED',
                           'VISION_EMPTY_RESPONSE', 'VISION_STREAM_TOO_LARGE',
                           'VISION_STREAM_PROVIDER_ERROR', 'VISION_STREAM_UNEXPECTED_FINISH',
                           'VISION_STREAM_INVALID_EVENT', 'VISION_TLS_HOSTNAME_MISMATCH',
                           'VISION_RESPONSE_INCOMPLETE','VISION_RESPONSE_SCHEMA',
                           'DEEPSEEK_THINKING_NOT_DISABLED','DEEPSEEK_REQUIRES_TEXT_ONLY'}
    category = message if message in known_stream_errors else 'VISION_SERVICE_ERROR'
    for name,value in os.environ.items():
        if value and name.endswith(('API_KEY','AUTH_TOKEN')):
            message=message.replace(value,'[REDACTED]')
    message=re.sub(r'[A-Za-z0-9_-]{24,}','[REDACTED]',message)
    result=dict(ok=False,error=category,error_type=type(exc).__name__)
    result['safe_message']=message[:240]
    match=re.match(r'^(\d{3})\s+(.+)',message,re.S)
    if match:
        result['provider_http']=int(match.group(1))
        try:
            error=json.loads(match.group(2)).get('error',{})
            if isinstance(error,dict):
                result['provider_code']=str(error.get('code',''))[:40]
                result['provider_message']=str(error.get('message',''))[:160]
        except ValueError:
            pass
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('request', type=Path)
    parser.add_argument('response', type=Path)
    args = parser.parse_args()
    try:
        result = run(json.loads(args.request.read_text()),
                     telemetry_path=args.response.with_name('stream_telemetry.json'))
    except Exception as exc:
        
        result = service_error(exc)
    args.response.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    return 0 if result.get('ok') else 2


if __name__ == '__main__':
    raise SystemExit(main())
