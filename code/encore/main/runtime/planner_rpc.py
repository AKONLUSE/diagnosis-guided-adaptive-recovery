import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from plan_contract import make_prompt, validate_plan


def settings():
    base = os.environ.get('OPENAI_BASE_URL', '').rstrip('/')
    key = os.environ.get('OPENAI_API_KEY', '')
    model = next((os.environ[k] for k in ('LLM_FINAL_PLANNER_MODEL', 'RPENT_MODEL',
                 'AVOIDANCE_PLANNER_MODEL', 'MODEL') if os.environ.get(k)), '')
    model = model.removeprefix('openai-chat:')
    if not base or not key or not model:
        raise RuntimeError('planner configuration unavailable: base=%s key=%s model=%s' %
                           (bool(base), bool(key), bool(model)))
    return base, key, model


def request_plan(scene, evidence_dir):
    folder = Path(evidence_dir)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'scene.json').write_text(json.dumps(scene, indent=2, allow_nan=False))
    started = time.monotonic()
    key = os.environ.get('OPENAI_API_KEY', '')
    result = dict(call_attempted=False, http_ok=False, json_ok=False, plan_valid=False)
    try:
        base, key, model = settings()
        prompt = make_prompt(scene)
        body = dict(model=model, messages=[dict(role='user', content=prompt)],
                    max_tokens=2048, temperature=0, response_format=dict(type='json_object'))
        if 'deepseek' in model.lower():
            body['thinking'] = dict(type='disabled')
        (folder/'request.json').write_text(json.dumps(body, indent=2))
        request = urllib.request.Request(base+'/chat/completions',
                    data=json.dumps(body).encode(),
                    headers={'Content-Type':'application/json', 'Authorization':'Bearer '+key})
        result.update(call_attempted=True, requested_model=model)
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = json.load(response)
        result['http_ok'] = True
        (folder/'response.json').write_text(json.dumps(raw, indent=2))
        choice = raw['choices'][0]
        content = choice['message']['content']
        if isinstance(content, str) and content.strip().startswith('```'):
            content = '\n'.join(content.strip().splitlines()[1:-1])
        reply = json.loads(content) if isinstance(content, str) else content
        result.update(json_ok=True, response_model=raw.get('model'),
                      finish_reason=choice.get('finish_reason'), usage=raw.get('usage'))
        plan = validate_plan(reply, scene)
        result.update(plan_valid=True, **plan)
    except Exception as exc:
        detail = str(exc)
        if isinstance(exc, urllib.error.HTTPError):
            detail += ': ' + exc.read(1600).decode(errors='replace')
            result['http_status'] = exc.code
        if key:
            detail = detail.replace(key, '[REDACTED]')
        result.update(error_type=type(exc).__name__, error=detail[:2000])
    result['latency_s'] = round(time.monotonic()-started, 3)
    (folder/'result.json').write_text(json.dumps(result, indent=2))
    return result
