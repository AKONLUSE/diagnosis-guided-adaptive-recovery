
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

_deadline = None


def configure(args, env):
    data = {}
    parent = Path.cwd()
    if args.planner_config is not None:
        path = Path(args.planner_config).resolve()
        data = json.loads(path.read_text())
        if not isinstance(data,dict):raise ValueError('Agent configuration must be a JSON object')
        parent = path.parent
    names = dict(model='BRIDGE_AGENT_MODEL', base_url='BRIDGE_AGENT_BASE_URL', sam3_url='AGENT_SAM3_URL')
    for field, name in names.items():
        if data.get(field):
            env[name] = str(data[field])
    if args.planner_model:
        env['BRIDGE_AGENT_MODEL'] = args.planner_model
    if data.get('api_key_env'):
        env['BRIDGE_AGENT_API_KEY'] = env.get(data['api_key_env'], '')
    elif data.get('api_key_file'):
        path = Path(data['api_key_file'])
        path = path if path.is_absolute() else parent/path
        env['BRIDGE_AGENT_API_KEY'] = path.read_text().strip()
    for field, name in dict(vision_model='BRIDGE_AGENT_VISION_MODEL',
                           vision_base_url='BRIDGE_AGENT_VISION_BASE_URL',
                           reasoning_effort='BRIDGE_AGENT_REASONING_EFFORT',
                           thinking_mode='BRIDGE_AGENT_THINKING_MODE',
                           vision_reasoning_effort='BRIDGE_AGENT_VISION_REASONING_EFFORT',
                           max_tokens='BRIDGE_AGENT_MAX_TOKENS',
                           vision_max_tokens='BRIDGE_AGENT_VISION_MAX_TOKENS').items():
        if data.get(field) is not None:env[name]=str(data[field])
    if data.get('vision_api_key_env'):
        env['BRIDGE_AGENT_VISION_API_KEY']=env.get(data['vision_api_key_env'],'')
    elif data.get('vision_api_key_file'):
        path=Path(data['vision_api_key_file'])
        path=path if path.is_absolute() else parent/path
        env['BRIDGE_AGENT_VISION_API_KEY']=path.read_text().strip()
    required = ['BRIDGE_AGENT_MODEL','BRIDGE_AGENT_BASE_URL','BRIDGE_AGENT_API_KEY','AGENT_SAM3_URL']
    missing = [name for name in required if not env.get(name)]
    if missing:
        raise ValueError('required project settings absent: '+', '.join(missing))
    for name in ('BRIDGE_AGENT_BASE_URL','AGENT_SAM3_URL','BRIDGE_AGENT_VISION_BASE_URL'):
        if name not in env:continue
        url = urlsplit(env[name])
        if url.scheme not in ('http','https') or not url.netloc or url.username or url.password:
            raise ValueError('invalid service address: '+name)


def settings():
    names = ('BRIDGE_AGENT_BASE_URL','BRIDGE_AGENT_API_KEY','BRIDGE_AGENT_MODEL')
    if not all(os.environ.get(n) for n in names):
        raise ValueError('Agent coordinator configuration missing')
    return os.environ[names[0]].rstrip('/'), os.environ[names[1]], os.environ[names[2]]


def vision_settings():
    base,key,_=settings()
    model=os.environ.get('BRIDGE_AGENT_VISION_MODEL')
    if not model:return None
    return (os.environ.get('BRIDGE_AGENT_VISION_BASE_URL',base).rstrip('/'),
            os.environ.get('BRIDGE_AGENT_VISION_API_KEY',key),model)


def request_options(body, role):
    prefix='BRIDGE_AGENT_VISION_' if role=='vision' else 'BRIDGE_AGENT_'
    deepseek=body.get('model','').startswith('deepseek')
    mode=os.environ.get(prefix+'THINKING_MODE', 'disabled' if deepseek else None)
    if mode is not None:
        if mode not in ('enabled','disabled'):raise ValueError('thinking_mode must be enabled or disabled')
        body['thinking']=dict(type=mode)
    if os.environ.get(prefix+'REASONING_EFFORT'):
        body['reasoning_effort']=os.environ[prefix+'REASONING_EFFORT']
    if deepseek and mode=='disabled':
        body['reasoning_effort']='none'
    if os.environ.get(prefix+'MAX_TOKENS'):
        tokens=int(os.environ[prefix+'MAX_TOKENS'])
        if tokens<1:raise ValueError('positive model token limit required')
        body['max_tokens']=tokens
    return body


@contextmanager
def deadline_scope(deadline):
    global _deadline
    old, _deadline = _deadline, deadline
    try:
        yield
    finally:
        _deadline = old


def request_timeout(maximum):
    if _deadline is None:
        return maximum
    remaining = _deadline-time.time()
    if remaining <= 0:
        raise TimeoutError('episode wall-clock limit reached')
    return min(maximum, remaining)


def current_deadline():
    
    return _deadline
