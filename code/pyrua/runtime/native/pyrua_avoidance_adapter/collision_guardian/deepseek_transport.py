
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx2

from .glm_transport import ssl_context, timeout, _error_types

PROFILE = 'deepseek-x25519-connect8-read120-retry2-v1'


def settings(model_name, values):
    if not model_name.startswith('deepseek'):
        return values
    values = dict(values or {})
    extra = dict(values.get('extra_body') or {})
    extra.setdefault('thinking', dict(type=os.environ.get('RPENT_DEEPSEEK_THINKING', 'disabled')))
    if extra['thinking']['type'] == 'disabled':
        values['openai_reasoning_effort'] = 'none'
    values['extra_body'] = extra
    return values


def _log(event, *, out=None, **fields):
    path = out or os.environ.get('PYRUA_DEEPSEEK_HTTP_LOG')
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as stream:
            stream.write(json.dumps(dict(event=event, profile=PROFILE,
                monotonic_s=time.monotonic(), **fields))+'\n')


class _Transport(httpx2.AsyncBaseTransport):
    def __init__(self, inner):
        self.inner = inner

    async def handle_async_request(self, request):
        started = time.monotonic()
        body = json.loads(request.content)
        _log('DEEPSEEK_HTTP_REQUEST', **request_metadata(body))
        try:
            response = await self.inner.handle_async_request(request)
        except BaseException as exc:
            _log('DEEPSEEK_HTTP_ERROR', error_types=_error_types(exc),
                 elapsed_s=time.monotonic()-started)
            raise
        _log('DEEPSEEK_HTTP_RESPONSE', status_code=response.status_code,
             elapsed_s=time.monotonic()-started)
        return response

    async def aclose(self):
        await self.inner.aclose()


def _client():
    
    client = httpx2.AsyncClient(verify=ssl_context(), timeout=timeout(),
        limits=httpx2.Limits(max_connections=100, max_keepalive_connections=0))
    client._transport = _Transport(client._transport)
    client._mounts = {pattern: _Transport(transport) if transport is not None else None
                      for pattern, transport in client._mounts.items()}
    return client


def install_main_transport():
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.models.openai import OpenAIChatModel
    native = OpenAIProvider.__init__
    if not getattr(native, '_pyrua_deepseek_transport', False):
        signature = inspect.signature(native)

        @wraps(native)
        def init(self, *args, **kwargs):
            bound = signature.bind(self, *args, **kwargs)
            base = bound.arguments.get('base_url') or os.environ.get('OPENAI_BASE_URL', '')
            if (urlsplit(base).hostname != 'api.deepseek.com' or
                    bound.arguments.get('http_client') is not None or
                    bound.arguments.get('openai_client') is not None):
                return native(self, *args, **kwargs)
            client = _client()
            bound.arguments['http_client'] = client
            native(*bound.args, **bound.kwargs)
            self._own_http_client, self._http_client_factory = client, _client
            self.client.max_retries = 2
            _log('DEEPSEEK_HTTP_TRANSPORT_ARMED')

        init._pyrua_deepseek_transport = True
        OpenAIProvider.__init__ = init
    request = OpenAIChatModel.request
    if not getattr(request, '_pyrua_deepseek_settings', False):
        @wraps(request)
        async def invoke(self, messages, model_settings, model_request_parameters):
            return await request(self, messages, settings(self.model_name, model_settings),
                                 model_request_parameters)
        invoke._pyrua_deepseek_settings = True
        OpenAIChatModel.request = invoke


def request_metadata(body):
    
    return {key: body[key] for key in ('model', 'thinking', 'reasoning_effort',
            'max_tokens', 'max_completion_tokens', 'response_format') if key in body}


def post_json(request, *, out=None):
    _log('DEEPSEEK_HTTP_REQUEST', out=out, **request_metadata(json.loads(request.data)))
    with httpx2.Client(verify=ssl_context(), timeout=timeout(),
                      limits=httpx2.Limits(max_keepalive_connections=0)) as client:
        for attempt in range(3):
            try:
                response = client.post(request.full_url, content=request.data,
                                       headers=dict(request.header_items()))
            except httpx2.TransportError as exc:
                _log('DEEPSEEK_HTTP_ERROR', out=out, attempt=attempt+1,
                     error_types=_error_types(exc))
                if attempt == 2:
                    raise
            else:
                _log('DEEPSEEK_HTTP_RESPONSE', out=out, attempt=attempt+1,
                     status_code=response.status_code)
                if response.status_code not in (502, 503, 504) or attempt == 2:
                    response.raise_for_status()
                    return response.json()
            time.sleep(attempt+1)
