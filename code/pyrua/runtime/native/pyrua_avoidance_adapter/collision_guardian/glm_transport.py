
from __future__ import annotations

from functools import wraps
import inspect
import json
import os
from pathlib import Path
import ssl
import threading
import time
from urllib.parse import urlsplit

import httpx2
import httpcore2
from . import glm_peers

PROFILE = 'glm-dns-failover-connect8-write15-read120-retry2-v2'
CONNECT_S = 8
WRITE_S = 15
READ_S = 120
MAX_RETRIES = 2
RETRY_STATUS = {502, 503, 504}
_LOG_LOCK = threading.Lock()


def ssl_context():
    context = ssl.create_default_context()
    
    
    try:
        context.set_ecdh_curve('X25519')
    except ssl.SSLError as exc:
        if ssl.OPENSSL_VERSION_INFO >= (3, 5) or 'UNKNOWN_GROUP' not in str(exc):
            raise
        
        pass
    return context


def timeout():
    return httpx2.Timeout(connect=CONNECT_S, read=READ_S, write=WRITE_S, pool=CONNECT_S)


def metadata():
    return dict(profile=PROFILE, key_exchange='X25519', connect_timeout_s=CONNECT_S,
                read_timeout_s=READ_S, write_timeout_s=WRITE_S, max_retries=MAX_RETRIES,
                dns_ttl_s=glm_peers.DNS_TTL_S, peer_cooldown_s=glm_peers.PEER_COOLDOWN_S,
                dns_failover=True, keepalive=False,
                certificate_verification=True, hostname_verification=True)


def _log(role, event, *, out=None, **fields):
    path = out or os.environ.get('PYRUA_GLM_HTTP_LOG')
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(event=event, role=role, monotonic_s=time.monotonic(), **fields)
    row.setdefault('profile', PROFILE)
    
    
    with _LOG_LOCK, path.open('a') as stream:
        stream.write(json.dumps(row)+'\n')


def _error_types(exc):
    types, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        types.append(type(exc).__name__)
        exc = exc.__cause__ or exc.__context__
    return types


def _attempt(role, out=None):
    return dict(peer=None, phase=None,
                log=lambda event, **fields: _log(role, event, out=out, **fields))


def _trace(attempt, name, info):
    if name.endswith('.started') and 'response_closed' not in name:
        attempt['phase'] = name.removesuffix('.started')
    if name.endswith('.failed'):
        attempt['phase'] = name.removesuffix('.failed')
        exc = info.get('exception')
        if isinstance(exc, (httpcore2.NetworkError, httpcore2.TimeoutException)):
            glm_peers.PEERS.failed(attempt['peer'])
            if 'receive_response_body' in name:
                attempt['log']('GLM_HTTP_STREAM_ERROR', peer_ip=attempt['peer'],
                               phase=attempt['phase'], error_types=_error_types(exc))


def _peer_response(attempt, status):
    if status in RETRY_STATUS:
        glm_peers.PEERS.failed(attempt['peer'])
        attempt['log']('GLM_PEER_AVOIDED', peer_ip=attempt['peer'], reason='retryable_http',
                       status_code=status, cooldown_s=glm_peers.PEER_COOLDOWN_S)
    elif 200 <= status < 300:
        glm_peers.PEERS.succeeded(attempt['peer'])


def _peer_error(attempt, exc):
    glm_peers.PEERS.failed(attempt['peer'])
    attempt['log']('GLM_PEER_AVOIDED', peer_ip=attempt['peer'], reason='transport_error',
                   error_types=_error_types(exc), phase=attempt['phase'],
                   cooldown_s=glm_peers.PEER_COOLDOWN_S)


def _sync_client():
    context = ssl_context()
    
    
    
    client = httpx2.Client(verify=context, timeout=timeout(),
        limits=httpx2.Limits(max_connections=1000, max_keepalive_connections=0))
    if isinstance(client._transport, httpx2.HTTPTransport):
        client._transport._pool._network_backend = glm_peers.SyncPeerBackend()
    return client


def post_json(request, *, out=None):
    
    with _sync_client() as client:
        for attempt in range(1, MAX_RETRIES+2):
            started = time.monotonic()
            state = _attempt('collision', out)
            token = glm_peers.ATTEMPT.set(state)
            _log('collision', 'GLM_HTTP_ATTEMPT', out=out, attempt=attempt)
            try:
                response = client.post(request.full_url, content=request.data,
                                       headers=dict(request.header_items()),
                                       extensions={'trace':lambda name, info:_trace(state, name, info)})
            except httpx2.TransportError as exc:
                _peer_error(state, exc)
                _log('collision', 'GLM_HTTP_ERROR', out=out, attempt=attempt,
                     elapsed_s=time.monotonic()-started, error_types=_error_types(exc),
                     retry=attempt <= MAX_RETRIES, peer_ip=state['peer'], phase=state['phase'])
                if attempt > MAX_RETRIES:
                    raise
            else:
                _peer_response(state, response.status_code)
                retry = response.status_code in RETRY_STATUS and attempt <= MAX_RETRIES
                _log('collision', 'GLM_HTTP_RESPONSE', out=out, attempt=attempt,
                     status_code=response.status_code, elapsed_s=time.monotonic()-started,
                     retry=retry, peer_ip=state['peer'])
                if not retry:
                    response.raise_for_status()
                    
                    return response.json()
            finally:
                glm_peers.ATTEMPT.reset(token)
            time.sleep(min(attempt, 2))


class _MainTransport(httpx2.AsyncBaseTransport):
    def __init__(self):
        self.inner = httpx2.AsyncHTTPTransport(verify=ssl_context(), retries=0,
            limits=httpx2.Limits(max_connections=1000, max_keepalive_connections=0))
        self.inner._pool._network_backend = glm_peers.AsyncPeerBackend()

    async def handle_async_request(self, request):
        started = time.monotonic()
        state = _attempt('main')
        token = glm_peers.ATTEMPT.set(state)
        previous = request.extensions.get('trace')

        async def trace(name, info):
            _trace(state, name, info)
            if previous is not None:
                result = previous(name, info)
                if inspect.isawaitable(result):
                    await result

        request.extensions['trace'] = trace
        _log('main', 'GLM_HTTP_ATTEMPT')
        try:
            response = await self.inner.handle_async_request(request)
        except BaseException as exc:
            if isinstance(exc, httpx2.TransportError):
                _peer_error(state, exc)
            _log('main', 'GLM_HTTP_ERROR', elapsed_s=time.monotonic()-started,
                 error_types=_error_types(exc), peer_ip=state['peer'], phase=state['phase'])
            raise
        finally:
            glm_peers.ATTEMPT.reset(token)
        _peer_response(state, response.status_code)
        _log('main', 'GLM_HTTP_RESPONSE', status_code=response.status_code,
             elapsed_s=time.monotonic()-started, peer_ip=state['peer'])
        return response

    async def aclose(self):
        await self.inner.aclose()


def _main_client():
    return httpx2.AsyncClient(transport=_MainTransport(), timeout=timeout(),
        limits=httpx2.Limits(max_connections=1000, max_keepalive_connections=100))


def install_main_transport():
    
    from pydantic_ai.providers.openai import OpenAIProvider
    native = OpenAIProvider.__init__
    if getattr(native, '_pyrua_glm_transport', False):
        return
    signature = inspect.signature(native)

    @wraps(native)
    def init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        base = bound.arguments.get('base_url') or os.environ.get('OPENAI_BASE_URL', '')
        if (urlsplit(base).hostname != 'open.bigmodel.cn' or
            bound.arguments.get('http_client') is not None or
            bound.arguments.get('openai_client') is not None):
            return native(self, *args, **kwargs)
        client = _main_client()
        bound.arguments['http_client'] = client
        native(*bound.args, **bound.kwargs)
        
        self._own_http_client = client
        self._http_client_factory = _main_client
        self.client.max_retries = MAX_RETRIES
        _log('main', 'GLM_HTTP_TRANSPORT_ARMED', **metadata())

    init._pyrua_glm_transport = True
    OpenAIProvider.__init__ = init
