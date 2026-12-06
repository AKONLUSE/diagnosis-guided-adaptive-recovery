
from __future__ import annotations

from functools import wraps
import inspect
import io
import json
import os
from pathlib import Path
import ssl
import threading
import time
import queue
import socket
import urllib.error
from urllib.parse import urlsplit

import httpx2
import httpcore2
from . import glm_peers

PROFILE = 'glm-dns-failover-connect8-write15-read120-retry2-v2-bridge-stream-v1'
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
        
        
    return context


def timeout():
    return httpx2.Timeout(connect=CONNECT_S, read=READ_S, write=WRITE_S, pool=CONNECT_S)


def metadata():
    return dict(profile=PROFILE, key_exchange='X25519', connect_timeout_s=CONNECT_S,
                read_timeout_s=READ_S, write_timeout_s=WRITE_S, max_retries=MAX_RETRIES,
                dns_ttl_s=glm_peers.DNS_TTL_S, peer_cooldown_s=glm_peers.PEER_COOLDOWN_S,
                dns_failover=True, keepalive=False,
                certificate_verification=True, hostname_verification=True,
                episode_deadline_enforced=True, streaming=True)


def _log(role, event, *, out=None, **fields):
    path = out or os.environ.get('BRIDGE_AGENT_HTTP_LOG')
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


def _cap(timeout_s, deadline, error_type=httpcore2.ConnectTimeout):
    if deadline is None:
        return timeout_s
    remaining = deadline-time.time()
    if remaining <= 0:
        raise error_type('episode wall-clock deadline reached')
    return remaining if timeout_s is None else min(timeout_s, remaining)


class _DeadlineStream(httpcore2.NetworkStream):
    
    def __init__(self, inner, deadline):
        self.inner, self.deadline = inner, deadline

    def read(self, max_bytes, timeout=None):
        return self.inner.read(max_bytes, _cap(timeout, self.deadline, httpcore2.ReadTimeout))

    def write(self, buffer, timeout=None):
        return self.inner.write(buffer, _cap(timeout, self.deadline, httpcore2.WriteTimeout))

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        stream = self.inner.start_tls(ssl_context, server_hostname,
                                      _cap(timeout, self.deadline))
        return _DeadlineStream(stream, self.deadline)

    def get_extra_info(self, info):
        return self.inner.get_extra_info(info)

    def close(self):
        return self.inner.close()


class _EpisodePeerBackend(glm_peers.SyncPeerBackend):
    def __init__(self, deadline, inner=None):
        super().__init__(inner)
        self.deadline = deadline

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        timeout = _cap(timeout, self.deadline)
        started = time.monotonic()
        if glm_peers._host(host) == glm_peers.HOST and glm_peers.PEERS.cached() is None:
            
            
            result = queue.Queue(maxsize=1)
            def resolve():
                try: result.put((socket.getaddrinfo(glm_peers.HOST, port, type=socket.SOCK_STREAM), None))
                except Exception as exc: result.put((None, exc))
            threading.Thread(target=resolve, daemon=True).start()
            try: addresses, error = result.get(timeout=timeout)
            except queue.Empty as exc:
                raise httpcore2.ConnectTimeout('GLM DNS resolution timed out') from exc
            if error is not None:
                raise httpcore2.ConnectError('GLM DNS resolution failed') from error
            glm_peers.PEERS.update(addresses)
        remaining = None if timeout is None else max(.001, timeout-(time.monotonic()-started))
        stream = super().connect_tcp(host, port, _cap(remaining, self.deadline),
                                     local_address, socket_options)
        return _DeadlineStream(stream, self.deadline)


def _sync_client(deadline=None):
    context = ssl_context()
    
    
    
    limits = httpx2.Timeout(connect=_cap(CONNECT_S,deadline), read=_cap(READ_S,deadline),
                           write=_cap(WRITE_S,deadline), pool=_cap(CONNECT_S,deadline))
    client = httpx2.Client(verify=context, timeout=limits,
        limits=httpx2.Limits(max_connections=1000, max_keepalive_connections=0))
    if isinstance(client._transport, httpx2.HTTPTransport):
        client._transport._pool._network_backend = _EpisodePeerBackend(deadline)
    return client


def _read_stream(response, role, out, attempt, *, provider='GLM', log_callback=None):
    
    pieces=[];raw={};finish=None;done=False;events=0;reasoning=0;characters=0
    last_progress=0.
    emit=log_callback or _log
    for line in response.iter_lines():
        if not line.startswith('data:'):continue
        data=line[5:].strip()
        if data=='[DONE]':done=True;break
        event=json.loads(data);events+=1
        if not isinstance(event,dict) or event.get('error'):
            raise ValueError(f'{provider} stream provider error')
        for name in ('id','model','created','usage'):
            if event.get(name) is not None:raw[name]=event[name]
        for choice in event.get('choices',[]):
            if choice.get('index',0)!=0:continue
            delta=choice.get('delta') or {}
            text=delta.get('content') or ''
            if not isinstance(text,str):raise ValueError(f'{provider} stream content must be text')
            pieces.append(text);characters+=len(text)
            reasoning+=len(delta.get('reasoning_content') or '')
            finish=choice.get('finish_reason') or finish
        now=time.monotonic()
        if now-last_progress>=5:
            emit(role,'GLM_HTTP_STREAM_PROGRESS',out=out,attempt=attempt,
                 content_chars=characters,reasoning_chars=reasoning,events=events)
            last_progress=now
    if not events:raise ValueError(f'{provider} stream returned no JSON events')
    if not done:raise httpx2.ReadError(f'{provider} stream ended before completion')
    usage=raw.get('usage') if isinstance(raw.get('usage'),dict) else {}
    safe_usage={name:usage[name] for name in ('prompt_tokens','completion_tokens','total_tokens')
                if isinstance(usage.get(name),int)}
    safe_finish=finish if finish in ('stop','length','tool_calls','content_filter','insufficient_system_resource',None) else 'other'
    emit(role,'GLM_HTTP_STREAM_END',out=out,attempt=attempt,finish_reason=safe_finish,
         content_chars=characters,reasoning_chars=reasoning,**safe_usage)
    if finish!='stop':
        error=ValueError(f'{provider} stream did not finish with stop (finish_reason={safe_finish!r})')
        error.response_metadata=dict(finish_reason=safe_finish,usage=safe_usage or None)
        raise error
    content=''.join(pieces)
    if not content.strip():
        error=ValueError(f'{provider} stream returned no visible response')
        error.response_metadata=dict(finish_reason=safe_finish,usage=safe_usage or None,blank_response=True)
        raise error
    raw.update(object='chat.completion',choices=[dict(index=0,
        message=dict(role='assistant',content=content),finish_reason=finish)],
        stream_metadata=dict(completed=True,events=events,content_chars=characters,reasoning_chars=reasoning))
    return raw


def post_json(request, *, out=None, role='main', deadline=None, stream=False):
    
    payload=request.data
    headers=dict(request.header_items())
    if stream:
        body=json.loads(payload);body['stream']=True;payload=json.dumps(body).encode()
        headers={key:value for key,value in headers.items() if key.lower()!='content-length'}
    with _sync_client(deadline) as client:
        for attempt in range(1, MAX_RETRIES+2):
            started = time.monotonic()
            state = _attempt(role, out)
            token = glm_peers.ATTEMPT.set(state)
            _log(role, 'GLM_HTTP_ATTEMPT', out=out, attempt=attempt)
            try:
                with client.stream('POST', request.full_url, content=payload, headers=headers,
                        extensions={'trace':lambda name, info:_trace(state, name, info)}) as response:
                    _log(role,'GLM_HTTP_HEADERS',out=out,attempt=attempt,
                         status_code=response.status_code,elapsed_s=time.monotonic()-started,
                         peer_ip=state['peer'],stream=stream)
                    if 200<=response.status_code<300:
                        raw=_read_stream(response,role,out,attempt) if stream else json.loads(response.read())
            except httpx2.TransportError as exc:
                _peer_error(state, exc)
                _log(role, 'GLM_HTTP_ERROR', out=out, attempt=attempt,
                     elapsed_s=time.monotonic()-started, error_types=_error_types(exc),
                     retry=attempt <= MAX_RETRIES, peer_ip=state['peer'], phase=state['phase'])
                if attempt > MAX_RETRIES:
                    
                    
                    
                    error = urllib.error.URLError('GLM transport retries exhausted: '+type(exc).__name__)
                    error.transport_retries_exhausted = True
                    raise error from None
            else:
                _peer_response(state, response.status_code)
                retry = response.status_code in RETRY_STATUS and attempt <= MAX_RETRIES
                _log(role, 'GLM_HTTP_RESPONSE', out=out, attempt=attempt,
                     status_code=response.status_code, elapsed_s=time.monotonic()-started,
                     retry=retry, peer_ip=state['peer'])
                if not retry:
                    if not 200 <= response.status_code < 300:
                        error = urllib.error.HTTPError(request.full_url, response.status_code,
                            'GLM HTTP response rejected', {}, io.BytesIO(b''))
                        error.transport_retries_exhausted = True
                        raise error
                    
                    return raw
            finally:
                glm_peers.ATTEMPT.reset(token)
            pause = _cap(min(attempt, 2), deadline)
            time.sleep(pause)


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
