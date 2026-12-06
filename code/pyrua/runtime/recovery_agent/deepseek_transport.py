
import io
import json
import queue
import socket
import threading
import time
import urllib.error
import httpcore2
import httpx2
from httpcore2._backends.sync import SyncBackend
from . import glm_transport as shared
from .glm_peers import PeerPool

HOST='api.deepseek.com'
PROFILE='deepseek-direct-vision-connect8-write15-read120-retry2-stream-v1'
PEERS=PeerPool()


def metadata():
    return dict(profile=PROFILE,provider='deepseek',streaming=True,key_exchange='X25519',
        connect_timeout_s=8,write_timeout_s=15,read_timeout_s=120,max_retries=2,
        dns_ttl_s=60,peer_cooldown_s=60,certificate_verification=True,
        hostname_verification=True,episode_deadline_enforced=True)


def _log(role,event,*,out=None,**fields):
    shared._log(role,event.replace('GLM_','DEEPSEEK_',1),out=out,profile=PROFILE,**fields)


class _Backend:
    def __init__(self,deadline,state,inner=None):
        self.deadline,self.state=deadline,state
        self.inner=inner or SyncBackend()

    def connect_tcp(self,host,port,timeout=None,local_address=None,socket_options=None):
        started=time.monotonic();timeout=shared._cap(timeout,self.deadline)
        hostname=host.decode('ascii') if isinstance(host,bytes) else host
        addresses=PEERS.cached() if hostname==HOST else None
        if addresses is None:
            result=queue.Queue(maxsize=1)
            def resolve():
                try:result.put((socket.getaddrinfo(hostname,port,type=socket.SOCK_STREAM),None))
                except Exception as exc:result.put((None,exc))
            threading.Thread(target=resolve,daemon=True).start()
            try:records,error=result.get(timeout=timeout)
            except queue.Empty as exc:raise httpcore2.ConnectTimeout('DeepSeek DNS resolution timed out') from exc
            if error is not None:raise httpcore2.ConnectError('DeepSeek DNS resolution failed') from error
            if not records:raise httpcore2.ConnectError('DeepSeek DNS returned no addresses')
            if hostname==HOST:PEERS.update(records)
        destination=PEERS.choose() if hostname==HOST else records[0][4][0]
        if hostname==HOST:
            self.state['peer']=destination
            _log(self.state['role'],'DEEPSEEK_PEER_SELECTED',out=self.state['out'],
                 peer_ip=destination,dns_address_count=len(PEERS.peers))
        remaining=None if timeout is None else max(.001,timeout-(time.monotonic()-started))
        stream=self.inner.connect_tcp(destination,port,shared._cap(remaining,self.deadline),
                                      local_address,socket_options)
        return shared._DeadlineStream(stream,self.deadline)


def _client(deadline,state):
    limits=httpx2.Timeout(connect=shared._cap(8,deadline),write=shared._cap(15,deadline),
        read=shared._cap(120,deadline),pool=shared._cap(8,deadline))
    client=httpx2.Client(verify=shared.ssl_context(),timeout=limits,
        limits=httpx2.Limits(max_connections=10,max_keepalive_connections=0))
    
    
    transports={client._transport,*[p for p in client._mounts.values() if p is not None]}
    for transport in transports:
        if isinstance(transport,httpx2.HTTPTransport):
            transport._pool._network_backend=_Backend(deadline,state)
    return client


def post_json(request,*,out=None,role='main',deadline=None):
    body=json.loads(request.data);body['stream']=True
    body.setdefault('stream_options',{}).setdefault('include_usage',True)
    _log(role,'DEEPSEEK_HTTP_REQUEST',out=out,**{k:body[k] for k in
        ('model','thinking','reasoning_effort','max_tokens','response_format') if k in body})
    payload=json.dumps(body).encode()
    headers={k:v for k,v in request.header_items() if k.lower()!='content-length'}
    for attempt in range(1,4):
        state=dict(peer=None,phase=None,role=role,out=out)
        started=time.monotonic()
        _log(role,'DEEPSEEK_HTTP_ATTEMPT',out=out,attempt=attempt)
        def trace(name,info):
            if name.endswith(('.started','.failed')) and 'response_closed' not in name:
                state['phase']=name.rsplit('.',1)[0]
        try:
            with _client(deadline,state) as client:
                with client.stream('POST',request.full_url,content=payload,headers=headers,
                                   extensions={'trace':trace}) as response:
                    status=response.status_code
                    _log(role,'DEEPSEEK_HTTP_HEADERS',out=out,attempt=attempt,status_code=status,
                         elapsed_s=time.monotonic()-started,peer_ip=state['peer'])
                    if 200<=status<300:
                        raw=shared._read_stream(response,role,out,attempt,
                            provider='DeepSeek',log_callback=_log)
        except httpx2.TransportError as exc:
            PEERS.failed(state['peer'])
            _log(role,'DEEPSEEK_HTTP_ERROR',out=out,attempt=attempt,retry=attempt<3,
                peer_ip=state['peer'],phase=state['phase'],elapsed_s=time.monotonic()-started,
                error_types=shared._error_types(exc))
            if attempt==3:
                error=urllib.error.URLError('DeepSeek transport retries exhausted: '+type(exc).__name__)
                error.transport_retries_exhausted=True
                raise error from None
        else:
            retry=status in (502,503,504) and attempt<3
            if status in (502,503,504):PEERS.failed(state['peer'])
            _log(role,'DEEPSEEK_HTTP_RESPONSE',out=out,attempt=attempt,status_code=status,
                 elapsed_s=time.monotonic()-started,retry=retry,peer_ip=state['peer'])
            if not retry:
                if not 200<=status<300:
                    error=urllib.error.HTTPError(request.full_url,status,'DeepSeek HTTP response rejected',{},io.BytesIO(b''))
                    error.transport_retries_exhausted=True
                    raise error
                PEERS.succeeded(state['peer'])
                return raw
        time.sleep(shared._cap(min(attempt,2),deadline))
