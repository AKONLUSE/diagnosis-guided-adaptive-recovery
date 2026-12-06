
from __future__ import annotations

import asyncio
from contextvars import ContextVar
import socket
import threading
import time
import httpcore2

from httpcore2._backends.anyio import AnyIOBackend
from httpcore2._backends.sync import SyncBackend

HOST = 'open.bigmodel.cn'
DNS_TTL_S = 60
PEER_COOLDOWN_S = 60
ATTEMPT = ContextVar('glm_http_attempt', default=None)


class PeerPool:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.Lock()
        self.peers = []
        self.expires = 0.
        self.failed_until = {}
        self.preferred = None

    def cached(self):
        with self.lock:
            return list(self.peers) if self.clock() < self.expires else None

    def update(self, addresses):
        peers = list(dict.fromkeys(item[4][0] for item in addresses))
        if not peers:
            raise OSError('GLM DNS returned no stream addresses')
        with self.lock:
            self.peers, self.expires = peers, self.clock()+DNS_TTL_S
            self.failed_until = {p:t for p,t in self.failed_until.items() if p in peers}
            if self.preferred not in peers:
                self.preferred = None

    def choose(self):
        with self.lock:
            now = self.clock()
            healthy = [p for p in self.peers if self.failed_until.get(p, 0) <= now]
            if self.preferred in healthy:
                return self.preferred
            if healthy:
                return healthy[0]
            
            return min(self.peers, key=lambda p:self.failed_until.get(p, 0))

    def failed(self, peer):
        if peer is None:
            return
        with self.lock:
            self.failed_until[peer] = self.clock()+PEER_COOLDOWN_S
            if self.preferred == peer:
                self.preferred = None

    def succeeded(self, peer):
        with self.lock:
            if peer in self.peers and self.failed_until.get(peer, 0) <= self.clock():
                self.preferred = peer


PEERS = PeerPool()


def _host(host):
    return host.decode('ascii') if isinstance(host, bytes) else host


def _selected(peer):
    attempt = ATTEMPT.get()
    if attempt is not None:
        attempt['peer'] = peer
        attempt['log']('GLM_PEER_SELECTED', peer_ip=peer,
                       dns_address_count=len(PEERS.peers))


class SyncPeerBackend(SyncBackend):
    def __init__(self, inner=None):
        self.inner = inner or SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        started = time.monotonic()
        if _host(host) != HOST:
            return self.inner.connect_tcp(host, port, timeout, local_address, socket_options)
        if PEERS.cached() is None:
            try:
                PEERS.update(socket.getaddrinfo(HOST, port, type=socket.SOCK_STREAM))
            except OSError as exc:
                raise httpcore2.ConnectError('GLM DNS resolution failed') from exc
        peer = PEERS.choose()
        _selected(peer)
        remaining = None if timeout is None else max(.001, timeout-(time.monotonic()-started))
        return self.inner.connect_tcp(peer, port, remaining, local_address, socket_options)


class AsyncPeerBackend(AnyIOBackend):
    def __init__(self, inner=None):
        self.inner = inner or AnyIOBackend()

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        started = time.monotonic()
        if _host(host) != HOST:
            return await self.inner.connect_tcp(host, port, timeout, local_address, socket_options)
        if PEERS.cached() is None:
            try:
                addresses = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(
                    HOST, port, type=socket.SOCK_STREAM), timeout=timeout)
            except TimeoutError as exc:
                raise httpcore2.ConnectTimeout('GLM DNS resolution timed out') from exc
            except OSError as exc:
                raise httpcore2.ConnectError('GLM DNS resolution failed') from exc
            PEERS.update(addresses)
        peer = PEERS.choose()
        _selected(peer)
        remaining = None if timeout is None else max(.001, timeout-(time.monotonic()-started))
        return await self.inner.connect_tcp(peer, port, remaining, local_address, socket_options)
