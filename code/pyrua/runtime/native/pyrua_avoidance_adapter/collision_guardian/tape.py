
from __future__ import annotations
from contextlib import contextmanager
import contextvars
from pathlib import Path
import numpy as np
from .common import identity, read_json, write_json

_SCOPE = contextvars.ContextVar('pyrua_program_call', default=None)


class TapeError(RuntimeError):
    pass


class ProgramTape:
    SCHEMA = 'pyrua-frozen-program-v1'

    def __init__(self, data=None):
        self.data = data or dict(schema=self.SCHEMA, commands=[])
        if self.data.get('schema') != self.SCHEMA:
            raise TapeError('UNSUPPORTED_PROGRAM_TAPE')
        self.next_id = len(self.data['commands']) + 1
        for row in self.data['commands']:
            if set(row) - {'id', 'name', 'kwargs', 'vla_chunks'}:
                raise TapeError('UNEXPECTED_TAPE_FIELDS')

    @classmethod
    def load(cls, path):
        return cls(read_json(path))

    def save(self, path):
        write_json(path, self.data, exclusive=True)

    @property
    def fingerprint(self):
        return identity(self.data)

    @contextmanager
    def recording(self, name, kwargs):
        row = dict(id=self.next_id, name=name, kwargs=kwargs, vla_chunks=[])
        self.next_id += 1
        self.data['commands'].append(row)
        token = _SCOPE.set(dict(row=row, replay=False, index=0))
        try:
            yield row
        finally:
            _SCOPE.reset(token)

    @contextmanager
    def replaying(self, row):
        scope = dict(row=row, replay=True, index=0)
        token = _SCOPE.set(scope)
        try:
            yield
        finally:
            _SCOPE.reset(token)

    @staticmethod
    @contextmanager
    def recovery():
        token = _SCOPE.set(None)
        try:
            yield
        finally:
            _SCOPE.reset(token)


class TapeModel:
    
    def __init__(self, native=None):
        self.native = native

    def predict_action_batch(self, obs, mode='eval'):
        scope = _SCOPE.get()
        if scope is not None and scope['replay']:
            chunks = scope['row']['vla_chunks']
            i = scope['index']
            if i >= len(chunks):
                raise TapeError('FROZEN_VLA_TAPE_EXHAUSTED')
            scope['index'] += 1
            actions = np.asarray(chunks[i], dtype=np.float32)
            self._validate(actions)
            return actions, {}
        if self.native is None:
            raise TapeError('LIVE_VLA_UNAVAILABLE')
        actions, info = self.native.predict_action_batch(obs, mode=mode)
        actions = np.asarray(actions)
        self._validate(actions)
        if scope is not None:
            scope['row']['vla_chunks'].append(actions.tolist())
        return actions, info

    @staticmethod
    def _validate(actions):
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
            raise TapeError('INVALID_VLA_ACTION_CHUNK')
