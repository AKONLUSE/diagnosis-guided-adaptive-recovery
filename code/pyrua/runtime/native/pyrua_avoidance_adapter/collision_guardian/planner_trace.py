
from __future__ import annotations

import dataclasses
from datetime import datetime
import hashlib
from pathlib import Path
import time

from .common import write_json


def safe(value):
    if isinstance(value, bytes):
        return dict(binary_sha256=hashlib.sha256(value).hexdigest(), bytes=len(value))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if dataclasses.is_dataclass(value):
        return {f.name: safe(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    return dict(type=type(value).__name__)


def install(out, events, snapshot):
    from pydantic_ai.models.openai import OpenAIChatModel
    original = OpenAIChatModel.request
    if getattr(original, '_handoff_trace', False):
        raise RuntimeError('PLANNER_TRACE_ALREADY_INSTALLED')
    out = Path(out)
    sequence = 0

    async def request(self, messages, model_settings, model_request_parameters):
        nonlocal sequence
        sequence += 1
        index = sequence
        path = out / f'request_{index:04d}.json'
        
        settings = {k: safe(v) for k, v in (model_settings or {}).items()
                    if k in ('max_tokens', 'openai_reasoning_effort', 'thinking', 'temperature')}
        try:
            state = safe(snapshot())
        except Exception as exc:
            state = dict(observation_error=type(exc).__name__)
        write_json(path, dict(index=index, monotonic_s=time.monotonic(),
                             wall_time_s=time.time(), model=self.model_name,
                             settings=settings, messages=safe(messages), state=state))
        events.write('MAIN_MODEL_REQUEST', index=index, path=str(path),
                     native_step=state.get('native_step'), settings=settings,
                     wall_time_s=time.time())
        try:
            result = await original(self, messages, model_settings, model_request_parameters)
        except BaseException as exc:
            events.write('MAIN_MODEL_ERROR', index=index,
                         error_type=type(exc).__name__,
                         status_code=getattr(exc, 'status_code', None), wall_time_s=time.time())
            raise
        response = out / f'response_{index:04d}.json'
        write_json(response, safe(result))
        events.write('MAIN_MODEL_RESPONSE', index=index, path=str(response), wall_time_s=time.time())
        return result

    request._handoff_trace = True
    OpenAIChatModel.request = request
    return original
