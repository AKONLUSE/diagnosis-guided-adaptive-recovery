
import asyncio
from functools import wraps


INVALID_JSON = 'Invalid response from openai chat completions endpoint, expected JSON data'


def with_decode_retry(request, error_class, log, wall_seconds=180):
    @wraps(request)
    async def invoke(model, *args, **kwargs):
        if not model.model_name.startswith('deepseek'):
            return await request(model, *args, **kwargs)
        for attempt in (1, 2):
            try:
                return await asyncio.wait_for(request(model, *args, **kwargs), timeout=wall_seconds)
            except asyncio.TimeoutError:
                if attempt == 2:
                    log('DEEPSEEK_MAIN_WALL_EXHAUSTED', attempt=attempt, timeout_s=wall_seconds)
                    raise
                log('DEEPSEEK_MAIN_WALL_RETRY', attempt=2, timeout_s=wall_seconds)
            except error_class as error:
                if not str(error).startswith(INVALID_JSON) or attempt == 2:
                    raise
                
                log('DEEPSEEK_MAIN_JSON_RETRY', reason='invalid_success_response_body', attempt=2)

    invoke._pyrua_main_decode_retry = True
    return invoke


def install():
    from collision_guardian.deepseek_transport import _log, install_main_transport
    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from pydantic_ai.models.openai import OpenAIChatModel

    install_main_transport()
    request = OpenAIChatModel.request
    if not getattr(request, '_pyrua_main_decode_retry', False):
        OpenAIChatModel.request = with_decode_retry(request, UnexpectedModelBehavior, _log)
