
from functools import wraps
import json,time


def install():
    from collision_guardian import deepseek_transport
    original=deepseek_transport.post_json
    if getattr(original,'_benchmark_usage',False):return
    @wraps(original)
    def post(request,*args,**kwargs):
        begin=time.monotonic();result=None;error=None
        try:
            result=original(request,*args,**kwargs);return result
        except BaseException as exc:
            error=type(exc).__name__;raise
        finally:
            out=kwargs.get('out')
            if out is not None:
                from pathlib import Path
                row=dict(duration_s=round(time.monotonic()-begin,3),error_type=error,
                    usage=result.get('usage') if result else None,response_model=result.get('model') if result else None)
                try:
                    with (Path(out).parent/'collision_model_calls.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                except Exception:
                    if error is None:raise
    post._benchmark_usage=True;deepseek_transport.post_json=post
