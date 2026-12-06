
import base64
import io
import json
import os
import socket
import urllib.request
from .configuration import settings
from .model_roles import prepare_planning
from pathlib import Path
import tempfile
import time
import random
from .configuration import deadline_scope, request_timeout
from .http_requests import request_json,transport_metadata


def probe():
    from PIL import Image
    import numpy as np
    import scipy.spatial
    color=random.SystemRandom().choice(['red','green','blue'])
    image = Image.new('RGB',(64,64),dict(red=(220,30,30),green=(30,220,30),blue=(30,30,220))[color])
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    encoded = base64.b64encode(buf.getvalue()).decode()
    base, key, model = settings()
    content = [dict(type='text',text='Inspect the image and return JSON {"color":"COLOR"}. Replace COLOR with the actual dominant primary color: red, green, or blue.'),
               dict(type='image_url',image_url=dict(url='data:image/png;base64,'+encoded))]
    body = dict(model=model,messages=[dict(role='user',content=content)],max_tokens=128,
                temperature=0,response_format=dict(type='json_object'))
    with tempfile.TemporaryDirectory(prefix='bridge_agent_preflight_') as folder:
        body,vision=prepare_planning(body,Path(folder))
        req = urllib.request.Request(base+'/chat/completions',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        result = request_json(req,role='preflight-main')
    parsed = json.loads(result['choices'][0]['message']['content'])
    if parsed.get('color','').lower()!=color:
        raise ValueError('model vision/JSON probe did not match supplied image')
    url = os.environ['AGENT_SAM3_URL'].rstrip('/')
    payload = dict(method='segment',args=[],kwargs=dict(image_base64=encoded,text_prompt='square',min_score=.2,return_all=True))
    req = urllib.request.Request(url+'/call',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=request_timeout(35)) as response:
        segment = json.load(response)
    if not segment.get('ok') or not isinstance(segment.get('result'),dict):
        raise ValueError('SAM3 segment protocol probe failed')
    with socket.create_connection(('127.0.0.1',6666),timeout=2):
        pass
    profile=transport_metadata(base)
    return dict(ok=True,model=model,vision_json=True,sam3=True,graspvla=True,
                vision=vision,direct_vision=vision is None,image_input_verified=True,
                response_model=result.get('model'),planning_usage=result.get('usage'),transport=profile)


def main():
    try:
        with deadline_scope(time.time()+150):
            result = probe()
    except Exception as exc:
        
        result = dict(ok=False,error_type=type(exc).__name__,error='Agent service/dependency preflight failed')
    print(json.dumps(result))
    return 0 if result['ok'] else 2


if __name__=='__main__':
    raise SystemExit(main())
