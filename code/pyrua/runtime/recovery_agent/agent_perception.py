
import base64
import io
import json
import os
from pathlib import Path
import urllib.request
from .configuration import request_timeout
import numpy as np
from PIL import Image


def segment(robot,query,camera,evidence,point_uv=None):
    if camera not in robot.cameras:raise ValueError('unknown camera')
    return segment_frame(robot.capture(camera),query,camera,int(robot.sim_steps),evidence,point_uv=point_uv)


def segment_frame(frame,query,camera,native_step,evidence,point_uv=None):
    url=os.environ.get('AGENT_SAM3_URL','')
    if not url:raise RuntimeError('isolated SAM3 service unavailable')
    if point_uv is None and (not isinstance(query,str) or not 0<len(query.strip())<=160):raise ValueError('query length')
    folder=Path(evidence);folder.mkdir(parents=True,exist_ok=False)
    image=Image.fromarray(frame.rgb)
    image.save(folder/'image.png');buf=io.BytesIO();image.save(buf,format='JPEG',quality=95)
    options=dict(image_base64=base64.b64encode(buf.getvalue()).decode(),min_score=.2,return_all=point_uv is None)
    if point_uv is None:options['text_prompt']=query
    else:
        if len(point_uv)!=2:raise ValueError('point_uv=[u,v] required')
        options['point']=[int(point_uv[1]),int(point_uv[0])]
    payload=dict(method='segment',args=[],kwargs=options)
    req=urllib.request.Request(url+'/call',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=request_timeout(35)) as r:reply=json.load(r)
    if not reply.get('ok'):raise RuntimeError('SAM3 inference failed: '+str(reply.get('error'))[:1000])
    result=reply['result'];instances=result.get('instances') or ([result] if result.get('found') else [])
    info=dict(query=query,camera=camera,native_step=int(native_step),found=bool(result.get('found')),
              reason=result.get('reason'),point_uv=point_uv,instances=[])
    for i,m in enumerate(instances):
        mask=np.asarray(Image.open(io.BytesIO(base64.b64decode(m['mask_png_base64']))))>0
        Image.fromarray(mask.astype(np.uint8)*255).save(folder/('mask_%02d.png'%i))
        info['instances'].append(dict(index=i,score=m.get('score'),box=m.get('box'),pixels=int(mask.sum())))
    np.savez_compressed(folder/'depth.npz',depth=frame.depth,intrinsics=frame.intrinsics,t_base_cam=frame.t_base_cam)
    (folder/'record.json').write_text(json.dumps(info,indent=2))
    return dict(found=info['found'],reason=info['reason'],instances=instances),[
        np.asarray(frame.rgb),np.asarray(frame.depth),np.asarray(frame.intrinsics),np.asarray(frame.t_base_cam)]
