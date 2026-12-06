
import base64
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import numpy as np
from PIL import Image, ImageDraw
from .configuration import settings, request_timeout
from .model_roles import prepare_planning
from .http_requests import request_json
from .agent_contract import validate_reply, system_prompt, scene_text, parse_content


def annotate(frame, components):
    image=Image.fromarray(np.asarray(frame.rgb,np.uint8)).copy(); draw=ImageDraw.Draw(image)
    inv=np.linalg.inv(np.asarray(frame.t_base_cam,float)); k=np.asarray(frame.intrinsics,float)
    for c in components:
        p=inv@np.r_[c['center'][:2],c['top'],1.]
        if p[2]<=0:continue
        q=k@p[:3];u,v=q[:2]/q[2]
        if 0<=u<image.width and 0<=v<image.height:
            x,y=int(u),int(v);draw.rectangle((x-2,y-2,x+14,y+12),fill='yellow')
            draw.text((x,y),str(c['id']),fill='black')
    return image


def semantic_labels(semantic,camera,height):
    
    labels=[]
    for role in ('target','receiver'):
        for proposal in semantic.get(role,[]):
            if proposal.get('camera')!=camera or proposal.get('box') is None:continue
            x0,y0,x1,y1=proposal['box']
            y=max(0,y0-12) if role=='target' else min(height-12,y1+2)
            labels.append(dict(box=(x0,y0,x1,y1),position=(max(0,x0),y),
                               text=proposal['id'],color='cyan' if role=='target' else 'lime'))
    return labels


def image_crop(image,box):
    if box is None:return None
    x0,y0,x1,y1=box
    rect=(max(0,int(x0)-10),max(0,int(y0)-10),min(image.width,int(x1)+11),min(image.height,int(y1)+11))
    if rect[2]<=rect[0] or rect[3]<=rect[1]:return None
    crop=image.crop(rect)
    crop.thumbnail((320,320))
    if max(crop.size)<200:
        scale=200/max(crop.size);crop=crop.resize((max(1,int(crop.width*scale)),max(1,int(crop.height*scale))))
    return crop


def history_text(scene,feedback):
    evidence=scene.get('independent_evidence',{})
    return json.dumps(dict(native_step=scene.get('native_step'),eef=scene.get('eef'),
        gripper=scene.get('gripper'),remaining_steps=scene.get('remaining_physical_steps'),
        identity=evidence.get('identity'),holding=evidence.get('holding'),target=evidence.get('target'),
        progress=evidence.get('progress'),contradictions=evidence.get('contradictions'),
        previous_execution=feedback),allow_nan=False,separators=(',',':'))


def request_agent(robot,request,state,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    scene=request['scene'];feedback=request.get('feedback');start=time.monotonic();key=''
    result=dict(call_attempted=False,http_ok=False,json_ok=False,code_valid=False)
    try:
        base,key,model=settings()
        if 'system' not in state:
            state['system']=system_prompt(request['program_source']);state['history']=[]
            if request.get('reference_png_b64'):
                state['reference_image']=request['reference_png_b64']
                state['reference_components']=request.get('reference_components',[])
                state['reference_path']=str(folder/'pre_action_reference.png')
                Path(state['reference_path']).write_bytes(base64.b64decode(state['reference_image']))
                if request.get('reference_geometry_b64'):
                    (folder/'initial_geometry.npz').write_bytes(base64.b64decode(request['reference_geometry_b64']))
        content=[dict(type='text',text=scene_text(scene,feedback))];image_meta=[]
        if state.get('reference_image'):
            image_meta.append(dict(kind='historical_pre_action_reference',image=state['reference_path'],components=state['reference_components']))
            content.append(dict(type='text',text='HISTORICAL pre-action reference (not current). Use to disambiguate identical objects and original task relations. Its measured geometry:'+json.dumps(state['reference_components'])))
            content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+state['reference_image'])))
            binding=scene.get('independent_evidence',{}).get('reference_binding',{})
            proposals=(scene.get('initial_semantic_reference') or {}).get('target',[])
            selected=next((p for p in proposals if p['id']==binding.get('initial_id')),None)
            if selected is not None:
                original=Image.open(io.BytesIO(base64.b64decode(state['reference_image']))).convert('RGB')
                crop=image_crop(original,selected.get('box'))
                if crop is not None:
                    crop.save(folder/'initial_target_crop.png');buf=io.BytesIO();crop.save(buf,format='PNG')
                    content.append(dict(type='text',text='HISTORICAL INITIAL TARGET crop. Match this exact appearance to current observations; its old location is not a current target. '+selected['id']))
                    content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())))
                    image_meta.append(dict(kind='historical_initial_target_crop',image=str(folder/'initial_target_crop.png')))
        for cam in robot.cameras:
            f=robot.capture(cam)
            image=annotate(f,scene.get('components',[])) if cam=='cam_high' else Image.fromarray(f.rgb)
            if cam in robot.cameras:
                draw=ImageDraw.Draw(image)
                semantic=scene.get('semantic_instances',{})
                for label in semantic_labels(semantic,cam,image.height):
                    draw.rectangle(label['box'],outline=label['color'],width=2)
                    draw.text(label['position'],label['text'],fill='black',stroke_width=1,stroke_fill=label['color'])
            image.save(folder/(cam+'.png'))
            np.savez_compressed(folder/(cam+'_depth.npz'),depth=f.depth,intrinsics=f.intrinsics,t_base_cam=f.t_base_cam)
            buf=io.BytesIO();image.save(buf,format='JPEG',quality=85)
            content.append(dict(type='text',text='Current camera '+cam+', dimensions '+str(image.size)+'. Yellow numbers are geometric proposals. Cyan T IDs appear above boxes, green R IDs below. Source and receiver noun proposals can overlap or select distractors; compare with initial scene and numerical geometry.'))
            content.append(dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode())))
            image_meta.append(dict(camera=cam,image=str(folder/(cam+'.png')),shape=list(f.rgb.shape)))
            selected_id=scene.get('independent_evidence',{}).get('identity',{}).get('selected_id')
            candidate=next((m for m in scene.get('semantic_instances',{}).get('target',[])
                            if m.get('camera')==cam and m['id']==selected_id),None)
            if candidate is not None:
                crop=image_crop(Image.fromarray(f.rgb),candidate.get('box'))
                if crop is not None:
                    path=folder/(cam+'_candidate_crop.png');crop.save(path);buf=io.BytesIO();crop.save(buf,format='PNG')
                    content.append(dict(type='text',text='CURRENT candidate crop '+selected_id+' at step '+str(scene['native_step'])+'. Identity is a hypothesis: compare with historical target crop.'))
                    content.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode())))
                    image_meta.append(dict(kind='current_candidate_crop',image=str(path),instance_id=selected_id))
        history=state['history'][-8:]
        messages=[dict(role='system',content=state['system'])]+history+[dict(role='user',content=content)]
        body=dict(model=model,messages=messages,max_tokens=5000,temperature=0,response_format=dict(type='json_object'))
        (folder/'scene.json').write_text(json.dumps(scene,indent=2,allow_nan=False))
        (folder/'request.json').write_text(json.dumps(dict(model=model,system=state['system'],history=history,history_total_messages=len(state['history']),
                current_text=scene_text(scene,feedback),images=image_meta,max_tokens=5000,temperature=0),indent=2))
        body,vision_report=prepare_planning(body,folder)
        if vision_report is not None:
            result['vision']=vision_report
            (folder/'planning_messages.json').write_text(json.dumps(body,indent=2))
        req=urllib.request.Request(base+'/chat/completions',data=json.dumps(body).encode(),
                headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        result.update(call_attempted=True,requested_model=model)
        raw=request_json(req,role='main',log_path=folder/'http_transport.jsonl')
        result['http_ok']=True;(folder/'response.json').write_text(json.dumps(raw,indent=2))
        message=raw['choices'][0]['message']['content']
        parsed=parse_content(message)
        result.update(json_ok=True,response_model=raw.get('model'),usage=raw.get('usage'))
        admitted=validate_reply(parsed);result.update(code_valid=True,**admitted)
        state['history'].extend([dict(role='user',content=history_text(scene,feedback)),
                                dict(role='assistant',content=json.dumps(admitted))])
    except Exception as exc:
        detail=str(exc)
        if isinstance(exc,urllib.error.HTTPError):
            detail+=': '+exc.read(1600).decode(errors='replace');result['http_status']=exc.code
        if key:detail=detail.replace(key,'[REDACTED]')
        metadata=getattr(exc,'response_metadata',None)
        if metadata is not None:
            result['response_metadata']=metadata
            if metadata.get('usage') is not None:result['usage']=metadata['usage']
        if getattr(exc,'transport_retries_exhausted',False):result['transport_retries_exhausted']=True
        result.update(error_type=type(exc).__name__,error=detail[:2400])
    result['latency_s']=round(time.monotonic()-start,3)
    (folder/'result.json').write_text(json.dumps(result,indent=2));return result
