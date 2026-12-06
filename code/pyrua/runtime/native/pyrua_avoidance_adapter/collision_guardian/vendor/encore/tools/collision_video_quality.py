




from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

QUALITY_SCHEMA = 'encore-dual-video-quality-v2'
MIN_PSNR_DB = 30.



MAX_REPEAT_CHANNEL_DIFFERENCE = 2
MAX_REPEAT_MEAN_DIFFERENCE = 1e-4


class VideoContentError(RuntimeError):
    pass


def enable_render_context_guard():
    
    from robosuite.utils.binding_utils import MjSim, MjRenderContext
    original = MjSim.render
    if not getattr(original, '_encore_context_guarded', False):
        def render(sim, *args, **kwargs):
            context = getattr(sim, '_render_context_offscreen', None)
            if context is not None:
                context.gl_ctx.make_current()
            return original(sim, *args, **kwargs)
        render._encore_context_guarded = True
        render._encore_original = original
        MjSim.render = render
    release = MjRenderContext.__del__
    if not getattr(release, '_encore_context_guarded', False):
        def destroy(context):
            gl = getattr(context, 'gl_ctx', None)
            if gl is not None:
                gl.make_current()
            if hasattr(context, 'con'):
                release(context)
            elif gl is not None:
                gl.free()
        destroy._encore_context_guarded = True
        destroy._encore_original = release
        MjRenderContext.__del__ = destroy


def _thumbnail(image):
    return np.asarray(Image.fromarray(image).resize((64, 64), Image.Resampling.BOX))


def capture_pair(robot):
    
    sim = robot.env.env.sim
    stamp = float(sim.data.time)
    height,width=np.asarray(robot.obs['agentview_image']).shape[:2]
    names=('agentview','guardian_topview')
    failures=[]
    for attempt in range(3):
        images=[np.asarray(sim.render(width=width,height=height,camera_name=name),np.uint8)[::-1].copy()
                for name in names]
        repeated=[np.asarray(sim.render(width=width,height=height,camera_name=name),np.uint8)[::-1].copy()
                  for name in names]
        if float(sim.data.time)!=stamp:raise VideoContentError('RENDER_ADVANCED_PHYSICS')
        errors=[];repeat_metrics=[]
        for name,image,again in zip(names,images,repeated):
            if image.shape!=(height,width,3) or again.shape!=image.shape:
                errors.append(dict(reason='INVALID_CAMERA_SHAPE',camera=name))
                continue
            difference=np.abs(image.astype(np.int16)-again.astype(np.int16))
            metric=dict(camera=name,mean_absolute_difference=float(difference.mean()),
                maximum_difference=int(difference.max()),changed_channels=int(np.count_nonzero(difference)))
            repeat_metrics.append(metric)
            if (metric['maximum_difference']>MAX_REPEAT_CHANNEL_DIFFERENCE or
                    metric['mean_absolute_difference']>MAX_REPEAT_MEAN_DIFFERENCE):
                errors.append(dict(reason='NONREPEATABLE_CAMERA_BUFFER',**metric))
            if float(image.std())<2.:errors.append(dict(reason='BLANK_CAMERA_BUFFER',camera=name))
        if np.array_equal(images[0],images[1]):errors.append(dict(reason='DUPLICATED_CAMERA_VIEWS'))
        if not errors:
            metadata=dict(schema=QUALITY_SCHEMA,source_sim_time_s=stamp,camera_names=list(names),
                repeated_render_equal=all(m['maximum_difference']==0 for m in repeat_metrics),
                repeated_render_within_tolerance=True,repeat_metrics=repeat_metrics,
                repeat_tolerance=dict(max_channel_difference=MAX_REPEAT_CHANNEL_DIFFERENCE,
                    max_mean_channel_difference=MAX_REPEAT_MEAN_DIFFERENCE),
                distinct_camera_views=True,render_attempts=attempt+1,
                rejected_render_attempts=failures,
                source_sha256=[hashlib.sha256(image.tobytes()).hexdigest() for image in images])
            return np.concatenate(images,axis=1),np.concatenate([_thumbnail(image) for image in images],axis=1),metadata
        failures.append(dict(attempt=attempt+1,errors=errors))
        
        
        context=getattr(sim,'_render_context_offscreen',None)
        if context is not None and attempt<2:
            context.gl_ctx.make_current()
            context.con.free()
            context._set_mujoco_context_and_buffers()
    raise VideoContentError('CAMERA_CONTENT_CHECK_FAILED:'+json.dumps(failures))



def validate_frame_timing(previous,row,content,fps):
    
    step=int(row['sim_steps']);stamp=float(row['sim_time_s'])
    if not np.isclose(stamp,content['source_sim_time_s'],atol=1e-8,rtol=0.):
        raise VideoContentError('FRAME_SOURCE_TIME_MISMATCH')
    if previous is not None:
        if step!=previous[0]+1:
            raise VideoContentError('CONTROL_FRAME_GAP_OR_DUPLICATE')
        if not np.isclose(stamp-previous[1],1./fps,atol=1e-7,rtol=0.):
            raise VideoContentError('CONTROL_FRAME_TIME_DISCONTINUITY')
    return step,stamp


def verify_encoded_content(path, thumbnails, *, header_height=0):
    filters = []
    if header_height:
        filters.append(f'crop=iw:ih-{header_height}:0:{header_height}')
    filters.append('scale=128:64:flags=area')
    result = subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(path),
        '-vf',','.join(filters),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],
        capture_output=True,check=True,timeout=180)
    expected = np.asarray(thumbnails,np.uint8)
    decoded = np.frombuffer(result.stdout,np.uint8)
    if decoded.size != expected.size:
        raise VideoContentError('DECODED_CONTENT_FRAME_COUNT_MISMATCH')
    decoded = decoded.reshape(expected.shape)
    mse = np.square(decoded.astype(float)-expected.astype(float)).mean(axis=(1,2,3))
    scores = np.full(len(mse),np.inf)
    mask = mse>0
    scores[mask] = 10*np.log10(255.**2/mse[mask])
    failed = np.flatnonzero(scores<MIN_PSNR_DB)
    return dict(schema=QUALITY_SCHEMA, frames=len(expected),
        status='PASS' if not len(failed) else 'FAIL',
        min_psnr_db=float(scores.min()) if np.isfinite(scores.min()) else None,
        min_required_psnr_db=MIN_PSNR_DB, failed_frames=failed.tolist())


def validate_quality_manifest(folder):
    try:
        record=json.loads((Path(folder)/'video_validation.json').read_text())
        quality=record['content_validation']
        return bool(record.get('status')=='PASS' and quality.get('schema')==QUALITY_SCHEMA and
            quality.get('source_frames_checked',0)>0 and
            quality.get('repeatability_passed') is True and quality.get('distinct_views_passed') is True and
            all(item.get('status')=='PASS' for item in quality.get('encoded_videos',[])) and
            len(quality.get('encoded_videos',[]))==len(record.get('videos',[])))
    except (OSError,ValueError,KeyError,TypeError):
        return False
