
from pathlib import Path
import numpy as np
from .common import write_json


def mask_points(frame, mask):
    mask=np.asarray(mask,bool)
    if mask.shape!=frame.depth.shape:
        raise ValueError('PAYLOAD_MASK_DEPTH_SHAPE_MISMATCH')
    valid=mask & np.isfinite(frame.depth) & (frame.depth>.01)
    if frame.robot_self_mask is not None:valid &= ~np.asarray(frame.robot_self_mask,bool)
    rows,cols=np.where(valid)
    if not len(rows):return np.empty((0,3))
    pixels=np.stack((cols,rows,np.ones(len(rows))),axis=0)
    local=(np.linalg.solve(frame.intrinsics,pixels)*frame.depth[rows,cols]).T
    return local@frame.t_base_cam[:3,:3].T+frame.t_base_cam[:3,3]


def observe(robot, legacy, out):
    from PIL import Image
    prompt=legacy._seg_prompt()
    if not prompt or robot.prim._sam3_client is None:return None
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    points=[];views=[]
    for i,frame in enumerate(robot._collision_sensor_rig.capture()):
        image=out/f'{i}_{frame.camera}.png'
        Image.fromarray(frame.rgb).save(image)
        result=robot.prim._sam3_client.segment(image,text_prompt=prompt)
        record=dict(camera=frame.camera,found=result.found,score=result.score)
        if result.found and result.mask is not None:
            cloud=mask_points(frame,result.mask)
            
            
            cloud=cloud[np.linalg.norm(cloud-robot.get_cartesian(),axis=1)<=.5]
            if len(cloud):points.append(cloud)
            record['points']=len(cloud)
            np.save(out/f'{i}_mask.npy',result.mask)
        views.append(record)
    write_json(out/'observations.json',dict(prompt=prompt,native_step=robot.sim_steps,views=views,
        provenance='current SAM3 masks, RGB-D calibration, robot-only self mask'))
    if not points:return None
    points=np.concatenate(points)
    if len(points)<15:return None
    extent=points.max(0)-points.min(0)
    foot=float(max(extent[:2]));height=float(extent[2])
    if not (.005<=foot<=.5 and .005<=height<=.5):return None
    
    
    stride=max(1,len(points)//1000)
    extrema=np.r_[np.argmin(points,axis=0),np.argmax(points,axis=0)]
    sample=np.concatenate((points[::stride],points[extrema]))
    local=(sample-robot.get_cartesian())@robot.get_tool_rotation()
    np.save(out/'observed_payload_world.npy',points)
    return dict(holding=True,foot=foot,h=height,payload_local_points=local.tolist(),
        envelope=dict(radius=foot/2,xy_padding=foot/2+.032,down=height+.02,up=.07),
        source='measured current multi-view SAM3 RGB-D points; visible surfaces only')
