
from __future__ import annotations
from pathlib import Path
from collections import Counter
from itertools import chain
import numpy as np
from scipy.spatial.transform import Rotation
from .common import read_json,write_json,digest
from .object_trajectory import seal
from .board_state_trigger import policy_for

SCHEMA='pyrua-transport-board-v3'
SIZES=([.20,.012,.16],[.12,.012,.10],[.08,.012,.08])
FRACTIONS=(.5,.45,.55,.4,.6,.35,.65)


def proposal_stream(ref,lateral_fraction=0.):
    if not np.isfinite(lateral_fraction) or abs(lateral_fraction)>.5:
        raise ValueError('LATERAL_FRACTION_OUT_OF_BOUNDS')
    rows=ref['W'];payload=ref['A']['body'];start,end=(ref['transport'][k] for k in ('start','end'))
    points=np.asarray([np.asarray(r['object_poses'][payload])[:3,3] for r in rows])
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points[start:end+1,:2],axis=0),axis=1))]
    if arc[-1]<.04:return
    for size in SIZES:
        seen=set()
        for fraction in FRACTIONS:
            local=int(np.argmin(abs(arc-fraction*arc[-1])));index=start+local
            if index in seen:continue
            seen.add(index)
            left=max(0,int(np.searchsorted(arc,arc[local]-.02,side='right'))-1)
            right=min(len(arc)-1,int(np.searchsorted(arc,arc[local]+.02)))
            delta=points[start+right]-points[start+left];length=np.linalg.norm(delta[:2])
            if length<.015 or abs(delta[2])>1.5*length:continue
            base=np.r_[delta[:2]/length,0.]
            for z_offset in (0.,.04,.08,.12,.16,.20,.24,-.02):
                for yaw in (0.,20.,-20.):
                    normal=Rotation.from_euler('z',yaw,degrees=True).apply(base)
                    rotation=np.column_stack(([normal[1],-normal[0],0.],normal,[0.,0.,1.]))
                    center=points[index].copy();center[2]=max(center[2]+z_offset,rows[index]['table_z_m']+.015+size[2]/2)
                    if lateral_fraction:center+=float(lateral_fraction)*size[0]*rotation[:,0]
                    signed=(points[start:end+1]-center)@normal
                    if not (np.any(signed[:local]<-size[1]/2) and np.any(signed[local+1:]>size[1]/2)):continue
                    
                    
                    activation=list(range(start,max(start,index-1),2))
                    if not activation:continue
                    quat=Rotation.from_matrix(rotation).as_quat()
                    proposal=dict(fraction=fraction,intercept_index=index,activation_indices=activation,
                               center=center.tolist(),normal=normal.tolist(),rotation=rotation.tolist(),
                               quat_wxyz=[float(quat[3]),*map(float,quat[:3])],board_size_m=list(size),
                               height_offset_m=z_offset,yaw_offset_deg=yaw)
                    if lateral_fraction:
                        proposal.update(lateral_fraction=float(lateral_fraction),lateral_offset_m=float(lateral_fraction)*size[0])
                    yield proposal


def build(reference_path,out):
    from .native import NativeConfig,NativeRobot
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .vendor.encore.tools.floating_board_scenarios import GeometryValidator,PARK
    from .vendor.encore.tools.task_preserving_injection import physical_model_signature
    reference_path,out=Path(reference_path),Path(out);ref=read_json(reference_path)
    rows=ref['W'];meta=ref['source'];payload=ref['A']['body'];end=ref['transport']['end']
    robot=NativeRobot(NativeConfig.load(meta['config']));accepted=[];rejected=Counter();per_size=Counter();accepted_shapes=set()
    try:
        restore_snapshot(robot,meta['snapshot']);v=GeometryValidator(robot)
        with np.load(Path(meta['reference'])/'private_reference_states.npz',allow_pickle=False) as arrays:
            def restore(i,proposal):
                v.pin(PARK,[1.,0.,0.,0.]);v.restore_step(arrays,i);v.resize(proposal['board_size_m'])
                v.pin(proposal['center'],proposal['quat_wxyz'])
            def tool_hits():
                return [h for h in v.overlaps(clearance=.005) if h['body'].startswith('gripper0') or h['body']==payload]
            streams=(proposal_stream(ref,fraction) for fraction in (0.,.25,-.25,.5,-.5))
            for proposal in chain.from_iterable(streams):
                size=tuple(proposal['board_size_m'])
                if per_size[size]>=2:continue
                shape=(size,proposal['intercept_index'],proposal['height_offset_m'],proposal.get('lateral_fraction',0.))
                if shape in accepted_shapes:continue
                i=proposal['intercept_index'];restore(i,proposal)
                if not tool_hits():rejected['FINITE_BOARD_MISSES_TOOL_PAYLOAD']+=1;continue
                
                restore(len(rows)-1,proposal)
                if tool_hits():rejected['ACTUAL_PLACEMENT_BLOCKED']+=1;continue
                found=None
                for a in proposal['activation_indices']:
                    restore(a,proposal)
                    hits=v.overlaps(clearance=.01)
                    if hits:
                        rejected['ACTIVATION_OVERLAP:'+hits[0]['body']]+=1;continue
                    bounds=np.asarray(rows[a]['workspace']);half=np.asarray(size)/2
                    corners=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
                    corners=corners@np.asarray(proposal['rotation']).T+proposal['center']
                    if np.any(corners<bounds[0]) or np.any(corners>bounds[1]):
                        rejected['BOARD_OUTSIDE_WORKSPACE']+=1;continue
                    found=a;break
                if found is None:continue
                
                
                rejoin=None
                for b in range(i+2,end+1):
                    p=np.asarray(rows[b]['object_poses'][payload])[:3,3]
                    if float((p-np.asarray(proposal['center']))@np.asarray(proposal['normal']))<.015:continue
                    restore(b,proposal)
                    if not tool_hits():rejoin=b;break
                if rejoin is None:rejected['NO_CLEAR_REFERENCE_REJOIN']+=1;continue
                v.resize(size);signature=physical_model_signature(robot.env.env.sim.model)
                scene=dict(schema=SCHEMA,status='EXPLORATORY_READY',profile_status='UNCERTIFIED',
                           **proposal,candidate_index=len(accepted),activation_index=found,
                           activation_step=rows[found]['step'],activation_state=rows[found],payload=payload,
                           receiver=ref['B']['body'],physical_model_sha256=signature,source=meta,rejoin_index=rejoin,
                           derived_reference=str(reference_path.resolve()),derived_reference_sha256=digest(reference_path),
                           activation_policy=policy_for(ref),
                           search_policy='bounded-transport-middle-v3')
                scene.pop('activation_indices');scene['sha256']=seal(scene)
                path=out/f'candidate_{len(accepted):02d}.json';write_json(path,scene,exclusive=True)
                accepted.append(str(path.resolve()));per_size[size]+=1;accepted_shapes.add(shape)
                if len(accepted)>=6:break
    finally:robot.shutdown()
    write_json(out/'generation.json',dict(policy='transport-v3',candidates=accepted,
               rejections=[dict(reason=k,count=v)for k,v in rejected.items()],size_tiers=[list(s)for s in per_size],
               lateral_fractions=[0.,.25,-.25,.5,-.5]))
    return accepted
