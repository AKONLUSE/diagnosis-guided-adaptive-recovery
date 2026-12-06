import numpy as np


class NativeStepLimit(Exception):
    pass


def bounded_grasp(robot,request,grasper_class):
    limit=request.get('max_native_steps')
    if limit is not None and (isinstance(limit,bool) or not isinstance(limit,int) or not 1<=limit<=600):
        raise ValueError('max_native_steps must be an integer in [1,600]')
    start=int(robot.sim_steps);native_step=robot._step_env
    def step(*args,**kwargs):
        if limit is not None and int(robot.sim_steps)-start>=limit:raise NativeStepLimit()
        return native_step(*args,**kwargs)
    cameras=[]
    try:
        sim=robot.env.env.sim
        for name in ['frontview','sideview']:
            index=sim.model.camera_name2id(name)
            cameras.append((index,sim.model.cam_pos[index].copy(),sim.model.cam_quat[index].copy(),
                            float(sim.model.cam_fovy[index])))
    except (AttributeError,KeyError,ValueError):sim=None
    from pathlib import Path
    bddl=Path(str(getattr(robot,'_gvla_bddl',''))).name
    gr=grasper_class(robot,str(request.get('text','')),bddl_name=bddl,
                     gap_ok=request.get('gap_ok'),hint_xyz=request.get('hint_xyz'))
    if limit is not None:gr._preclose_bowl_xy=lambda xy:None
    robot._step_env=step
    result=dict(held=False,budget_exhausted=False)
    try:
        result['held']=bool(gr.run_grasp())
    except NativeStepLimit:
        result['budget_exhausted']=True
    finally:
        robot._step_env=native_step
        if sim is not None:
            for index,pos,quat,fovy in cameras:
                sim.model.cam_pos[index]=pos;sim.model.cam_quat[index]=quat;sim.model.cam_fovy[index]=fovy
            sim.forward()
    result.update(consumed_native_steps=int(robot.sim_steps)-start,
                  gripper_command_closed=bool(getattr(robot,'_grip_cmd',-1)>0))
    if getattr(gr,'last_close_xy',None) is not None:result['grasp_xy']=gr.last_close_xy
    return result
