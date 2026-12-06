




from __future__ import annotations
import os
from pathlib import Path
from types import SimpleNamespace
from .common import read_json,write_json


class CoordinatorClient:
    def __init__(self,target,call):
        object.__setattr__(self,'_target',target)
        object.__setattr__(self,'_client',SimpleNamespace(call=call))
    def __getattr__(self,name):return getattr(self._target,name)
    def __setattr__(self,name,value):
        if name in ('_target','_client','elapsed_steps'):object.__setattr__(self,name,value)
        else:setattr(self._target,name,value)
    def __delattr__(self,name):
        if name in ('_target','_client','elapsed_steps'):object.__delattr__(self,name)
        else:delattr(self._target,name)


def local_call(robot, previous, method, kwargs=None, **unused):
    kwargs=kwargs or {}
    active=robot._avoidance_monitor
    if method=='env.avoidance_state':
        from .rgbd_payload import sensor_hold
        packet=active.packet()
        packet.update(native_step=int(robot.sim_steps),horizon=int(robot.cfg.libero.horizon),hold=sensor_hold(robot))
        from .bridge_motion import profile
        packet['motion_api']=profile(robot)
        return packet
    if method=='env.avoidance_capture':return robot.sensor_capture()
    if method=='env.avoidance_phase':return active.set_phase(kwargs['phase'])
    if method=='env.avoidance_ack':return robot.client.acknowledge_gmo_event(kwargs['event_id'])
    if method=='env.avoidance_geometry':
        raise RuntimeError('GT_IS_PRIVATE_TO_INJECTION_AND_EVALUATION')
    if method=='env.avoidance_gt_targets':
        raise RuntimeError('GT_IS_PRIVATE_TO_INJECTION_AND_EVALUATION')
    return previous(method,kwargs=kwargs,**unused)


class Runtime:
    def __init__(self,robot,out,calibration):
        from .live_runner import live_child_environment
        from .env_server import install_avoidance_worker
        from .grasp_recovery import install as install_endpoint_recovery
        from guardian_avoidance_rpent import install,manager_for
        self.robot,self.out=robot,Path(out);self.out.mkdir(parents=True,exist_ok=True)
        cfg=read_json(robot.cfg._source);cfg['_avoidance_calibration']=str(Path(calibration).resolve())
        os.environ.update(live_child_environment(dict(os.environ),cfg,guardian_recovery=False,collision_recovery=True))
        os.environ['AVOIDANCE_OUT']=str(self.out)
        self.monitor,self.provenance=install_avoidance_worker(robot,self.out)
        self.original_env=robot.prim.env
        previous=self.original_env._client.call
        robot.prim.env=CoordinatorClient(self.original_env,
            lambda method,kwargs=None,**kw:local_call(robot,previous,method,kwargs,**kw))
        install()
        
        
        install_endpoint_recovery()
        self.manager=manager_for(robot.prim)
        write_json(self.out/'native_guardian_binding.json',dict(
            implementation='existing-live-pyrua-adapter',calibration=self.provenance,
            gmo_threshold=self.monitor.alarm.threshold,geometry_source=os.environ['AVOIDANCE_GEOMETRY_SOURCE'],
            endpoint_target_source=os.environ['AVOIDANCE_ENDPOINT_TARGET_SOURCE'],
            vla_chunk_recovery_enabled=os.environ.get('AVOIDANCE_TASK_ENDPOINT','1')=='1'))
    def summary(self):
        return dict(collision_transactions=self.manager.transactions,
                    calibration=self.provenance,implementation='existing-live-pyrua-adapter')
    def close(self):
        from .env_server import close_avoidance_worker
        write_json(self.out/'native_guardian_summary.json',self.summary())
        close_avoidance_worker(self.robot)
