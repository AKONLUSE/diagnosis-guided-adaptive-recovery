
from dataclasses import replace
import json
import numpy as np


class SupportFramePrimitives:
    def __init__(self,native,offset):
        self.native,self.offset=native,float(offset)

    def __getattr__(self,name):
        return getattr(self.native,name)

    @property
    def _last_obs_eef_pos(self):
        value=np.asarray(self.native._last_obs_eef_pos,float).copy()
        value[2]+=self.offset
        return value

    @property
    def _last_obs_eef_z(self):
        return float(self.native._last_obs_eef_z)+self.offset

    def segment(self,*args,**kwargs):
        result=self.native.segment(*args,**kwargs)
        if not isinstance(result,dict):return result
        result=dict(result)
        for key in ('world_xyz','center_xyz','world_center','center'):
            if result.get(key) is not None and len(result[key])>=3:
                value=list(result[key]);value[2]=float(value[2])+self.offset
                result[key]=value
        return result

    def _move(self,name,xyz,kwargs):
        value=json.loads(xyz) if isinstance(xyz,str) else list(xyz)
        value[2]=float(value[2])-self.offset
        return getattr(self.native,name)(value,**kwargs)

    def move_to(self,xyz,**kwargs):
        return self._move('move_to',xyz,kwargs)

    def move_pose(self,xyz,**kwargs):
        return self._move('move_pose',xyz,kwargs)


def install(legacy,table_z):
    
    offset=.9-float(table_z)
    if abs(offset)<1e-6:return legacy
    original_segment=legacy._seg_target
    original_geometry=legacy._geometry_grasp
    legacy._support_frame_active=False

    def segment():
        evidence=original_segment()
        if evidence is None:return None
        support=.9 if legacy._support_frame_active else float(table_z)
        return replace(evidence,supported=bool(float(evidence.center[2])<=support+.01))

    def geometry():
        primitive,log=legacy.prim,legacy._log
        legacy.prim=SupportFramePrimitives(primitive,offset)
        legacy._support_frame_active=True
        def framed_log(code,**fields):
            log(code,coordinate_frame='legacy-support',support_z_offset_m=offset,**fields)
        legacy._log=framed_log
        try:
            return original_geometry()
        finally:
            legacy.prim=primitive
            legacy._log=log
            legacy._support_frame_active=False
    legacy._seg_target=segment
    legacy._geometry_grasp=geometry
    legacy._log('SUPPORT_FRAME_ADAPTER',world_table_z=float(table_z),legacy_table_z=.9,z_offset_m=offset)
    return legacy
