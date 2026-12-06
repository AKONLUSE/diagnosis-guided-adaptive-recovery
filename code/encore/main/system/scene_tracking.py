import numpy as np
from diagnostic_core import Region
from target_matching import bind_anchor,compatible,distance,locate_translation,MotionVerdict
from generic_release import observed_region


def summary(c):
    return {k:float(c[k]) for k in ('cx','cy','top','h','dx','dy','blue')}


class TargetMemory:
    def __init__(self):
        self.anchor=None;self.current=None;self.reference=None;self.clean=[]
        self.verdict=MotionVerdict('TARGET_UNOBSERVABLE')
    def bind(self,clean,xyz):
        if self.anchor is None:
            p=bind_anchor(clean,xyz)
            if p is not None:self.anchor=p;self.reference=p;self.current=p;self.clean=list(clean)
        return self.anchor
    def observe(self,scene,after_verified_transport=False):
        ref=self.reference or self.anchor
        if ref is None:return self.verdict
        clean=[p for p in self.clean if distance(p,self.anchor)>.025]+[ref]
        v=locate_translation(ref,clean,scene)
        if v.target is None:
            candidates=[]
            for c in scene:
                if max(c['dx'],c['dy'])>.24 or not .012<c['h']<.25:continue
                d=distance(ref,c)
                search_limit=.60 if after_verified_transport else .20
                if d>search_limit or abs(c['blue']-ref['blue'])>45:continue
                if any(distance(p,c)<.025 and compatible(p,c) for p in clean if p is not ref):continue
                a=sorted([ref['dx'],ref['dy'],ref['h']]);b=sorted([c['dx'],c['dy'],c['h']])
                shape_ok=all(abs(x-y)<=max(.035,.45*max(x,y)) for x,y in zip(a,b))
                if d<.035 or shape_ok:candidates.append(c)
            unique=[]
            for c in sorted(candidates,key=lambda p:-p.get('n',0)):
                if not any(distance(c,p)<.020 for p in unique):unique.append(c)
            if len(unique)==1:
                c=unique[0]
                v=MotionVerdict('TARGET_POSE_OR_POSITION_CHANGED',
                    (c['cx']-ref['cx'],c['cy']-ref['cy']),c,{'association':'unique_locked_source'})
            elif len(unique)>1:v=MotionVerdict('TARGET_AMBIGUOUS')
        self.verdict=v
        if v.target is not None:self.current=v.target
        return v
    def learn_current_reference(self,component):
        if component is not None:self.reference=component;self.current=component


class GoalMemory:
    def __init__(self):
        self.anchor=None;self.initial=None;self.current=None;self.clean=[]
        self.declared_xy=None;self.delta=np.zeros(2);self.last_observed_step=None
    def bind(self,clean_observation,xyz,relation):
        if self.anchor is not None or relation is None:return self.current
        region=observed_region(clean_observation,np.asarray(xyz)[:2],relation)
        if region is None:return None
        clean=clean_observation[2]
        candidates=[p for p in clean if p['h']<.40 and max(p['dx'],p['dy'])<.45
                    and np.linalg.norm(np.array([p['cx'],p['cy']])-region.center)<.08]
        candidates.sort(key=lambda p:np.linalg.norm(np.array([p['cx'],p['cy']])-region.center))
        if not candidates:return None
        if len(candidates)>1 and distance(candidates[0],candidates[1])<.025:return None
        self.anchor=candidates[0];self.clean=list(clean)
        self.initial=region;self.current=region;self.declared_xy=np.asarray(xyz,float)[:2].copy()
        return region
    def observe(self,observation,step):
        if self.anchor is None:return None
        v=locate_translation(self.anchor,self.clean,observation[2])
        if v.target is not None:
            self.delta=np.asarray([v.target['cx']-self.anchor['cx'],v.target['cy']-self.anchor['cy']])
            self.current=Region((np.asarray(self.initial.center)+self.delta).tolist(),
                                self.initial.size,self.initial.surface_z,self.initial.relation,.8)
            self.last_observed_step=int(step)
        return self.current
    def translate(self,xyz):
        out=np.asarray(xyz,float).copy()
        if self.declared_xy is not None:
            old=np.linalg.norm(out[:2]-self.declared_xy)
            new=np.linalg.norm(out[:2]-(self.declared_xy+self.delta))
            if old<.08 and new>old+.012:out[:2]+=self.delta
        return out
