





from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import hashlib
import time

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class RRTResult:
    path: list
    solved: bool
    reason: str | None
    samples: int
    validity_calls: int
    elapsed_s: float


class RRTConnect:
    
    def __init__(self, lower, upper, valid, rng, *, step=.25, resolution=.025,
                 max_samples=2500, timeout_s=8.):
        self.lower=np.asarray(lower,float);self.upper=np.asarray(upper,float)
        if self.lower.ndim!=1 or self.lower.shape!=self.upper.shape or np.any(self.lower>=self.upper):
            raise ValueError('invalid RRT bounds')
        if step<=0 or resolution<=0 or max_samples<1 or timeout_s<=0:
            raise ValueError('invalid RRT budget')
        self.valid,self.rng=valid,rng
        self.step,self.resolution=float(step),float(resolution)
        self.max_samples,self.timeout_s=int(max_samples),float(timeout_s)
        self.calls=0

    def state_valid(self,q):
        q=np.asarray(q,float)
        if q.shape!=self.lower.shape or not np.isfinite(q).all() or np.any(q<self.lower) or np.any(q>self.upper):return False
        self.calls+=1
        return bool(self.valid(q))

    def edge_valid(self,a,b):
        count=max(1,int(np.ceil(np.max(np.abs(np.asarray(b)-a))/self.resolution)))
        return all(self.state_valid(np.asarray(a)+(np.asarray(b)-a)*i/count) for i in range(1,count+1))

    def solve(self,start,goal):
        started=time.monotonic();self.calls=0
        start,goal=np.asarray(start,float),np.asarray(goal,float)
        def result(path,reason,samples):
            return RRTResult(path,reason is None,reason,samples,self.calls,time.monotonic()-started)
        if not self.state_valid(start):return result([],'INVALID_START',0)
        if not self.state_valid(goal):return result([],'INVALID_GOAL',0)
        if self.edge_valid(start,goal):return result([start.copy(),goal.copy()],None,0)
        trees=[dict(points=[start.copy()],parents=[-1],root='start'),
               dict(points=[goal.copy()],parents=[-1],root='goal')]
        def extend(tree,target):
            points=np.asarray(tree['points']);near=int(np.argmin(np.linalg.norm(points-target,axis=1)))
            delta=target-points[near];distance=float(np.linalg.norm(delta))
            if distance<1e-10:return near,True
            q=points[near]+delta*min(1.,self.step/distance)
            if not self.edge_valid(points[near],q):return None,False
            tree['points'].append(q);tree['parents'].append(near)
            return len(tree['points'])-1,distance<=self.step
        def ancestry(tree,index):
            path=[]
            while index>=0:
                path.append(tree['points'][index]);index=tree['parents'][index]
            return path[::-1]
        for sample in range(1,self.max_samples+1):
            if time.monotonic()-started>self.timeout_s:return result([],'PLANNER_BUDGET_EXHAUSTED',sample-1)
            a,b=trees
            target=(b['points'][-1] if self.rng.random()<.15 else self.rng.uniform(self.lower,self.upper))
            index,_=extend(a,target)
            if index is not None:
                target=a['points'][index]
                while time.monotonic()-started<=self.timeout_s:
                    other,reached=extend(b,target)
                    if other is None:break
                    if reached:
                        left,right=ancestry(a,index),ancestry(b,other)
                        if a['root']=='goal':left,right=right,left
                        return result(left+right[-2::-1],None,sample)
            trees=[b,a]
        return result([],'PLANNER_SAMPLE_BUDGET_EXHAUSTED',self.max_samples)

    def shortcut(self,path,*,attempts=40):
        path=[np.asarray(point,float).copy() for point in path]
        for _ in range(attempts):
            if len(path)<3:break
            a,b=sorted(self.rng.choice(len(path),size=2,replace=False))
            if b>a+1 and self.edge_valid(path[a],path[b]):path=path[:a+1]+path[b:]
        return path


class JointCollisionWorld:
    
    def __init__(self,robot,carried=(),*,allowed_pairs=(),interaction_points=()):
        import mujoco
        self.robot=robot;self.sim=robot.env.env.sim
        self.model=self.sim.model._model;self.data=mujoco.MjData(self.model)
        live=self.sim.data
        self.q_template=np.asarray(live.qpos).copy()
        self.mocap_pos=np.asarray(live.mocap_pos).copy();self.mocap_quat=np.asarray(live.mocap_quat).copy()
        self.joint_ids=np.asarray([self.model.joint(f'robot0_joint{i}').id for i in range(1,8)])
        self.qpos_ids=self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_ids=self.model.jnt_dofadr[self.joint_ids].copy()
        self.lower=self.model.jnt_range[self.joint_ids,0]+.001
        self.upper=self.model.jnt_range[self.joint_ids,1]-.001
        site=robot.env.env.robots[0].eef_site_id
        self.site=int(next(iter(site.values()))) if isinstance(site,dict) else int(site)
        self.names=[self.model.body(i).name or 'world' for i in range(self.model.nbody)]
        self.carried=set(carried);self.allowed={tuple(sorted(pair)) for pair in allowed_pairs}
        self.interaction_points=[np.asarray(point,float) for point in interaction_points]
        self.attached={}
        self.set_q(self.q_template[self.qpos_ids],attach=False)
        point=self.data.site_xpos[self.site].copy();turn=self.data.site_xmat[self.site].reshape(3,3).copy()
        for name in carried:
            body=self.model.body(name).id;joint=int(self.model.body_jntadr[body])
            if joint<0 or int(self.model.jnt_type[joint])!=0:raise ValueError('payload needs free-joint attachment')
            self.attached[name]=dict(qpos=int(self.model.jnt_qposadr[joint]),body=body,
                position=turn.T@(self.data.xpos[body]-point),rotation=turn.T@self.data.xmat[body].reshape(3,3))
        self.cache={}

    def set_q(self,q,*,attach=True):
        import mujoco
        self.data.qpos[:]=self.q_template;self.data.qpos[self.qpos_ids]=q
        self.data.mocap_pos[:]=self.mocap_pos;self.data.mocap_quat[:]=self.mocap_quat
        mujoco.mj_forward(self.model,self.data)
        if attach and self.attached:
            p=self.data.site_xpos[self.site];r=self.data.site_xmat[self.site].reshape(3,3)
            for item in self.attached.values():
                address=item['qpos'];self.data.qpos[address:address+3]=p+r@item['position']
                quat=Rotation.from_matrix(r@item['rotation']).as_quat()
                self.data.qpos[address+3:address+7]=np.r_[quat[3],quat[:3]]
            mujoco.mj_forward(self.model,self.data)

    def pose(self,q):
        self.set_q(q)
        return self.data.site_xpos[self.site].copy(),self.data.site_xmat[self.site].reshape(3,3).copy()

    def valid(self,q):
        key=tuple(np.round(q,6))
        if key in self.cache:return self.cache[key]
        self.set_q(q);point=self.data.site_xpos[self.site]
        near=any(np.linalg.norm(point-goal)<.065 for goal in self.interaction_points)
        valid=True
        for contact in self.data.contact[:self.data.ncon]:
            if float(contact.dist)>=-.0005:continue
            a,b=(self.names[int(self.model.geom_bodyid[int(g)])] for g in (contact.geom1,contact.geom2))
            if not any(n.startswith(('robot0','gripper0')) or n in self.carried for n in (a,b)):continue
            if all(n.startswith('gripper0') and 'finger' in n for n in (a,b)):continue
            if any(n.startswith('gripper0') for n in (a,b)) and any(n in self.carried for n in (a,b)):continue
            if near and tuple(sorted((a,b))) in self.allowed:continue
            valid=False;break
        self.cache[key]=valid
        return valid

    def ik(self,target,rotation,seed,*,iterations=160):
        import mujoco
        q=np.clip(np.asarray(seed,float),self.lower,self.upper).copy();seed=q.copy()
        target=np.asarray(target,float);rotation=np.asarray(rotation,float)
        jp=np.zeros((3,self.model.nv));jr=np.zeros_like(jp)
        for _ in range(iterations):
            self.set_q(q)
            position=target-self.data.site_xpos[self.site]
            angular=Rotation.from_matrix(rotation@self.data.site_xmat[self.site].reshape(3,3).T).as_rotvec()
            if np.linalg.norm(position)<.003 and np.linalg.norm(angular)<.04:
                return q if self.valid(q) else None
            mujoco.mj_jacSite(self.model,self.data,jp,jr,self.site)
            jac=np.concatenate([jp[:,self.dof_ids],.15*jr[:,self.dof_ids]])
            error=np.r_[position,.15*angular]
            inverse=jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*2e-5,np.eye(6))
            delta=inverse@error+.02*(np.eye(7)-inverse@jac)@(seed-q)
            norm=float(np.linalg.norm(delta))
            if norm>.20:delta*=.20/norm
            q=np.clip(q+delta,self.lower,self.upper)
        return None


class SweptConstraint:
    
    def __init__(self,sim,*,margin_m=.006,grid_m=.002):
        self.sim=sim;self.margin=float(margin_m);self.grid=float(grid_m)
        m=sim.model
        moving=set(map(int,m.jnt_bodyid));dynamic=[]
        for body in range(m.nbody):
            ancestor=body
            while ancestor and ancestor not in moving:ancestor=int(m.body_parentid[ancestor])
            if ancestor in moving:dynamic.append(body)
        dynamic=set(dynamic)
        self.ids=np.asarray([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in dynamic and
            (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))],int)
        self.offset=np.zeros((len(self.ids),3));self.half=np.asarray(m.geom_size[self.ids],float).copy()
        for index,geom in enumerate(self.ids):
            kind=int(m.geom_type[geom]);half=self.half[index]
            if kind==2:half[:]=half[0]
            elif kind in (3,5):half[:]=[half[0],half[0],half[1]+(half[0] if kind==3 else 0.)]
            elif kind==7:
                self.offset[index]=m.geom_aabb[geom,:3];half[:]=m.geom_aabb[geom,3:]
        self.low=[];self.high=[];self.times=[];self.boxes=None
        self.positions=[];self.rotations=[];self.obb_centers=None;self.obb_half=None;self.obb_rotations=None
        self.frame_ranges=None;self.geometry_indices=None;self.exact_model=None;self.exact_data=None;self.model_file=None

    def observe(self):
        d=self.sim.data;r=np.asarray(d.geom_xmat[self.ids]).reshape(-1,3,3)
        p=np.asarray(d.geom_xpos[self.ids])+np.einsum('nij,nj->ni',r,self.offset)
        half=np.einsum('nij,nj->ni',np.abs(r),self.half)
        self.low.append((p-half).astype(np.float32));self.high.append((p+half).astype(np.float32))
        self.positions.append(p.astype(np.float32));self.rotations.append(r.astype(np.float32))
        self.times.append(float(d.time))

    def seal(self):
        if not self.low:raise ValueError('empty executed swept-volume witness')
        positions=np.asarray(self.positions,float);rotations=np.asarray(self.rotations,float)
        centers=[];halves=[];turns=[];ranges=[];geom_indices=[]
        radius=np.linalg.norm(self.half,axis=1)
        
        
        
        block=25
        for first in range(0,len(positions),block):
            last=min(first+block+1,len(positions));middle=(first+last-1)//2
            p=positions[first:last];r=rotations[first:last];anchor=rotations[middle];origin=positions[middle]
            relative=np.einsum('gji,fgjk->fgik',anchor,r)
            local=np.einsum('gji,fgj->fgi',anchor,p-origin)
            half=np.einsum('fgij,gj->fgi',np.abs(relative),self.half)
            extra=np.zeros(len(self.ids))
            if len(p)>1:
                relative_step=np.einsum('fgji,fgjk->fgik',r[:-1],r[1:])
                cosine=np.clip((np.trace(relative_step,axis1=2,axis2=3)-1.)/2.,-1.,1.)
                angular=2*radius*np.sin(np.arccos(cosine)/2.)
                extra=(np.linalg.norm(np.diff(p,axis=0),axis=2)+angular).max(axis=0)
            low=(local-half).min(axis=0)-self.margin-extra[:,None]
            high=(local+half).max(axis=0)+self.margin+extra[:,None]
            centers.append(origin+np.einsum('gij,gj->gi',anchor,(low+high)/2.))
            halves.append((high-low)/2.);turns.append(anchor)
            ranges.append(np.repeat([[first,last]],len(self.ids),axis=0))
            geom_indices.append(np.arange(len(self.ids)))
        self.obb_centers=np.concatenate(centers);self.obb_half=np.concatenate(halves)
        self.obb_rotations=np.concatenate(turns)
        self.frame_ranges=np.concatenate(ranges);self.geometry_indices=np.concatenate(geom_indices)
        self.source_positions=positions-np.einsum('fgij,gj->fgi',rotations,self.offset)
        self.source_rotations=rotations
        extent=np.einsum('nij,nj->ni',np.abs(self.obb_rotations),self.obb_half)
        self.boxes=np.concatenate([self.obb_centers-extent,self.obb_centers+extent],axis=1)
        return self

    def intersects(self,center,rotation,size):
        if self.boxes is None:raise ValueError('witness must be sealed before generating obstacles')
        center,rotation,size=np.asarray(center,float),np.asarray(rotation,float),np.asarray(size,float)
        if getattr(self,'exact_model',None) is not None:
            board=self.exact_board;half=size/2.
            self.exact_model.geom_size[board]=half
            self.exact_model.geom_rbound[board]=np.linalg.norm(half)
            self.exact_model.geom_aabb[board]=np.r_[np.zeros(3),half]
        lower,upper=self.boxes[:,:3],self.boxes[:,3:]
        world_half=np.abs(rotation)@(size/2)
        broad=np.all(upper>=center-world_half,axis=1)&np.all(lower<=center+world_half,axis=1)
        if not broad.any():return False
        indices=np.flatnonzero(broad)
        if getattr(self,'obb_centers',None) is None:
            a=(lower[broad]+upper[broad])/2.;half=(upper[broad]-lower[broad])/2.
            axes=np.repeat(np.eye(3)[None],len(a),axis=0)
        else:
            a=self.obb_centers[broad];half=self.obb_half[broad];axes=self.obb_rotations[broad]
        turn=np.einsum('nji,jk->nik',axes,rotation)
        absolute=np.abs(turn)+1e-12
        delta=np.einsum('nji,nj->ni',axes,center-a)
        keep=np.all(np.abs(delta)<=half+np.einsum('nij,j->ni',absolute,size/2.),axis=1)
        if not keep.any():return False
        half,turn,absolute,delta=half[keep],turn[keep],absolute[keep],delta[keep]
        indices=indices[keep]
        keep=np.all(np.abs(np.einsum('ni,nij->nj',delta,turn))<=
                    np.einsum('ni,nij->nj',half,absolute)+size/2.,axis=1)
        if not keep.any():return False
        half,turn,absolute,delta=half[keep],turn[keep],absolute[keep],delta[keep]
        indices=indices[keep]
        for i in range(3):
            for j in range(3):
                i1,i2=(i+1)%3,(i+2)%3;j1,j2=(j+1)%3,(j+2)%3
                left=np.abs(delta[:,i2]*turn[:,i1,j]-delta[:,i1]*turn[:,i2,j])
                right=half[:,i1]*absolute[:,i2,j]+half[:,i2]*absolute[:,i1,j]+                    size[j1]/2.*absolute[:,i,j2]+size[j2]/2.*absolute[:,i,j1]
                keep=left<=right
                if not keep.any():return False
                half,turn,absolute,delta=half[keep],turn[keep],absolute[keep],delta[keep]
                indices=indices[keep]
        if getattr(self,'exact_model',None) is not None:
            return self._exact_intersects(indices,center,rotation,size)
        return bool(len(delta))

    def attach_exact_model(self,path):
        import mujoco
        self.model_file=Path(path).resolve()
        self.exact_model=mujoco.MjModel.from_binary_path(str(self.model_file))
        self.exact_data=mujoco.MjData(self.exact_model)
        self.exact_board=int(self.exact_model.geom('encore_floating_board_geom').id)
        return self

    def _exact_intersects(self,indices,center,rotation,size):
        import mujoco
        m,d=self.exact_model,self.exact_data;board=self.exact_board
        half=np.asarray(size)/2.;m.geom_size[board]=half;m.geom_rbound[board]=np.linalg.norm(half)
        m.geom_aabb[board]=np.r_[np.zeros(3),half]
        d.geom_xpos[board]=center;d.geom_xmat[board]=rotation.reshape(9)
        seen=set()
        for index in indices:
            geometry=int(self.geometry_indices[index]);geom=int(self.ids[geometry])
            first,last=map(int,self.frame_ranges[index])
            for frame in range(first,last):
                p=self.source_positions[frame,geometry];r=self.source_rotations[frame,geometry]
                key=(geom,p.tobytes(),r.tobytes())
                if key in seen:continue
                seen.add(key);d.geom_xpos[geom]=p;d.geom_xmat[geom]=r.reshape(9)
                distance=mujoco.mj_geomDistance(m,d,board,geom,self.margin+.01,None)
                if distance<self.margin:return True
        return False

    def construct(self,center,rotation,requested_size,*,valid=lambda size:True,min_scale=.12):
        
        requested=np.asarray(requested_size,float)
        def shape(scale):return requested*np.array([scale,1.,scale])
        def permitted(scale):
            size=shape(scale)
            return not self.intersects(center,rotation,size) and bool(valid(size))
        if not permitted(min_scale):return None
        if permitted(1.):scale=1.
        else:
            lo,hi=min_scale,1.
            for _ in range(14):
                middle=(lo+hi)/2
                if permitted(middle):lo=middle
                else:hi=middle
            scale=lo
        return dict(center=np.asarray(center).tolist(),rotation=np.asarray(rotation).tolist(),
                    board_size_m=shape(scale).tolist(),feasible_scale=float(scale),
                    feasibility_constraint='disjoint_from_executed_rrt_witness')

    def save(self,path):
        if self.boxes is None:self.seal()
        path=Path(path);np.savez_compressed(path,boxes=self.boxes,margin_m=self.margin,
            grid_m=self.grid,geometry_ids=self.ids,time_s=np.asarray(self.times),
            centers=self.obb_centers,half_extents=self.obb_half,rotations=self.obb_rotations,
            schema=np.asarray('executed-swept-obb-v1'),frame_ranges=self.frame_ranges,
            geometry_indices=self.geometry_indices,source_positions=self.source_positions,
            source_rotations=self.source_rotations,model_file=np.asarray(self.model_file.name if self.model_file else ''))
        return hashlib.sha256(path.read_bytes()).hexdigest()
