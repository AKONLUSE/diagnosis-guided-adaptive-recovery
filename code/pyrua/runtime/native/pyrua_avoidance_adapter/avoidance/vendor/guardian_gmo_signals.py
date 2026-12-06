
from __future__ import annotations

import numpy as np

from .guardian_gmo import GMOInputError, NominalDynamics


class MotorSignalTap:
    def __init__(self, robot):
        import mujoco
        self.robot=robot
        self.inner=robot.env.env
        self.sim=self.inner.sim
        native=self.inner.robots[0]
        self.dynamics=NominalDynamics(native.robot_model.get_xml(),native.robot_joints)
        m=self.sim.model
        raw=m._model
        joints=[mujoco.mj_name2id(raw,mujoco.mjtObj.mjOBJ_JOINT,name) for name in self.dynamics.names]
        if any(j<0 for j in joints):raise GMOInputError('encoder joint map')
        self.qadr=np.array([m.jnt_qposadr[j] for j in joints],int)
        self.vadr=np.array([m.jnt_dofadr[j] for j in joints],int)
        
        
        arm_ids=[mujoco.mj_name2id(raw,mujoco.mjtObj.mjOBJ_JOINT,name)
                 for name in native.robot_joints]
        self.act=actuators_for_joints(m,arm_ids)
        self.gear=[]
        for i,joint in zip(self.act,native.robot_joints):
            jid=mujoco.mj_name2id(raw,mujoco.mjtObj.mjOBJ_JOINT,joint)
            if (int(m.actuator_trnid[i,0])!=jid or int(m.actuator_trntype[i])!=0 or
                    int(m.actuator_dyntype[i])!=0 or int(m.actuator_gaintype[i])!=0 or
                    int(m.actuator_biastype[i])!=0 or not np.isclose(m.actuator_gainprm[i,0],1) or
                    not np.allclose(m.actuator_gear[i,1:],0)):
                raise GMOInputError('unsupported actuator; direct joint torque motors required')
            self.gear.append(float(m.actuator_gear[i,0]))
        self.gear=np.asarray(self.gear)
        self.original_pre=None

    def sample(self):
        d,m=self.sim.data,self.sim.model
        command=np.array(d.ctrl[self.act],float,copy=True)
        for n,i in enumerate(self.act):
            if m.actuator_ctrllimited[i]:command[n]=np.clip(command[n],*m.actuator_ctrlrange[i])
            if m.actuator_forcelimited[i]:command[n]=np.clip(command[n],*m.actuator_forcerange[i])
        return dict(time_s=float(d.time),q=np.array(d.qpos[self.qadr],copy=True),
                    dq=np.array(d.qvel[self.vadr],copy=True),torque_nm=command*self.gear)

    def install(self,on_sample,on_private_step):
        self.original_pre=self.inner._pre_action
        def pre(action,policy_step=False):
            self.original_pre(action,policy_step)
            on_sample(self.sample())
        self.inner._pre_action=pre
        
        

    def close(self):
        if self.original_pre is not None:
            self.inner._pre_action=self.original_pre
            self.original_pre=None


def actuators_for_joints(model, joint_ids):
    result=[]
    for joint in joint_ids:
        matches=np.flatnonzero((np.asarray(model.actuator_trnid)[:,0]==joint)
                               & (np.asarray(model.actuator_trntype)==0))
        if joint<0 or len(matches)!=1:
            raise GMOInputError('one direct motor per arm joint is required')
        result.append(int(matches[0]))
    return np.asarray(result,int)
