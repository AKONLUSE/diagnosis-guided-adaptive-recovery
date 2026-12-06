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
        indices = getattr(native, '_ref_arm_joint_actuator_indexes', None)
        if indices is None:indices = getattr(native, '_ref_joint_actuator_indexes', None)
        if indices is None:raise GMOInputError('arm actuator map unavailable')
        self.act=np.asarray(indices,int)
        if self.act.shape != (7,) or len(set(self.act)) != 7 or np.any(self.act < 0) or np.any(self.act >= m.nu):
            raise GMOInputError('expected seven distinct arm actuators')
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
        self.original_steps={}

    def sample(self):
        d,m=self.sim.data,self.sim.model
        command=np.array(d.ctrl[self.act],float,copy=True)
        for n,i in enumerate(self.act):
            if m.actuator_ctrllimited[i]:command[n]=np.clip(command[n],*m.actuator_ctrlrange[i])
            if m.actuator_forcelimited[i]:command[n]=np.clip(command[n],*m.actuator_forcerange[i])
        return dict(time_s=float(d.time),q=np.array(d.qpos[self.qadr],copy=True),
                    dq=np.array(d.qvel[self.vadr],copy=True),torque_nm=command*self.gear)

    def install(self,on_sample,on_private_step):
        if self.original_pre is not None:
            raise GMOInputError('motor tap already installed')
        original_pre=self.inner._pre_action
        original_steps={name:getattr(self.sim,name) for name in ('step','step2')
                        if callable(getattr(self.sim,name,None))}
        if 'step' not in original_steps:
            raise GMOInputError('simulator physical step unavailable')
        def pre(action,policy_step=False):
            original_pre(action,policy_step)
            on_sample(self.sample())
        self.original_pre=original_pre
        self.original_steps={}
        try:
            self.inner._pre_action=pre
            for name,original in original_steps.items():
                def step(*a,_original=original,**kw):
                    result=_original(*a,**kw)
                    on_private_step()
                    return result
                setattr(self.sim,name,step)
                self.original_steps[name]=original
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.original_pre is not None:
            self.inner._pre_action=self.original_pre
            for name,original in self.original_steps.items():setattr(self.sim,name,original)
            self.original_pre=None
            self.original_steps={}
