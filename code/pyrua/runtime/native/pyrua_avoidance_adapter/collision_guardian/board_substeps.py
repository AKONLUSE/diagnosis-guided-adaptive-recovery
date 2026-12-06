
import json
import numpy as np

class BoardSubsteps:
    def __init__(self,robot,out,injector):
        self.robot,self.injector=robot,injector
        self.sim=robot.env.env.sim;self.native=self.sim.step
        self.board=int(self.sim.model.geom_name2id('encore_floating_board_geom'))
        self.stream=(out/'board_substeps.jsonl').open('x')
        self.samples=self.contact_samples=self.moving_samples=0
        self.control_contacts={}
        def step(*a,**kw):
            result=self.native(*a,**kw)
            if injector.placed:self.observe()
            return result
        self.sim.step=step
    def observe(self):
        import mujoco
        m,d=self.sim.model,self.sim.data;contacts=[];self.samples+=1
        payload=self.injector.scenario['payload']
        for i in range(int(d.ncon)):
            c=d.contact[i];a,b=int(c.geom1),int(c.geom2)
            if self.board not in (a,b) or int(c.efc_address)<0:continue
            force=np.zeros(6);mujoco.mj_contactForce(m._model,d._data,i,force)
            if abs(force[0])<.1:continue
            other=a if b==self.board else b;body=int(m.geom_bodyid[other]);name=m.body(body).name or ''
            ancestors=[];current=body
            while current>0:
                ancestors.append(m.body(current).name or '');current=int(m.body_parentid[current])
            moving=name.startswith(('robot0','gripper0')) or payload in ancestors
            world_force=np.asarray(c.frame).reshape(3,3).T @ force[:3]
            world_force*=1. if a==self.board else -1.
            contacts.append(dict(body=name,force_n=abs(float(force[0])),moving=moving,
                                 force_on_other_world=world_force.tolist()))
        if contacts:
            self.contact_samples+=1;self.moving_samples+=any(c['moving'] for c in contacts)
            step=int(self.robot.sim_steps)+1
            if any(c['moving'] for c in contacts) and self.injector.first_contact_step is None:
                self.injector.first_contact_step=step
                self.injector.event('FIRST_CONTACT', contacts=contacts, control_step=step, physics_substep=True)
            total=self.control_contacts.setdefault(step,dict(contact_substeps=0,moving_substeps=0,max_force_n=0.,
                                                            summed_moving_force_world=[0.,0.,0.]))
            total['contact_substeps']+=1
            total['moving_substeps']+=int(any(c['moving'] for c in contacts))
            total['max_force_n']=max(total['max_force_n'],max(c['force_n'] for c in contacts))
            summed=np.asarray(total['summed_moving_force_world'])
            for contact in contacts:
                if contact['moving']:summed+=contact['force_on_other_world']
            total['summed_moving_force_world']=summed.tolist()
            self.stream.write(json.dumps(dict(control_step=int(self.robot.sim_steps)+1,time_s=float(d.time),contacts=contacts))+'\n');self.stream.flush()
    def summary(self):
        return dict(physics_substeps=self.samples,board_contact_substeps=self.contact_samples,moving_contact_substeps=self.moving_samples)
    def close(self):
        self.sim.step=self.native;self.stream.close()
