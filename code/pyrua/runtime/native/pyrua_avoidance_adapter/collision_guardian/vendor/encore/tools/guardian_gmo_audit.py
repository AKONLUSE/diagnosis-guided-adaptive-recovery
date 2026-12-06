
from __future__ import annotations

import numpy as np


class MicroContactAudit:
    def __init__(self,robot,out):
        from pathlib import Path
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import BOARD
        self.robot,self.out=robot,Path(out)
        self.sim=robot.env.env.sim
        m=self.sim.model
        self.board=int(m.geom_name2id(BOARD))
        self.names=[m.body(i).name or 'world' for i in range(m.nbody)]
        self.free={int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j])==0}
        self.held=set()
        site=robot.env.env.robots[0].eef_site_id
        self.site=int(next(iter(site.values()))) if isinstance(site,dict) else int(site)
        self.rows=[]

    def observe(self):
        import mujoco
        m,d=self.sim.model,self.sim.data
        if self.robot._grip_cmd<=0:self.held.clear()
        contacts=[]
        for index in range(int(d.ncon)):
            c=d.contact[index]
            if int(c.efc_address)<0:continue
            g1,g2=int(c.geom1),int(c.geom2)
            b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
            force=np.zeros(6)
            mujoco.mj_contactForce(m._model,d._data,index,force)
            value=abs(float(force[0]))
            if value<.1:continue
            if self.robot._grip_cmd>0:
                if self.names[b1].startswith('gripper0') and b2 in self.free:self.held.add(b2)
                if self.names[b2].startswith('gripper0') and b1 in self.free:self.held.add(b1)
            contacts.append((g1,g2,b1,b2,value))
        self.held={b for b in self.held if np.linalg.norm(d.body_xpos[b]-d.site_xpos[self.site])<.25}
        board_force=0.;other=False
        for g1,g2,b1,b2,value in contacts:
            moving=lambda b:self.names[b].startswith(('robot0','gripper0')) or b in self.held
            if self.board in (g1,g2):
                body=b2 if g1==self.board else b1
                if moving(body):board_force=max(board_force,value)
            elif moving(b1) or moving(b2):
                grasp=(self.names[b1].startswith('gripper0') and b2 in self.held or
                       self.names[b2].startswith('gripper0') and b1 in self.held)
                if not grasp:other=True
        self.rows.append((float(d.time),board_force,other,bool(self.held)))

    def close(self):
        rows=np.asarray(self.rows,float).reshape(-1,4)
        np.savez_compressed(self.out/'private_contact_micro.npz',time_s=rows[:,0],
            board_force_n=rows[:,1],other_contact=rows[:,2].astype(bool),held=rows[:,3].astype(bool))


def contact_events(times,force,held=None):
    events=[]
    for i in np.flatnonzero(np.asarray(force)>=.1):
        t=float(times[i])
        if events and t-events[-1]['end_s']<=.050+1e-9:
            events[-1]['end_s']=t
            events[-1]['held']=events[-1]['held'] or bool(held[i] if held is not None else False)
        else:
            events.append(dict(start_s=t,end_s=t,held=bool(held[i] if held is not None else False)))
    return events


def event_metrics(alarms,events,*,timely_window_s=.250):
    timely_window_s=float(timely_window_s)
    if not np.isfinite(timely_window_s) or timely_window_s<0:
        raise ValueError('finite nonnegative detection deadline required')
    alarms=sorted(map(float,alarms)); used=set(); matches=[]; duplicates=late=0
    for t in alarms:
        available=[(i,e) for i,e in enumerate(events) if i not in used and
                   e['start_s']-1e-9<=t<=e['start_s']+timely_window_s+1e-9]
        if available:
            i,e=available[0];used.add(i);matches.append(dict(alarm_s=t,event=i,latency_s=max(0.,t-e['start_s'])))
        elif any(e['start_s']<=t<=e['end_s']+timely_window_s for i,e in enumerate(events) if i in used):
            duplicates+=1
        elif any(e['start_s']+timely_window_s<t<=e['end_s']+timely_window_s for e in events):late+=1
    tp=len(matches);fp=len(alarms)-tp;fn=len(events)-tp
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    strata={}
    for name,held in (('empty',False),('held',True)):
        total=sum(bool(e.get('held',False))==held for e in events)
        correct=sum(bool(events[m['event']].get('held',False))==held for m in matches)
        strata[name]=dict(tp=correct,fn=total-correct,recall=correct/total if total else None)
    return dict(tp=tp,fp=fp,fn=fn,precision=precision,recall=recall,f1=f1,
                duplicate_alarms=duplicates,late_alarms=late,matches=matches,
                case_detected=bool(matches),first_event_detected=0 in used,
                timely_window_s=timely_window_s,contact_events=len(events),alarm_events=len(alarms),strata=strata)
