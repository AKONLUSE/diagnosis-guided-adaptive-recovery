
import copy
import json


SKILLS=('observe','verify_hold','regrasp','close_lift','carry','place','release_verify','contact_escape','retreat')


def validate_plan(steps):
    if not isinstance(steps,list) or not 1<=len(steps)<=8:
        raise ValueError('plan must contain one to eight skill steps')
    rows=[]
    for item in steps:
        if not isinstance(item,dict) or set(item)-{'skill','args','purpose'}:
            raise ValueError('skill step fields: skill,args,purpose')
        if item.get('skill') not in SKILLS:raise ValueError('unknown recovery skill')
        if not isinstance(item.get('args',{}),dict):raise ValueError('skill args must be a dictionary')
        try:json.dumps(item.get('args',{}),allow_nan=False)
        except (TypeError,ValueError):raise ValueError('skill arguments require finite JSON values; convert arrays with .tolist()')
        rows.append(dict(skill=item['skill'],args=copy.deepcopy(item.get('args',{})),
                         purpose=str(item.get('purpose',''))[:300],status='PENDING'))
    return rows


class PlanState:
    def __init__(self):
        self.revision=0;self.steps=[];self.reason=None;self.next_id=0

    def replace(self,steps,reason='model replacement'):
        rows=validate_plan(steps)
        self.revision+=1
        for row in rows:
            row['id']='p%d_s%d'%(self.revision,self.next_id);self.next_id+=1
        self.steps=rows;self.reason=reason
        return self.snapshot()

    def invalidate(self,reason):
        retired=[s['id'] for s in self.steps if s['status']!='DONE']
        self.steps=[];self.revision+=1;self.reason=reason
        return retired

    def next(self):
        return next((s for s in self.steps if s['status']=='PENDING'),None)

    def snapshot(self):
        return dict(revision=self.revision,reason=self.reason,steps=copy.deepcopy(self.steps))


def reset_transient_namespace(namespace,base_names):
    removed=sorted(k for k in namespace if k not in base_names)
    for name in removed:del namespace[name]
    return removed
