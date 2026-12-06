
from dataclasses import dataclass, field
import math
import re


@dataclass(frozen=True)
class MotionVerdict:
    code: str
    delta: tuple = (0., 0.)
    target: object = None
    evidence: dict = field(default_factory=dict)


def distance(a, b):
    return math.hypot(float(a['cx'])-float(b['cx']), float(a['cy'])-float(b['cy']))


def compatible(a, b):
    
    required=('cx','cy','h','dx','dy','blue')
    if any(k not in p or not math.isfinite(float(p[k])) for p in (a,b) for k in required):
        return False
    if abs(float(a['blue'])-float(b['blue'])) > 25.:
        return False
    if abs(float(a['h'])-float(b['h'])) > .035:
        return False
    if min(float(a['h']),float(b['h'])) < .60*max(float(a['h']),float(b['h'])):
        return False
    aa=sorted([float(a['dx']),float(a['dy'])])
    bb=sorted([float(b['dx']),float(b['dy'])])
    return all(abs(x-y)<=max(.022,.35*max(x,y)) for x,y in zip(aa,bb))


def identifiable(anchor, scene):
    return not any(p is not anchor and distance(anchor,p)>.025 and compatible(anchor,p) for p in scene)


def bind_anchor(scene, xyz):
    choices=[]
    for p in scene:
        if not (.012<=float(p['h'])<=.22 and max(p['dx'],p['dy'])<=.20):
            continue
        d=math.hypot(float(p['cx'])-xyz[0],float(p['cy'])-xyz[1])
        if d<=.075 and xyz[2]<=p['top']+.16:
            choices.append((d,p))
    choices.sort(key=lambda x:x[0])
    if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<.015):
        return None
    return choices[0][1]


def locate_translation(anchor, clean, current):
    




    still=[c for c in current if distance(anchor,c)<.025 and compatible(anchor,c)]
    if len(still)==1:
        return MotionVerdict('TARGET_AT_REFERENCE',target=still[0])
    if len(still)>1:
        return MotionVerdict('TARGET_AMBIGUOUS')
    appeared=[]
    for c in current:
        d=distance(anchor,c)
        if not (.030<=d<=.140 and compatible(anchor,c)):
            continue
        if any(distance(p,c)<.025 and compatible(p,c) for p in clean):
            continue
        sources=[p for p in clean if .030<=distance(p,c)<=.140 and compatible(p,c)
                 and not any(distance(p,q)<.025 and compatible(p,q) for q in current)]
        unique_sources=[]
        for p in sources:
            if not any(distance(p,q)<.025 for q in unique_sources):unique_sources.append(p)
        sources=unique_sources
        if len(sources)!=1 or distance(sources[0],anchor)>.015:
            continue
        appeared.append(c)
    if len(appeared)!=1:
        return MotionVerdict('TARGET_AMBIGUOUS' if appeared else 'TARGET_UNOBSERVABLE',
                             evidence={'candidate_count':len(appeared)})
    c=appeared[0]
    delta=(float(c['cx'])-float(anchor['cx']),float(c['cy'])-float(anchor['cy']))
    return MotionVerdict('MATCHED_XY_DISPLACEMENT',delta,c,
                         {'translation_m':math.hypot(*delta),'association':'unique_missing_to_new'})


def translate_stale_command(xyz, anchor, verdict):
    out=list(map(float,xyz))
    if verdict.code!='MATCHED_XY_DISPLACEMENT':
        return out,False
    dx,dy=verdict.delta
    old=math.hypot(out[0]-anchor['cx'],out[1]-anchor['cy'])
    new=math.hypot(out[0]-verdict.target['cx'],out[1]-verdict.target['cy'])
    
    
    if old>.085 or new<=old+.012 or out[2]>anchor['top']+.16:
        return out,False
    out[0]+=dx;out[1]+=dy
    return out,True


def incompatible_retry_target(xyz, anchor, clean, current, verdict):
    
    if verdict.code!='MATCHED_XY_DISPLACEMENT' or verdict.target is None:return None
    selected=bind_anchor(current,xyz)
    if selected is None or compatible(anchor,selected):return None
    if distance(selected,verdict.target)<.065:return None
    stationary=[p for p in clean if distance(p,selected)<.02 and compatible(p,selected)]
    if not stationary:return None
    return selected


def placement_intent(text):
    



    s=' '.join((text or '').lower().split())
    clauses=list(re.finditer(r'\b(?:place|put|lay)\b',s))
    if not clauses:
        return None
    tail=s[clauses[-1].end():].strip()
    m=re.match(r'(?:the\s+)?(.+?)\s+(inside|into|onto|in|on)(?:\s+(?:the\s+)?(.+))?$',tail)
    if not m:
        return None
    subject,relation,destination=m.groups()
    subject=subject.strip()
    if subject in ('it','them'):
        pick=re.search(r'\b(?:pick up|grab|take)\s+(?:the\s+)?(.+?)\s+and\s+(?:place|put|lay)\b',s)
        if pick:
            subject=re.split(r'\b(?:between|next to|on|in|from)\b',pick.group(1),maxsplit=1)[0].strip()
    if destination is None or destination in ('it','there'):
        earlier=re.search(r'\b(?:open|close)\s+(?:the\s+)?(.+?)\s+and\b',s)
        destination=earlier.group(1).strip() if earlier else 'unspecified region'
    noun=destination.split()[-1].strip('.,')
    return dict(subject=subject,destination=noun,rule='IN' if relation in ('in','into','inside') else 'BODY_ON',
                threshold=.03)


def composite_articulation(text):
    return bool(re.search(r'\b(?:open|close|turn on|turn off|push|pull)\b',(text or '').lower())
                and placement_intent(text))


def self_heal_grace(fresh_perception, identity_uncertain, completed_empty_rounds,
                    motion_evidence=False, close_progress=False, ordinary_limit=2):
    limit=4 if identity_uncertain else ordinary_limit
    evidence=fresh_perception and (identity_uncertain or motion_evidence or close_progress)
    return bool(evidence and completed_empty_rounds<=limit),limit


def post_release_identity_known(prior, ambiguous, how):
    return prior is not None and not ambiguous and how in ('appeared','signature')


def primitive_upper_steps(operation, seconds=0.):
    if operation=='move':return max(40,int(math.ceil(120*float(seconds))))+12
    if operation=='settle':return max(1,int(60*float(seconds)))
    if operation=='grip':return 20
    raise ValueError('unknown primitive')
