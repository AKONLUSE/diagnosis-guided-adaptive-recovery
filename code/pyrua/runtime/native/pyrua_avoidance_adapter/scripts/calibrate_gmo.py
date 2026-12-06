
import argparse
import json
from pathlib import Path
import numpy as np
from avoidance.vendor.guardian_gmo import GAIN, SCALE_FLOOR_NM, sustained_peak
from avoidance.vendor.guardian_gmo_v2 import SCHEMA, consensus_score, validate_calibration


def load(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows:
        raise ValueError('empty motor trace')
    
    rows = [r for r in rows if not r['reset']]
    return dict(time_s=np.asarray([r['time_s'] for r in rows]),
                residual_nm=np.asarray([r['residual_nm'] for r in rows]),
                phase=np.asarray([r['phase'] for r in rows]))


def fit(training, validation, development=False):
    training, validation = list(map(Path,training)), list(map(Path,validation))
    if not training or not validation or {p.resolve() for p in training}&{p.resolve() for p in validation}:
        raise ValueError('independent nonempty training and validation traces required')
    if len(set(training))!=len(training) or len(set(validation))!=len(validation):
        raise ValueError('duplicate motor trace')
    if not development and (len(training)!=40 or len(validation)!=20):
        raise ValueError('formal profile requires 40 train and 20 independent clean calibration cases')
    metadata=[json.loads((p.parent/(p.stem.replace('motor_','motor_meta_')+'.json')).read_text())
              for p in training+validation]
    groups=[item.get('episode_group') for item in metadata]
    if any(not group for group in groups) or len(set(groups))!=len(groups):
        raise ValueError('one trace per independently identified episode; split by episode, not reset')
    if any(not item.get('declared_clean') or item.get('baseline_recovery_enabled') for item in metadata):
        raise ValueError('clean native baseline traces with recovery disabled are required')
    xmls = [(p.parent/(p.stem.replace('motor_','nominal_')+'.xml')).read_text() for p in training+validation]
    if any(x != xmls[0] for x in xmls):
        raise ValueError('direct nominal XML comparison failed')
    train, val = list(map(load,training)), list(map(load,validation))
    out = dict(schema=SCHEMA, backend='pyrua-rpent',gain_s_inv=GAIN,threshold=1.,
               nominal_xml=xmls[0],phases={},development_only=development,
               training_paths=list(map(str,training)),calibration_paths=list(map(str,validation)),
               episode_groups=groups,
               calibration_alarm_cases=0)
    for phase,rank in [('open',3),('closed',2)]:
        values = np.concatenate([r['residual_nm'][r['phase']==phase] for r in train])
        if len(values)<100:
            raise ValueError('insufficient '+phase+' clean motor samples')
        bias = np.median(values,axis=0)
        scale = np.maximum(1.4826*np.median(abs(values-bias),axis=0),SCALE_FLOOR_NM)
        peaks = []
        for record in val:
            mask = record['phase']==phase
            if np.count_nonzero(mask)<100:
                raise ValueError('calibration trace lacks '+phase+' samples')
            normalized = abs(record['residual_nm'][mask]-bias)/scale
            scores = np.partition(normalized,-rank,axis=1)[:,-rank]
            peaks.append(sustained_peak(record['time_s'][mask],scores,record['phase'][mask]))
        out['phases'][phase] = dict(bias_nm=bias.tolist(),scale_nm=scale.tolist(),rank=rank,
                                   threshold=max(3.,float(np.nextafter(max(peaks),np.inf))))
    validate_calibration(out)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',nargs='+',required=True)
    parser.add_argument('--validation',nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--development',action='store_true')
    args=parser.parse_args()
    result=fit(args.train,args.validation,args.development)
    with args.out.open('x') as file:
        json.dump(result,file,indent=2)
    print('WROTE',args.out,'development_only',args.development)


if __name__=='__main__':
    main()
