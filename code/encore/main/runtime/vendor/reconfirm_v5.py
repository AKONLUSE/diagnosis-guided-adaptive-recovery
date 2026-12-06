import numpy as np
THRESHOLD = 0.6313664317131042
POST_MEAN_CAP = 1.5

def decide(*,times,residual_nm,phase,enabled,command_id,alarm_time,boundary_time,
           calibration,model_sha256,alarm_phase,alarm_command_id,alarm_present):
    if not alarm_present:return dict(decision='NO_ALARM')
    if model_sha256!=calibration['nominal_sha256']:return dict(decision='UNKNOWN',reason='MODEL_MISMATCH')
    if alarm_phase not in ('open','closed') or alarm_command_id<0:return dict(decision='UNKNOWN',reason='CONTEXT_UNAVAILABLE')
    times=np.asarray(times,float);res=np.asarray(residual_nm,float);phase=np.asarray(phase);enabled=np.asarray(enabled,bool);command_id=np.asarray(command_id)
    if (times.ndim!=1 or res.shape!=(len(times),7) or any(len(x)!=len(times) for x in (phase,enabled,command_id)) or
            not np.isfinite(times).all() or not np.isfinite(res).all() or np.any(np.diff(times)<=0)):
        return dict(decision='UNKNOWN',reason='INVALID_SIGNALS')
    pre=(times>=alarm_time-.04-1e-9)&(times<=alarm_time+.0005)
    post=(times>alarm_time+.0005)&(times<=boundary_time-.001+1e-9)
    if np.count_nonzero(pre)<4 or np.count_nonzero(post)<2:return dict(decision='UNKNOWN',reason='INSUFFICIENT_PRE_OR_POST')
    if (not np.all(enabled[pre]) or not np.all(phase[pre]==alarm_phase) or
            not np.all(command_id[pre]==alarm_command_id)):
        return dict(decision='UNKNOWN',reason='PREALARM_CONTEXT_CHANGED')
    if (not np.all(enabled[post]) or not np.all(phase[post]==alarm_phase) or
            not np.all(command_id[post]==alarm_command_id)):
        return dict(decision='UNKNOWN',reason='CONTEXT_CHANGED')
    c=calibration['phases'][alarm_phase]
    divisor=float(c['scale_nm'][3])*float(c['threshold'])
    if not np.isfinite(divisor) or divisor<=0:return dict(decision='UNKNOWN',reason='BAD_CALIBRATION')
    signed=(res[:,3]-float(c['bias_nm'][3]))/divisor
    before=float(signed[pre].mean());after=float(signed[post].mean())
    from_alarm=post | (np.abs(times-alarm_time)<=.0005)
    components=np.abs(res[from_alarm]-np.asarray(c['bias_nm'],float))/np.asarray(c['scale_nm'],float)
    original_score=np.partition(components,-int(c['rank']),axis=1)[:,-int(c['rank'])]/float(c['threshold'])/float(calibration['threshold'])
    if float(np.max(original_score))>2.:
        return dict(decision='CONFIRM',reason='STRONG_ORIGINAL_GMO')
    post_components=np.abs(res[post]-np.asarray(c['bias_nm'],float))/np.asarray(c['scale_nm'],float)
    post_scores=np.partition(post_components,-int(c['rank']),axis=1)[:,-int(c['rank'])]/float(c['threshold'])/float(calibration['threshold'])
    if float(np.mean(post_scores))>=POST_MEAN_CAP:
        return dict(decision='CONFIRM',reason='POST_GMO_MEAN_CAP',post_score_mean=float(np.mean(post_scores)))
    expected=alarm_phase=='closed' and before>THRESHOLD and after>0.
    return dict(decision='SUPPRESS' if expected else 'CONFIRM',reason='EXPECTED_SIGNED_RESIDUAL' if expected else 'ORIGINAL_ALARM',
                pre_joint4_mean=before,post_joint4_mean=after,post_samples=int(np.count_nonzero(post)))
