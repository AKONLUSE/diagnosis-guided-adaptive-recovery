import numpy as np
from vendor.reconfirm_v5 import decide

def case():
 t=np.arange(-.04,.05,.002);r=np.zeros((len(t),7));r[:,3]=.7
 return dict(times=t,residual_nm=r,phase=np.full(len(t),'closed'),enabled=np.ones(len(t),bool),command_id=np.ones(len(t),int),
    alarm_time=0.,boundary_time=.05,calibration=dict(nominal_sha256='m',threshold=1.,phases=dict(closed=dict(bias_nm=[0]*7,scale_nm=[1]*7,threshold=1.,rank=2),open=dict(bias_nm=[0]*7,scale_nm=[1]*7,threshold=1.,rank=3))),model_sha256='m',alarm_phase='closed',alarm_command_id=1,alarm_present=True)

def test_requires_original_alarm():
 x=case();x['alarm_present']=False;assert decide(**x)['decision']=='NO_ALARM'

def test_expected_and_post_warning_sign():
 x=case();assert decide(**x)['decision']=='SUPPRESS'
 x['residual_nm'][x['times']>.0005,3]=-.1;assert decide(**x)['decision']=='CONFIRM'

def test_open_phase_never_suppressed():
 x=case();x['phase'][:]='open';x['alarm_phase']='open';assert decide(**x)['decision']=='CONFIRM'

def test_context_and_model_fail_closed():
 x=case();x['enabled'][x['times']>.0005]=False;assert decide(**x)['decision']=='UNKNOWN'
 x=case();x['model_sha256']='other';assert decide(**x)['decision']=='UNKNOWN'

def test_future_samples_do_not_change_decision():
 x=case();a=decide(**x);x['times']=np.r_[x['times'],.06,.062];x['residual_nm']=np.r_[x['residual_nm'],np.full((2,7),99.)];x['phase']=np.r_[x['phase'],['closed','closed']];x['enabled']=np.r_[x['enabled'],[True,True]];x['command_id']=np.r_[x['command_id'],[1,1]];assert decide(**x)==a

def test_no_post_samples_fails_closed():
 x=case();x['boundary_time']=.002;assert decide(**x)['decision']=='UNKNOWN'

def test_pre_warning_context_change_is_unknown():
 x=case();x['command_id'][0]=2;assert decide(**x)['decision']=='UNKNOWN'

def test_strong_gmo_is_never_suppressed():
 x=case();x['residual_nm'][x['times']>.0005,:]=5.;assert decide(**x)['decision']=='CONFIRM'

def test_sustained_moderate_gmo_prevents_suppression():
 x=case();x['residual_nm'][x['times']>.0005,2:4]=1.6
 result=decide(**x);assert result['decision']=='CONFIRM' and result['reason']=='POST_GMO_MEAN_CAP'
