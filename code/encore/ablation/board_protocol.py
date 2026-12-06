GROUPS=('original','l1','l2','local','full','full_v5_off')
PILOT_CELLS=('obj_orange_juice','spa_bowl_on_stove','goal_put_bowl_on_plate')
PROTOCOL_VERSION='board-v5-monitored-v1'

def capabilities(group):
    if group not in GROUPS:raise ValueError('unknown group')
    l3=group in ('full','full_v5_off')
    return dict(guardian=True,gmo=True,v5=group!='full_v5_off',l1=group in ('l1','local','full','full_v5_off'),
        l2=group in ('l2','local','full','full_v5_off'),l3=l3,native_horizon=1600 if l3 else 2000,
        llm_extra_steps=400 if l3 else 0,total_horizon=2000,collision_cap=650,reserve=150)

def group_flags(group):
    c=capabilities(group)
    flags=['--arm','bridge','--planner','on' if c['l3'] else 'off','--collision','on',
        '--gmo-reconfirm','v5' if c['v5'] else 'off','--collision-recovery','on' if c['l2'] else 'off',
        '--ablation-group',group,'--native-horizon',str(c['native_horizon']),
        '--llm-extra-steps',str(c['llm_extra_steps'])]
    if group in ('l1','l2'):flags+=['--ablation-layer',group]
    if group=='original':flags+=['--passive']
    return flags

METRICS={
 'IIa_S5':dict(fields=['scheduled','valid','success','delta_sr_pp','task_time_all','task_time_success','steps_all','steps_success'],denominator='all scheduled cases; successful subset separately'),
 'IIb_timing':dict(fields=['local','retreat','collision_l3','terminal_l3','all_l3'],denominator='episodes entering each stage; intervals clipped to task and unions without overlap'),
 'IIb_S10':dict(fields=['examined','auditable','response','success_after_response','correct_class_and_role','success_after_correct','unscorable_reason'],denominator='independently established first-fault windows'),
 'S7':dict(fields=['planned_insert','actual_insert','inserted','not_inserted_reason','contacts','native_success','final_predicate'],denominator='all scheduled cases'),
 'S8':dict(fields=['retained','rescued','new_failures','full_v5_paired'],denominator='matched task and seed'),
 'S9':dict(fields=['board','suite','seed'],denominator='fixed scheduled subgroup'),
 'S11':dict(fields=['role','requests','retries','rejected','input','output','cached','missing_usage','pilot_usage'],denominator='all scheduled cases; cached is part of input'),
 'GMO_V5':dict(fields=['raw','eligible','suppress','confirm','unknown','emitted','diagnosed','recovery_disabled','actual_recovery','contact_windows','time_alignment'],denominator='events and episodes separately; no unsupported global false-positive claim'),
}
