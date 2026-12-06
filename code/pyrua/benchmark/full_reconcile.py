





from pathlib import Path
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'benchmark'))
from full_metrics import optional,rows,collect
from collision_guardian.terminal_result import apply_terminal_execution


def model_image_path_errors(case,errors):
    
    evidence=[]
    for error in errors or []:
        prefix='FileNotFoundError: File not found: '
        if not str(error).startswith(prefix):return []
        bad=Path(str(error)[len(prefix):].strip())
        if bad.parent!=case/'agent' or bad.exists():return []
        good=None
        for view in ('cam','wrist'):
            head=f'images_{view}_hi_'
            if bad.name.startswith(head):good=case/'agent'/f'images_{view}_hi'/bad.name.replace(head,f'image_{view}_hi_',1)
        if good is None or not good.is_file():return []
        evidence.append(dict(model_requested=str(bad),actual_image=str(good),actual_image_exists=True))
    return evidence


def scoreable(row):
    ordinary=row.get('status')=='COMPLETE' and isinstance(row.get('official_success'),bool) and not row.get('artifact_error') and not row.get('agent_errors')
    return ordinary or (row.get('status')=='MODEL_TOOL_ERROR' and row.get('model_tool_error_evidence') and row.get('official_success') is False and not row.get('artifact_error'))


def canonical_result(root,slot):
    case=Path(root)/'cases'/f'{slot["suite"]}__t{slot["task"]:02d}__s{slot["seed"]}'/slot['arm']/'cases'/f'task{slot["task"]:02d}'
    raw=optional(case/'result.json')
    if not raw:
        return dict(status='IMPLEMENTATION_ERROR',error=slot.get('error','missing canonical case result'),official_success=None) if slot.get('status')=='ERROR' else {}
    row=dict(raw,suite=slot['suite'],seed=slot['seed'],arm=slot['arm'],case=str(case))
    agent=optional(case/'evidence/recovery_agent/agent_result.json')
    life=rows(case/'evidence/recovery_agent/agent_lifecycle.jsonl')
    entered=next((r for r in life if r.get('event')=='AGENT_ENTER'),None)
    armed=any(r.get('event')=='AGENT_ARMED' for r in life)
    manifest=optional(case/'evidence/live_environment.json') or optional(case/'evidence/clean_environment.json')
    missing='terminal_recovery_agent_enabled' not in manifest
    terminal_enabled=armed if missing else bool(manifest['terminal_recovery_agent_enabled'])
    flags=[bool(manifest.get(k)) for k in ('original_guardian_enabled','collision_recovery_enabled')]+[terminal_enabled]
    expected=[slot['arm']=='guardian']*3
    row.update(terminal_agent_entered=entered is not None,terminal_agent_result=agent,
        terminal_agent_start_step=entered.get('physical_steps') if entered else None,
        terminal_agent_steps=agent.get('physical_steps',0),old_rpc_rejected=sum(r.get('event')=='OLD_RPC_REJECTED' for r in life),
        actual_guardian_switches=flags,terminal_enable_evidence='AGENT_ARMED lifecycle' if missing and armed else 'environment manifest',
        final_manifest_field_reconciled=bool(missing and armed),normalization_version=2)
    if flags!=expected:row.update(status='IMPLEMENTATION_ERROR',error='Guardian switch mismatch: '+str(flags))
    if agent.get('execution_status') in ('agent_error','infrastructure_error'):
        row.update(status=agent['execution_status'].upper(),error=agent.get('reason'))
    elif flags==expected and raw.get('status')=='ERROR' and raw.get('official_success') is False and not raw.get('artifact_error') and not (raw.get('process') or {}).get('timed_out'):
        evidence=model_image_path_errors(case,raw.get('agent_errors'))
        if evidence:row.update(status='MODEL_TOOL_ERROR',raw_runner_status=raw['status'],model_tool_error_evidence=evidence)
    metrics=optional(case/'full_case_metrics.json').get('metrics')
    row['metrics']=metrics or collect(case)
    return apply_terminal_execution(case, row)


def main(args):
    root=args.out.resolve();code=args.code.resolve()
    if args.background:
        with (root/'report_reconcile.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--out',str(root),'--code',str(code)],
                cwd=code,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        sys.path.insert(0,str(code));import run
        from collision_guardian.jobs import process_identity
        (root/'report_job.json').write_text(json.dumps(process_identity(p.pid),indent=2))
        print('REPORT_PID',p.pid);return
    sys.path[:0]=[str(code),str(code/'benchmark')]
    spec=importlib.util.spec_from_file_location('frozen_matrix_report',code/'benchmark/full_matrix.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.result_for=canonical_result
    module.valid=scoreable
    original_md=module.atomic_md;original_json=module.write_json
    def markdown(path,text):
        name=path.name
        if name in ('PROGRESS.md','REPORT.md'):
            path=path.with_name('LIVE_'+name)
            text+='\n报告读取修正：旧环境最终清单会漏掉末级Agent开关字段；仅在字段缺失且存在AGENT_ARMED日志时，使用实际运行证据恢复该字段。显式false不覆盖，其他运行错误不豁免。原始结果和旧报告均保留；冻结执行代码、动作、预算和调度不变。\n'
            text+='\n主模型请求错误图片路径、且对应实际图片确实存在时，保留输入和文件证据，记为MODEL_TOOL_ERROR策略失败并计入任务失败。服务故障、实现异常及真实缺失图片不按此规则豁免。\n'
        original_md(path,text)
    def write(path,data,**kw):
        if Path(path)==root/'matrix_state.json':path=root/'LIVE_STATE.json'
        return original_json(path,data,**kw)
    module.atomic_md=markdown;module.write_json=write
    patch=dict(reason='finalizer drops newly added Agent switch metadata',evidence='AGENT_ARMED lifecycle marker',
        physical_execution_changed=False,raw_results_preserved=True,explicit_false_never_overridden=True,
        report_code=str(Path(__file__).resolve()),report_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    original_json(root/'REPORT_RECONCILIATION.json',patch)
    while True:
        state=optional(root/'matrix_state.json');manifest=optional(root/'MANIFEST.json')
        if state.get('slots'):
            slots=[{k:v for k,v in s.items() if k not in ('result','label')} for s in state['slots']]
            corrected=[]
            for s in slots:
                row=canonical_result(root,s)
                if row:
                    s['status']='DONE' if module.valid(row) else 'ERROR'
                    if row.get('final_manifest_field_reconciled'):corrected.append(dict(suite=s['suite'],task=s['task'],seed=s['seed'],arm=s['arm']))
            status=manifest.get('status',state.get('status','RUNNING'))
            if status in ('COMPLETE','COMPLETE_WITH_ERRORS'):
                status='COMPLETE' if all(s['status']=='DONE' for s in slots) and not manifest.get('gif_errors') else 'COMPLETE_WITH_ERRORS'
            module.publish(root,slots,status,state.get('active',{}))
            if status=='COMPLETE' and optional(root/'LIVE_STATE.json').get('pair_errors'):
                module.publish(root,slots,'COMPLETE_WITH_ERRORS',state.get('active',{}))
            original_json(root/'reconciled_cases.json',dict(cases=corrected,count=len(corrected)))
        if manifest.get('finished_at') or manifest.get('status') in ('COMPLETE','COMPLETE_WITH_ERRORS','ERROR'):break
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Reconcile final manifest metadata using recorded runtime lifecycle proof.\n\nDoes not change, stop, restart or reschedule any episode. The frozen native\nfinalizer rewrites its manifest from an older dictionary and omits the new\nAgent field. Missing metadata is distinct from an explicitly false switch.\n');p.add_argument('--out',type=Path,required=True);p.add_argument('--code',type=Path,required=True)
    p.add_argument('--background',action='store_true');main(p.parse_args())
