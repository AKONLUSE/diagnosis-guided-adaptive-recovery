




from __future__ import annotations
import argparse
import asyncio
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as NS

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
sys.path.insert(0,str(CODE/'benchmark'))
import run as native
import run_paired as bridge
from full_metrics import collect as collect_metrics,rows as tolerant_rows
from collision_guardian.common import read_json,write_json,timestamp,Case
from collision_guardian.jobs import process_identity,identity_alive,terminate_identity,read_jsonl
from collision_guardian.launcher import Services,runtime_environment

SUITES=('libero_spatial','libero_object','libero_goal')
SEEDS=(51,52,53)
ARMS=('control','guardian')
MODEL='openai-chat:deepseek-flash'
NONTHINKING_ENV=dict(RPENT_DEEPSEEK_THINKING='disabled',RPENT_MODEL_REASONING_EFFORT='none',
    BRIDGE_AGENT_THINKING_MODE='disabled',BRIDGE_AGENT_REASONING_EFFORT='none')


def optional(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}


def atomic_md(path,text):
    pending=path.with_suffix('.md.pending');pending.write_text(text);pending.replace(path)


def source_hashes():
    files={}
    for folder in (CODE,CODE/'benchmark',CODE/'config',CODE/'runtime',CODE/'guardian_runtime'):
        iterator=folder.glob('*') if folder==CODE else folder.rglob('*')
        for p in iterator:
            if p.is_file() and p.suffix in ('.py','.json','.yaml','.yml','.sh','.md') and '__pycache__' not in p.parts:
                files[str(p.relative_to(CODE))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return files


def calibration_for(suite):
    name=('aee92ad5eaa0d1587267504d9f24e61d1ef7c259ebea4e3fa0de90e33fe52c61' if suite=='libero_object'
          else 'c039cf7b44939c69ab41fad648597eb6ae11484df1fd7fa057ed5d8e9b796752')
    profile=CODE/'config/calibration'/(name+'.json');data=read_json(profile)
    if data['backend']!='pyrua-rpent' or hashlib.sha256(data['nominal_xml'].encode()).hexdigest()!=data['nominal_sha256']:
        raise ValueError('NATIVE_PROFILE_INTEGRITY_FAILED')
    return profile


def case_run(args):
    launcher=native.load_launcher()
    from board_policy import install_launcher
    install_launcher(launcher,CODE)
    if getattr(args,'disturbance',None):
        from collision_protocol import install_launcher as install_unified_protocol
        install_unified_protocol(launcher,CODE)
    original_spawn=launcher.Services.spawn
    deadline=time.time()+3600
    shared_owner_dir=os.environ.get('COLLISION_GPU_OWNER_DIR')
    shared_gpu_pids=os.environ.get('COLLISION_OWNED_GPU_PIDS','')
    def spawn(services,name,command,**kwargs):
        command=list(command);env=dict(kwargs.get('env') or services.env)
        if shared_owner_dir:
            
            
            services.env['COLLISION_GPU_OWNER_DIR']=shared_owner_dir
            env['COLLISION_GPU_OWNER_DIR']=shared_owner_dir
            owners=','.join(sorted(set(filter(None,(shared_gpu_pids+','+services.env.get('COLLISION_OWNED_GPU_PIDS','')).split(',')))))
            services.env['COLLISION_OWNED_GPU_PIDS']=owners
            env['COLLISION_OWNED_GPU_PIDS']=owners
        env.update(NONTHINKING_ENV)
        env.update(PYTHONPATH=os.pathsep.join([str(CODE),str(CODE/'runtime'),env['PYTHONPATH']]),
            PYRUA_RECOVERY_AGENT='1' if args.arm=='guardian' else '0',
            PYRUA_EPISODE_DEADLINE=str(deadline),PYRUA_SHARED_VLA_ENDPOINT=args.vla_endpoint)
        if '-m' in command and command[command.index('-m')+1]=='collision_guardian.env_server':
            command[command.index('-m')+1]='bridge_env'
            if args.arm=='guardian':
                env.update(BRIDGE_AGENT_BASE_URL=env['OPENAI_BASE_URL'],BRIDGE_AGENT_API_KEY=env['OPENAI_API_KEY'],
                    BRIDGE_AGENT_MODEL='deepseek-flash',AGENT_SAM3_URL=args.sam3_endpoint,
                    BRIDGE_AGENT_THINKING_MODE='disabled',BRIDGE_AGENT_REASONING_EFFORT='none',
                    BRIDGE_AGENT_MAX_TOKENS='16384')
        kwargs['env']=env
        process=original_spawn(services,name,command,**kwargs)
        with (args.out/'environment_jobs.jsonl').open('a') as f:f.write(json.dumps(process_identity(process.pid))+'\n')
        return process
    launcher.Services.spawn=spawn
    original_run=launcher.run_process
    def run_agent(command,**kwargs):
        command=list(command);env=dict(kwargs['env'])
        env.update(NONTHINKING_ENV)
        env.update(PYTHONPATH=os.pathsep.join([str(CODE),str(CODE/'runtime'),env['PYTHONPATH']]),
                   PYRUA_RECOVERY_AGENT='1' if args.arm=='guardian' else '0')
        from tool_serialization import agent_command
        command=agent_command(command,args.arm)
        kwargs['env']=env
        return original_run(command,**kwargs)
    launcher.run_process=run_agent
    profile=calibration_for(args.suite)
    sys.argv=[str(native.WORK/'scripts/run_online_handoff.py'),'--out',str(args.out),
        '--suite',args.suite,'--tasks',str(args.task),'--seed',str(args.seed),'--arm',args.arm,
        '--workers','1','--gpu',str(getattr(args, 'gpu', 1)),'--planner-env',str(args.planner_env),
        '--calibration',str(profile),'--robosuite-root',native.ROBOSUITE,'--python',native.PYTHON,
        '--model',MODEL,'--all-guardians','--episode-walltime','3600','--board-policy',('clean' if getattr(args,'clean',False) else 'ab-midpoint-v1'),
        '--vla-endpoint',args.vla_endpoint,'--sam3-endpoint',args.sam3_endpoint,
        '--vla-checkpoint','/disk/shepherd/.models/pi05-libero','--sam3-checkpoint','/disk/shepherd/.models/sam3/sam3.pt']
    if getattr(args, 'disturbance', None):
        sys.argv[sys.argv.index('--board-policy') + 1] = 'unified'
        sys.argv.extend(['--disturbance-kind', args.disturbance, '--disturbance-seed', str(args.disturbance_seed)])
    launcher.main()


def case_path(root,slot):
    return root/'cases'/f'{slot["suite"]}__t{slot["task"]:02d}__s{slot["seed"]}'/slot['arm']


def result_for(root,slot):
    
    
    from full_reconcile import canonical_result
    case=case_path(root,slot)/'cases'/f'task{slot["task"]:02d}'
    row=canonical_result(root,slot)
    if not row:return row
    write_json(case/'full_case_metrics.json',row)
    return row


def valid(row):
    from full_reconcile import scoreable
    return scoreable(row)


def publish(root,slots,state,active):
    seeds=optional(root/'task_manifest.json').get('seeds',SEEDS)
    pairs_planned=30*len(seeds);arm_planned=len(slots)//2
    rows=[];counts={a:Counter() for a in ARMS}
    for s in slots:
        row=result_for(root,s);label=s['status']
        if row:
            label=('成功' if row['official_success'] else '失败') if valid(row) else '异常'
            if valid(row):counts[s['arm']]['valid']+=1;counts[s['arm']]['success']+=int(row['official_success'])
            else:counts[s['arm']]['invalid']+=1
            counts[s['arm']]['takeovers']+=int(row.get('terminal_agent_entered',False))
        elif label=='RUNNING':counts[s['arm']]['running']+=1
        rows.append(dict(**s,result=row,label=label))
    paired=[];pair_errors=[]
    for suite in SUITES:
        for task in range(10):
            for seed in seeds:
                pair=[r['result'] for r in rows if (r['suite'],r['task'],r['seed'])==(suite,task,seed)]
                if len(pair)==2 and all(valid(r) for r in pair):
                    fingerprints=[(r.get('metrics') or {}).get('initial_fingerprint') for r in pair]
                    if all(fingerprints) and fingerprints[0]==fingerprints[1]:paired.append(pair)
                    else:pair_errors.append(dict(suite=suite,task=task,seed=seed,reason='INITIAL_STATE_MISMATCH_OR_MISSING'))
    lines=['# PyRUA 全功能：三套任务对照，thinking关闭','',f'更新时间：{timestamp()}；状态：**{state}**。','',
        f'30任务 × seeds {"/".join(map(str,seeds))} × Control/Guardian = **{len(slots)}回合**；6个并发槽位（3+3），物理GPU1。',
        '原生 RPent/PyRUA 工具和技能入口；Guardian组开启原Guardian、Collision、ZIP末级recovery_agent；Control全部关闭。',
        'DeepSeek Flash；主planner、Collision、末级Agent均显式thinking=disabled、reasoning_effort=none。',
        '10000总步、旧恢复1000步事务上限、150完成预留；40轮主planner、末级32轮；3600秒/回合。',
        'Collision使用原工具包络，忽略持物；没有42cm球。任务、物理、原持物算法和官方成功判定保持原版。',
        '固定场景为当前AB中点插板策略；不支持插板的任务仍执行，实际未施加干扰的回合单列。此为探索性校准实验。','']
    for arm in ARMS:
        c=counts[arm];finished=[r['result'] for r in rows if r['arm']==arm and r['result']]
        injected=sum(bool((r.get('injection') or {}).get('placed')) for r in finished)
        takeover_success=sum(bool(r.get('terminal_agent_entered') and r.get('official_success')) for r in finished if valid(r))
        official=[r for r in finished if isinstance(r.get('official_success'),bool)]
        raw_success=sum(r['official_success'] for r in official)
        lines += [f'**{arm}**：已结束{len(official)}/{arm_planned}，官方成功{raw_success}/{len(official)}（异常未成功保留在分母）；有效{c["valid"]}，异常{c["invalid"]}；运行中{c["running"]}；末级接管{c["takeovers"]}（接管后官方成功{takeover_success}）；实际插板{injected}。','']
    lines += [f'有效配对 **{len(paired)}/{pairs_planned}**；只在同任务同seed两组均有效时纳入下方配对表，整体官方结果以上述全量分母为准。','',
        '|套件|任务|seed|组别|状态|物理步|插板|末级接管|证据|', '|---|---:|---:|---|---|---:|---|---|---|']
    for r in rows:
        x=r['result'];inject=x.get('injection') or {};case=case_path(root,r)/'cases'/f'task{r["task"]:02d}'
        steps=x.get('sim_steps','—')
        lines.append(f'|{r["suite"]}|{r["task"]}|{r["seed"]}|{r["arm"]}|{r["label"]}|{steps}|{"是" if inject.get("placed") else "否" if x else "—"}|{"是" if x.get("terminal_agent_entered") else "否" if x else "—"}|[记录]({case.relative_to(root)})|')
    issues=[r for r in rows if r['result'] and not valid(r['result'])]
    if issues:
        lines+=['','异常详情：','']
        for r in issues:
            x=r['result'];message=x.get('error') or x.get('artifact_error') or x.get('agent_errors') or x['status']
            lines.append(f'- {r["suite"]}/task{r["task"]}/seed{r["seed"]}/{r["arm"]}: {message}')
    if pair_errors:lines+=['','初态配对错误：'+str(pair_errors)]
    lines+=['','|套件|有效配对|Control成功|Guardian成功|','|---|---:|---:|---:|']
    for suite in SUITES:
        matched=[p for p in paired if p[0]['suite']==suite]
        success={a:sum(r['official_success'] for p in matched for r in p if r['arm']==a) for a in ARMS}
        lines.append(f'|{suite}|{len(matched)}|{success["control"]}|{success["guardian"]}|')
    lines+=['','模型用量只汇总服务实际报告的tokens；缺失不估算。','',
        '|组别|模型角色|API响应/调用|模型等待秒|输入tokens|输出tokens|缓存输入tokens|','|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for role in ('main','collision','terminal'):
            values=[r['result'].get('metrics',{}).get(role,{}) for r in rows if r['arm']==arm and r['result']]
            calls=sum(v.get('api_responses',v.get('api_calls',v.get('api_rounds',0))) for v in values)
            usage={k:sum(v.get('usage',{}).get(k,0) for v in values) for k in ('input_tokens','output_tokens','cached_input_tokens')}
            wait=sum(v.get('model_wait_s',0.) for v in values)
            lines.append(f'|{arm}|{role}|{calls}|{wait:.1f}|{usage["input_tokens"]}|{usage["output_tokens"]}|{usage["cached_input_tokens"]}|')
    lines+=['','[运行计划](RUN_PLAN.md) · [GIF索引](GIFS.md) · [任务清单](TASKS.md) · [冻结源码摘要](source_manifest.json)','',
        '异常回合不静默归入普通失败。末级完整结束仍以官方结果计成败；未自然接管表示未覆盖，禁止人为压缩前级预算来补覆盖。']
    text='\n'.join(lines)+'\n'
    atomic_md(root/'PROGRESS.md',text);atomic_md(root/'REPORT.md',text)
    write_json(root/'matrix_state.json',dict(status=state,updated_at=timestamp(),active=active,counts={k:dict(v) for k,v in counts.items()},valid_pairs=len(paired),pair_errors=pair_errors,slots=rows))


def export_gif(root,slot):
    case=case_path(root,slot)/'cases'/f'task{slot["task"]:02d}'
    video=case/'evidence/episode.mp4'
    if not video.exists():
        choices=list((case/'evidence').glob('*.mp4'))
        video=choices[0] if choices else video
    if not video.exists() or optional(case/'evidence/video_validation.json').get('status')!='PASS':return
    dest=root/'gifs'/f'{slot["suite"]}_t{slot["task"]:02d}_s{slot["seed"]}_{slot["arm"]}.gif'
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():return
    import imageio.v2 as imageio
    from PIL import Image
    reader=imageio.get_reader(video);fps=float(reader.get_meta_data()['fps']);stride=max(1,round(fps/4));frames=[];total=0
    try:
        for i,frame in enumerate(reader):
            total=i+1
            if i%stride==0:
                im=Image.fromarray(frame);im.thumbnail((448,224));frames.append(im.convert('P',palette=Image.Palette.ADAPTIVE,colors=96))
    finally:reader.close()
    if frames:
        durations=[max(10,round(1000*stride/fps))]*len(frames)
        durations[-1]=max(10,round(1000*(total-(len(frames)-1)*stride)/fps))
        pending=dest.with_suffix('.pending');frames[0].save(pending,format='GIF',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False,disposal=2);pending.replace(dest)
    atomic_md(root/'GIFS.md','# 完整GIF\n\n'+'\n'.join(f'- [{p.stem}]({p.relative_to(root)})' for p in sorted((root/'gifs').glob('*.gif')))+'\n')


def main(args):
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.background:
        command=[native.PYTHON,'-B',str(Path(__file__).resolve()),'--out',str(root),'--planner-env',str(args.planner_env.resolve()),'--seeds',*map(str,args.seeds)]
        with (root/'supervisor.log').open('x') as log:
            process=subprocess.Popen(command,cwd=CODE,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(root/'launch.json',process_identity(process.pid));print('BACKGROUND_PID',process.pid,flush=True);print('REPORT',root/'PROGRESS.md',flush=True);return
    if (root/'MANIFEST.json').exists():raise ValueError('fresh matrix output required')
    source=source_hashes();write_json(root/'source_manifest.json',source)
    from collision_guardian.cli import catalog
    tasks=[]
    for suite in SUITES:
        for task in range(10):
            _,cfg=catalog(Case(suite,task,51,700))
            tasks.append(dict(suite=suite,task=task,language=cfg['libero']['language']))
    slots=[dict(suite=suite,task=task,seed=seed,arm=arm,status='PENDING') for seed in args.seeds for task in range(10) for suite in SUITES for arm in ARMS]
    planned=60*len(args.seeds)
    assert len(slots)==planned
    write_json(root/'task_manifest.json',dict(tasks=tasks,seeds=args.seeds,slots=slots,planned=planned,thinking='disabled'))
    (root/'TASKS.md').write_text('# 全部30个官方任务\n\n|套件|任务|描述|\n|---|---:|---|\n'+'\n'.join(f'|{r["suite"]}|{r["task"]}|{r["language"]}|' for r in tasks)+'\n')
    (root/'RUN_PLAN.md').write_text('''# 固定运行条件

LIBERO Spatial/Object/Goal 每套全部10任务；seed51、52、53；两组共180回合。6个回合槽位：Control与Guardian各3个；共享GPU1上的π0.5和SAM3。禁止GPU0。主模型、Collision与末级Agent均为DeepSeek Flash。

每回合沿用项目自有run_online_handoff.py -> guardian_collision_rpent -> rpent.cli.main官方原生链，保留全部工具、技能、物理控制器与成功判定。适配层只在原恢复链明确失败后，事务退出、环境可执行、剩余至少230步时单向交接ZIP末级Agent；之后旧Guardian RPC与动作被拒绝，环境证据和官方判定继续。Control不开启任一恢复模块。

10000总物理步；旧恢复事务上限1000步、最多2次Collision恢复；150步完成预留包含在总预算中。主planner40轮；末级32轮，每段12物理命令，45秒代码时限；墙钟3600秒。接管不补步；图像、模型等待与反馈不推进物理步。使用各套件原生模型对应校准。

两组AB中点插板配置、任务初态种子和干扰种子700相同；插入时机/高度随各自实际轨迹变化。未施加插板单列；非取放任务不删除。Collision保持原工具包络并忽略持物；原Guardian持物算法保持原样。

冻结完整当前有效源码，含未提交内容及新Agent经验库。源码快照不含凭据；项目私有配置由协调器读取，末级模型请求由环境进程执行。每回合保留原视频、GIF、模型轨迹、预算、交接和官方结果。有效配对单独统计，基础设施异常与实现错误单列，不与历史成绩混算。
'''.replace('seed51、52、53','seed'+','.join(map(str,args.seeds))).replace('180回合',str(planned)+'回合')+'\n三处模型调用均关闭thinking；本轮不修改其他物理或恢复策略。\n')
    manifest=dict(status='PREFLIGHT',started_at=timestamp(),planned=planned,seeds=args.seeds,thinking='disabled',workers=6,physical_gpu=1,code=str(CODE),model=MODEL,terminal_recovery_agent=True,source_digest=hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest(),supervisor=process_identity(os.getpid()))
    write_json(root/'MANIFEST.json',manifest)
    publish(root,slots,'预检模型、服务与冻结版本',{})
    service_args=NS(gpu=1,planner_env=args.planner_env,robosuite_root=native.ROBOSUITE,python=native.PYTHON,
        vla_endpoint=None,sam3_endpoint=None,vla_checkpoint=Path('/disk/shepherd/.models/pi05-libero'),sam3_checkpoint=Path('/disk/shepherd/.models/sam3/sam3.pt'))
    active={};queues={a:deque(i for i,s in enumerate(slots) if s['arm']==a) for a in ARMS}
    export_queue=deque();exporter=None;export_index=None;export_log=None;export_errors=[]
    try:
        env=runtime_environment(service_args)
        env.update(NONTHINKING_ENV)
        env.update(COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'),COLLISION_OWNED_GPU_PIDS=str(os.getpid()),HF_HUB_OFFLINE='1',
            PYTHONPATH=os.pathsep.join([str(CODE),str(CODE/'runtime'),env['PYTHONPATH']]),
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        for k in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY'):
            if k in env:os.environ[k]=env[k]
        from run_spatial_subset import probe_model
        asyncio.run(probe_model(env,root,MODEL))
        export_log=(root/'gif_export.log').open('x')
        with Services(service_args,env,root/'services') as services:
            services.ensure();services.probe()
            terminal_env=dict(env,BRIDGE_AGENT_BASE_URL=env['OPENAI_BASE_URL'],BRIDGE_AGENT_API_KEY=env['OPENAI_API_KEY'],
                BRIDGE_AGENT_MODEL='deepseek-flash',AGENT_SAM3_URL=services.sam,
                BRIDGE_AGENT_THINKING_MODE='disabled',BRIDGE_AGENT_REASONING_EFFORT='none',BRIDGE_AGENT_MAX_TOKENS='16384')
            
            probe_command=[native.PYTHON,'-B',str(Path(__file__).resolve()),'--probe-agent','--out',str(root),'--planner-env',str(args.planner_env)]
            subprocess.run(probe_command,cwd=CODE,env=terminal_env,check=True,timeout=180)
            shared_env=dict(services.env,PYTHONPATH=env['PYTHONPATH'],PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            manifest['status']='RUNNING';write_json(root/'MANIFEST.json',manifest)
            while active or any(queues.values()) or export_queue or exporter is not None:
                if any(p.poll() is not None for p in services.processes):
                    raise RuntimeError('SHARED_INFERENCE_SERVICE_EXITED; no restart or model fallback')
                for i,job in list(active.items()):
                    rc=job['process'].poll()
                    if rc is None:continue
                    job['log'].close();slot=slots[i];row=result_for(root,slot)
                    slot.update(status='DONE' if valid(row) else 'ERROR',returncode=rc,finished_at=timestamp())
                    if not row:
                        slot['error']='case_runner failed before canonical result'
                    export_queue.append(i)
                    del active[i]
                for arm in ARMS:
                    while queues[arm] and sum(slots[i]['arm']==arm for i in active)<3:
                        if source_hashes()!=source:raise RuntimeError('FROZEN_CODE_CHANGED')
                        i=queues[arm].popleft();s=slots[i];out=case_path(root,s);out.mkdir(parents=True,exist_ok=False)
                        cmd=[native.PYTHON,'-B',str(Path(__file__).resolve()),'--case','--suite',s['suite'],'--task',str(s['task']),'--seed',str(s['seed']),'--arm',s['arm'],'--out',str(out),'--planner-env',str(args.planner_env),'--vla-endpoint',services.vla,'--sam3-endpoint',services.sam]
                        log=(out/'supervisor.log').open('x');p=subprocess.Popen(cmd,cwd=CODE,env=shared_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        s.update(status='RUNNING',started_at=timestamp(),process=process_identity(p.pid));write_json(out/'case_job.json',s['process']);active[i]=dict(process=p,log=log)
                if exporter is not None and exporter.poll() is not None:
                    if exporter.returncode!=0:export_errors.append(dict(slot=export_index,returncode=exporter.returncode))
                    exporter=None;export_index=None
                if exporter is None and export_queue:
                    export_index=export_queue.popleft()
                    exporter=subprocess.Popen([native.PYTHON,'-B',str(Path(__file__).resolve()),'--export-one',str(export_index),'--out',str(root)],cwd=CODE,env=shared_env,stdin=subprocess.DEVNULL,stdout=export_log,stderr=subprocess.STDOUT,start_new_session=True)
                publish(root,slots,'RUNNING',{str(i):slots[i] for i in active})
                manifest['gif_errors']=export_errors
                write_json(root/'MANIFEST.json',manifest)
                time.sleep(10)
        manifest['status']='COMPLETE_WITH_ERRORS' if any(s['status']=='ERROR' for s in slots) or export_errors else 'COMPLETE'
        if optional(root/'matrix_state.json').get('pair_errors'):manifest['status']='COMPLETE_WITH_ERRORS'
    except BaseException as exc:
        manifest.update(status='ERROR',error_type=type(exc).__name__)
        raise
    finally:
        if exporter is not None and exporter.poll() is None:terminate_identity(process_identity(exporter.pid))
        if export_log is not None:export_log.close()
        for job in active.values():
            slot=next(s for s in slots if s.get('process',{}).get('pid')==job['process'].pid)
            slot.update(status='ERROR',error='matrix interrupted before case completion')
            
            
            out=case_path(root,slot);case=out/'cases'/f'task{slot["task"]:02d}'
            for ident in [optional(case/'agent_job.json'),*tolerant_rows(out/'environment_jobs.jsonl')]:
                if identity_alive(ident):terminate_identity(ident)
            ident=process_identity(job['process'].pid)
            if identity_alive(ident):terminate_identity(ident)
            job['log'].close()
        manifest.update(finished_at=timestamp(),changed_sources=source_hashes()!=source)
        write_json(root/'MANIFEST.json',manifest);publish(root,slots,manifest['status'],{})


def probe_agent(args):
    sys.path.insert(0,str(CODE/'runtime'))
    from recovery_agent.configuration import settings,deadline_scope,request_options
    from recovery_agent.http_requests import request_json
    from PIL import Image
    import base64,io,urllib.request
    b=io.BytesIO();Image.new('RGB',(64,64),(0,220,0)).save(b,format='PNG');encoded=base64.b64encode(b.getvalue()).decode()
    base,key,model=settings()
    body=dict(model=model,messages=[dict(role='user',content=[dict(type='text',text='Inspect the image. Return JSON {"color":"green"} with the actual color.'),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+encoded))])],response_format=dict(type='json_object'),max_tokens=2048)
    body=request_options(body,'planning')
    with deadline_scope(time.time()+150):
        req=urllib.request.Request(base+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        response=request_json(req,role='main',log_path=args.out/'agent_preflight_http.jsonl')
    assert json.loads(response['choices'][0]['message']['content'])['color']=='green'
    assert not response.get('stream_metadata',{}).get('reasoning_chars'), 'THINKING_DISABLED_NOT_HONORED'
    write_json(args.out/'agent_preflight.json',dict(status='PASS',model=model,vision_json=True,usage=response.get('usage'),thinking=body.get('thinking'),reasoning_effort=body.get('reasoning_effort'),stream_metadata=response.get('stream_metadata')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description='All 30 official tasks x seeds 51/52/53 x Control/Guardian; six slots.\n\nEach episode uses the existing pinned native PyRUA project launcher. This file\nonly schedules cases, enables the optional terminal Agent and records evidence.\n')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--planner-env',type=Path,default=CODE/'private/deepseek.env')
    p.add_argument('--background',action='store_true');p.add_argument('--case',action='store_true');p.add_argument('--probe-agent',action='store_true');p.add_argument('--export-one',type=int)
    p.add_argument('--suite',choices=SUITES);p.add_argument('--task',type=int);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--arm',choices=ARMS)
    p.add_argument('--vla-endpoint');p.add_argument('--sam3-endpoint')
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=list(SEEDS))
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds):p.error('seeds must be unique')
    if args.case:case_run(args)
    elif args.probe_agent:probe_agent(args)
    elif args.export_one is not None:
        slots=read_json(args.out/'task_manifest.json')['slots'];export_gif(args.out,slots[args.export_one])
    else:main(args)
