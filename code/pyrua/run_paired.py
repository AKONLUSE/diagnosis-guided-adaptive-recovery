
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from run import ROOT as CODE, REPO, WORK, PYTHON, ROBOSUITE, hashes, load_launcher, analyze_handoff
from collision_guardian.common import read_json, write_json, timestamp
from collision_guardian.jobs import process_identity, identity_alive, terminate_identity, read_jsonl, append_jsonl
from collision_guardian.launcher import Services, runtime_environment

DEFAULT_OUT=CODE/'runs/spatial10_seed51'
PLANNER_ENV=Path(os.environ.get('PYRUA_PLANNER_ENV', CODE/'private/planner.env'))
CALIBRATION=CODE/'config/calibration/c039cf7b44939c69ab41fad648597eb6ae11484df1fd7fa057ed5d8e9b796752.json'
VLA_CHECKPOINT = Path(os.environ.get("PYRUA_VLA_CHECKPOINT", CODE / "runtime/models/pi05-libero"))
SAM3_CHECKPOINT = Path(os.environ.get("PYRUA_SAM3_CHECKPOINT", CODE / "runtime/models/sam3/sam3.pt"))
TASKS=list(range(10))
ARMS=('guardian','control')


def optional_json(path):
    try:return read_json(path)
    except (OSError,ValueError):return {}


def atomic_md(path,text):
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(text);pending.replace(path)


def counters(case):
    path=case/'collision/bridge_goal_guard.jsonl'
    counts=Counter()
    if path.exists():
        with path.open() as stream:
            for line in stream:
                try:row=json.loads(line)
                except ValueError:continue
                if row.get('event')=='BRIDGE_GOAL_GATE_SUPPRESSED_ALARM':
                    counts[row.get('reason','UNKNOWN')]+=1
    return dict(counts)


def progress(root,status):
    states={arm:optional_json(root/arm/'state.json') for arm in ARMS}
    lines=['# Spatial 10任务：Guardian / Control 对比','',
        f'更新时间：{timestamp()}；状态：**{status}**。','',
        '10任务 × seed51 × 两组 = 20次；4个并发槽位：2 Guardian + 2 Control。物理GPU1，共享一套π0.5和SAM3；GLM-5.3-Flash low，在线重新规划，无冻结程序或动作回放。','',
        '两组使用相同插板代码：运输阶段优先，阶段距离判定放宽3cm。Guardian启用Bridge接回、5cm近目标及显式闭爪保护；Control仅插板，所有Guardian关闭并校验实际开关。','']
    error=optional_json(root/'coordinator_error.json')
    if error:lines+=['协调/服务异常：`'+error.get('error_type','UNKNOWN')+'`，'+str(error.get('message') or '详见supervisor.log')+'。','']
    summaries={};all_rows=[];issues=[]
    for arm in ARMS:
        rows={r['task']:r for r in states[arm].get('rows',[])}
        summary=Counter()
        for task in TASKS:
            case=root/arm/'cases'/f'task{task:02d}'
            row=rows.get(task) or optional_json(case/'result.json')
            live=states[arm].get('active',{}).get(str(task),{})
            valid=(row.get('status')=='COMPLETE' and isinstance(row.get('official_success'),bool)
                and not row.get('artifact_error') and not row.get('agent_errors'))
            if valid:label='成功' if row['official_success'] else '失败';summary['valid']+=1;summary['success']+=int(row['official_success'])
            elif row:label='运行异常';summary['error']+=1
            elif case.exists():label='运行中';summary['running']+=1
            else:label='待运行';summary['pending']+=1
            injection=row.get('injection') or live.get('insertion') or {}
            placed=bool(injection.get('placed') or live.get('inserted'))
            contact=injection.get('first_contact_step') is not None or live.get('moving_board_contact_substeps',0)>0
            summary['inserted']+=int(placed);summary['contact']+=int(contact)
            phase={'PRE_GRASP':'抓取前','POST_GRASP':'持物后'}.get(injection.get('phase'),'—')
            if injection.get('status')=='SKIPPED':phase='跳过'
            step=row.get('sim_steps')
            if step is None:
                event=live.get('latest_event') or {}
                step=event.get('native_step_end',event.get('native_step_start','—'))
            guard=counters(case)
            handoff=optional_json(case/'bridge_handoff_analysis.json')
            all_rows.append(dict(arm=arm,task=task,label=label,steps=step,phase=phase,inserted=placed,
                contact=contact,recoveries=row.get('recovery_count',live.get('recovery_count','—')),
                near_suppressed=guard.get('WITHIN_5CM_OF_DECLARED_GOAL',0),handoff=handoff.get('verified',0)))
            if label=='运行异常':
                reason=row.get('error') or row.get('artifact_error') or '; '.join(row.get('agent_errors',[])) or row.get('status')
                issues.append(f'| {arm} task{task} | {str(reason).replace(chr(10)," ").replace("|","/")[:240]} |')
        summaries[arm]=dict(summary)
        lines.append(f'**{arm}**：有效结束 {summary["valid"]}/10，官方成功 {summary["success"]}/{summary["valid"]}；运行异常 {summary["error"]}；运行中 {summary["running"]}；待运行 {summary["pending"]}；已插板 {summary["inserted"]}，有接触 {summary["contact"]}。')
        lines.append('')
    lines+=['|组别|任务|结果|原生步数|插板阶段|已插板|接触|恢复|5cm屏蔽报警样本|主planner接回|',
        '|---|---|---|---:|---|---|---|---:|---:|---:|']
    for r in sorted(all_rows,key=lambda r:(r['task'],r['arm'])):
        lines.append(f'|{r["arm"]}|task{r["task"]}|{r["label"]}|{r["steps"]}|{r["phase"]}|{"是" if r["inserted"] else "否"}|{"有" if r["contact"] else "无"}|{r["recoveries"]}|{r["near_suppressed"]}|{r["handoff"]}|')
    if issues:lines+=['','运行异常单列，不作为有效任务失败率：','','|任务|错误|','|---|---|',*issues]
    lines+=['','插板、接触、绕行/后退和官方任务成功分别统计。5cm计数是被屏蔽的原始报警样本数，不是恢复次数；未知目标不盲目关闭监控。GT只用于私有插板与事后审计，Guardian目标来自公开感知和声明。','',
        '同任务同seed的初始场景、阶段选择和板XY/法向相同；动态插入高度取各组当时EEF高度，在线planner轨迹也可能不同。本轮使用探索性校准，不作为正式benchmark认证。','',
        '[Guardian逐任务报告](guardian/REPORT.md) · [Control逐任务报告](control/REPORT.md) · [完整GIF](GIFS.md) · [运行配置](RUN_PLAN.md) · [源码校验](SOURCE_CHECK.md)','',
        '每20秒刷新本报告，每5分钟保存一份Markdown快照；每个任务结束后导出完整GIF（左主视角、右俯视），保留原视频时长。']
    value=dict(status=status,updated_at=timestamp(),summaries=summaries,rows=all_rows)
    write_json(root/'pair_state.json',value)
    text='\n'.join(lines)+'\n'
    for name in ('REPORT.md','PROGRESS.md'):atomic_md(root/name,text)
    return text


def export_completed_gifs(root):
    
    import imageio.v2 as imageio
    from PIL import Image
    target=root/'gifs';target.mkdir(exist_ok=True)
    lines=['# 完整实验GIF','', '全程视频，4fps预览，保留原时长；左主视角、右俯视。未结束任务暂不列出。','']
    for arm in ARMS:
        for case in sorted((root/arm/'cases').glob('task*')):
            video=case/'evidence/raw_dual.mp4'
            check=optional_json(case/'evidence/video_validation.json')
            result=optional_json(case/'result.json')
            if not result or check.get('status')!='PASS' or not video.exists():continue
            dest=target/f'{arm}_{case.name}.gif';meta_path=dest.with_suffix('.json')
            if not dest.exists():
                reader=imageio.get_reader(video);fps=float(reader.get_meta_data()['fps']);stride=max(1,round(fps/4))
                frames=[];total=0
                try:
                    for i,frame in enumerate(reader):
                        total=i+1
                        if i%stride==0:
                            image=Image.fromarray(frame);image.thumbnail((448,224))
                            frames.append(image.convert('P',palette=Image.Palette.ADAPTIVE,colors=96))
                finally:reader.close()
                if not frames:continue
                durations=[max(10,round(1000*stride/fps))]*len(frames)
                durations[-1]=max(10,round(1000*(total-(len(frames)-1)*stride)/fps))
                pending=dest.with_suffix('.pending')
                frames[0].save(pending,format='GIF',save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False,disposal=2)
                write_json(meta_path,dict(source_frames=total,native_duration_s=total/fps,gif_frames=len(frames)))
                pending.replace(dest)
            info=optional_json(meta_path)
            lines += [f'**{arm} {case.name}** · {info.get("native_duration_s",0):.1f}秒 · 官方结果 {result.get("official_success","—")}','',f'![{arm} {case.name}](gifs/{dest.name})','']
    atomic_md(root/'GIFS.md','\n'.join(lines)+'\n')


def arm_main(args):
    launcher=load_launcher()
    from board_policy import install_launcher,GEOMETRY_POLICY
    install_launcher(launcher,CODE)
    original_spawn=launcher.Services.spawn
    def spawn(services,name,command,**kwargs):
        services.env['COLLISION_GPU_OWNER_DIR']=str(args.out.parent/'gpu_owners')
        if kwargs.get('env') is not None:
            kwargs['env']=dict(kwargs['env'],COLLISION_GPU_OWNER_DIR=services.env['COLLISION_GPU_OWNER_DIR'])
        process=original_spawn(services,name,command,**kwargs)
        append_jsonl(args.out/'env_jobs.jsonl',process_identity(process.pid))
        return process
    launcher.Services.spawn=spawn
    original_run=launcher.run_process
    def run_agent(command,**kwargs):
        from tool_serialization import agent_command
        command=agent_command(command,args.arm)
        if '-m' in command and command[command.index('-m')+1] in ('bridge_agent','control_agent'):
            kwargs['env']=dict(kwargs['env'],PYTHONPATH=str(CODE)+os.pathsep+kwargs['env']['PYTHONPATH'])
        return original_run(command,**kwargs)
    launcher.run_process=run_agent
    original_analyze=launcher.analyze
    def analyze(case):
        result=original_analyze(case);result['bridge']=analyze_handoff(case);return result
    launcher.analyze=analyze
    original_write=launcher.write_json
    def write(path,value,**kwargs):
        if Path(path)==args.out/'MANIFEST.json':
            value=dict(value,geometry_policy=GEOMETRY_POLICY,phase_distance_tolerance_m=.03,
                bridge_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
                bridge_goal_proximity_m=.05 if args.arm=='guardian' else None,
                bridge_closing_gripper_protected=args.arm=='guardian',
                vla_contact_goal_required=args.arm=='guardian',
                insertion_contract='transport-first; distance+3cm >= half-head-width+2cm; pre checks A and B; fixed midpoint/normal; original GT stage, height fitting and no-penetration checks',
                shared_inference_services=True,paired_root=str(args.out.parent))
        return original_write(path,value,**kwargs)
    launcher.write_json=write
    sys.argv=[str(WORK/'scripts/run_online_handoff.py'),'--out',str(args.out),'--suite','libero_spatial',
        '--tasks',*[str(t) for t in getattr(args,'tasks',TASKS)],'--seed','51','--arm',args.arm,
        '--workers',str(getattr(args,'workers',2)),'--gpu','1',
        '--planner-env',str(PLANNER_ENV),'--calibration',str(CALIBRATION),'--robosuite-root',ROBOSUITE,
        '--python',PYTHON,'--board-policy','ab-midpoint-v1','--vla-endpoint',args.vla_endpoint,
        '--sam3-endpoint',args.sam3_endpoint,'--vla-checkpoint',str(VLA_CHECKPOINT),
        '--sam3-checkpoint',str(SAM3_CHECKPOINT)]
    if getattr(args,'all_guardians',False):
        sys.argv.extend(['--all-guardians','--episode-walltime',str(getattr(args,'episode_walltime',3600))])
    if getattr(args,'model',None):
        sys.argv.extend(['--model',args.model])
    launcher.main()


async def probe_glm(env,root):
    os.environ['PYRUA_GLM_HTTP_LOG']=str(root/'glm_preflight_http.jsonl')
    from collision_guardian.glm_transport import install_main_transport
    from pydantic_ai.providers.openai import OpenAIProvider
    install_main_transport()
    async with OpenAIProvider(base_url=env['OPENAI_BASE_URL'],api_key=env['OPENAI_API_KEY']) as provider:
        started=time.monotonic()
        result=await provider.client.chat.completions.create(model='glm-5.3-flash',
            messages=[dict(role='user',content='Reply OK.')],reasoning_effort='low',max_tokens=16)
        if not result.choices:raise RuntimeError('GLM_PREFLIGHT_EMPTY')
        write_json(root/'glm_preflight.json',dict(status='PASS',elapsed_s=time.monotonic()-started,reasoning_effort='low'))


def coordinator(args):
    root=args.out;root.mkdir(parents=True,exist_ok=True)
    if (root/'PAIR_MANIFEST.json').exists():raise RuntimeError('PAIR_ALREADY_EXISTS')
    protected=(REPO,CODE)
    before={str(p):hashes(p) for p in protected};write_json(root/'source_before.json',before)
    manifest=dict(status='STARTING',suite='libero_spatial',tasks=TASKS,seed=51,total_runs=20,
        guardian_workers=2,control_workers=2,physical_gpu=1,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        bridge_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
        bridge_source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE.glob('*.py')},
        supervisor=process_identity(os.getpid()),started_at=timestamp(),formal_benchmark=False)
    write_json(root/'PAIR_MANIFEST.json',manifest,exclusive=True)
    atomic_md(root/'RUN_PLAN.md','\n'.join(['# Spatial10配对在线测试','',
        '20次独立在线运行：task0–9，各seed51，Guardian和Control各一次。固定4个槽位，各组2个，不跨组借用空闲槽位。物理GPU1，CUDA与EGL均绑定GPU1；不使用GPU0。','',
        f'Bridge代码：`{manifest["bridge_source_commit"]}`；主集成工程：`{manifest["source_commit"]}`。','',
        '使用项目原生run_online_handoff启动器、40轮主模型、10000原生步、1000恢复步上限、GLM Flash low和原有120秒读超时/2次重试。Control实际禁用所有Guardian；两组共享同一套π0.5与SAM3服务。原项目源码不改。','',
        '先验证GLM响应与VLA/SAM3真实推理响应。每20秒更新REPORT，每5分钟保存Markdown快照。每个任务结束后导出完整GIF；保留异常结果，不悄悄重试或替换失败任务。','',
        '板宽/厚度/高度及无穿模检查沿用；运输优先，阶段距离容差3cm。近目标保护仅Guardian启用：原始Cartesian目标或公开感知声明的VLA接触TCP目标5cm内和显式闭爪阶段不触发GMO恢复，不使用GT。','',
        '有效任务失败、基础服务错误、未插板和未接触分别统计。两组同seed但在线轨迹不保证相同；插板高度仍由各自触发时的EEF决定。探索性校准不作为正式benchmark认证。',''])+'\n')
    processes={};logs=[];final='INTERRUPTED';last_snapshot=0;exporter=None;export_log=None
    stage={'value':'检查GLM与共享服务'};publish_lock=threading.RLock();stop=threading.Event()
    def publish(status=None):
        nonlocal last_snapshot
        with publish_lock:
            if status is not None:stage['value']=status
            text=progress(root,stage['value'])
            if time.monotonic()-last_snapshot>=300:
                snapshots=root/'snapshots';snapshots.mkdir(exist_ok=True)
                atomic_md(snapshots/(time.strftime('%Y%m%d_%H%M%S')+'.md'),text);last_snapshot=time.monotonic()
    def monitor():
        while not stop.wait(20):
            try:publish()
            except (OSError,ValueError):pass
    publish();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        service_args=SimpleNamespace(gpu=1,planner_env=PLANNER_ENV,robosuite_root=ROBOSUITE,python=PYTHON,
            vla_endpoint=None,sam3_endpoint=None,vla_checkpoint=VLA_CHECKPOINT,sam3_checkpoint=SAM3_CHECKPOINT)
        env=runtime_environment(service_args)
        env.update(COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'),COLLISION_OWNED_GPU_PIDS=str(os.getpid()),HF_HUB_OFFLINE='1')
        
        for key in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY'):
            if key in env:os.environ[key]=env[key]
        asyncio.run(probe_glm(env,root))
        publish('加载共享VLA/SAM3')
        with Services(service_args,env,root/'services') as services:
            services.ensure();services.probe()
            shared_env=dict(services.env,PYTHONPATH=str(CODE)+os.pathsep+services.env['PYTHONPATH'])
            for arm in ARMS:
                arm_out=root/arm;arm_out.mkdir(exist_ok=False)
                log=(arm_out/'supervisor.log').open('x');logs.append(log)
                process=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--out',str(arm_out),
                    '--arm',arm,'--vla-endpoint',services.vla,'--sam3-endpoint',services.sam],
                    cwd=WORK,env=shared_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                processes[arm]=process
                write_json(arm_out/'launch.json',dict(process=process_identity(process.pid),started_at=timestamp()))
            write_json(root/'arm_jobs.json',{a:process_identity(p.pid) for a,p in processes.items()})
            export_log=(root/'gif_export.log').open('a')
            while True:
                running=any(p.poll() is None for p in processes.values())
                publish('RUNNING' if running else '汇总结果')
                if exporter is None or exporter.poll() is not None:
                    exporter=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--out',str(root),'--export-gifs'],
                        cwd=CODE,stdin=subprocess.DEVNULL,stdout=export_log,stderr=subprocess.STDOUT,start_new_session=True)
                if not running:break
                time.sleep(20)
            finished={a:optional_json(root/a/'state.json') for a in ARMS}
            final='COMPLETE' if all(p.returncode==0 and finished[a].get('status')=='COMPLETE' and len(finished[a].get('rows',[]))==10 for a,p in processes.items()) else 'INTERRUPTED'
        if exporter is not None:exporter.wait(timeout=600)
        export_completed_gifs(root)
    except BaseException as exc:
        write_json(root/'coordinator_error.json',dict(error_type=type(exc).__name__,message=str(exc)[:240] if isinstance(exc,RuntimeError) else None,updated_at=timestamp()))
        raise
    finally:
        for p in processes.values():
            if p.poll() is None:
                identity=process_identity(p.pid)
                if identity_alive(identity):terminate_identity(identity)
        if final!='COMPLETE':
            
            for arm in ARMS:
                jobs=read_jsonl(root/arm/'env_jobs.jsonl')
                jobs += [optional_json(p) for p in (root/arm/'cases').glob('*/agent_job.json')]
                for identity in jobs:
                    if identity_alive(identity):terminate_identity(identity)
            if exporter is not None and exporter.poll() is None:terminate_identity(process_identity(exporter.pid))
        for log in logs:log.close()
        if export_log:export_log.close()
        after={str(p):hashes(p) for p in protected};write_json(root/'source_after.json',after)
        lines=['# 原项目源码SHA256核对','']
        for p in protected:
            a,b=before[str(p)],after[str(p)];changed=[n for n in a.keys()|b.keys() if a.get(n)!=b.get(n)]
            lines.append(f'`{p}`：{len(a)}个跟踪文件，变化{len(changed)}个。')
            if changed:lines.append(str(changed))
        atomic_md(root/'SOURCE_CHECK.md','\n\n'.join(lines)+'\n')
        manifest.update(status=final,finished_at=timestamp());write_json(root/'PAIR_MANIFEST.json',manifest)
        stop.set();thread.join(timeout=5);publish(final)


def main():
    parser=argparse.ArgumentParser(description='Run native Spatial tasks with two Guardian and two control slots.')
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--background',action='store_true')
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--vla-endpoint');parser.add_argument('--sam3-endpoint')
    parser.add_argument('--export-gifs',action='store_true')
    args=parser.parse_args();args.out=args.out.resolve()
    if args.export_gifs:export_completed_gifs(args.out);return
    if args.arm:
        if not args.vla_endpoint or not args.sam3_endpoint:parser.error('both shared endpoints required')
        arm_main(args);return
    if args.background:
        args.out.mkdir(parents=True,exist_ok=True)
        if (args.out/'launch.json').exists():raise RuntimeError('PAIR_ALREADY_LAUNCHED')
        with (args.out/'supervisor.log').open('x') as log:
            process=subprocess.Popen([PYTHON,'-B',str(Path(__file__).resolve()),'--out',str(args.out)],cwd=CODE,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(args.out/'launch.json',dict(process=process_identity(process.pid),started_at=timestamp()),exclusive=True)
        print(f'BACKGROUND_PID {process.pid}\nREPORT {args.out/"REPORT.md"}',flush=True);return
    coordinator(args)


if __name__=='__main__':main()
