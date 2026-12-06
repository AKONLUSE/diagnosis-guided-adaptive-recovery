
from collections import Counter
from pathlib import Path
import json,re,time,subprocess
from catalog_plan import ROOT,SUITES
from collision_guardian.common import write_json,timestamp

ARMS=('guardian','control')
RESOURCE_PATTERN=re.compile(r'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|EGL_BAD_ALLOC|MemoryError|cannot allocate memory|Address already in use|rate_limit_exceeded|Too Many Requests',re.I)

def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}

def jsonl(path):
    result=[]
    try:
        with Path(path).open() as stream:
            for line in stream:
                try:result.append(json.loads(line))
                except ValueError:pass
    except OSError:pass
    return result

def atomic_md(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.pending');temporary.write_text(text);temporary.replace(path)

def valid(row):
    return row.get('status')=='COMPLETE' and isinstance(row.get('official_success'),bool) and not row.get('artifact_error') and not row.get('agent_errors')

def slot_key(task,arm):return f'{task["suite"]}__t{task["task"]:02d}__{arm}'

def case_dir(slot,attempt):return Path(attempt['out'])/'cases'/f'task{slot["task"]:02d}'

def profile_mismatch(out):
    for path in Path(out).glob('services/*.log'):
        try:text=path.read_text(errors='replace')
        except OSError:continue
        if 'GMO calibration robot model differs' in text:return True
    return False

class AdoptedProcess:
    
    def __init__(self,identity,out=None):self.identity=identity;self.pid=int(identity['pid']);self.out=Path(out) if out else None
    def poll(self):
        from collision_guardian.jobs import identity_alive
        alive=identity_alive(self.identity)
        if alive:
            try:alive=Path(f'/proc/{self.pid}/stat').read_text().split()[2]!='Z'
            except OSError:alive=False
        if alive:return None
        return 0 if self.out is None or read(self.out/'state.json').get('status')=='COMPLETE' else 1
    @property
    def returncode(self):return self.poll()
    def wait(self,timeout=None):
        deadline=None if timeout is None else time.monotonic()+timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic()>=deadline:raise subprocess.TimeoutExpired(str(self.pid),timeout)
            time.sleep(.1)
        return self.poll()

class Admission:
    def __init__(self):self.limit=4;self.active=Counter();self.events=[]
    def set_limit(self,limit,reason):
        if limit not in (2,3,4):raise ValueError('PER_ARM_LIMIT_MUST_BE_2_3_OR_4')
        self.limit=limit;self.events.append(dict(at=timestamp(),reason=reason,guardian_limit=limit,control_limit=limit,kind='requested_limit'))
    def can_start(self,arm):return self.active[arm]<self.limit
    def start(self,arm):
        if not self.can_start(arm):raise RuntimeError('LANE_LIMIT_EXCEEDED')
        self.active[arm]+=1
    def finish(self,arm):
        if self.active[arm]<=0:raise RuntimeError('UNBALANCED_LANE_FINISH')
        self.active[arm]-=1
    def lower(self,reason):
        if self.limit==2:return False
        self.limit=2;self.events.append(dict(at=timestamp(),reason=reason,guardian_limit=2,control_limit=2))
        return True

def resource_failure(out):
    out=Path(out)
    paths=[out/'supervisor.log',*out.glob('services/*.log'),*out.glob('cases/*/agent_process.log')]
    for path in paths:
        try:
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-200000));text=stream.read().decode(errors='replace')
        except OSError:continue
        match=RESOURCE_PATTERN.search(text)
        if match:return match.group(0)
    return None

def slot_view(slot):
    view={k:slot[k] for k in ('suite','task','arm','key','status','attempts')}
    attempt=slot['attempts'][-1] if slot['attempts'] else None
    row={};active={};frame={};handoff={};guard=Counter()
    if attempt:
        case=case_dir(slot,attempt);row=read(case/'result.json')
        state=read(Path(attempt['out'])/'state.json');active=state.get('active',{}).get(str(slot['task']),{})
        frame=read(case/'evidence/live_frame.json');handoff=read(case/'bridge_handoff_analysis.json')
        for event in jsonl(case/'collision/bridge_goal_guard.jsonl'):
            if event.get('event')=='BRIDGE_GOAL_GATE_SUPPRESSED_ALARM':guard[event.get('reason')]+=1
    injection=row.get('injection') or active.get('insertion') or {}
    label={'PENDING':'待运行','RUNNING':'运行中','RETRY_PENDING':'等待降并发补跑','ERROR':'运行异常'}.get(slot['status'])
    if slot['status']=='DONE':label='成功' if row.get('official_success') else '失败'
    errors=row.get('error') or row.get('artifact_error') or '; '.join(row.get('agent_errors',[]))
    view.update(label=label,valid=slot['status']=='DONE' and valid(row),official_success=row.get('official_success'),
        steps=row.get('sim_steps',frame.get('native_step')),inserted=bool(injection.get('placed') or active.get('inserted')),
        contact=injection.get('first_contact_step') is not None or active.get('moving_board_contact_substeps',0)>0,
        recoveries=row.get('recovery_count',active.get('recovery_count')),phase=injection.get('phase'),
        height_cm=injection['board_size_m'][2]*100 if injection.get('board_size_m') else None,
        handoffs=handoff.get('verified',0),near_suppressed=guard['WITHIN_5CM_OF_DECLARED_GOAL'],
        closing_suppressed=guard['CLOSING_GRIPPER'],error=errors or slot.get('error'),
        control_validated=row.get('control_validation',{}).get('status')=='PASS')
    return view

def publish(slots,gate,status,gpu=None):
    views=[slot_view(s) for s in slots.values()]
    counters={}
    for arm in ARMS:
        selected=[v for v in views if v['arm']==arm]
        counters[arm]=dict(planned=len(selected),valid=sum(v['valid'] for v in selected),
            success=sum(v['valid'] and bool(v['official_success']) for v in selected),
            errors=sum(v['status']=='ERROR' for v in selected),running=sum(v['status']=='RUNNING' for v in selected),
            pending=sum(v['status'] in ('PENDING','RETRY_PENDING') for v in selected),
            inserted=sum(v['inserted'] for v in selected),contact=sum(v['contact'] for v in selected))
    state=dict(status=status,updated_at=timestamp(),planned=len(views),per_arm_limit=gate.limit,
        actual_active=dict(gate.active),resource_events=gate.events,gpu=gpu,counts=counters,rows=views)
    write_json(ROOT/'state.json',state)
    lines=['# Spatial / Goal / Object：seed51抓取搬运对比','',f'更新时间：{state["updated_at"]}；状态：**{status}**。','',
        f'27个任务 × 两组 = 54次。当前并发上限{gate.limit*2}（Guardian {gate.limit} + Control {gate.limit}）；实际运行 G={gate.active["guardian"]}，C={gate.active["control"]}。物理GPU1，共享π0.5/SAM3，GLM-5.3-Flash low。','',
        '板上沿已减回TCP+7cm，下沿请求桌面+1cm；宽20cm、厚3mm，3cm阶段判定容差。Guardian沿用5cm近目标/显式闭爪保护和VLA接回；Control关闭全部Guardian。','',
        '|组别|有效结束|官方成功|运行异常|运行中|待运行|已插板|有接触|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,d in counters.items():lines.append(f'|{arm}|{d["valid"]}/{d["planned"]}|{d["success"]}/{d["valid"]}|{d["errors"]}|{d["running"]}|{d["pending"]}|{d["inserted"]}|{d["contact"]}|')
    lookup={(v['suite'],v['task'],v['arm']):v for v in views}
    for suite in SUITES:
        lines+=['',f'## {suite}','', '|任务|Guardian|Control|G / C原生步数|G / C插板|G / C接触|G恢复事件|G主planner接回|',
            '|---|---|---|---|---|---|---:|---:|']
        for task in sorted({v['task'] for v in views if v['suite']==suite}):
            g,c=(lookup[(suite,task,a)] for a in ARMS)
            yes=lambda v:'是' if v else '否'
            lines.append(f'|task{task}|{g["label"]}|{c["label"]}|{g["steps"] if g["steps"] is not None else "—"} / {c["steps"] if c["steps"] is not None else "—"}|{yes(g["inserted"])} / {yes(c["inserted"])}|{yes(g["contact"])} / {yes(c["contact"])}|{g["recoveries"] if g["recoveries"] is not None else "—"}|{g["handoffs"]}|')
    issues=[v for v in views if v['status']=='ERROR']
    if issues:
        lines+=['','## 运行异常（不混入有效任务失败率）','', '|任务|原因|','|---|---|']
        for v in issues:lines.append(f'|{v["key"]}|{str(v.get("error") or "见该次运行日志").replace("|","/")[:220]}|')
    if gate.events:
        lines+=['','## 并发调整记录','']
        for event in gate.events:lines.append(f'- {event["at"]}：{event["reason"]}；后续上限{event["guardian_limit"]}+{event["control_limit"]}，已有有效运行保留。')
    lines+=['','资源失败的尝试保留，降并发后最多补跑一次；任务有效失败和普通工具/网络错误不会被偷偷替换。各次attempt及结果保存在cases目录。','',
        '校准按机器人模型绑定：Spatial/Goal使用c039模型组，Object使用aee9模型组；沿用已有seed54配置，仅重定位已核验等价的资源路径。','',
        '官方任务成功、插板、实际接触、恢复结果分别统计。动态高度仍取各次触发时EEF，因此同seed两组实际板高可能不同；本轮为探索性测试，使用现有校准并保留原模型一致性检查。GT只用于私有插板与事后审计。','',
        '[任务筛选清单](TASKS.md) · [完整GIF](GIFS.md) · [源码校验](SOURCE_CHECK.md) · [运行计划](RUN_PLAN.md)','',
        '每20秒刷新，每5分钟保存Markdown快照。']
    text='\n'.join(lines)+'\n'
    from unified_stats import write_summary
    summary=write_summary(state,[],ROOT/'infra_retry')
    text=summary+'\n---\n\n'+text
    atomic_md(ROOT/'REPORT.md',text)
    if status in ('COMPLETE','INTERRUPTED'):atomic_md(ROOT/'RESULTS.md',text)
    return text

def export_gifs():
    import imageio.v2 as imageio
    from PIL import Image
    state=read(ROOT/'state.json');target=ROOT/'gifs';target.mkdir(exist_ok=True)
    lines=['# 完整实验GIF','', '全程录像，4fps预览、保留原时长；左主视角、右俯视。未结束或视频校验未通过的尝试暂不列出。','']
    for slot in state.get('rows',[]):
        for index,attempt in enumerate(slot['attempts'],1):
            if attempt.get('returncode') is None:continue
            case=case_dir(slot,attempt);row=read(case/'result.json');check=read(case/'evidence/video_validation.json')
            video=case/'evidence/raw_dual.mp4'
            if not row or check.get('status')!='PASS' or not video.exists():continue
            name=f'{slot["key"]}__a{index:02d}';dest=target/(name+'.gif');meta=dest.with_suffix('.json')
            if not dest.exists():
                reader=imageio.get_reader(video);fps=float(reader.get_meta_data()['fps']);stride=max(1,round(fps/4));images=[];total=0
                try:
                    for i,frame in enumerate(reader):
                        total=i+1
                        if i%stride==0:
                            image=Image.fromarray(frame);image.thumbnail((448,224));images.append(image.convert('P',palette=Image.Palette.ADAPTIVE,colors=96))
                finally:reader.close()
                if not images:continue
                durations=[max(10,round(1000*stride/fps))]*len(images)
                durations[-1]=max(10,round(1000*(total-(len(images)-1)*stride)/fps))
                pending=dest.with_suffix('.pending')
                images[0].save(pending,format='GIF',save_all=True,append_images=images[1:],duration=durations,loop=0,optimize=False,disposal=2)
                write_json(meta,dict(source_frames=total,native_duration_s=total/fps,gif_frames=len(images)));pending.replace(dest)
            info=read(meta);label='运行异常' if not valid(row) else '成功' if row['official_success'] else '失败'
            lines += [f'**{name}：{label}，{info.get("native_duration_s",0):.2f}秒。**','',f'![{name}](gifs/{dest.name})','']
    atomic_md(ROOT/'GIFS.md','\n'.join(lines)+'\n')
