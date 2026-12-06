
from pathlib import Path
import hashlib,importlib.util,json,os,sys

SCRIPTS=Path(__file__).resolve().parent
CODE=SCRIPTS.parent
ROOT=Path(os.environ.get('COLLISION_BENCHMARK_OUT',str(CODE/'runs/three_suites_seed51'))).resolve()
sys.path.insert(0,str(CODE))
import run as pinned
from collision_guardian.common import Case,write_json

SUITES=('libero_spatial','libero_goal','libero_object')

def movable_goals(node,objects):
    found=[]
    if isinstance(node,(list,tuple)):
        if len(node)>=3 and isinstance(node[0],str) and node[0].lower() in ('on','in') and node[1] in objects:
            found.append(list(node))
        for value in node:found.extend(movable_goals(value,objects))
    return found

def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'admission_config.json').exists():
        write_json(ROOT/'admission_config.json',dict(revision=1,per_arm_limit=3,reason='Collision Final：3 Guardian + 3 Control'))
    for key in ('CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID'):
        if os.environ.get(key) and any(v.strip()=='0' for v in os.environ[key].split(',')):
            raise ValueError('GPU0_RESERVED')
        os.environ.setdefault(key,'1')
    from collision_guardian.cli import catalog
    path=pinned.REPO/'vendor/libero/libero/envs/bddl_utils.py'
    spec=importlib.util.spec_from_file_location('official_bddl_parser',path)
    parser=importlib.util.module_from_spec(spec);spec.loader.exec_module(parser)
    records=[]
    for suite in SUITES:
        for task in range(10):
            _,config=catalog(Case(suite,task,51,700));cfg=config['libero']
            problem=parser.robosuite_parse_problem(cfg['bddl_file'])
            objects={name for values in problem['objects'].values() for name in values}
            goals=movable_goals(problem.get('goal_state'),objects)
            language=cfg['language'];push=language.lower().strip().startswith('push ')
            selected=bool(goals) and not push
            records.append(dict(suite=suite,task=task,seed=51,selected=selected,language=language,
                goal=problem.get('goal_state'),movable_transfer_goals=goals,
                bddl=cfg['bddl_file'],bddl_sha256=hashlib.sha256(Path(cfg['bddl_file']).read_bytes()).hexdigest(),
                reason='GRASP_AND_PLACE' if selected else 'PUSH_ONLY' if push else 'NO_MOVABLE_TRANSFER_GOAL'))
    selected=[r for r in records if r['selected']]
    write_json(ROOT/'task_manifest.json',dict(seed=51,selected_count=len(selected),run_count=len(selected)*2,tasks=records))
    lines=['# 三套任务筛选','',f'seed51；选入{len(selected)}个抓取搬运任务，Guardian/Control各一次，共{len(selected)*2}次。','',
        '使用官方benchmark编号和BDDL目标：有可移动物体的On/In目标则纳入；纯推移、开关任务排除。开抽屉后取放物体的复合任务保留。','',
        '|套件|编号|是否运行|任务|原因|','|---|---:|---|---|---|']
    for r in records:lines.append(f'|{r["suite"]}|{r["task"]}|{"是" if r["selected"] else "跳过"}|{r["language"]}|{r["reason"]}|')
    (ROOT/'TASKS.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'RUN_PLAN.md').write_text('27个抓取搬运任务 × seed51 × Guardian/Control。全新在线执行；共享GPU1服务；默认3+3，资源不足后续降2+2。使用Bridge内置运行时与对应模型校准；原预算不变。\n')
    print('SELECTED',len(selected),'RUNS',len(selected)*2)
    for suite in SUITES:print(suite,[r['task'] for r in selected if r['suite']==suite])
    print('SKIPPED',[(r['suite'],r['task'],r['language']) for r in records if not r['selected']])
    return records

if __name__=='__main__':prepare()
