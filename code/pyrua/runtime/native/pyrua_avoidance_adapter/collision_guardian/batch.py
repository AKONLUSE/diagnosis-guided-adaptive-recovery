
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from .batch_report import clean_row, write_bank_indexes, write_clean_index
from .clean_validation import (
    TERMINAL_CLEAN,
    build_clean_pointer,
    classify_clean_attempt,
    publish_clean_result,
    retryable_runner_failure,
    validate_clean_reference,
)
from .common import PACKAGE, SEEDS, SUITES, digest, read_json, timestamp, write_json
from .jobs import (
    EnvironmentLease,
    RunLock,
    append_jsonl,
    clear_pause,
    identity_alive,
    pause_path,
    pause_requested,
    process_identity,
    read_jsonl,
    request_pause,
    start_heartbeat,
    terminate_identity,
    update_job,
    update_progress,
)


SCHEMA = 'pyrua-glm-clean-seedbank-v1'
STAGES = ('clean', 'bank')
TERMINAL_BANK = {
    'V3_READY',
    'BACKUP_VERIFIED_UNCERTIFIED',
    'GENERATION_FAILED',
    'GENERATION_ERROR',
    'GENERATION_INTERRUPTED',
    'HALFWAY_NOT_PHYSICALLY_VERIFIED',
    'CLEAN_REPLAY_MISMATCH',
    'SCENE_CERTIFICATE_INVALID',
    'ARTIFACT_INVALID',
    'BLOCKED_CLEAN_TASK_FAILED',
    'BLOCKED_CLEAN_INCOMPLETE',
    'BLOCKED_INFRA_ERROR',
    'BLOCKED_ARTIFACT_INVALID',
    'BLOCKED_PENDING_CLEAN',
}

SOURCE_SUFFIXES = {
    '.py', '.json', '.yaml', '.yml', '.toml', '.sh', '.md', '.txt',
    '.cfg', '.ini', '.diff', '.patch', '.bddl',
}
SOURCE_EXCLUDED_PARTS = {
    '__pycache__', '.pytest_cache', '.git', '.venv', 'results', 'logs',
}
SOURCE_EXCLUDED_NAMES = {
    '.glmkey', '.deepseekkey', 'planner.env', 'planner.env.example',
}


def _case_id(suite, task, seed, disturbance_seed):
    return f'{suite}__t{int(task):02d}__s{int(seed)}__d{int(disturbance_seed)}'


def _expected_slots(run_root):
    expected = set()
    for suite in SUITES:
        for task in range(10):
            for seed, disturbance in SEEDS.items():
                expected.add((suite, task, seed, disturbance))
    return expected


def load_slots(run_root):
    
    run_root = Path(run_root)
    path = run_root/'SLOTS_PLANNED.csv'
    if not path.is_file():
        raise ValueError('SLOTS_PLANNED.csv is missing')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 90:
        raise ValueError(f'expected 90 planned slots, found {len(rows)}')
    seen = set()
    ids = set()
    for row in rows:
        for key in ('case_id', 'suite', 'task', 'seed', 'disturbance_seed',
                    'cell', 'language', 'bddl', 'reference_pointer',
                    'clean_slot_dir', 'first_attempt_dir'):
            if key not in row or row[key] in (None, ''):
                raise ValueError(f'slot field missing: {key}')
        key = (row['suite'], int(row['task']), int(row['seed']),
               int(row['disturbance_seed']))
        if key in seen:
            raise ValueError(f'duplicate planned slot: {key}')
        if row['case_id'] in ids:
            raise ValueError(f'duplicate case id: {row["case_id"]}')
        seen.add(key)
        ids.add(row['case_id'])
        if row['suite'] not in SUITES or not 0 <= key[1] < 10:
            raise ValueError(f'invalid suite/task: {key}')
        if SEEDS.get(key[2]) != key[3]:
            raise ValueError(f'invalid seed pairing: {key}')
        expected_root = run_root/'clean/records'/key[0]/f't{key[1]:02d}'/f's{key[2]}'
        if Path(row['clean_slot_dir']).resolve() != expected_root.resolve():
            raise ValueError(f'planned clean path mismatch: {row["case_id"]}')
        expected_pointer = expected_root/'reference.json'
        if Path(row['reference_pointer']).resolve() != expected_pointer.resolve():
            raise ValueError(f'planned pointer path mismatch: {row["case_id"]}')
    if seen != _expected_slots(run_root):
        raise ValueError('planned slots do not cover the exact 3x10x3 matrix')
    return rows


def slot_by_id(run_root, case_id):
    rows = {row['case_id']: row for row in load_slots(run_root)}
    if case_id not in rows:
        raise KeyError(case_id)
    return rows[case_id]


def _write_source_snapshot(run_root, *, adapter_root=None, package_root=None):
    
    run_root = Path(run_root)
    adapter_root = Path(adapter_root or PACKAGE.parent)
    package_root = Path(package_root or adapter_root.parent)
    destination = run_root/'_meta/source'
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    roots = (
        ('pyrua_avoidance_adapter', adapter_root),
        ('rpent', package_root/'rpent'),
        ('vendor', package_root/'vendor'),
        ('env', package_root/'env'),
        ('patches', package_root/'patches'),
    )
    files = {}
    source_symlinks = []
    for label, root in roots:
        if not root.is_dir():
            continue
        for source in sorted(root.rglob('*')):
            relative = source.relative_to(root)
            if source.is_symlink():
                target = destination/label/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.symlink_to(os.readlink(source))
                source_symlinks.append(dict(
                    path=str(source), target=os.readlink(source),
                    reason='shared asset link; provenance only, not copied'))
                continue
            if not source.is_file() or source.suffix.lower() not in SOURCE_SUFFIXES:
                continue
            if any(part in SOURCE_EXCLUDED_PARTS for part in relative.parts):
                continue
            if source.name in SOURCE_EXCLUDED_NAMES:
                continue
            target = destination/label/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            files[f'{label}/{relative.as_posix()}'] = dict(
                source_sha256=digest(source), snapshot_sha256=digest(target),
                size=source.stat().st_size)
    git = []
    for root in (adapter_root.parent, Path('/disk/shepherd/PyRUA'),
                 Path('/disk/shepherd/RPent')):
        if not (root/'.git').exists():
            continue
        try:
            commit = subprocess.check_output(
                ['git', '-C', str(root), 'rev-parse', 'HEAD'],
                text=True, stderr=subprocess.DEVNULL).strip()
            dirty = subprocess.check_output(
                ['git', '-C', str(root), 'status', '--porcelain'],
                text=True, stderr=subprocess.DEVNULL).splitlines()
            git.append(dict(root=str(root), commit=commit, dirty=bool(dirty),
                            dirty_count=len(dirty)))
        except (OSError, subprocess.SubprocessError):
            continue
    manifest = dict(schema='pyrua-seedbank-source-manifest-v1',
                    created_at=timestamp(), destination=str(destination),
                    source_roots={label: str(root) for label, root in roots},
                    files=files, file_count=len(files), git=git,
                    symlinks=source_symlinks,
                    exclusions=sorted(SOURCE_EXCLUDED_NAMES |
                                      SOURCE_EXCLUDED_PARTS))
    write_json(run_root/'_meta/source_manifest.json', manifest)
    return manifest


def _verify_source_snapshot(run_root, *, compare_sources=False):
    manifest = read_json(Path(run_root)/'_meta/source_manifest.json')
    changed = []
    source_changed = []
    current_files = set()
    if compare_sources:
        for label, root_name in manifest['source_roots'].items():
            root = Path(root_name)
            if not root.is_dir():
                continue
            for source in sorted(root.rglob('*')):
                relative = source.relative_to(root)
                if (source.is_symlink() or not source.is_file() or
                        source.suffix.lower() not in SOURCE_SUFFIXES or
                        any(part in SOURCE_EXCLUDED_PARTS
                            for part in relative.parts) or
                        source.name in SOURCE_EXCLUDED_NAMES):
                    continue
                current_files.add(f'{label}/{relative.as_posix()}')
        expected_files = set(manifest['files'])
        if current_files != expected_files:
            source_changed.extend(sorted(current_files ^ expected_files))
    for relative, entry in manifest['files'].items():
        path = Path(run_root)/'_meta/source'/relative
        if (not path.is_file() or path.stat().st_size != entry['size'] or
                digest(path) != entry['snapshot_sha256']):
            changed.append(relative)
        source_root = Path(manifest['source_roots'].get(relative.split('/', 1)[0], ''))
        source = source_root/relative.split('/', 1)[1]
        if compare_sources and (
                not source.is_file() or digest(source) != entry['source_sha256']):
            source_changed.append(str(source))
    if changed:
        raise RuntimeError('FROZEN_SOURCE_SNAPSHOT_CHANGED:'+','.join(changed[:5]))
    if source_changed:
        raise RuntimeError(
            'IMPLEMENTATION_CHANGED_SINCE_PLAN:'+','.join(source_changed[:5]))
    return manifest


def _write_baseline_review(run_root, *, adapter_root=None):
    
    from .common import verify_baseline

    run_root = Path(run_root)
    adapter_root = Path(adapter_root or PACKAGE.parent)
    package_root = adapter_root.parent
    approved_doc = read_json(PACKAGE/'accepted_existing_diffs.json')
    approved = {row['path']: row for row in approved_doc['files']}
    authorized_doc = (
        read_json(PACKAGE/'authorized_adapter_changes.json')
        if (PACKAGE/'authorized_adapter_changes.json').is_file()
        else {'files': [], 'policy': 'No authorized adapter changes.'}
    )
    authorized = {
        row['path']: row for row in authorized_doc.get('files', [])
    }
    changed = verify_baseline()
    unapproved = [
        path for path in changed
        if path not in approved and path not in authorized
    ]
    mismatched = []
    changed_rows = []
    for path in changed:
        expected = approved.get(path)
        authorized_expected = authorized.get(path)
        current = digest(package_root/path)
        if authorized_expected is not None:
            if current != authorized_expected['after_sha256']:
                mismatched.append(dict(path=path, current_sha256=current))
                continue
            changed_rows.append(dict(
                path=path,
                expected_sha256=authorized_expected.get(
                    'before_sha256', authorized_expected['after_sha256']
                ),
                accepted_current_sha256=current,
                origin=authorized_expected.get('origin', 'authorized adapter change'),
                review=authorized_expected.get('review', 'authorized adapter change'),
            ))
            continue
        if expected is None or current != expected['accepted_current_sha256']:
            mismatched.append(dict(path=path, current_sha256=current))
            continue
        changed_rows.append(dict(
            path=path, expected_sha256=expected['expected_sha256'],
            accepted_current_sha256=current,
            origin=expected['origin'], review=expected['review']))
    if unapproved or mismatched:
        raise RuntimeError(
            'BASELINE_AUDIT_REJECTED:' +
            ','.join(unapproved + [row['path'] for row in mismatched]))
    meta = run_root/'_meta'
    meta.mkdir(parents=True, exist_ok=True)
    accepted = dict(
        schema='pyrua-accepted-existing-diffs-v1',
        created_at=timestamp(),
        baseline_manifest=str(PACKAGE/'baseline_files.json'),
        baseline_manifest_sha256=digest(PACKAGE/'baseline_files.json'),
        policy=approved_doc['policy'] + ' ' + authorized_doc.get('policy', ''),
        changed_files=changed_rows,
        unapproved_diffs=[],
    )
    write_json(meta/'accepted_existing_diffs.json', accepted)
    patch_lines = [
        '# Reviewed current-file patch',
        '',
        'The historical baseline manifest contains SHA-256 identities only, not file bytes. '
        'The exact accepted current bytes are reproduced below and remain bound to their '
        'recorded hash; any byte change is rejected before a run starts.',
        '',
    ]
    for row in changed_rows:
        source = package_root/row['path']
        patch_lines.extend([
            f'## {row["path"]}',
            '',
            f'- expected: `{row["expected_sha256"]}`',
            f'- accepted current: `{row["accepted_current_sha256"]}`',
            f'- origin: {row["origin"]}',
            f'- review: {row["review"]}',
            '',
            '```diff',
            f'--- /dev/null',
            f'+++ b/{row["path"]}',
            '@@',
            *['+'+line for line in source.read_text(errors='replace').splitlines()],
            '```',
            '',
        ])
    (meta/'baseline_diff_review.md').write_text('\n'.join(patch_lines)+'\n')
    return accepted


def _runtime_manifest(run_root, config):
    dependencies = {}
    for name in ('numpy', 'scipy', 'mujoco', 'robosuite', 'imageio',
                 'omegaconf', 'pydantic-ai', 'libero', 'rlinf', 'rpent'):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    checkpoint_paths = {
        'vla': config.get('vla_checkpoint'),
        'sam3': config.get('sam3_checkpoint'),
    }
    manifest = dict(
        schema='pyrua-seedbank-runtime-manifest-v1',
        created_at=timestamp(),
        python=dict(executable=config.get('python'),
                    version=sys.version.split()[0]),
        dependencies=dependencies,
        physical_gpu=config.get('gpu'),
        gpu_zero_reserved=True,
        cuda_visible_devices=str(config.get('gpu')),
        egl_device_id=str(config.get('gpu')),
        control=dict(horizon=int(config.get('horizon', 10000)),
                     control_frequency_hz=20,
                     timestep_s=None,
                     timestep_status='RESOLVED_ONLY_AFTER_SIMULATOR_START'),
        robot=dict(type='Franka Panda', joints=7, gripper='PandaGripper',
                   action_dimension=7),
        cameras=dict(
            native=dict(agentview='256x256 RGB-D',
                        wrist='robot0_eye_in_hand 256x256 RGB-D',
                        top='guardian_topview 256x256 RGB-D'),
            collision_rig=dict(views=['cam_top', 'cam_high',
                                      'guardian_side_left',
                                      'guardian_side_right'],
                               resolution='512x512 RGB-D')),
        model=dict(id=config.get('model'), planner='api',
                   base_url=config.get('base_url'), max_turns=40,
                   max_tokens=16384, reasoning_effort='low',
                   credential_value_recorded=False),
        checkpoints={
            name: dict(path=path, exists=(bool(path) and Path(path).exists()),
                       identity_status='PATH_ONLY_NOT_HASHED')
            for name, path in checkpoint_paths.items()
        },
        services=dict(
            vla=dict(endpoint=config.get('vla_endpoint'), owned=False),
            sam3=dict(endpoint=config.get('sam3_endpoint'), owned=False),
            identities=config.get('service_identities', []),
            started_at=config.get('services_started_at'),
            probe=config.get('service_probe')),
    )
    write_json(Path(run_root)/'_meta/runtime_manifest.json', manifest)
    return manifest


def _plan_preflight(run_root, slots, config):
    errors = []
    python = Path(config['python'])
    if not python.is_file():
        errors.append('PYTHON_EXECUTABLE_MISSING')
    if len(slots) != 90:
        errors.append('SLOT_COUNT_NOT_90')
    if int(config['gpu']) < 1:
        errors.append('PHYSICAL_GPU_ZERO_RESERVED')
    for key in ('vla_checkpoint', 'sam3_checkpoint'):
        path = config.get(key)
        if path and not Path(path).exists():
            errors.append(key.upper()+'_MISSING')
    if 'clean' in config.get('stages', STAGES):
        credential = Path(config.get('credential_path') or '')
        if not credential.is_file():
            errors.append('PROJECT_GLM_CREDENTIAL_MISSING')
    implementation = config.get('implementation_sha256')
    if not implementation:
        errors.append('IMPLEMENTATION_HASH_MISSING')
    value = dict(schema='pyrua-seedbank-plan-preflight-v1',
                 created_at=timestamp(), ok=not errors, errors=errors,
                 planned=len(slots), workers=int(config['workers']),
                 physical_gpu=int(config['gpu']), gpu_probe_performed=False,
                 model_request_performed=False, simulation_started=False)
    write_json(Path(run_root)/'state/plan_preflight.json', value)
    return value


def _default_config(run_root, args):
    from .generation import implementation_binding
    plan = read_json(Path(run_root)/'PLAN.json')
    model = plan.get('model', {})
    clean = plan.get('clean', {})
    generation = plan.get('generation', {})
    return dict(
        schema=SCHEMA,
        run_root=str(Path(run_root).resolve()),
        python=getattr(args, 'python', None) or
            '/disk/shepherd/.robot-envs/libero-pro/bin/python',
        adapter_root=str(PACKAGE.parent.resolve()),
        workers=int(getattr(args, 'workers', None) or plan.get('workers', 4)),
        max_environments=int(plan.get('max_active_simulation_environments', 4)),
        gpu=int(getattr(args, 'gpu', None) if getattr(args, 'gpu', None) is not None
                else plan.get('physical_gpu', 1)),
        model=getattr(args, 'model', None) or model.get(
            'id', 'openai-chat:glm-5.3-flash'),
        base_url=model.get('base_url',
                           'https://open.bigmodel.cn/api/coding/paas/v4'),
        credential_path=str(getattr(args, 'credential', None) or
                            model.get('credential_path',
                                      '/disk/shepherd/PyRUA/.glmkey')),
        vla_checkpoint=model.get(
            'vla_checkpoint', '/disk/shepherd/.models/pi05-libero'),
        sam3_checkpoint=model.get('sam3_checkpoint', '/disk/shepherd/.models/sam3/sam3.pt'),
        vla_endpoint=getattr(args, 'vla_endpoint', None),
        sam3_endpoint=getattr(args, 'sam3_endpoint', None),
        horizon=int(clean.get('horizon_control_steps', 10000)),
        clean_timeout_s=int(clean.get('episode_timeout_s', 1800)),
        max_infrastructure_retries=int(clean.get('max_infrastructure_retries', 2)),
        reference_root=str(Path(run_root)/'clean/records'),
        bank_root=str(Path(run_root)/'bank'),
        generation_config=generation.get('config_path'),
        generation_config_sha256=generation.get('config_sha256'),
        require_existing_reference=True,
        retry_infra=False,
        stages=list(STAGES),
        implementation_binding=implementation_binding(),
        implementation_sha256=implementation_binding()['implementation_sha256'],
        seed_plan=[dict(suite=s, task=t, seed=seed, disturbance_seed=d)
                   for s in SUITES for t in range(10) for seed, d in SEEDS.items()],
    )


def plan(run_root, args):
    
    run_root = Path(run_root)
    slots = load_slots(run_root)
    config = _default_config(run_root, args)
    if config['gpu'] < 1:
        raise ValueError('physical GPU must be >=1; GPU 0 is reserved')
    if config['workers'] != 4 or config['max_environments'] != 4:
        raise ValueError('fixed plan requires 4 workers and 4 environment leases')
    config['source_snapshot'] = str(run_root/'_meta/source')
    config['stages'] = list(STAGES)
    accepted = _write_baseline_review(run_root)
    source = _write_source_snapshot(run_root)
    config['source_manifest_sha256'] = digest(run_root/'_meta/source_manifest.json')
    config['accepted_existing_diffs_sha256'] = digest(
        run_root/'_meta/accepted_existing_diffs.json')
    write_json(run_root/'state/run_config.planned.json', config)
    _runtime_manifest(run_root, config)
    preflight = _plan_preflight(run_root, slots, config)
    update_progress(run_root/'state', state='PLANNED', stage='plan',
                    planned=len(slots), completed=0, active_workers=0,
                    active_environments=0, physical_gpu=config['gpu'])
    append_jsonl(run_root/'state/events.jsonl', dict(
        event='PLAN_IMPLEMENTED', timestamp=timestamp(),
        source_manifest_sha256=config['source_manifest_sha256'],
        implementation_sha256=config['implementation_sha256'],
        planned=len(slots)))
    plan_doc = read_json(run_root/'PLAN.json')
    plan_doc.update(state='PLANNED_IMPLEMENTED', experiment_started=False)
    plan_doc['background']['supervisor_implemented'] = True
    plan_doc['implementation'] = dict(
        schema=SCHEMA,
        source_manifest_sha256=config['source_manifest_sha256'],
        accepted_existing_diffs=len(accepted['changed_files']),
        implementation_sha256=config['implementation_sha256'],
        runtime_entry=str(run_root/'_meta/source/pyrua_avoidance_adapter/run_clean_seedbank.py'),
        planned_at=timestamp(),
    )
    write_json(run_root/'PLAN.json', plan_doc)
    return dict(ok=preflight['ok'], planned=len(slots),
                workers=config['workers'], gpu=config['gpu'],
                source_files=source['file_count'],
                accepted_existing_diffs=len(accepted['changed_files']),
                preflight=preflight,
                model_request_performed=False,
                simulation_started=False)


def _load_credential(path, env):
    
    path = Path(path)
    if not path.is_file():
        raise RuntimeError('PROJECT_GLM_CREDENTIAL_MISSING')
    text = path.read_text().strip()
    if not text:
        raise RuntimeError('PROJECT_GLM_CREDENTIAL_EMPTY')
    if '=' not in text and '\n' not in text:
        env['OPENAI_API_KEY'] = text
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[7:].strip()
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        key, value = key.strip(), value.strip().strip('"\'')
        if key in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'ANTHROPIC_AUTH_TOKEN',
                   'ANTHROPIC_BASE_URL', 'MODEL'):
            env[key] = value


def _runtime_env(config, *, load_planner=True):
    from .gpu import physical_index
    from .launcher import runtime_environment

    physical_index(config['gpu'])
    owner_dir = str(Path(config['run_root'])/'state/gpu_owners')
    os.environ['COLLISION_GPU_OWNER_DIR'] = owner_dir
    namespace = argparse.Namespace(
        gpu=int(config['gpu']),
        planner_env=None,
        robosuite_root='/disk/shepherd/experiments/'
            'pyrua_guardian_collision_port/runtime/robosuite141',
    )
    env = runtime_environment(namespace, verify_gpu=True)
    if load_planner:
        _load_credential(config['credential_path'], env)
        env.setdefault('OPENAI_BASE_URL', config['base_url'])
        env['MODEL'] = config['model']
        env['RPENT_MODEL_REASONING_EFFORT'] = 'low'
    env['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION'] = config[
        'implementation_sha256']
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['COLLISION_GPU_OWNER_DIR'] = owner_dir
    env.pop('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION', None)
    env.pop('PYRUA_COLLISION_CALIBRATION_SOURCE', None)
    env['GUARDIAN_ARM'] = '0'
    env['AVOIDANCE_ARM'] = '0'
    for key in list(env):
        if key.startswith('DISTURB_'):
            env.pop(key)
        if key.startswith('COLLISION_') and key != 'COLLISION_OWNED_GPU_PIDS':
            env.pop(key)
    return env


def _clean_environment(env):
    value = dict(env)
    for key in list(value):
        if key.startswith('DISTURB_'):
            value.pop(key)
        if key.startswith('COLLISION_') and key != 'COLLISION_OWNED_GPU_PIDS':
            value.pop(key)
    for key in ('AVOIDANCE_DETECTOR', 'AVOIDANCE_CALIBRATION',
                'AVOIDANCE_OUT', 'PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION',
                'PYRUA_COLLISION_CALIBRATION_SOURCE'):
        value.pop(key, None)
    value['GUARDIAN_ARM'] = '0'
    value['AVOIDANCE_ARM'] = '0'
    return value


def _save_run_config(run_root, config):
    state = Path(run_root)/'state'
    state.mkdir(parents=True, exist_ok=True)
    write_json(state/'run_config.json', config)
    write_json(Path(run_root)/'processes.json', dict(
        schema=SCHEMA, run_root=str(Path(run_root).resolve()),
        supervisor=None, workers=[], started_at=timestamp()))


def _read_run_config(run_root):
    path = Path(run_root)/'state/run_config.json'
    if not path.is_file():
        path = Path(run_root)/'state/run_config.planned.json'
    if not path.is_file():
        raise RuntimeError('RUN_CONFIG_MISSING; run plan first')
    return read_json(path)


def start(run_root, args):
    run_root = Path(run_root)
    slots = load_slots(run_root)
    config = _default_config(run_root, args)
    config['stages'] = list(args.stages)
    config['require_existing_reference'] = bool(args.require_existing_reference)
    config['retry_infra'] = bool(getattr(args, 'retry_infra', False))
    if config['gpu'] < 1:
        raise ValueError('physical GPU must be >=1; GPU 0 is reserved')
    if config['workers'] != 4 or config['max_environments'] != 4:
        raise ValueError('this fixed plan requires 4 workers and 4 environment leases')
    source = _verify_source_snapshot(run_root, compare_sources=True)
    config['source_manifest_sha256'] = digest(
        run_root/'_meta/source_manifest.json')
    config['source_adapter_root'] = str(
        run_root/'_meta/source/pyrua_avoidance_adapter')
    _write_baseline_review(run_root)
    preflight = _plan_preflight(run_root, slots, config)
    if not preflight['ok']:
        raise RuntimeError('START_PREFLIGHT_FAILED:'+','.join(preflight['errors']))
    _save_run_config(run_root, config)
    _runtime_manifest(run_root, config)
    clear_pause(run_root/'state')
    document = read_json(run_root/'PLAN.json')
    document['experiment_started'] = True
    document['state'] = 'RUNNING_OR_RESUMABLE'
    write_json(run_root/'PLAN.json', document)
    if args.background:
        return _spawn_supervisor(run_root)
    return _supervise(run_root)


def _spawn_supervisor(run_root):
    run_root = Path(run_root)
    config = _read_run_config(run_root)
    if identity_alive(config.get('supervisor')):
        raise RuntimeError('SUPERVISOR_ALREADY_RUNNING')
    source_root = Path(config.get('source_adapter_root') or PACKAGE.parent)
    script = source_root/'run_clean_seedbank.py'
    env = dict(os.environ)
    package_root = source_root.parent
    env['PYTHONPATH'] = os.pathsep.join(
        [str(source_root), str(package_root/'rpent'),
         str(package_root/'vendor'), env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    log_path = run_root/'supervisor.log'
    with log_path.open('a') as log:
        process = subprocess.Popen(
            [config['python'], str(script),
             '_supervise', '--out', str(run_root)],
            cwd=source_root, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    identity = process_identity(process.pid)
    config['supervisor'] = identity
    write_json(run_root/'state/run_config.json', config)
    write_json(run_root/'processes.json', dict(
        schema=SCHEMA, run_root=str(run_root.resolve()), supervisor=identity,
        workers=[], started_at=timestamp()))
    return dict(background=True, supervisor=identity, out=str(run_root),
                log=str(log_path))


def _supervisor_snapshot(run_root, config, stage, active, completed):
    total = 90
    elapsed = time.monotonic()-config.get('_monotonic_start', time.monotonic())
    rate = completed/elapsed if elapsed > 0 and completed else None
    remaining = max(0, total-completed)
    return dict(
        stage=stage, state='PAUSED' if pause_requested(Path(run_root)/'state')
        else 'RUNNING',
        active_workers=len(active), max_workers=int(config['workers']),
        active_cases=sorted(active), completed=completed, planned=total,
        remaining=remaining,
        active_environments=len(active),
        environment_limit=int(config['max_environments']),
        elapsed_s=elapsed,
        eta_s=(remaining/rate if rate else None),
        model=config['model'], physical_gpu=config['gpu'],
    )


def _clean_terminal(run_root, slot, *, retry_infra=False):
    pointer = Path(slot['reference_pointer'])
    if not pointer.is_file():
        return False
    try:
        value = read_json(pointer)
    except Exception:
        return False
    status = value.get('status')
    if retry_infra and retryable_runner_failure(pointer):
        return False
    return status in TERMINAL_CLEAN


def _bank_terminal(run_root, clean):
    if clean['status'] != 'CLEAN_SUCCEEDED':
        return True
    folder = clean.get('_bank_folder')
    if folder is None:
        return False
    if (Path(folder)/'manifest.json').is_file():
        return True
    if list(Path(folder).glob('attempt_*/failure.json')):
        return True
    job = Path(run_root)/'state/jobs'/f'{clean["case_id"]}.json'
    if job.is_file():
        value = read_json(job)
        if (value.get('bank_status') or value.get('state')) in TERMINAL_BANK:
            return True
    return False


def _prepare_bank_cache(clean_rows, run_root):
    from .bank import SceneBank
    from .common import Case
    from .generation import reference_binding
    for row in clean_rows:
        if row['status'] != 'CLEAN_SUCCEEDED' or not row.get('eligible'):
            continue
        try:
            binding = reference_binding(row['reference_dir'])
            case = Case(row['suite'], int(row['task']), int(row['seed']),
                        int(row['disturbance_seed']), row.get('cell', ''))
            row['_binding'] = binding
            row['_bank_folder'] = str(
                SceneBank(Path(run_root)/'bank').folder(case, binding))
        except Exception as exc:
            row['status'] = 'ARTIFACT_INVALID'
            row['eligible'] = False
            row['reasons'] = [str(exc)[:300]]
    return clean_rows


def _spawn_worker(run_root, config, case_id, stage):
    run_root = Path(run_root)
    if stage == 'clean':
        log = run_root/'clean/jobs'/case_id/'worker.log'
        action = '_clean-one'
    else:
        log = run_root/'bank/jobs'/case_id/'worker.log'
        action = '_bank-one'
    log.parent.mkdir(parents=True, exist_ok=True)
    stream = log.open('a')
    source_root = Path(config.get('source_adapter_root') or PACKAGE.parent)
    package_root = source_root.parent
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(
        [str(source_root), str(package_root/'rpent'),
         str(package_root/'vendor'), env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    process = subprocess.Popen(
        [config['python'], str(source_root/'run_clean_seedbank.py'),
         action, '--out', str(run_root), '--case-id', case_id],
        cwd=source_root, env=env, stdin=subprocess.DEVNULL,
        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    identity = process_identity(process.pid)
    update_job(run_root/'state', case_id, stage=stage, state='RUNNING',
               worker=identity, log=str(log))
    append_jsonl(run_root/'state/events.jsonl', dict(
        event='JOB_STARTED', timestamp=timestamp(), case_id=case_id,
        stage=stage, worker=identity))
    return dict(process=process, stream=stream, identity=identity,
                case_id=case_id, stage=stage, started=time.monotonic())


def _write_live_workers(run_root, workers):
    path = Path(run_root)/'processes.json'
    value = read_json(path) if path.is_file() else {}
    value['workers'] = [worker['identity'] for worker in workers]
    value['updated_at'] = timestamp()
    write_json(path, value)


def _finish_worker(run_root, worker, *, interrupted=False, timeout=False):
    worker['stream'].close()
    status = 'INTERRUPTED' if interrupted else (
        'INTERRUPTED' if timeout and worker['stage'] == 'clean' else
        'GENERATION_INTERRUPTED' if timeout else 'EXITED')
    values = dict(state=status, returncode=worker['process'].returncode,
                  finished_at=timestamp(),
                  elapsed_s=time.monotonic()-worker['started'])
    if not interrupted and not timeout:
        values['state'] = 'FINISHED'
    if worker['process'].returncode not in (0, None) and not interrupted and not timeout:
        current = read_json(Path(run_root)/'state/jobs'/f'{worker["case_id"]}.json')
        if not current.get('clean_status') and not current.get('bank_status'):
            values.update(state='INFRA_ERROR', error=(
                f'worker exited {worker["process"].returncode} without a terminal status'))
    update_job(Path(run_root)/'state', worker['case_id'], **values)
    append_jsonl(Path(run_root)/'state/events.jsonl', dict(
        event='JOB_FINISHED', timestamp=timestamp(), case_id=worker['case_id'],
        stage=worker['stage'], status=values['state'],
        returncode=worker['process'].returncode,
        elapsed_s=values['elapsed_s']))


def _run_stage(run_root, config, stage, pending, terminal, *, integration_first=False):
    run_root = Path(run_root)
    active = {}
    attempted = set()
    stage_slots = load_slots(run_root)
    integration = ({
        slot['case_id'] for slot in stage_slots
        if '__t02__s51__' in slot['case_id']}
        if integration_first else set())
    completed = sum(1 for slot in stage_slots
                    if terminal(slot))
    snapshot = lambda: _supervisor_snapshot(
        run_root, config, stage, active, completed)
    update_progress(run_root/'state', **snapshot())
    timeout_s = float(config.get('clean_timeout_s', 1800))*(1+int(
        config.get('max_infrastructure_retries', 2))) + 300
    if stage == 'bank':
        timeout_s = 14400.
    while True:
        for case_id, worker in list(active.items()):
            code = worker['process'].poll()
            if code is None and time.monotonic()-worker['started'] > timeout_s:
                terminate_identity(worker['identity'])
                worker['process'].wait(timeout=20)
                _finish_worker(run_root, worker, timeout=True)
                active.pop(case_id)
                completed += 1
                continue
            if code is None:
                continue
            pause_mode = None
            if pause_path(run_root/'state').is_file():
                try:
                    pause_mode = read_json(pause_path(run_root/'state')).get('mode')
                except (OSError, ValueError):
                    pause_mode = 'boundary'
            interrupted = pause_mode == 'now' and code != 0
            _finish_worker(run_root, worker, interrupted=interrupted)
            active.pop(case_id)
            completed += 1
            if interrupted:
                attempted.discard(case_id)
        remaining = [case_id for case_id in pending()
                     if case_id not in active and case_id not in attempted]
        paused = pause_requested(run_root/'state')
        if not paused:
            if integration_first:
                integration_slots = [slot for slot in stage_slots
                                     if slot['case_id'] in integration]
                if any(not terminal(slot) for slot in integration_slots):
                    remaining = [
                        case_id for case_id in remaining
                        if case_id in integration]
            while remaining and len(active) < int(config['workers']):
                case_id = remaining.pop(0)
                worker = _spawn_worker(run_root, config, case_id, stage)
                active[case_id] = worker
                attempted.add(case_id)
                _write_live_workers(run_root, active.values())
        update_progress(run_root/'state', **snapshot())
        if not remaining and not active:
            break
        time.sleep(.5)
    _write_live_workers(run_root, [])
    return completed


def _supervise(run_root):
    run_root = Path(run_root)
    config = _read_run_config(run_root)
    config['_monotonic_start'] = time.monotonic()
    _verify_source_snapshot(run_root)
    reused_services = [
        identity for identity in config.get('service_identities', [])
        if identity_alive(identity)]
    if reused_services:
        os.environ['COLLISION_OWNED_GPU_PIDS'] = ','.join(
            str(identity['pid']) for identity in reused_services)
    slots = load_slots(run_root)
    with RunLock(run_root/'state/supervisor.lock'):
        identity = process_identity(os.getpid())
        config['supervisor'] = identity
        write_json(run_root/'state/run_config.json', config)
        processes = read_json(run_root/'processes.json')
        processes.update(supervisor=identity, updated_at=timestamp())
        write_json(run_root/'processes.json', processes)
        append_jsonl(run_root/'state/events.jsonl', dict(
            event='SUPERVISOR_STARTED', timestamp=timestamp(),
            identity=identity, stages=config['stages']))
        stop_event = __import__('threading').Event()
        heartbeat = start_heartbeat(
            run_root/'state',
            lambda: _supervisor_snapshot(run_root, config, 'STARTING', {}, 0),
            stop_event=stop_event)
        status = 0
        services = None
        try:
            if 'clean' in config['stages']:
                clean_terminal = lambda slot: _clean_terminal(
                    run_root, slot, retry_infra=config.get('retry_infra', False))
                clean_pending = [
                    slot for slot in slots if not clean_terminal(slot)]
                if clean_pending:
                    from .launcher import Services
                    service_args = argparse.Namespace(
                        action='record', python=config['python'],
                        gpu=config['gpu'],
                        vla_endpoint=config.get('vla_endpoint'),
                        sam3_endpoint=config.get('sam3_endpoint'),
                        vla_checkpoint=config.get('vla_checkpoint'),
                        sam3_checkpoint=config.get('sam3_checkpoint'),
                        model=config['model'],
                    )
                    runtime = _runtime_env(config, load_planner=True)
                    os.environ.update(runtime)
                    services = Services(service_args, runtime,
                                        run_root/'services').__enter__()
                    services.ensure()
                    probe = services.probe()
                    os.environ.update(services.env)
                    config.update(
                        vla_endpoint=services.vla, sam3_endpoint=services.sam,
                        service_probe=probe,
                        service_identities=[
                            process_identity(process.pid)
                            for process in services.processes],
                        services_started_at=timestamp())
                    write_json(run_root/'state/run_config.json', config)
                    process_doc = read_json(run_root/'processes.json')
                    process_doc.update(
                        services=config['service_identities'],
                        services_started_at=config['services_started_at'],
                        vla_endpoint=services.vla, sam3_endpoint=services.sam)
                    write_json(run_root/'processes.json', process_doc)
                    _runtime_manifest(run_root, config)
                    pending = lambda: [
                        slot['case_id'] for slot in clean_pending
                        if not clean_terminal(slot)]
                    _run_stage(run_root, config, 'clean', pending,
                               clean_terminal,
                               integration_first=True)
                clean_rows = write_clean_index(run_root, slots)
                if any(row['status'] == 'PENDING_CLEAN' for row in clean_rows):
                    status = 2
                if services is not None:
                    completed_services, services = services, None
                    completed_services.close()
                for identity in reused_services:
                    terminate_identity(identity)
                reused_services = []
                config.update(vla_endpoint=None, sam3_endpoint=None,
                              services_stopped_at=timestamp())
                os.environ.pop('COLLISION_OWNED_GPU_PIDS', None)
                write_json(run_root/'state/run_config.json', config)
            else:
                clean_rows = [
                    clean_row(slot, run_root) for slot in slots]
            if 'bank' in config['stages'] and status == 0:
                clean_rows = _prepare_bank_cache(clean_rows, run_root)
                clean_map = {row['case_id']: row for row in clean_rows}

                def bank_pending():
                    return [case_id for case_id, clean in clean_map.items()
                            if not _bank_terminal(run_root, clean)]

                _run_stage(run_root, config, 'bank', bank_pending,
                           lambda slot: _bank_terminal(
                               run_root, clean_map[slot['case_id']]),
                           integration_first=False)
                clean_rows = [clean_row(slot, run_root) for slot in slots]
                bank_rows = write_bank_indexes(run_root, clean_rows)
                if any(row['status'] not in TERMINAL_BANK for row in bank_rows):
                    status = 2
            config['finished_at'] = timestamp()
            config['exit_status'] = status
            write_json(run_root/'state/run_config.json', config)
            append_jsonl(run_root/'state/events.jsonl', dict(
                event='SUPERVISOR_FINISHED', timestamp=timestamp(),
                exit_status=status))
            return status
        except BaseException as exc:
            status = 2
            request_pause(run_root/'state', mode='infra', identity=identity)
            append_jsonl(run_root/'state/events.jsonl', dict(
                event='SUPERVISOR_INFRA_ERROR', timestamp=timestamp(),
                error_type=type(exc).__name__, error=str(exc)[:500]))
            return 2
        finally:
            if services is not None:
                services.close()
            for identity in reused_services:
                terminate_identity(identity)
            stop_event.set()
            heartbeat.join(timeout=2)
            update_progress(run_root/'state', state=(
                'FINISHED' if status == 0 else
                'PAUSED_INFRA' if pause_path(run_root/'state').is_file() else
                'FINISHED_WITH_FAILURES'),
                exit_status=status, finished_at=timestamp())
            document = read_json(run_root/'PLAN.json')
            document['state'] = (
                'COMPLETE' if status == 0 else
                'PAUSED_INFRA' if pause_path(run_root/'state').is_file() else
                'COMPLETE_WITH_REPORTED_FAILURES')
            write_json(run_root/'PLAN.json', document)


def _clean_one(run_root, case_id):
    run_root = Path(run_root)
    config = _read_run_config(run_root)
    slot = slot_by_id(run_root, case_id)
    env = _runtime_env(config)
    os.environ.update(env)
    from .generation import require_implementation
    require_implementation(config['implementation_sha256'])
    from .cli import catalog
    from .launcher import Services, record_clean
    from .common import Case

    case = Case(slot['suite'], int(slot['task']), int(slot['seed']),
                int(slot['disturbance_seed']), slot['cell'])
    namespace = argparse.Namespace(
        action='record', python=config['python'], gpu=config['gpu'],
        vla_endpoint=config.get('vla_endpoint'),
        sam3_endpoint=config.get('sam3_endpoint'),
        vla_checkpoint=config.get('vla_checkpoint'),
        sam3_checkpoint=config.get('sam3_checkpoint'),
        model=config['model'],
    )
    lease = EnvironmentLease(run_root/'state/leases/environment',
                             config['max_environments'])
    started = time.monotonic()
    try:
        with lease.acquire():
            case, cfg = catalog(case)
            cfg['disturbance_seed'] = int(slot['disturbance_seed'])
            cfg['task_order_index'] = 0
            cfg['implementation_sha256'] = config['implementation_sha256']
            clean_env = _clean_environment(env)
            with Services(namespace, clean_env, run_root/'state/jobs'/case_id/'services') as services:
                pointer = record_clean(
                    case, cfg, Path(config['reference_root']), services,
                    timeout_s=config['clean_timeout_s'],
                    max_retries=config['max_infrastructure_retries'],
                    retry_after_exhausted=config.get('retry_infra', False))
        value = read_json(pointer)
        update_job(run_root/'state', case_id, state=value['status'],
                   clean_status=value['status'], eligible=value['eligible'],
                   pointer=str(pointer), elapsed_s=time.monotonic()-started,
                   error=None)
        return 0
    except BaseException as exc:
        update_job(run_root/'state', case_id, state='INFRA_ERROR',
                   clean_status='INFRA_ERROR', eligible=False,
                   error=f'{type(exc).__name__}: {exc}'[:500],
                   elapsed_s=time.monotonic()-started)
        raise


def _bank_one(run_root, case_id):
    run_root = Path(run_root)
    config = _read_run_config(run_root)
    slot = slot_by_id(run_root, case_id)
    pointer_path = Path(slot['reference_pointer'])
    started = time.monotonic()
    if not pointer_path.is_file():
        update_job(run_root/'state', case_id, stage='bank',
                   state='BLOCKED_PENDING_CLEAN', elapsed_s=0.)
        return 0
    try:
        pointer = validate_clean_reference(pointer_path, require_success=True)
    except Exception as exc:
        update_job(run_root/'state', case_id, stage='bank',
                   state='BLOCKED_'+str(exc).split(':', 1)[0],
                   error=str(exc)[:500], elapsed_s=time.monotonic()-started)
        return 0
    env = _runtime_env(config, load_planner=False)
    os.environ.update(env)
    from .bank import SceneBank
    from .common import Case
    from .generation import (
        generate_scene,
        reference_binding,
        require_implementation,
    )
    require_implementation(config['implementation_sha256'])
    case = Case(slot['suite'], int(slot['task']), int(slot['seed']),
                int(slot['disturbance_seed']), slot['cell'])
    reference = Path(pointer['reference'])
    binding = reference_binding(reference)
    bank = SceneBank(config['bank_root'])
    lease = EnvironmentLease(run_root/'state/leases/environment',
                             config['max_environments'])
    try:
        with lease.acquire():
            result = bank.resolve(
                case, binding,
                lambda current, folder: generate_scene(
                    current, folder, reference, allow_halfway=True))
        update_job(run_root/'state', case_id, stage='bank',
                   state=result['status'], bank_status=result['status'],
                   scenario=result.get('scenario'), reason=result.get('reason'),
                   elapsed_s=time.monotonic()-started, error=None)
        return 0
    except BaseException as exc:
        update_job(run_root/'state', case_id, stage='bank',
                   state='GENERATION_ERROR',
                   error=f'{type(exc).__name__}: {exc}'[:500],
                   elapsed_s=time.monotonic()-started)
        raise


def status(run_root):
    run_root = Path(run_root)
    config = _read_run_config(run_root)
    progress = read_json(run_root/'state/progress.json') if (
        run_root/'state/progress.json').is_file() else {}
    processes = read_json(run_root/'processes.json') if (
        run_root/'processes.json').is_file() else {}
    supervisor = processes.get('supervisor') or config.get('supervisor')
    jobs = [read_json(path) for path in sorted((run_root/'state/jobs').glob('*.json'))]
    config_summary = {key: config.get(key) for key in (
        'workers', 'max_environments', 'gpu', 'model', 'base_url',
        'stages', 'require_existing_reference', 'implementation_sha256',
        'vla_endpoint', 'sam3_endpoint', 'finished_at', 'exit_status')}
    return dict(
        schema=SCHEMA, run_root=str(run_root.resolve()),
        supervisor_alive=identity_alive(supervisor), supervisor=supervisor,
        paused=pause_requested(run_root/'state'),
        state=progress.get('state', 'UNKNOWN'), stage=progress.get('stage'),
        progress=progress, config=config_summary,
        jobs=jobs,
        clean_index=(str(run_root/'clean/CLEAN_INDEX.jsonl')
                     if (run_root/'clean/CLEAN_INDEX.jsonl').is_file() else None),
        bank_index=(str(run_root/'bank_index/ALL_90.jsonl')
                    if (run_root/'bank_index/ALL_90.jsonl').is_file() else None),
    )


def pause(run_root, *, now=False):
    run_root = Path(run_root)
    processes = read_json(run_root/'processes.json')
    supervisor = processes.get('supervisor')
    request_pause(run_root/'state', mode='now' if now else 'boundary',
                  identity=supervisor)
    killed = []
    if now:
        for worker in processes.get('workers', []):
            if terminate_identity(worker):
                killed.append(worker)
    append_jsonl(run_root/'state/events.jsonl', dict(
        event='PAUSE_REQUESTED', timestamp=timestamp(),
        mode='now' if now else 'boundary', killed_workers=killed))
    return dict(paused=True, mode='now' if now else 'boundary',
                killed_workers=killed)


def resume(run_root, args):
    run_root = Path(run_root)
    _verify_source_snapshot(run_root, compare_sources=True)
    config = _read_run_config(run_root)
    if args.stages:
        config['stages'] = list(args.stages)
    if args.require_existing_reference:
        config['require_existing_reference'] = True
    if getattr(args, 'retry_infra', False):
        config['retry_infra'] = True
    write_json(run_root/'state/run_config.json', config)
    clear_pause(run_root/'state')
    processes = read_json(run_root/'processes.json')
    if identity_alive(processes.get('supervisor')):
        return dict(resumed=True, already_running=True,
                    supervisor=processes['supervisor'])
    append_jsonl(run_root/'state/events.jsonl', dict(
        event='RESUME_REQUESTED', timestamp=timestamp(),
        stages=config['stages']))
    if args.background:
        return _spawn_supervisor(run_root)
    return _supervise(run_root)
