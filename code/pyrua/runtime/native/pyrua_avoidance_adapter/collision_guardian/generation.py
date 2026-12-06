
from __future__ import annotations
from contextlib import contextmanager
import os
from pathlib import Path
from .common import digest, identity, read_json, write_json, PACKAGE
from .evaluator import replay
from .native import NativeConfig, NativeRobot


@contextmanager
def case_config(path):
    previous = os.environ.get('COLLISION_CASE_CONFIG')
    os.environ['COLLISION_CASE_CONFIG'] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('COLLISION_CASE_CONFIG', None)
        else:
            os.environ['COLLISION_CASE_CONFIG'] = previous


def implementation_binding():
    files = {}
    for path in sorted(PACKAGE.rglob('*')):
        active = path.suffix == '.py' and 'tests' not in path.relative_to(PACKAGE).parts and not path.name.endswith('_check.py')
        resource = path.suffix in ('.json','.yaml') and (
            path.relative_to(PACKAGE).parts[0] in ('vendor','configs') or
            path.name in (
                'source_manifest.json',
                'accepted_existing_diffs.json',
                'authorized_adapter_changes.json',
            ))
        if path.is_file() and (active or resource):
            files[str(path.relative_to(PACKAGE))] = digest(path)
    for path in sorted((PACKAGE.parent/'avoidance').rglob('*.py')):
        files['../'+str(path.relative_to(PACKAGE.parent))] = digest(path)
    for name in ('guardian_collision_rpent.py', 'guardian_avoidance_rpent.py',
                 'run_clean_seedbank.py', 'run_gmo_clean_calibration.py', 'run_unified_suite.py'):
        path = PACKAGE.parent/name
        if path.is_file():
            files['../'+name] = digest(path)
    preview_script = PACKAGE.parent/'scripts/check_step_preview.py'
    if preview_script.is_file():
        files['../scripts/check_step_preview.py'] = digest(preview_script)
    return dict(implementation_sha256=identity(files),baseline_manifest_sha256=digest(PACKAGE/'baseline_files.json'),
                horizon=10000,backend='pyrua-rpent')


def reference_binding(reference):
    reference = Path(reference)
    meta = read_json(reference/'private_program_metadata.json')
    return dict(**implementation_binding(), program_sha256=meta['program_sha256'],
                config_sha256=meta['config_sha256'],
                snapshot_sha256=meta['snapshot_sha256'],
                bddl_sha256=meta['bddl_sha256'])


def clean_admission(reference):
    
    reference = Path(reference)
    attempt = reference.parent
    result_path = attempt/'clean_result.json'
    official_path = reference/'results.jsonl'
    if not result_path.is_file():
        return dict(status='CLEAN_INCOMPLETE', eligible=False,
                    reason='clean_result.json is missing')
    result = read_json(result_path)
    if result.get('status') != 'CLEAN_SUCCEEDED' or not result.get('eligible'):
        return dict(status=result.get('status', 'ARTIFACT_INVALID'),
                    eligible=False,
                    reason='; '.join(map(str, result.get('reasons') or []))[:300])
    rows = read_json_lines(official_path) if official_path.is_file() else []
    if not rows:
        return dict(status='CLEAN_INCOMPLETE', eligible=False,
                    reason='official result is missing')
    official = rows[-1]
    if official.get('benchmark_success') is not True:
        return dict(status='CLEAN_TASK_FAILED', eligible=False,
                    reason='clean official task did not succeed')
    pointer = attempt.parent/'reference.json'
    if pointer.is_file():
        try:
            from .clean_validation import validate_clean_reference
            validate_clean_reference(pointer, require_success=True)
        except Exception as exc:
            return dict(status='ARTIFACT_INVALID', eligible=False,
                        reason=str(exc)[:300])
    return dict(status='CLEAN_SUCCEEDED', eligible=True, reason=None,
                official_result=official, clean_result=result)


def clean_replay_mismatch(clean, replay_result, *,
                          clean_commands=None, replay_commands=None):
    
    reasons = []
    if replay_result.get('benchmark_success') is not True:
        reasons.append('REPLAY_OFFICIAL_NOT_SUCCESSFUL')
    if replay_result.get('program_returncode') != 0:
        reasons.append('REPLAY_PROGRAM_RETURNCODE')
    if replay_result.get('error') or replay_result.get('program_error'):
        reasons.append('REPLAY_EXECUTION_ERROR')
    if replay_result.get('artifact_error'):
        reasons.append('REPLAY_ARTIFACT_ERROR')
    if float(replay_result.get('command_coverage') or 0.) < 1.:
        reasons.append('REPLAY_COMMAND_COVERAGE')
    expected = clean.get('official_result') or {}
    for key in ('program_sha256', 'snapshot_sha256'):
        if clean.get(key) and replay_result.get(key) != clean.get(key):
            reasons.append('REPLAY_BINDING_MISMATCH:'+key)
    initial = Path(clean['attempt'])/'reference/initial_pair.json'
    if initial.is_file():
        expected_fingerprint = read_json(initial).get('fingerprint')
        if replay_result.get('initial_fingerprint') != expected_fingerprint:
            reasons.append('REPLAY_INITIAL_STATE_MISMATCH')
    if clean_commands is not None or replay_commands is not None:
        def signature(row):
            return dict(
                id=row.get('command_id'),
                source=row.get('source'),
                start=[None if v is None else round(float(v), 6)
                       for v in (row.get('start') or [])],
                goal=[None if v is None else round(float(v), 6)
                      for v in (row.get('goal') or [])],
            )
        if ([signature(row) for row in (clean_commands or [])] !=
                [signature(row) for row in (replay_commands or [])]):
            reasons.append('REPLAY_COMMAND_TRACE_MISMATCH')
    return reasons


def validate_scene(scene, entry):
    try:
        if entry.get('case'):
            case = entry['case']
            snapshot = read_json(entry['snapshot'])
            if (scene.get('suite') != case['suite'] or scene.get('episode') != case['seed'] or
                    scene.get('master_seed') != case['disturbance_seed'] or
                    scene.get('task') != (case['cell'] or str(case['task']))):
                return False
            if entry['status'] == 'V3_READY' and (
                    scene.get('certification', {}).get('initial_fingerprint') != snapshot.get('fingerprint') or
                    scene.get('certification', {}).get('original_program_sha256') != digest(entry['program'])):
                return False
    except (OSError, ValueError, KeyError):
        return False
    if entry['status'] == 'V3_READY':
        from .vendor.encore.tools.collision_injection_strict import strict_scene_valid
        return strict_scene_valid(scene, verify_artifacts=True)
    if entry['status'] != 'BACKUP_VERIFIED_UNCERTIFIED':
        return False
    from .vendor.bridge_halfway import SCHEMA, digest_scene
    try:
        audit = read_json(Path(entry['scenario']).parent/'halfway_control/private_injection_summary.json')
        return (scene.get('schema') == SCHEMA and scene.get('status') == 'EXPLORATORY_READY'
            and scene.get('sha256') == digest_scene(scene)
            and scene.get('snapshot_sha256') == digest(entry['snapshot'])
            and scene.get('program_sha256') == digest(entry['program'])
            and audit.get('placed') is True and audit.get('first_contact_step') is not None
            and audit.get('scenario_sha256') == scene['sha256'])
    except (OSError, ValueError, KeyError):
        return False


def generate_scene(case, out, reference, *, allow_halfway=True):
    
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .vendor.encore.tools.task_preserving_rrt import sample_rrt_constrained
    from .vendor.encore.tools.collision_injection_strict import strict_scene_valid
    pinned=implementation_binding()['implementation_sha256']
    reference, out = Path(reference).resolve(), Path(out).resolve()
    admission = clean_admission(reference)
    if not admission['eligible']:
        return dict(status='CLEAN_NOT_ELIGIBLE',
                    clean_status=admission['status'],
                    reason=admission.get('reason') or admission['status'])
    meta = read_json(reference/'private_program_metadata.json')
    for key in ('program','config','snapshot','bddl'):
        if digest(meta[key]) != meta[key+'_sha256']:
            raise ValueError('PRIVATE_REFERENCE_CHANGED: '+key)
    
    clean_check = replay(meta['config'], meta['program'], meta['snapshot'], out/'clean_replay')
    clean_original = read_json_lines(reference/'results.jsonl')[-1]
    clean_commands = read_json_lines(reference/'commands.jsonl')
    replay_commands_path = out/'clean_replay/commands.jsonl'
    replay_commands = (read_json_lines(replay_commands_path)
                       if replay_commands_path.is_file() else [])
    mismatch = clean_replay_mismatch(admission['clean_result'] | {
        'official_result': clean_original,
        'attempt': str(reference.parent),
        'program_sha256': meta['program_sha256'],
        'snapshot_sha256': meta['snapshot_sha256'],
    }, clean_check, clean_commands=clean_commands,
       replay_commands=replay_commands)
    if mismatch:
        write_json(out/'clean_replay_mismatch.json', dict(
            status='CLEAN_REPLAY_MISMATCH', reasons=mismatch,
            clean=clean_original, replay=clean_check))
        return dict(status='CLEAN_REPLAY_MISMATCH',
                    reason=','.join(mismatch),
                    artifact_paths=[str(out/'clean_replay_mismatch.json')])
    cfg = NativeConfig.load(meta['config'])
    robot = NativeRobot(cfg)
    try:
        restore_snapshot(robot, meta['snapshot'])
        robot.bind_primitives()
        strict = sample_rrt_constrained(robot, reference, case.suite,
            case.cell or str(case.task), case.seed, case.disturbance_seed, output=out/'strict')
    finally:
        robot.shutdown()
    if strict.get('status') == 'READY':
        if not strict_scene_valid(strict, verify_artifacts=True):
            raise ValueError('SCENE_CERTIFICATE_INVALID')
        scenario = out/'scenario.json'
        write_json(scenario, strict, exclusive=True)
        require_implementation(pinned)
        return selection('V3_READY', scenario, meta, out)
    write_json(out/'strict_failure.json', strict)
    reason = strict.get('reason', 'V3_GENERATION_FAILED')
    if not allow_halfway:
        return dict(status='GENERATION_FAILED', reason=reason)
    
    
    
    if not Path(meta['snapshot']).is_file() or not (reference/'reference_steps.jsonl').is_file():
        return dict(status='GENERATION_FAILED', reason=reason+'; HALFWAY_REFERENCE_UNAVAILABLE')
    from .vendor.halfway_generation import construct
    source = out/'halfway_source'
    source.mkdir()
    (source/'reference').symlink_to(reference, target_is_directory=True)
    (source/'private_initial_snapshot.json').symlink_to(Path(meta['snapshot']).resolve())
    with case_config(meta['config']):
        scene, rejections = construct(case.key, dict(last_attempt=str(source)),
            dict(bddl=meta['bddl'], language=meta['language']))
    write_json(out/'halfway_rejections.json', dict(rejections))
    if scene is None:
        return dict(status='GENERATION_FAILED', reason=reason+'; HALFWAY_NO_SAFE_CANDIDATE')
    scenario = out/'scenario.json'
    write_json(scenario, scene, exclusive=True)
    control = replay(meta['config'], meta['program'], meta['snapshot'], out/'halfway_control', scenario=scene)
    if (control.get('program_returncode') != 0 or control.get('artifact_error') or
            not control.get('injection_placed') or control.get('first_contact_step') is None):
        return dict(status='HALFWAY_NOT_PHYSICALLY_VERIFIED', v3_reason=reason,
                    reason=control.get('program_error') or control.get('injection_status'))
    require_implementation(pinned)
    result = selection('BACKUP_VERIFIED_UNCERTIFIED', scenario, meta, out)
    result['v3_reason'] = reason
    return result


def read_json_lines(path):
    import json
    return [json.loads(row) for row in Path(path).read_text().splitlines() if row.strip()]


def selection(status, scenario, meta, out):
    files = [meta['program'], meta['snapshot'], meta['config'], meta['bddl'], str(scenario)]
    files.extend(str(p) for p in Path(out).rglob('*') if p.is_file() and not p.is_symlink())
    
    snap = read_json(meta['snapshot'])
    if snap.get('observation_npz'):
        files.append(snap['observation_npz'])
    return dict(status=status, scenario=str(scenario), program=meta['program'],
                snapshot=meta['snapshot'], artifact_paths=sorted(set(files)))


def require_implementation(expected):
    
    if expected and implementation_binding()['implementation_sha256'] != expected:
        raise RuntimeError('SOURCE_CHANGED_DURING_RUN')
