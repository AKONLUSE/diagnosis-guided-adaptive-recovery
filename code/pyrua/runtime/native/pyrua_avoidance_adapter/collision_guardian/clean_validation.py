
from __future__ import annotations

import json
from pathlib import Path

from .common import digest, read_json, timestamp, write_json


TERMINAL_CLEAN = {
    'CLEAN_SUCCEEDED',
    'CLEAN_TASK_FAILED',
    'CLEAN_INCOMPLETE',
    'INFRA_ERROR',
    'ARTIFACT_INVALID',
}

REFERENCE_FILES = (
    'reference_steps.jsonl',
    'private_reference_states.npz',
    'commands.jsonl',
    'events.jsonl',
    'private_contacts.jsonl',
    'raw_dual.mp4',
    'results.jsonl',
    'initial_pair.json',
    'video_validation.json',
    'diagnostic_summary.json',
    'clean_environment.json',
)

ATTEMPT_FILES = (
    'program.json',
    'config.json',
    'tool_events.jsonl',
    'private_initial_snapshot.json',
    'private_initial_snapshot.obs.npz',
)

INFRA_MARKERS = (
    '401 unauthorized',
    '403 forbidden',
    '429 too many requests',
    'go usage limit exceeded',
    'rate_limit_exceeded',
    'modelhttperror',
    'insufficient balance',
    'quota exhausted',
    'rate limit',
    'authentication failed',
    'api connection',
    'modelapierror',
    'connection error',
    'connection refused',
    'connection reset',
    'remote end closed',
    'service exited',
    'service readiness',
    'no space left',
    'cuda error',
    'egl',
    'rpc error',
)

BENIGN_TOOL_ERRORS = {
    'ENVIRONMENT_TERMINATED',
    'EPISODE_TERMINATED',
    'ENVIRONMENT_TRUNCATED',
}


def read_json_objects(path):
    
    path = Path(path)
    if not path.is_file():
        return []
    text = path.read_text(errors='replace')
    decoder = json.JSONDecoder()
    rows, offset = [], 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset >= len(text):
            break
        try:
            value, end = decoder.raw_decode(text, offset)
        except json.JSONDecodeError:
            return rows
        rows.append(value)
        offset = end
    return rows


def read_rows(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(errors='replace').splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _walk(value):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def discover_errors(attempt):
    
    attempt = Path(attempt)
    sources = []
    for path in sorted((attempt/'agent').glob('transcript*.json')):
        sources.extend(read_json_objects(path))
    states = attempt/'agent/states.json'
    if states.is_file():
        try:
            sources.append(read_json(states))
        except (OSError, ValueError):
            sources.append(dict(error='INVALID_AGENT_STATES_JSON'))
    errors = []
    for root in sources:
        for node in _walk(root):
            if not isinstance(node, dict):
                continue
            for key in ('agent_error', 'program_error', 'error'):
                value = node.get(key)
                if value in (None, '', False):
                    continue
                text = str(value).strip()
                if text and text.upper() not in BENIGN_TOOL_ERRORS:
                    errors.append(dict(kind=key, message=text[:500]))
    return errors


def infra_evidence(attempt, *, agent_returncode=None, timed_out=False,
                   env_returncode=None):
    
    attempt = Path(attempt)
    fragments = []
    if timed_out:
        fragments.append(dict(source='launcher', message='CLEAN_TIMEOUT'))
    if agent_returncode not in (None, 0):
        fragments.append(dict(source='agent_process',
                              message=f'AGENT_RETURNCODE={agent_returncode}'))
    if env_returncode not in (None, 0):
        fragments.append(dict(source='env_process',
                              message=f'ENV_RETURNCODE={env_returncode}'))
    for row in discover_errors(attempt):
        fragments.append(dict(source='agent', message=row['message']))
    log = attempt/'agent_process.log'
    if log.is_file():
        text = log.read_text(errors='replace').lower()
        for marker in INFRA_MARKERS:
            if marker in text:
                fragments.append(dict(source='agent_process.log', message=marker))
                break
    return fragments


def is_infrastructure_error(fragments):
    text = ' '.join(str(row.get('message', row)) for row in fragments).lower()
    return any(marker in text for marker in INFRA_MARKERS)


def retryable_runner_failure(pointer):
    
    try:
        value = read_json(pointer)
        if value.get('status') == 'INFRA_ERROR':
            return True
        if value.get('status') != 'CLEAN_INCOMPLETE':
            return False
        attempt = Path(value.get('attempt') or '')
        result = read_json(attempt/'clean_result.json')
        reasons = ' '.join(map(str, result.get('reasons') or []))
        evidence = ' '.join(map(str, result.get('infrastructure_evidence') or []))
        interrupted = int(result.get('agent_returncode') or 0) < 0
        log = attempt/'agent_process.log'
        log_text = log.read_text(errors='replace').lower() if log.is_file() else ''
        return ('RECORD_FINISH_NOT_CONFIRMED' in reasons or interrupted or
                'INTERRUPTED' in evidence.upper() or
                'modelapierror' in log_text or
                'connection error' in log_text)
    except (OSError, ValueError, TypeError):
        return False


def artifact_hashes(attempt):
    attempt = Path(attempt)
    values = {}
    for path in sorted(attempt.rglob('*')):
        if path.is_file() and not path.is_symlink():
            values[str(path.resolve())] = digest(path)
    return values


def missing_or_invalid_artifacts(attempt):
    attempt = Path(attempt)
    reasons = []
    for name in ATTEMPT_FILES:
        if not (attempt/name).is_file():
            reasons.append('MISSING:'+name)
    for name in REFERENCE_FILES:
        if not (attempt/'reference'/name).is_file():
            reasons.append('MISSING:reference/'+name)
    if not list((attempt/'agent').glob('transcript*.json')):
        reasons.append('MISSING:agent/transcript*.json')
    if not (attempt/'agent/states.json').is_file():
        reasons.append('MISSING:agent/states.json')
    video = attempt/'reference/video_validation.json'
    if video.is_file():
        try:
            if read_json(video).get('status') != 'PASS':
                reasons.append('VIDEO_VALIDATION_FAILED')
        except (OSError, ValueError):
            reasons.append('VIDEO_VALIDATION_INVALID')
    environment = attempt/'reference/clean_environment.json'
    if environment.is_file():
        try:
            value = read_json(environment)
            if (not value.get('obstacle_parked') or value.get('injection_active') or
                    value.get('recovery_enabled') or
                    value.get('original_guardian_enabled') or
                    value.get('collision_recovery_enabled') or
                    value.get('disturbance_environment_names') or
                    value.get('collision_environment_names') or
                    (value.get('active_events') not in (None, 0))):
                reasons.append('CLEAN_ENVIRONMENT_NOT_ISOLATED')
        except (OSError, ValueError):
            reasons.append('CLEAN_ENVIRONMENT_INVALID')
    return reasons


def _official(attempt):
    rows = read_rows(Path(attempt)/'reference/results.jsonl')
    return rows[-1] if rows else None


def program_integrity(attempt):
    attempt = Path(attempt)
    reasons = []
    commands = []
    program = attempt/'program.json'
    if program.is_file():
        try:
            commands = read_json(program).get('commands', [])
        except (OSError, ValueError):
            reasons.append('PROGRAM_JSON_INVALID')
    else:
        reasons.append('PROGRAM_MISSING')
    events = read_rows(attempt/'tool_events.jsonl')
    names = [row.get('event') for row in events]
    if not commands:
        reasons.append('PROGRAM_HAS_NO_COMMANDS')
    if 'RECORD_FINISHED' not in names:
        reasons.append('RECORD_FINISH_NOT_CONFIRMED')
    exceptions = [row for row in events if row.get('event') == 'TOOL_EXCEPTION']
    if exceptions:
        reasons.append('TOOL_EXCEPTION:'+str(
            exceptions[-1].get('error_type') or exceptions[-1].get('error'))[:200])
    if 'PROGRAM_COMMAND_END_ERROR' in names:
        reasons.append('PROGRAM_COMMAND_END_ERROR')
    returned = {row.get('command_id') for row in events
                if row.get('event') == 'TOOL_RETURNED'}
    expected = {row.get('id') for row in commands if isinstance(row, dict)}
    if expected and not expected <= returned:
        reasons.append('PROGRAM_COMMAND_COVERAGE')
    return reasons


def token_usage(attempt):
    
    for path in sorted((Path(attempt)/'agent').glob('transcript*.json')):
        for record in reversed(read_json_objects(path)):
            stats = record.get('stats') if isinstance(record, dict) else None
            if not isinstance(stats, dict):
                continue
            keys = ('total_input_tokens', 'total_output_tokens',
                    'cache_read_tokens', 'cache_write_tokens', 'requests',
                    'turns_used', 'tool_calls')
            if any(key in stats for key in keys):
                return dict(known=True,
                            provider_usage={key: stats.get(key) for key in keys})
    return dict(known=False, provider_usage=None)


def classify_clean_attempt(attempt, *, agent_returncode=0, timed_out=False,
                           env_returncode=None):
    
    attempt = Path(attempt)
    result = _official(attempt)
    missing = missing_or_invalid_artifacts(attempt)
    errors = discover_errors(attempt)
    integrity = program_integrity(attempt)
    infra = infra_evidence(attempt, agent_returncode=agent_returncode,
                           timed_out=timed_out, env_returncode=env_returncode)
    reasons = []
    status = None
    if is_infrastructure_error(infra):
        status = 'INFRA_ERROR'
        reasons.extend(row['message'] for row in infra)
    elif result is None:
        status = 'CLEAN_INCOMPLETE'
        reasons.append('OFFICIAL_RESULT_MISSING')
    elif missing:
        status = 'ARTIFACT_INVALID'
        reasons.extend(missing)
    elif agent_returncode not in (0, None):
        status = 'CLEAN_INCOMPLETE'
        reasons.append(f'AGENT_RETURNCODE={agent_returncode}')
    elif timed_out or not result.get('program_completed', True):
        status = 'CLEAN_INCOMPLETE'
        reasons.append('PROGRAM_DID_NOT_COMPLETE')
    elif integrity:
        status = 'CLEAN_INCOMPLETE'
        reasons.extend(integrity)
    elif result.get('artifact_error'):
        status = 'ARTIFACT_INVALID'
        reasons.append(str(result.get('artifact_error'))[:300])
    elif result.get('program_returncode') not in (0, None) or result.get('error'):
        status = 'CLEAN_INCOMPLETE'
        reasons.append(str(result.get('error') or 'PROGRAM_RETURNCODE'))
    elif errors:
        status = 'CLEAN_INCOMPLETE'
        reasons.extend(row['message'] for row in errors)
    elif result.get('benchmark_success') is True:
        status = 'CLEAN_SUCCEEDED'
    elif result.get('benchmark_success') is False:
        status = 'CLEAN_TASK_FAILED'
    else:
        status = 'ARTIFACT_INVALID'
        reasons.append('OFFICIAL_SUCCESS_NOT_BOOLEAN')
    return dict(
        schema='pyrua-clean-result-v1',
        status=status,
        eligible=status == 'CLEAN_SUCCEEDED',
        benchmark_success=(None if result is None else result.get('benchmark_success')),
        program_completed=(None if result is None else result.get('program_completed')),
        first_success_step=(None if result is None else result.get('first_success_step')),
        termination_reason=(None if result is None else result.get('termination_reason')),
        sim_steps=(None if result is None else result.get('sim_steps')),
        official_result=result,
        agent_returncode=agent_returncode,
        env_returncode=env_returncode,
        timed_out=bool(timed_out),
        reasons=reasons,
        agent_errors=errors,
        infrastructure_evidence=infra,
        missing_artifacts=missing,
        token_usage=token_usage(attempt),
        validated_at=timestamp(),
    )


def publish_clean_result(attempt, value):
    attempt = Path(attempt)
    write_json(attempt/'clean_result.json', value)
    return value


def build_clean_pointer(attempt):
    
    attempt = Path(attempt)
    result = read_json(attempt/'clean_result.json')
    config = read_json(attempt/'config.json')
    metadata_path = attempt/'reference/private_program_metadata.json'
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    snapshot_json = attempt/'private_initial_snapshot.json'
    snapshot = read_json(snapshot_json) if snapshot_json.is_file() else {}
    observation = snapshot.get('observation_npz')
    artifacts = artifact_hashes(attempt)
    program = attempt/'program.json'
    reference_steps = attempt/'reference/reference_steps.jsonl'
    private_states = attempt/'reference/private_reference_states.npz'
    return dict(
        schema='pyrua-clean-reference-v2',
        status=result['status'],
        eligible=bool(result['eligible']),
        suite=config['libero']['suite'],
        task=int(config['libero']['task_id']),
        seed=int(config['libero']['seed']),
        disturbance_seed=config.get('disturbance_seed'),
        attempt=str(attempt.resolve()),
        config=str((attempt/'config.json').resolve()),
        config_sha256=digest(attempt/'config.json'),
        program=(str(program.resolve()) if program.is_file() else None),
        program_sha256=(digest(program) if program.is_file() else None),
        snapshot=(str(snapshot_json.resolve()) if snapshot_json.is_file() else None),
        snapshot_sha256=(digest(snapshot_json) if snapshot_json.is_file() else None),
        observation_npz=(None if not observation else str(Path(observation).resolve())),
        observation_npz_sha256=(None if not observation or not Path(observation).is_file()
                               else digest(observation)),
        reference=str((attempt/'reference').resolve()),
        reference_steps_sha256=(digest(reference_steps)
                                if reference_steps.is_file() else None),
        private_reference_states_sha256=(digest(private_states)
                                         if private_states.is_file() else None),
        bddl=metadata.get('bddl', config['libero']['bddl_file']),
        bddl_sha256=metadata.get('bddl_sha256'),
        language=metadata.get('language', config['libero']['language']),
        clean_result_sha256=digest(attempt/'clean_result.json'),
        artifacts=artifacts,
        official_result=result.get('official_result'),
        published_at=timestamp(),
    )


def validate_clean_reference(pointer_path, *, require_success=True):
    
    pointer_path = Path(pointer_path)
    pointer = read_json(pointer_path)
    if pointer.get('schema') != 'pyrua-clean-reference-v2':
        raise ValueError('CLEAN_POINTER_SCHEMA_INVALID')
    if pointer.get('status') not in TERMINAL_CLEAN:
        raise ValueError('CLEAN_POINTER_STATUS_INVALID')
    if require_success and pointer.get('status') != 'CLEAN_SUCCEEDED':
        raise ValueError('CLEAN_NOT_ELIGIBLE:'+str(pointer.get('status')))
    attempt = Path(pointer['attempt'])
    result_path = attempt/'clean_result.json'
    if not result_path.is_file() or digest(result_path) != pointer['clean_result_sha256']:
        raise ValueError('CLEAN_RESULT_CHANGED')
    result = read_json(result_path)
    if result.get('status') != pointer.get('status') or require_success and not result.get('eligible'):
        raise ValueError('CLEAN_RESULT_STATUS_MISMATCH')
    current_artifacts = artifact_hashes(attempt)
    if set(current_artifacts) != set(pointer['artifacts']):
        raise ValueError('CLEAN_ARTIFACT_SET_CHANGED')
    for path, expected in pointer['artifacts'].items():
        if not Path(path).is_file() or digest(path) != expected:
            raise ValueError('CLEAN_ARTIFACT_CHANGED:'+Path(path).name)
    for key in ('program', 'config', 'snapshot'):
        if not pointer.get(key):
            if require_success:
                raise ValueError('CLEAN_REFERENCE_MISSING:'+key)
            continue
        if not Path(pointer[key]).is_file() or digest(pointer[key]) != pointer[key+'_sha256']:
            raise ValueError('CLEAN_REFERENCE_CHANGED:'+key)
    if pointer.get('observation_npz'):
        if (not Path(pointer['observation_npz']).is_file() or
                digest(pointer['observation_npz']) != pointer['observation_npz_sha256']):
            raise ValueError('CLEAN_REFERENCE_CHANGED:observation_npz')
    if pointer.get('bddl') and pointer.get('bddl_sha256'):
        if (not Path(pointer['bddl']).is_file() or
                digest(pointer['bddl']) != pointer['bddl_sha256']):
            raise ValueError('CLEAN_REFERENCE_CHANGED:bddl')
    if require_success:
        official = _official(attempt)
        if official is None or official.get('benchmark_success') is not True:
            raise ValueError('CLEAN_NOT_OFFICIALLY_SUCCESSFUL')
    return pointer
