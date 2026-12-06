
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .clean_validation import validate_clean_reference
from .common import Case, digest, read_json, timestamp
from .jobs import write_jsonl


BANK_FAILURE_STATUSES = {
    'CLEAN_NOT_ELIGIBLE',
    'CLEAN_REPLAY_MISMATCH',
    'GENERATION_FAILED',
    'GENERATION_ERROR',
    'GENERATION_INTERRUPTED',
    'HALFWAY_NOT_PHYSICALLY_VERIFIED',
    'SCENE_CERTIFICATE_INVALID',
}

TERMINAL_BANK_STATUSES = BANK_FAILURE_STATUSES | {
    'V3_READY',
    'BACKUP_VERIFIED_UNCERTIFIED',
    'BLOCKED_CLEAN_TASK_FAILED',
    'BLOCKED_CLEAN_INCOMPLETE',
    'BLOCKED_INFRA_ERROR',
    'BLOCKED_ARTIFACT_INVALID',
    'BLOCKED_PENDING_CLEAN',
}


def _case(slot):
    return Case(slot['suite'], int(slot['task']), int(slot['seed']),
                int(slot['disturbance_seed']), slot.get('cell', ''))


def clean_row(slot, run_root):
    run_root = Path(run_root)
    pointer_path = Path(slot['reference_pointer'])
    row = dict(slot)
    row.update(case_id=slot['case_id'], stage='clean', status='PENDING_CLEAN',
               eligible=False, clean_result=None, attempt=None,
               reference_pointer=str(pointer_path), pointer_sha256=None,
               reasons=[], official_success=None)
    if not pointer_path.is_file():
        job = run_root/'state/jobs'/f'{slot["case_id"]}.json'
        if job.is_file():
            value = read_json(job)
            status = value.get('clean_status')
            if status in {'CLEAN_SUCCEEDED', 'CLEAN_TASK_FAILED',
                          'CLEAN_INCOMPLETE', 'INFRA_ERROR',
                          'ARTIFACT_INVALID'}:
                row.update(status=status, reasons=[value.get('error') or
                                                   'worker reported no pointer'])
            elif value.get('state') in {'INTERRUPTED', 'INFRA_ERROR'}:
                row.update(status='INFRA_ERROR',
                           reasons=[value.get('error') or value.get('state')])
        if row['status'] == 'PENDING_CLEAN':
            return row
    if not pointer_path.is_file():
        return row
    try:
        pointer = validate_clean_reference(pointer_path, require_success=False)
    except Exception as exc:
        row.update(status='ARTIFACT_INVALID', reasons=[str(exc)[:300]],
                   pointer_sha256=digest(pointer_path))
        return row
    result = read_json(Path(pointer['attempt'])/'clean_result.json')
    row.update(status=pointer['status'], eligible=bool(pointer['eligible']),
               clean_result=str(Path(pointer['attempt'])/'clean_result.json'),
               attempt=pointer['attempt'], pointer_sha256=digest(pointer_path),
               program_path=pointer['program'], program_sha256=pointer['program_sha256'],
               config_path=pointer['config'], config_sha256=pointer['config_sha256'],
               snapshot_path=pointer['snapshot'],
               snapshot_sha256=pointer['snapshot_sha256'],
               reference_dir=pointer['reference'],
               reference_steps_sha256=pointer['reference_steps_sha256'],
               private_reference_states_sha256=pointer[
                   'private_reference_states_sha256'],
               bddl=pointer['bddl'], bddl_sha256=pointer['bddl_sha256'],
               language=pointer['language'],
               official_success=result.get('benchmark_success'),
               first_success_step=result.get('first_success_step'),
               termination_reason=result.get('termination_reason'),
               sim_steps=result.get('sim_steps'),
               reasons=result.get('reasons', []),
               clean_elapsed_s=result.get('elapsed_s'),
               token_usage=result.get('token_usage'))
    return row


def write_clean_index(run_root, slots):
    run_root = Path(run_root)
    rows = [clean_row(slot, run_root) for slot in slots]
    clean = run_root/'clean'
    write_jsonl(clean/'CLEAN_INDEX.jsonl', rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (clean/'CLEAN_INDEX.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    _write_clean_report(clean/'REPORT.md', rows)
    sealed = dict(schema='pyrua-clean-index-seal-v1', sealed_at=timestamp(),
                  planned=len(rows),
                  terminal=sum(row['status'] in {
                      'CLEAN_SUCCEEDED', 'CLEAN_TASK_FAILED', 'CLEAN_INCOMPLETE',
                      'INFRA_ERROR', 'ARTIFACT_INVALID'} for row in rows),
                  index_sha256=digest(clean/'CLEAN_INDEX.jsonl'))
    from .common import write_json
    write_json(clean/'CLEAN_INDEX.seal.json', sealed)
    return rows


def _write_clean_report(path, rows):
    statuses = Counter(row['status'] for row in rows)
    per_suite = {}
    for suite in ('libero_spatial', 'libero_goal', 'libero_object'):
        selected = [row for row in rows if row['suite'] == suite]
        per_suite[suite] = dict(Counter(row['status'] for row in selected))
    lines = [
        '# GLM clean seed bank input',
        '',
        f'Planned slots: {len(rows)}',
        '',
        f'Clean statuses: {dict(statuses)}',
        '',
        'Official success and eligible artifacts are separate fields. '
        'Natural task failures are retained and are never retried as a clean success.',
        '',
        '## Per suite',
        '',
    ]
    for suite, counts in per_suite.items():
        lines.append(f'- `{suite}`: {counts}')
    lines.extend(['', '## Slots', '',
                  '| Case | Status | Official | Eligible | Reasons |',
                  '|---|---|---:|---:|---|'])
    for row in rows:
        reasons = '; '.join(map(str, row.get('reasons') or []))[:240]
        lines.append(f'| {row["case_id"]} | {row["status"]} | '
                     f'{row.get("official_success")} | {row["eligible"]} | {reasons} |')
    Path(path).write_text('\n'.join(lines)+'\n')


def _bank_binding(clean):
    if clean['status'] != 'CLEAN_SUCCEEDED' or not clean['eligible']:
        return None
    from .generation import reference_binding
    return reference_binding(clean['reference_dir'])


def _bank_state(clean, run_root):
    if clean['status'] != 'CLEAN_SUCCEEDED':
        return dict(status='BLOCKED_'+clean['status'], bank=None,
                    reason='clean outcome is not eligible')
    try:
        binding = _bank_binding(clean)
    except Exception as exc:
        return dict(status='BLOCKED_ARTIFACT_INVALID', bank=None,
                    reason=str(exc)[:300])
    from .bank import SceneBank
    from .common import identity
    bank = SceneBank(Path(run_root)/'bank')
    case = Case(clean['suite'], int(clean['task']), int(clean['seed']),
                int(clean['disturbance_seed']), clean.get('cell', ''))
    folder = bank.folder(case, binding)
    if (folder/'manifest.json').is_file():
        try:
            item = bank.lookup(case, binding)
            return dict(status=item['status'], bank=item, binding=binding,
                        folder=str(folder), reason=None)
        except Exception as exc:
            return dict(status='ARTIFACT_INVALID', bank=None, binding=binding,
                        folder=str(folder), reason=str(exc)[:300])
    failures = sorted(folder.glob('attempt_*/failure.json')) if folder.is_dir() else []
    if failures:
        failure = read_json(failures[-1])
        return dict(status=failure.get('status', 'GENERATION_FAILED'), bank=None,
                    binding=binding, folder=str(folder),
                    reason=failure.get('reason'))
    job = Path(run_root)/'state/jobs'/f'{clean["case_id"]}.json'
    if job.is_file():
        value = read_json(job)
        status = value.get('bank_status') or value.get('state')
        if status in TERMINAL_BANK_STATUSES:
            return dict(status=status, bank=None, binding=binding,
                        folder=str(folder), reason=value.get('error'))
    attempts = sorted(folder.glob('attempt_*')) if folder.is_dir() else []
    return dict(status='PENDING_BANK', bank=None, binding=binding,
                folder=str(folder), reason=(
                    None if not attempts else 'generation attempt has no terminal result'))


def bank_row(clean, run_root):
    state = _bank_state(clean, run_root)
    binding = state.get('binding')
    bank = state.get('bank') or {}
    folder = state.get('folder') or ''
    attempts = sorted(Path(folder).glob('attempt_*')) if folder and Path(folder).is_dir() else []
    scenario = bank.get('scenario')
    scene = read_json(scenario) if scenario and Path(scenario).is_file() else {}
    certification = scene.get('certification', {}) if isinstance(scene, dict) else {}
    return dict(
        case_id=clean['case_id'], suite=clean['suite'], task=clean['task'],
        cell=clean['cell'], language=clean['language'], bddl=clean['bddl'],
        bddl_sha256=clean.get('bddl_sha256'), seed=clean['seed'],
        disturbance_seed=clean['disturbance_seed'], status=state['status'],
        reason=state.get('reason'), clean_status=clean['status'],
        clean_result=clean.get('clean_result'),
        clean_pointer=clean.get('reference_pointer'),
        clean_pointer_sha256=clean.get('pointer_sha256'),
        program=clean.get('program_path'), program_sha256=clean.get('program_sha256'),
        config=clean.get('config_path'), config_sha256=clean.get('config_sha256'),
        snapshot=clean.get('snapshot_path'), snapshot_sha256=clean.get('snapshot_sha256'),
        implementation_sha256=(binding or {}).get('implementation_sha256'),
        binding_sha256=(None if binding is None else identity(binding)),
        bank_folder=folder or None, generation_attempts=[str(p) for p in attempts],
        scenario=scenario, scenario_sha256=scene.get('sha256'),
        certificate=certification,
        activation_command=certification.get('activation_command'),
        activation_step=certification.get('activation_step'),
        contact_audit=(bank.get('artifacts') if bank else None),
        negative_official_result=bank.get('negative_official_result'),
        positive_official_result=bank.get('positive_official_result'),
        video_paths=scene.get('videos') if isinstance(scene, dict) else None,
    )


def write_bank_indexes(run_root, clean_rows):
    run_root = Path(run_root)
    rows = [bank_row(clean, run_root) for clean in clean_rows]
    root = run_root/'bank_index'
    write_jsonl(root/'ALL_90.jsonl', rows)
    for suite in ('libero_spatial', 'libero_goal', 'libero_object'):
        selected = [row for row in rows if row['suite'] == suite]
        write_jsonl(root/f'{suite}.jsonl', selected)
        fields = list(dict.fromkeys(key for row in selected for key in row))
        with (root/f'{suite}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selected)
    _write_bank_report(root/'REPORT.md', rows)
    return rows


def _write_bank_report(path, rows):
    statuses = Counter(row['status'] for row in rows)
    clean = Counter(row['clean_status'] for row in rows)
    per_suite = {}
    for suite in ('libero_spatial', 'libero_goal', 'libero_object'):
        per_suite[suite] = dict(Counter(
            row['status'] for row in rows if row['suite'] == suite))
    lines = [
        '# GLM clean → PyRUA collision bank',
        '',
        f'Planned slots: {len(rows)}',
        '',
        f'Bank statuses: {dict(statuses)}',
        '',
        f'Clean inputs: {dict(clean)}',
        '',
        'Every planned slot remains visible. `V3_READY` and '
        '`BACKUP_VERIFIED_UNCERTIFIED` are not interchangeable.',
        '',
        '## Per suite',
        '',
    ]
    for suite, counts in per_suite.items():
        lines.append(f'- `{suite}`: {counts}')
    lines.extend(['', '## Slots', '',
                  '| Case | Clean | Bank | Reason |', '|---|---|---|---|'])
    for row in rows:
        lines.append(f'| {row["case_id"]} | {row["clean_status"]} | '
                     f'{row["status"]} | {str(row.get("reason") or "")[:200]} |')
    Path(path).write_text('\n'.join(lines)+'\n')
