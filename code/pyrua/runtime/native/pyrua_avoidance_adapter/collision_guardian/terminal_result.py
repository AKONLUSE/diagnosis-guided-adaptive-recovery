



import json
from pathlib import Path


def terminal_execution(case):
    folder = Path(case)/'evidence/recovery_agent'
    result_path = folder/'agent_result.json'
    life_path = folder/'agent_lifecycle.jsonl'
    try:
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        life = [json.loads(line) for line in life_path.read_text().splitlines() if line.strip()] if life_path.exists() else []
        if not isinstance(result, dict) or any(not isinstance(row, dict) for row in life):
            raise ValueError('terminal records must be objects')
    except (OSError, ValueError):
        return dict(terminal_agent_entered=None, terminal_agent_result={},
                    terminal_execution_status='IMPLEMENTATION_ERROR',
                    terminal_agent_error='TERMINAL_RESULT_UNREADABLE')
    entered = any(row.get('event') == 'AGENT_ENTER' for row in life)
    status = result.get('execution_status')
    reason = result.get('reason')
    error_status = status.upper() if status in ('agent_error', 'infrastructure_error') else None
    if error_status is None and reason == 'API_ERROR':
        error_status = 'INFRASTRUCTURE_ERROR'
    if error_status is None and reason in ('AGENT_ERROR', 'AGENT_INITIALIZATION_ERROR'):
        error_status = 'AGENT_ERROR'
    if entered and not result:
        error_status, reason = 'IMPLEMENTATION_ERROR', 'TERMINAL_RESULT_MISSING_AFTER_ENTRY'
    return dict(terminal_agent_entered=entered, terminal_agent_result=result,
                terminal_execution_status=error_status or ('COMPLETE' if entered else 'NOT_ENTERED'),
                terminal_agent_error=reason if error_status else None)


def apply_terminal_execution(case, row):
    
    value = dict(row)
    info = terminal_execution(case)
    value.update(info)
    if info['terminal_agent_error']:
        value.update(raw_runner_status=row.get('status'),
                     status=info['terminal_execution_status'],
                     error=info['terminal_agent_error'])
    return value
