





from functools import wraps
import json
from pathlib import Path

ORIGINALS = {}
POLICY = 'terminal-executed-outcome-clarity'
ACTION_CONTRACT = '''TERMINAL EXECUTION CONTRACT
You already own this recovery episode and may issue the existing bounded robot
skills without another approval. The native policy below is historical reference,
not a pending action queue. A reason describing a move does not execute it: only
your code or the first skill in your returned plan can command the robot.
Read recovery_handoff in current_scene for the entry reason and earlier local
attempts when present. Use current holding and scene observations for decisions.
Read next_action at the end of the current JSON. It summarizes actual execution,
not a guessed outcome. Printing eef/holding/points, verify(), and repeated reads
at one native_step do not move the robot or establish stability. After a read-only
round, use its returned values to select one defensible existing skill or bounded
action. Do not submit the same inspection again. If a prerequisite is missing,
obtain genuinely new relevant evidence or STOP unresolved with the missing
precondition. Never force movement, close on unobserved geometry, relax motion
guards, or claim success to escape a loop. A rejected skill must be repaired from
its reported failed precondition, not repeated unchanged. Prefer the existing
single-skill plan interface when applicable; custom Python remains available.
The usable physical budget is remaining_steps/llm_remaining_steps. llm_budget=0
means no EXTRA budget was granted beyond the shared horizon, not zero remaining
steps. All original checks and the original shared horizon still apply.
END TERMINAL EXECUTION CONTRACT

'''

PYTHON_CONTRACT = '''PYTHON SCHEMA CLARIFICATION
current_scene, holding, placement, attachment, semantic and completion are Python
dictionaries, not objects with attributes. Use current_scene['holding']['status']
or holding['status'], not current_scene.holding. Use api.move(xyz, ...),
api.grip(width_m), and api.settle(seconds). Historical bare helper move(api, xyz)
requires its explicit api argument; do not call it as move(xyz).
Receiver binding uses initial/current RGB-D semantic evidence. A historical
placement waypoint is not proof of receiver identity. If receiver_binding is
ambiguous or unobserved, do not invent a receiver floor or claim completion.
END PYTHON SCHEMA CLARIFICATION

'''


def decision_brief(scene, feedback):
    feedback = feedback or {}
    commands = feedback.get('commands') or []
    skills = feedback.get('skills') or []
    budget = scene.get('budget_guidance') or {}
    completion = scene.get('completion') or {}
    holding = scene.get('holding') or {}
    progress = feedback.get('progress_guard') or {}
    consumed = feedback.get('consumed')
    if feedback.get('error') or feedback.get('failure_report'):
        outcome = 'EXECUTION_FAILED_OR_REFUSED'
    elif commands or skills:
        outcome = 'ACTION_ATTEMPTED' if consumed else 'ACTION_ATTEMPTED_ZERO_STEPS'
    elif consumed is not None and consumed == 0:
        outcome = 'READ_ONLY_NO_PHYSICAL_PROGRESS'
    elif feedback.get('stop_accepted') is False or feedback.get('verification_required'):
        outcome = 'COMPLETION_NOT_VERIFIED'
    else:
        outcome = 'INITIAL_OR_OBSERVATION_REVIEW'
    attachment = scene.get('attachment') or {}
    carry_confirmed = (holding.get('status') == 'HOLD_VERIFIED_BY_MOTION'
                       and attachment.get('confirmed') and attachment.get('carry_allowed'))
    return dict(policy=POLICY, native_step=scene.get('native_step'),
        last_execution=outcome, physical_steps_last_round=consumed,
        command_count=len(commands), skill_attempt_count=len(skills),
        remaining_shared_steps=budget.get('remaining_steps',scene.get('remaining_physical_steps')),
        holding_status=holding.get('status'),
        confirmed_cargo_next_step=(
            'Preserve the verified grip and continue to the current receiver with carry or place. '
            'Use release only after the existing placement and grip checks.'
            if carry_confirmed and not completion.get('verified') else None),
        completion_verified=completion.get('verified',False),
        missing_completion_evidence=completion.get('missing',[]),
        last_stdout=(feedback.get('stdout') or '')[-1600:],
        last_error=feedback.get('error'), failure_report=feedback.get('failure_report'),
        progress_kind=progress.get('kind'), global_replan_required=bool(progress.get('replan')),
        conditional_existing_skills=(scene.get('skill_runtime') or {}).get('skills',[]),
        instruction=(
            'The last code executed no robot command. Use the returned measurements now. '
            'Choose one existing bounded action/skill that addresses the unresolved goal '
            'and whose measured preconditions hold. If they do not hold, obtain new '
            'relevant evidence or STOP unresolved. Reprinting the same values is not '
            'a diagnostic motion or a recovery action.'
            if outcome == 'READ_ONLY_NO_PHYSICAL_PROGRESS' else
            'Choose the next executable step from actual feedback. Resolve any refused '
            'precondition before retrying. Keep all existing measurement, budget and '
            'completion checks; STOP unresolved remains available.'))


def reset_replan_history(state, feedback):
    
    if not (feedback or {}).get('progress_guard', {}).get('replan'):
        return None
    old = state.get('history', [])
    outcomes = []
    for message in old[-8:]:
        if message.get('role') != 'user':
            continue
        try:
            value = json.loads(message.get('content', ''))
        except (ValueError, TypeError):
            continue
        if not isinstance(value, dict):
            continue
        previous = value.get('previous_execution') or {}
        outcomes.append(dict(native_step=value.get('native_step'),
            eef=value.get('eef'), holding=value.get('holding'),
            physical_steps=previous.get('consumed'),
            command_count=len(previous.get('commands') or []),
            skill_attempts=previous.get('skills') or [],
            error=previous.get('error'), failure_report=previous.get('failure_report'),
            stdout=(previous.get('stdout') or '')[-1600:]))
    summary = dict(event='GLOBAL_REPLAN_CONTEXT_RESET',
        instruction='The executor discarded the previous plan and transient Python '
        'variables. The old generated programs are obsolete and have been removed '
        'from conversation history. Retained below are execution outcomes, not a '
        'pending plan. Use the current scene, current execution feedback and original '
        'task to plan again. Re-observe only if it can resolve missing evidence; '
        'do not invent a target identity or repeat an ineffective action.',
        previous_execution_outcomes=outcomes)
    state['history'] = [dict(role='user', content=json.dumps(summary, allow_nan=False))]
    return dict(event=summary['event'], previous_history=old,
                replacement_history=state['history'])


def install():
    if ORIGINALS:
        return
    from recovery_agent import agent_rpc
    ORIGINALS.update(module=agent_rpc, system_prompt=agent_rpc.system_prompt,
                     scene_text=agent_rpc.scene_text, request_agent=agent_rpc.request_agent)

    @wraps(ORIGINALS['system_prompt'])
    def system_prompt(program_source):
        source = ORIGINALS['system_prompt'](program_source)
        
        
        import re
        prose, marker, historical = source.partition('<native_policy>')
        prose = re.sub(r'current_scene(?:\.[a-zA-Z_][a-zA-Z_0-9]*)+',
                       lambda match: 'current_scene' + ''.join("['" + name + "']"
                           for name in match.group(0).split('.')[1:]), prose)
        return ACTION_CONTRACT + prose + PYTHON_CONTRACT + marker + historical

    @wraps(ORIGINALS['scene_text'])
    def scene_text(scene, feedback):
        packet=json.loads(ORIGINALS['scene_text'](scene,feedback))
        packet['next_action']=decision_brief(scene,feedback)
        return json.dumps(packet,allow_nan=False,separators=(',',':'))

    @wraps(ORIGINALS['request_agent'])
    def request_agent(robot, request, state, folder):
        reset = reset_replan_history(state, request.get('feedback'))
        result=ORIGINALS['request_agent'](robot,request,state,folder)
        if reset is not None:
            (Path(folder)/'replan_context_reset.json').write_text(json.dumps(reset,indent=2)+'\n')
        (Path(folder)/'action_progress.json').write_text(json.dumps(
            decision_brief(request['scene'],request.get('feedback')),indent=2)+'\n')
        return result

    agent_rpc.system_prompt=system_prompt
    agent_rpc.scene_text=scene_text
    agent_rpc.request_agent=request_agent


def uninstall():
    if ORIGINALS:
        module=ORIGINALS['module']
        for name in ('system_prompt','scene_text','request_agent'):
            setattr(module,name,ORIGINALS[name])
        ORIGINALS.clear()
