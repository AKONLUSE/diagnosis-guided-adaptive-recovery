import os

FULL_NATIVE_WITH_L3 = 1600
FULL_NATIVE_WITHOUT_L3 = 2000
FULL_L3_EXTRA_STEPS = 400


def budget_settings(native_horizon=1000, llm_extra_steps=400, enabled=True):
    native, extra = int(native_horizon), int(llm_extra_steps)
    if native <= 0 or extra < 0:
        raise ValueError('native horizon must be positive and LLM extra steps nonnegative')
    extra = extra if enabled else 0
    return dict(native_horizon=native, llm_extra_steps=extra,
                total_horizon=native + extra, llm_enabled=bool(enabled))


def full_budget_settings(native_horizon=None, llm_extra_steps=FULL_L3_EXTRA_STEPS, enabled=True):
    if native_horizon is None:
        native_horizon = FULL_NATIVE_WITH_L3 if enabled else FULL_NATIVE_WITHOUT_L3
    return budget_settings(native_horizon, llm_extra_steps, enabled=enabled)


def budget_from_environment(environ=None, native_default=1000):
    env = os.environ if environ is None else environ
    settings = budget_settings(
        env.get('GD_NATIVE_HORIZON', env.get('GD_HORIZON', native_default)),
        env.get('GD_LLM_EXTRA_STEPS', 400),
        enabled=env.get('GD_LLM_FINAL_ENABLED', '0') == '1')
    declared = env.get('GD_TOTAL_HORIZON')
    if declared is not None and int(declared) != settings['total_horizon']:
        raise ValueError('GD_TOTAL_HORIZON must equal native horizon plus enabled LLM extra steps')
    return settings


def environment_horizon(requested, environ=None):
    env = os.environ if environ is None else environ
    requested = int(requested or 0)
    if not any(k in env for k in ('GD_HORIZON', 'GD_NATIVE_HORIZON',
                                 'GD_TOTAL_HORIZON', 'GD_LLM_EXTRA_STEPS',
                                 'GD_LLM_FINAL_ENABLED')):
        return requested
    settings = budget_from_environment(env, native_default=requested or 1000)
    if requested not in (0, settings['native_horizon'], settings['total_horizon']):
        raise ValueError('environment horizon disagrees with recovery budget settings')
    return settings['total_horizon']


def physical_budget_snapshot(native_horizon, extra_steps, phase_start, now):
    native, extra, now = int(native_horizon), int(extra_steps), int(now)
    total = native + extra
    active = phase_start is not None
    native_used = int(phase_start) if active else now
    llm_used = max(0, now - int(phase_start)) if active else 0
    return dict(budget_phase='llm' if active else 'native',
                native_horizon=native, llm_budget=extra, total_horizon=total,
                native_steps_used=native_used,
                native_remaining_steps=max(0, native - now),
                llm_start_step=phase_start,
                llm_phase_budget=max(0, total - int(phase_start)) if active else 0,
                llm_steps_used=llm_used,
                llm_remaining_steps=max(0, total - now) if active else 0,
                llm_extra_steps_used=max(0, now - native) if active else 0,
                total_remaining_steps=max(0, total - now), physical_steps=now)
