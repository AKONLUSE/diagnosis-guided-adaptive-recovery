from budget_config import physical_budget_snapshot


class EpisodeStepBudget:
    def __init__(self, robot, settings):
        self.robot = robot
        self.native_horizon = settings['native_horizon']
        self.extra_steps = settings['llm_extra_steps']
        self.total_horizon = settings['total_horizon']
        self.enabled = settings['llm_enabled']
        self.phase_start = None
        self._step = robot._step_env
        robot._step_env = self.step

    def snapshot(self):
        return physical_budget_snapshot(self.native_horizon, self.extra_steps,
                                        self.phase_start, self.robot.sim_steps)

    def enter_llm(self):
        if not self.enabled:
            raise ValueError('online planning is disabled for this episode')
        if self.robot.terminated:
            raise ValueError('native physical stream stopped before LLM handoff')
        if self.phase_start is None:
            self.phase_start = int(self.robot.sim_steps)
        return self.snapshot()

    def step(self, *args, **kwargs):
        limit = self.native_horizon if self.phase_start is None else self.total_horizon
        if int(self.robot.sim_steps) >= limit:
            return
        return self._step(*args, **kwargs)
