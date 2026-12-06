from types import SimpleNamespace as NS
from pathlib import Path

import pytest

from budget_config import budget_from_environment, full_budget_settings
from phase_budget import EpisodeStepBudget


def test_full_defaults_and_explicit_historical_budget(monkeypatch):
    assert full_budget_settings() == dict(native_horizon=1600,llm_extra_steps=400,
                                          total_horizon=2000,llm_enabled=True)
    assert full_budget_settings(enabled=False) == dict(native_horizon=2000,llm_extra_steps=0,
                                                       total_horizon=2000,llm_enabled=False)
    assert full_budget_settings(1000,400) == dict(native_horizon=1000,llm_extra_steps=400,
                                                  total_horizon=1400,llm_enabled=True)
    monkeypatch.setenv('DIMURE_POSE_ROOT',str(Path(__file__).resolve().parents[1]/'dependencies/pose'))
    from run_suite import suite_budget
    assert suite_budget(NS(arm='bridge',planner='on',native_horizon=None,llm_extra_steps=400))['total_horizon']==2000
    assert suite_budget(NS(arm='bridge',planner='off',native_horizon=None,llm_extra_steps=400))['native_horizon']==2000
    assert suite_budget(NS(arm='bare',planner='off',native_horizon=None,llm_extra_steps=400))['total_horizon']==1000
    assert suite_budget(NS(arm='bridge',planner='on',native_horizon=1000,llm_extra_steps=400))['total_horizon']==1400


@pytest.mark.parametrize('enabled,native,extra',[(True,1600,400),(False,2000,0)])
def test_coordinator_environment_budget_matches_full(enabled,native,extra):
    env=dict(GD_NATIVE_HORIZON=str(native),GD_HORIZON=str(native),GD_LLM_EXTRA_STEPS=str(extra),
             GD_TOTAL_HORIZON='2000',GD_LLM_FINAL_ENABLED='1' if enabled else '0')
    assert budget_from_environment(env)==full_budget_settings(enabled=enabled)
    env['GD_TOTAL_HORIZON']='1999'
    with pytest.raises(ValueError,match='must equal'):budget_from_environment(env)


def test_native_l3_handoff_and_absolute_ceiling():
    class Robot:
        def __init__(self):self.sim_steps=0;self.terminated=False
        def _step_env(self):self.sim_steps+=1
    robot=Robot();budget=EpisodeStepBudget(robot,full_budget_settings())
    robot.sim_steps=1599;robot._step_env();robot._step_env()
    assert robot.sim_steps==1600
    assert budget.enter_llm()['llm_phase_budget']==400
    robot.sim_steps=1999;robot._step_env();robot._step_env()
    assert robot.sim_steps==2000
    early=Robot();other=EpisodeStepBudget(early,full_budget_settings())
    early.sim_steps=500
    assert other.enter_llm()['llm_phase_budget']==1500


def test_no_l3_runs_up_to_2000_and_cannot_transfer():
    class Robot:
        def __init__(self):self.sim_steps=1999;self.terminated=False
        def _step_env(self):self.sim_steps+=1
    robot=Robot();budget=EpisodeStepBudget(robot,full_budget_settings(enabled=False))
    robot._step_env();robot._step_env()
    assert robot.sim_steps==2000
    with pytest.raises(ValueError,match='disabled'):budget.enter_llm()
