# PyRUA integration for RPent

This directory contains the research integration used with RPent. The archived PyRUA source revision is `9fa2fa3a951a4e317b561c369d105626ff367dfb`.

| Source | Purpose |
| --- | --- |
| [guardian_runtime](guardian_runtime/) | Online diagnosis, evidence tracking, and local recovery |
| [bridge_agent.py](bridge_agent.py) and [terminal_agent_bridge.py](terminal_agent_bridge.py) | Recovery handoff to the online planner |
| [runtime/recovery_agent](runtime/recovery_agent/) | Recovery agent and execution interface |
| [runtime/native/pyrua_avoidance_adapter](runtime/native/pyrua_avoidance_adapter/) | Simulator adapter, disturbance hooks, collision handling, and paired-run logic |
| [LIBERO-Disturb schedules](../libero-disturb/cases/) | Frozen seed 51 cases and the arm retraction rerun |

Use Python to check the packaged schedules without starting the simulator.

```sh
python code/libero-disturb/check.py
```

For simulation, prepare the compatible Linux environment and native RPent, RLinf, LIBERO, and Robosuite 1.4.1 dependencies. The native layout expects RPent under `runtime/native/rpent` and simulator source under `runtime/native/vendor`. Set `LIBERO_CONFIG_PATH` to an external LIBERO configuration directory and `PYRUA_ROBOSUITE_ROOT` to the directory containing the Robosuite package. Supply the planner settings through `PYRUA_PLANNER_ENV`. Configure the paired runner's native VLA and SAM3 weights through `PYRUA_VLA_CHECKPOINT` and `PYRUA_SAM3_CHECKPOINT`, or pass external inference endpoints to the native handoff launcher.

The archived integration provides [paired runner options](run_paired.py) and the [native handoff launcher](runtime/native/pyrua_avoidance_adapter/scripts/run_online_handoff.py). The paper's disturbance schedule and the original paired runner describe distinct evaluation tracks. Use the archived schedules to identify the tasks, bindings, and seeds for the paper track.
