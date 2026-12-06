# Encore integration

The source comes from the frozen Encore research release at revision `1aeb304a82479e49b8b5fac2e0fe27df114bb0f0`. It includes the original method modules, runtime adapters, programs, and schedules. The repository uses portable paths for external dependencies and keeps the original configuration names used by the runtime.

| Path | Purpose |
| --- | --- |
| [main/system](main/system/) | Online diagnosis, evidence tracking, bounded recovery, and planner handoff |
| [main/runtime](main/runtime/) | Runtime integration, sensing, physical step budgets, and collision handling |
| [main/programs](main/programs/) | Frozen Encore task programs |
| [ablation](ablation/) | Frozen diagnostic and recovery ablation configurations |
| [reproduce.py](reproduce.py) | Archived schedule validation and simulation entry point |
| [offline_demo.py](offline_demo.py) | Example observations passed to the diagnosis and handoff modules |

## Offline checks

Run from this directory with Python 3.10 or later.

```sh
python offline_demo.py
python reproduce.py --check
python reproduce.py --dry-run --arm local --job b001_local_t00_s51
python main/run_board_insert.py --check
```

The example exercises target displacement, empty grasp, and an unresolved transport case. The schedule checks validate the frozen plans and program paths. The disturbance schedules in this release are tied to the archived Encore source snapshot.

## Simulation runtime

The archived simulation runtime uses Linux, CUDA/EGL, and Python 3.12.14. The dependency versions and the runtime check are in [dependencies/official-runtime-requirements.txt](dependencies/official-runtime-requirements.txt) and [main/runtime/official_runtime.py](main/runtime/official_runtime.py).

Place compatible Encore sources, the pose extension, LIBERO Python sources, and the required LIBERO task descriptions under `dependencies/encore`, `dependencies/pose`, `dependencies/libero_python`, and `dependencies/bddl` respectively. The `--libero-data` directory supplies `assets/` and `init_files/`. Prepare a compatible `.venv` and use the launcher from this directory.

```sh
bash run_official.sh reproduce.py --run --arm original \
  --job b001_original_t00_s51 --gpus 0 \
  --libero-data /path/to/libero-data --out repro_results/original_run
```

Local recovery requires a compatible GraspVLA service. The full configuration also requires SAM3 and a planner endpoint. Supply those external model assets and service credentials through the local environment. The frozen planner configuration reads `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `LLM_FINAL_PLANNER_MODEL`. Pass the SAM3 endpoint with `--sam3-url`.
