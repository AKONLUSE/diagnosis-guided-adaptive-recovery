# Diagnosis-Guided Adaptive Recovery for Robot-Use Agents

[Paper](docs/paper.pdf) · [Research code](#research-code) · [Eight real-robot comparisons](docs/media/real-robot-highlights.mp4)

Disturbances can interrupt manipulation programs at different stages of execution. Online diagnosis acquires physical evidence on demand through proprioceptive monitoring, relational verification, and scene regrounding. Adaptive recovery uses that evidence to select and combine original program reuse, recovery skill invocation, and multimodal large language model–assisted replanning.

The paper also introduces **LIBERO-Disturb**, a benchmark with ten types of controlled mid-execution disturbances evaluated under matched conditions.

## Demonstrations

[![Encore and Encore with adaptive recovery under a real-robot path obstruction](docs/media/path-obstruction.webp)](docs/media/path-obstruction.mp4)

The field videos show Encore on the left and Encore with diagnosis-guided adaptive recovery on the right. Each comparison follows one continuous source interval, including the perturbation and subsequent execution. Both sides play at 4× speed, with event labels shown during playback.

| Real-robot demonstration | Observed comparison |
| --- | --- |
| [Path obstruction](docs/media/path-obstruction.mp4) | Both runs use the same blue-and-white notebook. It tips during the Encore run and remains upright during the recovery run's left-side bypass. |
| [Can moved before grasp](docs/media/can-displacement.mp4) | The recovery run grasps the can at its new position and places it in the basket. |
| [Basket moved during transport](docs/media/basket-relocation.mp4) | The recovery run places the can in the relocated basket. |
| [Can tipped before grasp](docs/media/can-tipover.mp4) | The recovery run grasps the horizontal can and moves it into the basket. |
| [Can removed after grasp](docs/media/can-regrasp.mp4) | The recovery run regrasps the can and moves it into the basket. |
| [Marker moved before grasp](docs/media/marker-displacement.mp4) | The recovery run releases the marker over the rack. The target slot is occluded. |
| [Rack moved during transport](docs/media/marker-rack-relocation.mp4) | The recovery run releases into the relocated rack area. The target slot is occluded. |
| [Marker rotated before grasp](docs/media/marker-rotation.mp4) | Both recordings show the operator rotating the marker. The Encore recording ends during the lift, and the recovery recording shows release into the rack area. The target slot is occluded. |

## Research code

| Component | Contents |
| --- | --- |
| [Encore](code/encore/) | Diagnosis and recovery integration, archived programs, and experiment runners |
| [PyRUA](code/pyrua/) | Diagnosis and recovery integration for the RPent runtime, including the collision and planner handoff code |
| [LIBERO-Disturb](code/libero-disturb/) | Disturbance implementations, archived case schedules, and offline validation for both integrations |

Run the Encore diagnosis example and validate the benchmark schedules with Python.

```sh
python code/encore/offline_demo.py
python code/libero-disturb/check.py
```

## Project page

Open [docs/index.html](docs/index.html) from a local checkout, or serve the site from the repository root.

```sh
python -m http.server 8000 --bind 127.0.0.1
```

Open `/docs/` on the local server. On GitHub, configure Pages to deploy from `main` and select `/docs`. [GitHub Pages publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
