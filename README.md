<h1 align="center">
  Diagnosis-Guided Adaptive Recovery<br>for Robot-Use Agents
</h1>

<p align="center">
  <a href="https://akonluse.github.io/diagnosis-guided-adaptive-recovery-website/"><strong>Project website</strong></a> ·
  <a href="docs/paper.pdf"><strong>Paper</strong></a> ·
  <a href="#real-robot-demonstrations"><strong>Real-robot demos</strong></a> ·
  <a href="#method"><strong>Method</strong></a> ·
  <a href="#research-code"><strong>Research code</strong></a>
</p>

<p align="center">
  <a href="docs/media/real-robot-highlights.mp4">
    <img src="docs/media/real-robot-highlights.webp" width="880" alt="Figure 4. Five real-robot disturbances, with executions from Encore and Encore with adaptive recovery.">
  </a><br>
  Figure 4 compares Encore and Encore with adaptive recovery across five representative real-robot disturbances.
</p>

<p align="center">
  <a href="docs/media/real-robot-highlights.mp4"><strong>Watch all eight real-robot comparisons at 4×</strong></a>
</p>

## Method

Disturbances can interrupt manipulation programs at different stages of execution. Online diagnosis acquires physical evidence on demand through proprioceptive monitoring, relational verification, and scene regrounding. Adaptive recovery uses that evidence to select and combine original program reuse, recovery skill invocation, and multimodal large language model–assisted replanning.

The paper also introduces **LIBERO-Disturb**, a benchmark with ten types of controlled mid-execution disturbances evaluated under matched conditions.

<p align="center">
  <a href="docs/media/figure-1.webp">
    <img src="docs/media/figure-1.webp" width="880" alt="Figure 1. Online diagnosis guides program reuse, skill invocation, or replanning after a manipulation disturbance.">
  </a>
</p>

Figure 1 shows how online diagnosis informs recovery selection and outcome verification. Select the figure to view it at full size.

## Real-robot demonstrations

The field videos show Encore on the left and Encore with diagnosis-guided adaptive recovery on the right. Each comparison follows one continuous source interval, including the perturbation and subsequent execution. Both sides play at 4× speed, with event labels shown during playback.

### Soda can placement

| Demonstration | Observed comparison |
| --- | --- |
| [Path obstruction](docs/media/path-obstruction.mp4) | Both runs use the same blue-and-white notebook. It tips during the Encore run and remains upright during the recovery run's left-side bypass. |
| [Can moved before grasp](docs/media/can-displacement.mp4) | The recovery run grasps the can at its new position and places it in the basket. |
| [Basket moved during transport](docs/media/basket-relocation.mp4) | The recovery run places the can in the relocated basket. |
| [Can tipped before grasp](docs/media/can-tipover.mp4) | The recovery run grasps the horizontal can and moves it into the basket. |
| [Can removed after grasp](docs/media/can-regrasp.mp4) | The recovery run regrasps the can and moves it into the basket. |

### Marker insertion

| Demonstration | Observed comparison |
| --- | --- |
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

## Project website

The [project website](https://akonluse.github.io/diagnosis-guided-adaptive-recovery-website/) presents the interactive demo gallery and method figure. For a local preview, open [docs/index.html](docs/index.html) from a repository checkout.
