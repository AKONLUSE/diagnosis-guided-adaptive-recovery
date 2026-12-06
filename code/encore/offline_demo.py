from dataclasses import asdict
import json
from pathlib import Path
import sys


runtime = Path(__file__).resolve().parent / "main"
sys.path[0:0] = [str(runtime), str(runtime / "system")]

from diagnostic_core import Context, GenericDiagnoser, ObjectEvidence
from recovery_handoff import handoff_required


def main():
    diagnoser = GenericDiagnoser()
    original = ObjectEvidence(center=(0.35, 0.0, 0.06), extent=(0.05, 0.05, 0.12))
    moved = ObjectEvidence(center=(0.40, 0.0, 0.06), extent=original.extent)
    examples = {
        "can_displacement": Context(
            consumed=230,
            horizon=1000,
            phase="GRASP",
            identity_consistent=True,
            target_before=original,
            target_now=moved,
        ),
        "empty_grasp": Context(
            consumed=300,
            horizon=1000,
            phase="GRASP",
            gripper_closed_command=True,
            finger_gap=0.001,
        ),
        "unresolved_transport": Context(
            consumed=690,
            horizon=1000,
            phase="TRANSPORT",
            movement_attempted=True,
            desired_xyz=(0.48, 0.28, 0.28),
            achieved_xyz=(0.38, 0.24, 0.28),
        ),
    }
    detections = {name: diagnoser.diagnose(context) for name, context in examples.items()}
    transport = examples["unresolved_transport"]
    requested = handoff_required(
        enabled=True,
        already_called=False,
        physical_stopped=False,
        remaining=transport.horizon - transport.consumed,
        verified_hold=False,
        fault_code=detections["unresolved_transport"].code,
        release_code=None,
        attempts=0,
        stalled_moves=2,
    )
    report = {name: asdict(diagnosis) for name, diagnosis in detections.items()}
    report["unresolved_transport"]["replanning_requested"] = requested
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
