from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RPENT_KINDS = {
    "arm_retract", "collision", "grasp_slip", "object_bump", "object_pose_change",
    "receptacle_relocate_12", "retrieve", "target_slow_drift", "target_tipover",
    "target_xy_offset",
}


def load_cases(filename):
    return json.loads((ROOT / "cases" / filename).read_text(encoding="utf-8"))


def validate_pairs(plan, expected_kinds):
    pairs = defaultdict(list)
    for row in plan["cases"]:
        pairs[row["pair"]].append(row)
    if len(pairs) != plan["pair_count"] or len(plan["cases"]) != plan["trial_count"]:
        raise ValueError("The number of scheduled cases does not match the RPent plan.")
    counts = Counter()
    identity = ("kind", "suite", "task", "seed", "disturbance_seed")
    for pair_id, rows in pairs.items():
        arms = Counter(row["arm"] for row in rows)
        match = {tuple(row[key] for key in identity) for row in rows}
        if arms != {"control": 1, "guardian": 1} or len(match) != 1:
            raise ValueError(f"Mismatched RPent case pair {pair_id}")
        counts[rows[0]["kind"]] += 1
    if set(counts) != expected_kinds:
        raise ValueError("The RPent plan has an unexpected set of disturbance kinds.")
    return dict(sorted(counts.items())), set(pairs)


def encore_check(entrypoint):
    code = ROOT.parent / "encore"
    result = subprocess.check_output([sys.executable, "-B", str(code / entrypoint), "--check"], cwd=code)
    return json.loads(result)


def main():
    rpent, base_pairs = validate_pairs(load_cases("rpent-seed51.json"), RPENT_KINDS)
    arm, arm_pairs = validate_pairs(load_cases("rpent-arm-retraction-seed51.json"), {"arm_retract"})
    if not arm_pairs <= base_pairs:
        raise ValueError("The arm retraction rerun includes cases outside the seed 51 schedule.")
    bump = load_cases("encore-targeted-object-bump.json")
    ids = {case["id"] for case in bump["cases"]}
    if len(ids) != len(bump["cases"]) or len(ids) != bump["scheduled"]:
        raise ValueError("The Encore targeted object bump case IDs are inconsistent.")
    print(json.dumps({
        "encore": encore_check("reproduce.py"),
        "encore_path_obstruction": encore_check("main/run_board_insert.py")["cases"],
        "encore_targeted_object_bump": len(ids),
        "rpent_scheduled_pairs_by_kind": rpent,
        "rpent_arm_retraction_rerun": arm["arm_retract"],
    }, indent=2))


if __name__ == "__main__":
    main()
