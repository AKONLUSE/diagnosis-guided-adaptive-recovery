
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .common import digest, identity, read_json, timestamp, write_json
from .vendor.bridge.guardian_gmo import GAIN, SCALE_FLOOR_NM, sustained_peak
from .vendor.bridge.guardian_gmo_v2 import (
    DEFAULT_RANKS,
    SCHEMA,
    consensus_score,
    validate_calibration,
)


PROTOCOL = "pyrua-gmo-clean30-v1"
ANOMALY_CLASSES = frozenset(("arm_scene", "arm_self", "gripper_scene"))


def _sha(path: Path) -> str:
    return digest(path)


def _split_cases(root: Path) -> dict[str, str]:
    split = read_json(root / "split.json")
    result = {}
    for group in split.get("groups", {}).values():
        for key in ("fit", "threshold"):
            for case in group.get(key, ()):
                if str(case) in result:
                    raise ValueError("DUPLICATE_EPISODE_IN_SPLIT:" + str(case))
                result[str(case)] = key
    if list(result.values()).count("fit") != 20 or list(result.values()).count("threshold") != 10:
        raise ValueError("INVALID_CLEAN30_GLOBAL_SPLIT_COUNTS")
    return result


def _annotation_intervals(
    reference: Path,
    *,
    pre_s: float,
    post_s: float,
    force_threshold_n: float = 0.1,
) -> tuple[list[tuple[float, float]], dict[str, int]]:
    path = reference / "calibration_contacts.jsonl"
    intervals = []
    counts: dict[str, int] = defaultdict(int)
    if not path.is_file():
        return intervals, counts
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = __import__("json").loads(line)
            category = str(row.get("contact_class") or "unknown")
            
            
            names = row.get('bodies') or []
            if category == 'unknown' and len(names) == 2:
                fingers = [str(name).startswith('gripper0') for name in names]
                if sum(fingers) == 1:
                    other = str(names[1 - fingers.index(True)])
                    held = row.get('held_bodies') or []
                    if not other.startswith(('robot0', 'gripper0')):
                        category = ('held_scene_contact' if any(
                            other == body or other.startswith(body + '_') for body in held
                        ) else 'gripper_scene')
            counts[category] += 1
            if category in ANOMALY_CLASSES and abs(float(row.get('force_n', 0.0))) >= force_threshold_n:
                time_s = float(row["sim_time_s"])
                intervals.append(
                    (time_s - float(pre_s), time_s + float(post_s))
                )
        except (ValueError, TypeError, KeyError):
            counts["invalid"] += 1
    
    
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged, dict(counts)


def _mask_intervals(
    times: np.ndarray,
    intervals: Iterable[tuple[float, float]],
) -> np.ndarray:
    keep = np.ones(len(times), bool)
    for start, end in intervals:
        keep &= ~((times >= start) & (times <= end))
    return keep


def load_trace_segments(
    trace_path: str | Path,
    *,
    phase: str | None = None,
    annotations: Iterable[tuple[float, float]] = (),
) -> list[dict[str, np.ndarray]]:
    
    trace_path = Path(trace_path)
    with np.load(trace_path, allow_pickle=False) as data:
        required = ("time_s", "residual_nm", "phase")
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError("TRACE_ARRAYS_MISSING:" + ",".join(missing))
        times = np.asarray(data["time_s"], float)
        residual = np.asarray(data["residual_nm"], float)
        phases = np.asarray(data["phase"]).astype(str)
        reset = (
            np.asarray(data["reset"], bool)
            if "reset" in data
            else np.zeros(len(times), bool)
        )
    if (
        times.ndim != 1
        or residual.ndim != 2
        or residual.shape != (len(times), 7)
        or phases.shape != times.shape
        or reset.shape != times.shape
        or not np.isfinite(times).all()
        or not np.isfinite(residual).all()
    ):
        raise ValueError("TRACE_DIMENSIONS_OR_FINITENESS")
    keep = ~reset & _mask_intervals(times, annotations)
    if phase is not None:
        keep &= phases == phase
    result = []
    start = 0
    for index in range(1, len(times) + 1):
        boundary = (
            index == len(times)
            or not keep[index - 1]
            or not keep[index]
            or phases[index] != phases[index - 1]
            or times[index] <= times[index - 1]
            or times[index] - times[index - 1] > 0.01 + 1e-12
        )
        if boundary:
            if index > start and keep[start:index].all():
                result.append(
                    dict(
                        time_s=times[start:index].copy(),
                        residual_nm=residual[start:index].copy(),
                        phase=phases[start:index].copy(),
                    )
                )
            start = index
    return result


def _entry(trace_path: Path, split: str, policy: dict[str, Any]) -> dict[str, Any]:
    meta_path = trace_path.with_name("motor_trace.meta.json")
    meta = read_json(meta_path)
    if not meta.get("collection_complete") or not meta.get("data_usable"):
        raise ValueError("TRACE_NOT_COMPLETE_OR_USABLE:" + str(trace_path))
    if (
        meta.get("backend") != "pyrua-rpent"
        or meta.get("protocol") != PROTOCOL
        or meta.get("clean") is not True
        or any(meta.get(key) is not False for key in (
            "injection_enabled", "legacy_recovery_enabled", "collision_recovery_enabled"
        ))
    ):
        raise ValueError("TRACE_NOT_CLEAN30_COLLECTION:" + str(trace_path))
    reference = trace_path.parent
    if not (reference / "calibration_contacts.jsonl").is_file():
        raise ValueError("TRACE_CONTACT_AUDIT_MISSING:" + str(trace_path))
    with np.load(trace_path, allow_pickle=False) as data:
        if 'nominal_sha256' not in data or str(data['nominal_sha256']) != meta['nominal_sha256']:
            raise ValueError("TRACE_NOMINAL_MODEL_MISMATCH:" + str(trace_path))
    
    
    from .clean_validation import infra_evidence, is_infrastructure_error
    if is_infrastructure_error(infra_evidence(reference.parent)):
        raise ValueError("TRACE_AGENT_INFRASTRUCTURE_ERROR:" + str(trace_path))
    intervals, contact_counts = _annotation_intervals(
        reference,
        pre_s=float(policy["anomaly_pre_padding_s"]),
        post_s=float(policy["anomaly_post_padding_s"]),
        force_threshold_n=float(policy.get('force_threshold_n', 0.1)),
    )
    segments = load_trace_segments(trace_path, annotations=intervals)
    if not segments:
        raise ValueError("TRACE_HAS_NO_USABLE_SEGMENT:" + str(trace_path))
    nominal_xml = reference / "gmo_nominal.xml"
    if not nominal_xml.is_file():
        raise ValueError("NOMINAL_XML_MISSING:" + str(nominal_xml))
    return dict(
        trace=trace_path,
        meta=meta,
        meta_path=meta_path,
        reference=reference,
        nominal_xml=nominal_xml,
        nominal_xml_text=nominal_xml.read_text(),
        nominal_xml_sha256=_sha(nominal_xml),
        split=split,
        segments=segments,
        annotation_intervals=intervals,
        contact_counts=contact_counts,
    )


def collect_entries(root: str | Path, policy: dict[str, Any]) -> dict[str, Any]:
    root = Path(root)
    split_map = _split_cases(root)
    entries = []
    skipped = []
    seen_cases = set()
    for meta_path in sorted(root.rglob("motor_trace.meta.json")):
        meta = read_json(meta_path)
        suite = str(meta.get("suite", ""))
        task = int(meta.get("task", -1))
        seed = int(meta.get("seed", -1))
        case = f"{suite}__t{task:02d}__s{seed}"
        split = split_map.get(case)
        if split is None:
            skipped.append(dict(path=str(meta_path), reason="NOT_IN_FIXED_SPLIT"))
            continue
        if case in seen_cases:
            skipped.append(
                dict(path=str(meta_path), reason="DUPLICATE_EPISODE_ATTEMPT")
            )
            continue
        try:
            entries.append(
                _entry(
                    meta_path.with_name("motor_trace.npz"),
                    split,
                    policy,
                )
            )
            seen_cases.add(case)
        except Exception as exc:
            skipped.append(
                dict(
                    path=str(meta_path),
                    reason=f"{type(exc).__name__}:{str(exc)[:200]}",
                )
            )
    return dict(entries=entries, skipped=skipped, split_map=split_map)


def _validate_continuation_snapshots(
    root: Path, manifest: dict[str, Any]
) -> None:
    continuation = manifest.get("continuation")
    if not continuation:
        return
    provenance = read_json(root / "CONTINUATION_ARTIFACT_PROVENANCE.json")
    if provenance.get("schema") != "pyrua-gmo-clean30-continuation-artifacts-v1":
        raise ValueError("CONTINUATION_PROVENANCE_SCHEMA_INVALID")
    expected = set(continuation.get("inherited_case_ids") or [])
    actual = set(provenance.get("slots") or {})
    if actual != expected:
        raise ValueError("CONTINUATION_PROVENANCE_CASES_MISMATCH")
    for case_id, row in provenance["slots"].items():
        slot = next(
            item for item in manifest["slots"] if item["case_id"] == case_id
        )
        child_attempt = (
            Path(manifest["run_root"])
            / "clean_references"
            / slot["suite"]
            / f"t{int(slot['task']):02d}"
            / f"s{int(slot['seed'])}"
            / "attempt_001"
        )
        parent_attempt = Path(row["parent_reference"]).parent
        groups = (
            ("reference", row.get("copied_files") or {}),
            ("attempt", row.get("copied_attempt_files") or {}),
        )
        for group, files in groups:
            child_base = child_attempt / group if group == "reference" else child_attempt
            parent_base = (
                Path(row["parent_reference"])
                if group == "reference"
                else parent_attempt
            )
            for name, expected_hash in files.items():
                child = child_base / name
                parent = parent_base / name
                if not child.is_file() or _sha(child) != expected_hash:
                    raise ValueError(
                        "CONTINUATION_SNAPSHOT_HASH_MISMATCH:"
                        + case_id
                        + ":"
                        + name
                    )
                if not parent.is_file() or _sha(parent) != expected_hash:
                    raise ValueError(
                        "CONTINUATION_PARENT_HASH_MISMATCH:"
                        + case_id
                        + ":"
                        + name
                    )


def _phase_values(
    entries: Iterable[dict[str, Any]],
    phase: str,
) -> np.ndarray:
    chunks = [
        segment["residual_nm"]
        for entry in entries
        for segment in entry["segments"]
        if segment["phase"][0] == phase and len(segment["phase"])
    ]
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7))


def _threshold_peaks(
    entries: Iterable[dict[str, Any]],
    phase: str,
    bias: np.ndarray,
    scale: np.ndarray,
    rank: int,
) -> list[float]:
    peaks = []
    for entry in entries:
        for segment in entry["segments"]:
            if segment["phase"][0] != phase:
                continue
            if segment['time_s'][-1] - segment['time_s'][0] < .010 - 1e-9:
                continue
            normalized = np.abs(segment["residual_nm"] - bias) / scale
            score = np.partition(normalized, -rank, axis=1)[:, -rank]
            peaks.append(
                float(
                    sustained_peak(
                        segment["time_s"],
                        score,
                        segment["phase"],
                    )
                )
            )
    return peaks


def _consensus_peaks(
    entries: Iterable[dict[str, Any]],
    profile: dict[str, Any],
) -> list[float]:
    peaks = []
    for entry in entries:
        for segment in entry["segments"]:
            scores = np.asarray(
                [
                    consensus_score(row, phase, profile)
                    for row, phase in zip(
                        segment["residual_nm"],
                        segment["phase"],
                    )
                ]
            )
            peaks.append(
                float(
                    sustained_peak(
                        segment["time_s"],
                        scores,
                        segment["phase"],
                    )
                )
            )
    return peaks


def fit_group(
    entries: list[dict[str, Any]],
    *,
    protocol: str,
    split_hash: str,
    source_commit: str,
    policy: dict[str, Any],
    expected_fit_episodes: int = 20,
    expected_threshold_episodes: int = 10,
) -> dict[str, Any]:
    fit_entries = [entry for entry in entries if entry["split"] == "fit"]
    threshold_entries = [
        entry for entry in entries if entry["split"] == "threshold"
    ]
    if (len(fit_entries) != expected_fit_episodes
            or len(threshold_entries) != expected_threshold_episodes
            or not fit_entries or not threshold_entries):
        return dict(
            status="DATA_INSUFFICIENT",
            fit_episodes=len(fit_entries),
            threshold_episodes=len(threshold_entries),
            reason="CLEAN30_SPLIT_COUNTS",
        )
    episode_groups = [entry["meta"]["episode_group"] for entry in entries]
    if len(set(episode_groups)) != len(episode_groups):
        return dict(status="DATA_INSUFFICIENT", reason="DUPLICATE_EPISODE_GROUP")
    xmls = {entry["nominal_xml_text"] for entry in entries}
    hashes = {entry["meta"]["nominal_sha256"] for entry in entries}
    if len(xmls) != 1 or len(hashes) != 1:
        return dict(
            status="DATA_INSUFFICIENT",
            reason="NOMINAL_MODEL_IDENTITY_MISMATCH",
        )
    nominal_xml = next(iter(xmls))
    nominal_sha256 = next(iter(hashes))
    if any(entry["nominal_xml_sha256"] != nominal_sha256 for entry in entries):
        return dict(
            status="DATA_INSUFFICIENT",
            reason="NOMINAL_XML_HASH_MISMATCH",
        )
    profile = dict(
        schema=SCHEMA,
        version="gmo-v2",
        backend="pyrua-rpent",
        gain_s_inv=GAIN,
        threshold=1.0,
        nominal_xml=nominal_xml,
        nominal_sha256=nominal_sha256,
        phases={},
        persistence_s=0.010,
        release_s=0.050,
        development_only=True,
        formal_pyrua_40_20=False,
        protocol=protocol,
        source_commit=source_commit,
        split_sha256=split_hash,
        annotation_policy=policy,
        annotation_policy_sha256=identity(policy),
        fit_episode_groups=sorted(
            entry["meta"]["episode_group"] for entry in fit_entries
        ),
        threshold_episode_groups=sorted(
            entry["meta"]["episode_group"] for entry in threshold_entries
        ),
        fit_seeds=sorted({int(entry["meta"]["seed"]) for entry in fit_entries}),
        threshold_seeds=sorted(
            {int(entry["meta"]["seed"]) for entry in threshold_entries}
        ),
        input_sha256={
            str(entry["trace"]): _sha(entry["trace"])
            for entry in entries
        },
        excluded_contact_counts=dict(
            sorted(
                {
                    key: sum(
                        entry["contact_counts"].get(key, 0)
                        for entry in entries
                    )
                    for key in set().union(
                        *(entry["contact_counts"] for entry in entries)
                    )
                }.items()
            )
        ),
    )
    for phase, rank in (("open", 3), ("closed", 2)):
        values = _phase_values(fit_entries, phase)
        if len(values) < 100:
            return dict(
                status="DATA_INSUFFICIENT",
                reason=f"INSUFFICIENT_FIT_{phase.upper()}",
                samples=len(values),
            )
        bias = np.median(values, axis=0)
        scale = np.maximum(
            1.4826 * np.median(np.abs(values - bias), axis=0),
            SCALE_FLOOR_NM,
        )
        peaks = _threshold_peaks(
            threshold_entries,
            phase,
            bias,
            scale,
            rank,
        )
        threshold_samples = len(_phase_values(threshold_entries, phase))
        if not peaks or threshold_samples < 100:
            return dict(
                status="DATA_INSUFFICIENT",
                reason=f"NO_THRESHOLD_{phase.upper()}_SEGMENTS",
            )
        profile["phases"][phase] = dict(
            bias_nm=bias.tolist(),
            scale_nm=scale.tolist(),
            rank=rank,
            threshold=max(
                3.0,
                float(np.nextafter(max(peaks), np.inf)),
            ),
            samples=len(values),
            threshold_samples=threshold_samples,
            fit_episodes_with_phase=sum(any(
                len(s["phase"]) and s["phase"][0] == phase
                for s in entry["segments"]
            ) for entry in fit_entries),
            threshold_episodes_with_phase=sum(any(
                len(s["phase"]) and s["phase"][0] == phase
                for s in entry["segments"]
            ) for entry in threshold_entries),
            clean_sustained_peaks=peaks,
        )
    consensus_peaks = _consensus_peaks(threshold_entries, profile)
    profile["threshold"] = max(
        1.0,
        float(np.nextafter(max(consensus_peaks), np.inf)),
    )
    profile["calibration_alarm_cases"] = sum(
        peak > profile["threshold"] for peak in consensus_peaks
    )
    validate_calibration(profile)
    return dict(status="READY", profile=profile)


def fit_run(
    root: str | Path,
    *,
    protocol: str = PROTOCOL,
    background: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    if protocol != PROTOCOL:
        raise ValueError("UNSUPPORTED_FIT_PROTOCOL")
    manifest = read_json(root / "manifest.json")
    from .generation import implementation_binding
    fit_binding = implementation_binding()
    _validate_continuation_snapshots(root, manifest)
    policy = dict(
        schema="pyrua-gmo-contact-annotation-policy-v2",
        anomaly_pre_padding_s=0.010,
        anomaly_post_padding_s=0.250,
        excluded_classes=sorted(ANOMALY_CLASSES),
        force_threshold_n=0.1,
        legacy_unknown_gripper_scene_reclassification=True,
    )
    collected = collect_entries(root, policy)
    groups = defaultdict(list)
    for entry in collected["entries"]:
        groups[entry["meta"]["nominal_sha256"]].append(entry)
    collected_cases = {
        f"{e['meta']['suite']}__t{int(e['meta']['task']):02d}__s{int(e['meta']['seed'])}"
        for e in collected["entries"]
    }
    missing_cases = sorted(set(collected["split_map"]) - collected_cases)
    profiles = {}
    profiles_dir = root / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)
    for nominal, entries in sorted(groups.items()):
        fit_count = sum(e["split"] == "fit" for e in entries)
        threshold_count = sum(e["split"] == "threshold" for e in entries)
        if missing_cases:
            profiles[nominal] = dict(
                status="DATA_INSUFFICIENT", reason="CLEAN30_EPISODES_MISSING",
                fit_episodes=fit_count, threshold_episodes=threshold_count,
            )
            continue
        result = fit_group(
            entries,
            protocol=protocol,
            split_hash=digest(root / "split.json"),
            source_commit=manifest["source"]["source_commit"],
            policy=policy,
            expected_fit_episodes=fit_count,
            expected_threshold_episodes=threshold_count,
        )
        if result["status"] != "READY":
            profiles[nominal] = result
            continue
        profile = result["profile"]
        profile["collection_source_commits"] = sorted(
            {str(entry["meta"].get("source_commit")) for entry in entries}
        )
        profile["collection_implementation_sha256"] = sorted(
            {
                str(entry["meta"].get("implementation_sha256"))
                for entry in entries
            }
        )
        if manifest.get("continuation"):
            profile["collection_continuation"] = manifest["continuation"]
        path = profiles_dir / f"{nominal}.json"
        if path.exists():
            if read_json(path) != profile:
                raise ValueError("PROFILE_ALREADY_PUBLISHED_WITH_DIFFERENT_INPUTS:" + str(path))
        else:
            write_json(path, profile, exclusive=True)
        profiles[nominal] = dict(
            status="READY",
            path=str(path.resolve()),
            sha256=digest(path),
            nominal_sha256=nominal,
            fit_episodes=fit_count,
            threshold_episodes=threshold_count,
        )
    ready = bool(profiles) and all(
        item["status"] == "READY" for item in profiles.values()
    )
    ready_doc = dict(
        schema="pyrua-gmo-profile-ready-v1",
        status="READY" if ready else "DATA_INSUFFICIENT",
        protocol=protocol,
        created_at=timestamp(),
        source_commit=manifest["source"]["source_commit"],
        split_sha256=digest(root / "split.json"),
        annotation_policy_sha256=identity(policy),
        fit_implementation_binding=fit_binding,
        fit_implementation_sha256=fit_binding["implementation_sha256"],
        collection_source_commits=sorted(
            {str(entry["meta"].get("source_commit")) for entry in collected["entries"]}
        ),
        collection_implementation_sha256=sorted(
            {
                str(entry["meta"].get("implementation_sha256"))
                for entry in collected["entries"]
            }
        ),
        collection_continuation=manifest.get("continuation"),
        profiles=profiles,
        skipped=collected["skipped"],
        input_entries=len(collected["entries"]),
        missing_cases=missing_cases,
    )
    write_json(profiles_dir / "PROFILE_READY.json", ready_doc)
    (profiles_dir / "REPORT.md").write_text(
        "# Clean30 profile report\n\n"
        f"- protocol: `{protocol}`\n"
        f"- status: `{ready_doc['status']}`\n"
        f"- usable entries: {len(collected['entries'])}\n"
        f"- skipped entries: {len(collected['skipped'])}\n"
        "- development_only: `true`\n"
        "- formal_pyrua_40_20: `false`\n"
    )
    
    with (profiles_dir / "PROFILE_INDEX.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("nominal_sha256", "status", "profile_sha256"))
        for nominal, item in sorted(profiles.items()):
            writer.writerow((nominal, item["status"], item.get("sha256")))
    return ready_doc
