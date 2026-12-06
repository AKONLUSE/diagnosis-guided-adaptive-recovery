import argparse
import json
from pathlib import Path
import sys

MAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MAIN))
from board_contract import SCHEMA, clean_cases, digest, validate_spec

ADVANCE_STEPS = 10


def convert(source, repo):
    source, repo = Path(source).resolve(), Path(repo).resolve()
    artifact_root = source/'benchmark_inputs/artifacts'
    manifest_path = artifact_root/'manifest.json'
    expected = json.loads((source/'runtime/backend/BUNDLE_MANIFEST.json').read_text())['artifact_manifest_sha256']
    if digest(manifest_path) != expected:
        raise ValueError('artifact manifest hash mismatch')
    manifest = json.loads(manifest_path.read_text())

    def artifact(value, expected_hash):
        key = str(value) if Path(value).is_absolute() else str(Path(manifest['legacy_backend_root'])/value)
        entry = manifest['files'][key]
        path = (artifact_root/entry['path']).resolve()
        path.relative_to(artifact_root.resolve())
        if digest(path) != expected_hash or expected_hash != entry['sha256']:
            raise ValueError('artifact hash mismatch: ' + key)
        return json.loads(path.read_text())

    primary_path = source/'benchmark_inputs/collision_scene_bank.json'
    other_path = source/'benchmark_inputs/collision_backup_scenes.json'
    primary = json.loads(primary_path.read_text())['slots']
    other = json.loads(other_path.read_text())['slots']
    selected = {k: (v, primary_path.name) for k, v in primary.items() if v['status'] == 'READY'}
    for key, value in other.items():
        if key in selected:
            raise ValueError('duplicate source case: ' + key)
        selected[key] = value, other_path.name
    if set(selected) != set(primary) or len(selected) != 90:
        raise ValueError('incomplete source bank')
    tasks = clean_cases(repo)
    cases, provenance = {}, {}
    aliases = {'goal_bowl_on_plate': 'goal_put_bowl_on_plate'}
    for source_key, (slot, index) in sorted(selected.items()):
        suite, cell, seed, disturbance_seed = source_key.split('/')
        key = f'{cell}/{seed}'
        scene = artifact(slot['scenario'], slot['scenario_sha256'])
        snapshot = artifact(slot['snapshot'], slot['snapshot_sha256'])
        proof = scene.get('certification', scene)
        row = tasks[key]
        if (scene['suite'] != suite or aliases.get(scene['task'], scene['task']) != cell or
                scene['episode'] != int(seed) or scene['master_seed'] != int(disturbance_seed) or
                int(disturbance_seed) != {51: 700, 52: 701, 53: 702}[int(seed)] or
                Path(row['bddl']).parent.name != suite or
                snapshot['fingerprint'] != slot['initial_fingerprint'] or
                proof['initial_fingerprint'] != slot['initial_fingerprint'] or
                digest(row['bddl']) != slot['bddl_sha256'] or
                digest(repo/'main/programs'/cell/'program.py') != slot['program_sha256'] or
                digest(source/'programs'/cell/'program.py') != slot['program_sha256']):
            raise ValueError('source/task binding mismatch: ' + key)
        absolute, initial = scene['reference']['sim_steps'], snapshot['sim_steps']
        if type(absolute) is not int or type(initial) is not int:
            raise ValueError('noninteger source step: ' + key)
        original_step = absolute-initial+1
        if original_step < 1:
            raise ValueError('source insertion precedes initialization: ' + key)
        cases[key] = validate_spec(dict(insert_step=max(1, original_step-ADVANCE_STEPS),
            position_m=scene['center'], size_m=scene['board_size_m'], quat_wxyz=scene['quat_wxyz']))
        provenance[key] = dict(source_index=index, source_key=source_key,
            scenario=slot['scenario'], scenario_sha256=slot['scenario_sha256'],
            snapshot=slot['snapshot'], snapshot_sha256=slot['snapshot_sha256'],
            initial_step=initial, reference_step=absolute, original_insert_step=original_step,
            insert_step=cases[key]['insert_step'],
            program_sha256=slot['program_sha256'], bddl_sha256=slot['bddl_sha256'])
    if set(cases) != set(tasks):
        raise ValueError('target case coverage mismatch')
    bank = dict(schema=SCHEMA, cases=cases)
    record = dict(source_root=str(source), advance_steps=ADVANCE_STEPS,
        formula='max(1, reference.sim_steps - snapshot.sim_steps + 1 - 10)',
        runtime_requires_legacy=False, cases=provenance,
        sources={str(p.relative_to(source)): digest(p) for p in (primary_path, other_path, manifest_path)})
    return bank, record


def main():
    p = argparse.ArgumentParser(description='One-time, hash-checked extraction; legacy files are read only, never imported.')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--check', action='store_true', help='compare without writing')
    args = p.parse_args()
    bank, record = convert(args.source, MAIN.parent)
    outputs = ((MAIN/'benchmark_inputs/board_insert.json', bank),
               (MAIN.parent/'board_port/SOURCE_MANIFEST.json', record))
    for path, data in outputs:
        raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n'
        if args.check:
            if path.read_text() != raw:
                raise ValueError('converted output differs: ' + str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(raw)
    print(json.dumps(dict(cases=len(bank['cases']), step_min=min(x['insert_step'] for x in bank['cases'].values()),
                         step_max=max(x['insert_step'] for x in bank['cases'].values()), checked=args.check)))


if __name__ == '__main__':
    main()
