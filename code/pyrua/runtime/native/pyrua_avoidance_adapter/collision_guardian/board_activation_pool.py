
import numpy as np

POOL_POLICY = 'bounded-middle-one-centimeter-normal-v3'


def lateral_candidates(scene):
    center = np.asarray(scene['center'], float)
    tangent = np.asarray(scene['rotation'], float)[:, 0]
    limit = float(scene['board_size_m'][0])/4
    vertical = np.asarray(scene['rotation'], float)[:, 2]
    normal = np.asarray(scene['rotation'], float)[:, 1]
    lateral = [(0, 0.)]
    for k in range(1, int(round(limit/.01))+1):
        if k*.01 <= limit+1e-9:
            lateral.extend([(2*k-1, k*.01), (2*k, -k*.01)])
    heights = [0.]
    if float(scene['board_size_m'][2])/4 >= .02-1e-9:
        heights += [-.02, .02]
    rows = []
    for normal_tier, advance in enumerate((0., .01, -.01)):
        for tier, height in enumerate(heights):
            for key, offset in lateral:
                rows.append(dict(id=1000*normal_tier+100*tier+key,
                    center=(center+offset*tangent+height*vertical+advance*normal).tolist(),
                    lateral_offset_m=offset, vertical_offset_m=height, normal_offset_m=advance))
    def priority(row):
        central = row['lateral_offset_m'] == 0. and row['vertical_offset_m'] == 0.
        return (0 if row['id'] == 0 else 1 if central else 2, row['id'])
    yield from sorted(rows, key=priority)


def checked_candidates(scene):
    candidates = scene.get('activation_candidates')
    if candidates is None:
        return [dict(id=0, center=scene['center'], lateral_offset_m=0.)]
    if scene.get('activation_candidate_policy') != POOL_POLICY or not 1 <= len(candidates) <= 99:
        raise ValueError('INVALID_ACTIVATION_CANDIDATE_POOL')
    allowed = {r['id']: r for r in lateral_candidates(scene)}
    seen = set()
    for row in candidates:
        key = row.get('id')
        position = np.asarray(row.get('center'), float)
        expected = allowed.get(key)
        if (key in seen or expected is None or position.shape != (3,)
                or not np.isfinite(position).all()
                or not np.allclose(position, expected['center'], atol=1e-10, rtol=0)
                or row.get('lateral_offset_m') != expected['lateral_offset_m']
                or row.get('vertical_offset_m') != expected['vertical_offset_m']
                or row.get('normal_offset_m') != expected['normal_offset_m']):
            raise ValueError('INVALID_ACTIVATION_CANDIDATE_POOL')
        proof = row.get('reference_check') or {}
        if not (proof.get('intercepts_tool_or_payload') and proof.get('placement_clear')
                and proof.get('within_workspace')):
            raise ValueError('UNVERIFIED_ACTIVATION_CANDIDATE')
        seen.add(key)
    return candidates
