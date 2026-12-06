from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from collision_recovery import CollisionGeometry, CollisionSkill
from diagnostic_core import Diagnosis
from guardian import Guardian
from recovery_budget import BudgetApi
import unified_adapter


def fit():
    corners = np.array([[x, y, z] for x in (-.02, .02) for y in (-.015, .015)
                        for z in (-.025, .025)])
    return dict(length=.04, width=.03, height=.05, center=np.zeros(3), corners=corners)


class Api:
    _collision_enabled = True
    done = False

    def __init__(self):
        self.n = 100
        self.xyz = np.zeros(3)
        self.calls = []
        self.after_move = lambda: None
        self._last_collision_event = None

    def steps(self): return self.n
    def eef(self): return self.xyz.copy()
    def gripper(self): return {'width_m': 0.}

    def move(self, xyz, **kw):
        self.n += 10
        self.xyz = np.asarray(xyz).copy()
        self.calls.append(('move', kw))
        self.after_move()
        return 0.

    def _call(self, op, **kw):
        self.calls.append((op, kw))
        if op == 'collision_budget': return dict(ceiling=min(850, self.n+450)), []
        if op == 'collision_start': return dict(status='move_required', xyz=[.1, 0, .4], seconds=.5), []
        if op == 'collision_next': return dict(status='recovered', reason='GOAL_REACHED'), []
        return {}, []


def setup(code='HOLD_UNOBSERVABLE', held=False):
    raw = Api()
    g = Guardian.__new__(Guardian)
    g.api = BudgetApi(raw, 1000, extra_horizon=400)
    g._pose_open = False
    g._holding_evidence = held
    g._ever_held = held
    g._pose_fit_at_close = fit()
    g._pose_grasp_eef = np.zeros(3)
    g._pose_grasp_rotation = np.eye(3)
    g._last_hold = None
    g._actions_enabled = True
    g._transport_phase = True
    g._origin = 'PROGRAM'
    g._motion_stall_count = 0
    g._record_grasp = False
    g._close_native = None
    g._pending_lift = False
    g._empty_rounds = 0
    g._reanchor_command = lambda xyz: xyz
    g._maybe_online_handoff = lambda reason: None
    g._diagnose = lambda *a, **kw: Diagnosis('GMO_COLLISION_ALARM', 1., 'RECOVER_COLLISION')
    g._diagnose_collision = lambda event: g._diagnose(collision=event)
    g._online_handoff_reason = None
    g._llm_final_called = False
    events, checks, regrasp = [], [], []
    @contextmanager
    def transaction(*a, **kw):
        g._recovery.active = True
        try:
            with g.api.recovery(cap=450): yield
        finally:
            g._recovery.active = False
    g._recovery = NS(active=False, transaction=transaction, FAULTS={'EMPTY_GRASP', 'OBJECT_SLIPPED'},
                     emit=lambda code, **kw: events.append(dict(code=code, **kw)))
    skill = CollisionSkill(g)
    g._collision = skill
    def measure():
        checks.append(skill.active)
        return NS(code=code)
    g._measure_hold = measure
    def recover(verdict, **kw):
        assert not skill.active and not g._recovery.active and g.api.ceiling is None
        regrasp.append(verdict.code)
        return False
    g._recovery.recover = recover
    g.api.collision_handler = skill.handle
    g.api.payload_reset = skill.clear
    return g, raw, skill, events, checks, regrasp


def event():
    return dict(event_id=1, detector='gmo-v2', native_step=100, score=2., threshold=1.,
                phase='closed', command_id=1, source='move', start=[0, 0, 0],
                goal=[.1, 0, .4], original_goal=[.1, 0, .4])


@pytest.mark.parametrize('code', ['HOLD_UNOBSERVABLE', 'OBJECT_SLIPPED', 'EMPTY_GRASP',
                                  'HOLD_LOST_AFTER_VERIFIED', 'GRASP_CONTACT_LOST', 'HOLD_VERIFIED'])
@pytest.mark.parametrize('held', [False, True])
def test_geometry_suffices_without_positive_hold_or_finger_gap(code, held):
    g, raw, skill, events, checks, _ = setup(code, held)
    original = g._pose_fit_at_close
    assert raw.gripper()['width_m'] == 0.
    assert skill.recover(event())['status'] == 'recovered'
    assert checks == [True, True]
    assert g._holding_evidence is held and g._ever_held is held and g._last_hold is None
    assert g._pose_fit_at_close is original
    request = next(kw for op, kw in raw.calls if op == 'collision_start')
    assert request['signature']['payload_mode'] == 'FIXED_TOOL'
    assert 'payload_local_points' not in request['signature']
    assert next(kw for op, kw in raw.calls if op == 'collision_next') == {'geometry_valid': True}


@pytest.mark.parametrize('code', ['EMPTY_GRASP', 'OBJECT_SLIPPED', 'HOLD_VERIFIED'])
def test_first_original_move_check_runs_after_collision(monkeypatch, code):
    g, raw, skill, events, checks, regrasp = setup(code, True)
    raw._last_collision_event = event()
    monkeypatch.setattr(unified_adapter.Guardian, 'move',
                        lambda self, xyz, **kw: self.api.move(xyz, **kw))
    assert g.move([.1, 0, .4]) == 0.
    assert checks == [True, True, False]
    assert regrasp == ([] if code == 'HOLD_VERIFIED' else [code])
    assert g._holding_evidence is (code == 'HOLD_VERIFIED')


@pytest.mark.parametrize('change', ['release', 'new_grasp', 'new_fit', 'role_reset'])
def test_geometry_lifecycle_interrupts_active_route(change):
    g, raw, skill, _, _, _ = setup()
    def change_geometry():
        if change == 'release': g._pose_open = True
        else: skill.clear(change.upper())
    raw.after_move = change_geometry
    assert skill.recover(event())['reason'] == 'PAYLOAD_GEOMETRY_INVALIDATED'
    assert not any(op == 'collision_next' for op, _ in raw.calls)
    assert not skill.active and g.api.ceiling is None


def test_signature_ignores_old_close_geometry():
    g, _, _, _, _, _ = setup()
    g._pose_grasp_eef = np.array([.1, .2, .3])
    g._pose_grasp_rotation = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    g._pose_fit_at_close['blob'] = {'points': [[float('nan'), 0, 0]]*8}
    sig = CollisionGeometry(g).signature()
    assert sig['payload_mode'] == 'FIXED_TOOL'
    assert 'payload_local_points' not in sig


@pytest.mark.parametrize('bad', ['rotation', 'dimensions', 'points', 'malformed_template'])
def test_invalid_old_geometry_does_not_block_fixed_tool_recovery(bad):
    g, raw, skill, _, _, _ = setup()
    if bad == 'rotation': g._pose_grasp_rotation = -np.eye(3)
    if bad == 'dimensions': g._pose_fit_at_close['height'] = float('nan')
    if bad == 'points': g._pose_fit_at_close['corners'] = []
    if bad == 'malformed_template': g._pose_fit_at_close = object()
    assert skill.recover(event())['status'] == 'recovered'
    assert any(op == 'collision_start' for op, _ in raw.calls)


def test_nearest_payload_uses_obb_surface_and_preserves_template():
    from vendor.collision_scene_3d import OrientedBox, PayloadTracker, bind_nearest_payload
    cloud = np.array([[x, y, z] for x in (.025, .035) for y in (-.01, .01)
                      for z in (-.01, .01)] + [[.2, .2, .2]] * 8)
    near = OrientedBox(np.array([.03, 0, 0]), np.array([.005, .01, .01]), np.eye(3), id='O1')
    near.point_indices = np.arange(8)
    far = OrientedBox(np.array([.2, .2, .2]), np.array([.01, .01, .01]), np.eye(3), id='O2')
    far.point_indices = np.arange(8, 16)
    tracker = PayloadTracker()
    result = bind_nearest_payload(NS(boxes=[far, near], cloud=cloud), tracker, np.eye(4))
    assert result['obstacle_id'] == 'O1' and result['distance_m'] == pytest.approx(.025)
    assert tracker.local_box is not None
    assert not bind_nearest_payload(NS(boxes=[far], cloud=cloud), tracker, np.eye(4))['status'] == 'BOUND'
    assert tracker.local_box is None


def test_payload_obb_is_not_in_planner_request(monkeypatch):
    pytest.importorskip("heron")
    from vendor.collision_instance_planning import InstancePlanningScene
    from vendor.collision_three_mode import PlanningScene
    monkeypatch.setattr(PlanningScene, 'planning_request', lambda *a: {
        'scene': {}, 'hard_constraints': {'clearance': {}}})
    scene = InstancePlanningScene.__new__(InstancePlanningScene)
    scene.planning_boxes = []
    scene.config = NS(safety_margin_m=.02, movement_tolerance_m=.012)
    request = scene.planning_request('over', [])
    assert 'attached_payload' not in request['scene']


def test_fixed_tool_preserves_open_gripper_without_assuming_hold():
    g, _, skill, _, checks, _ = setup(held=True)
    g._pose_open = True
    g._pose_fit_at_close = None
    sig = skill.geometry.signature()
    assert sig['payload_mode'] == 'FIXED_TOOL' and not sig['holding']
    assert not skill.geometry.placement_contact() and not checks


def test_rebind_hook_preserves_original_guardian_reference():
    g, raw, skill, _, _, _ = setup()
    raw.tool_rotation = lambda: np.eye(3)
    learned = []
    g._target = NS(learn_current_reference=learned.append)
    new = fit()
    new['blob'] = dict(blue=.2, h=.05, dx=.04, dy=.03)
    g._set_close_fit(new)
    assert g._pose_fit_at_close is new and learned == [new['blob']]
    assert skill._geometry_revision == 1
    assert ('collision_clear_payload', {'reason': 'GRASP_GEOMETRY_UPDATED'}) in raw.calls


def fixed_scene(monkeypatch, boxes, *, start=(0., 0., .3), holding=False, state=None):
    pytest.importorskip("heron")
    from vendor import collision_instance_planning as planning
    from vendor.collision_scene_3d import SceneState
    state = state if state is not None else SceneState()
    cloud = np.concatenate([b.corners() for b in boxes]) if boxes else np.empty((0, 3))
    def build(frames, bounds, pose, state, *args):
        mask = state.payload.update_and_mask(cloud, pose)
        return NS(boxes=boxes, raw_boxes=boxes, cloud=cloud[~mask], plane=np.array([0.,0.,1.,0.]),
                  raw_count=len(cloud), removed_payload_points=int(mask.sum()), consolidation={},
                  payload=state.payload.box(pose))
    monkeypatch.setattr(planning, 'build_scene', build)
    return planning.InstancePlanningScene([], ([-2.,-2.,0.], [2.,2.,3.]),
        dict(payload_mode='FIXED_TOOL', holding=holding,
             envelope=dict(radius=5., down=5., up=5.)),
        start, [.6,0.,.3], state=state)


@pytest.mark.parametrize('holding', [False, True])
@pytest.mark.parametrize('old_template', [False, True])
def test_fixed_size_clears_templates_and_keeps_observed_cloud(monkeypatch, holding, old_template):
    pytest.importorskip("heron")
    from vendor.collision_scene_3d import OrientedBox, SceneState
    from vendor.collision_instance_planning import instance_waypoint_prompt
    box = OrientedBox(np.array([0.,0.,.3]), np.array([.4,.3,.2]), np.eye(3), id='O7')
    state = SceneState()
    if old_template: state.payload.bind(box.corners(), np.eye(4))
    scene = fixed_scene(monkeypatch, [box], state=state, holding=holding)
    request = scene.planning_request('over', [])
    assert scene.radius == pytest.approx(np.hypot(.05,.07))
    assert scene.padding == pytest.approx(np.hypot(.05,.07)+.032)
    assert request['hard_constraints']['tool_envelope_m']['radius'] == scene.radius
    assert request['hard_constraints']['gripper_policy'] == ('keep_closed' if holding else 'preserve_original_state')
    assert state.payload.local_box is None and state.payload.local_points is None
    assert np.array_equal(scene.cloud, box.corners())
    metadata = scene.metadata('over')
    assert metadata['attached_payload'] is None and metadata['removed_payload_points'] == 0
    assert metadata['eef_containing_obb_ids'] == ['O7']
    assert metadata['obstacles'][0]['id'] == 'O7' and request['scene']['obstacles'] == []
    assert 'The attached payload is separate' not in instance_waypoint_prompt(request)


@pytest.mark.parametrize('angle', [0., 47.])
@pytest.mark.parametrize('local_eef,filtered', [
    ([0.,0.,0.], True), ([.1,0.,0.], True), ([.1+5e-10,0.,0.], True),
    ([.1+1e-7,0.,0.], False), ([0.,.03,0.], False), ([0.,0.,.031], False)])
def test_fixed_filter_uses_oriented_box_and_boundary(monkeypatch, angle, local_eef, filtered):
    from scipy.spatial.transform import Rotation
    from vendor.collision_scene_3d import OrientedBox
    rotation = Rotation.from_euler('z', angle, degrees=True).as_matrix()
    center = np.array([0.,0.,.3])
    box = OrientedBox(center, np.array([.1,.02,.03]), rotation, id='O5')
    start = center + rotation @ local_eef
    if angle and local_eef == [0.,.03,0.]:
        assert np.all(start >= box.corners().min(0)) and np.all(start <= box.corners().max(0))
    scene = fixed_scene(monkeypatch, [box], start=start)
    ids = [b['id'] for b in scene.planning_request('over', [])['scene']['obstacles']]
    assert ids == ([] if filtered else ['O5'])
    assert scene.geometry.boxes == [box]


def test_filter_updates_prompt_hints_and_recomputes_at_next_eef(monkeypatch):
    from vendor.collision_scene_3d import OrientedBox, SceneState
    state = SceneState()
    boxes = [OrientedBox(np.array([0.,0.,.8]), np.array([.02,.02,.6]), np.eye(3), id='O1'),
             OrientedBox(np.array([0.,0.,.3]), np.full(3,.01), np.eye(3), id='O4'),
             OrientedBox(np.array([.4,0.,.3]), np.full(3,.03), np.eye(3), id='O9')]
    scene = fixed_scene(monkeypatch, boxes, state=state)
    request = scene.planning_request('over', [])
    assert scene.eef_containing_obb_ids == ['O1','O4']
    assert [b['id'] for b in request['scene']['obstacles']] == ['O9']
    assert set(request['hard_constraints']['clearance']['above_obstacle_min_tool_z_m']) == {'O9'}
    assert request['planning_hints']['recommended_waypoint_z_m'] == pytest.approx(.45)
    assert scene.check_route([[0,0,.3],[.6,0,.3]])['segments'][0]['nearest']['obstacle'] == 'O1'
    later = fixed_scene(monkeypatch, boxes, state=state, start=(.1,0.,.3))
    assert later.eef_containing_obb_ids == []
    assert [b['id'] for b in later.planning_request('over', [])['scene']['obstacles']] == ['O1','O4','O9']
    assert later.mode_height('over') > scene.mode_height('over')


def test_fixed_filter_handles_empty_scene(monkeypatch):
    scene = fixed_scene(monkeypatch, [])
    request = scene.planning_request('over', [])
    assert request['scene']['obstacles'] == []
    assert request['hard_constraints']['clearance']['above_obstacle_min_tool_z_m'] == {}
    assert np.isfinite(request['planning_hints']['recommended_waypoint_z_m'])
