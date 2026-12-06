from types import SimpleNamespace as NS

import numpy as np
import pytest

from collision_render import decode_segmentation, render_segmentation
from vendor.guardian_gmo_signals import MotorSignalTap
from vendor.guardian_gmo import GMOInputError


def test_segmentation_byte_boundaries_background_and_invalid_ids():
    absent = NS(segid=-1)
    geoms = [absent] * 65536
    for index, encoded in enumerate((1, 255, 256, 65535, 65536)):
        geoms[index] = NS(segid=encoded-1, objtype=5 if index%2==0 else 6, objid=100+index)
    codes = np.array([[0, 1, 255, 256, 65535, 65536, 65537, 16777215]], dtype=np.uint32)
    rgb = np.stack((codes & 255, (codes >> 8) & 255, (codes >> 16) & 255), axis=-1).astype(np.uint8)
    original = rgb.copy()
    decoded = decode_segmentation(rgb, NS(ngeom=len(geoms), geoms=geoms))
    assert decoded.dtype == np.int32 and decoded.shape == (1, 8, 2)
    np.testing.assert_array_equal(decoded[0], [[-1,-1],[5,100],[6,101],[5,102],
                                               [6,103],[5,104],[-1,-1],[-1,-1]])
    np.testing.assert_array_equal(rgb, original)


def test_render_uses_original_context_but_not_original_decoder():
    pytest.importorskip("robosuite")
    calls = []
    def read(width, height, **kw):
        calls.append(('read', width, height, kw))
        assert kw == dict(depth=False, segmentation=False)
        return np.array([[[1,0,0]]], dtype=np.uint8)
    ctx = NS(render=lambda **kw: calls.append(('render', kw)), read_pixels=read,
             scn=NS(ngeom=1, geoms=[NS(segid=0, objtype=5, objid=12)]))
    sim = NS(_render_context_offscreen=ctx, model=NS(camera_name2id=lambda n: 7))
    assert render_segmentation(sim, width=1, height=1, camera_name='side').tolist() == [[[5,12]]]
    assert calls[0] == ('render', dict(width=1, height=1, camera_id=7, segmentation=True))


def tap_for(sim):
    tap = object.__new__(MotorSignalTap)
    tap.sim = sim
    tap.inner = NS(_pre_action=lambda a, policy_step=False: a)
    tap.original_pre = None
    tap.original_steps = {}
    tap.sample = lambda: {'time_s': 1.0}
    return tap


@pytest.mark.parametrize('split', [False, True])
def test_sampling_once_and_close_restores_original_methods(split):
    sim = NS(step=lambda: 'step')
    if split: sim.step2 = lambda: 'step2'
    tap = tap_for(sim)
    original_pre = tap.inner._pre_action
    originals = dict(vars(sim))
    samples, steps = [], []
    tap.install(samples.append, lambda: steps.append(1))
    with pytest.raises(GMOInputError, match='already installed'):
        tap.install(samples.append, lambda: None)
    tap.inner._pre_action(np.zeros(7), True)
    assert sim.step() == 'step'
    assert len(samples) == len(steps) == 1
    if split:
        tap.inner._pre_action(np.zeros(7), False)
        assert sim.step2() == 'step2'
        assert len(samples) == len(steps) == 2
    tap.close(); tap.close()
    assert tap.inner._pre_action is original_pre
    assert vars(sim) == originals


def test_failed_hook_install_rolls_back():
    class Sim:
        def step(self): pass
        @property
        def step2(self): return lambda: None
    sim = Sim(); tap = tap_for(sim)
    before = tap.inner._pre_action
    original_step = sim.step
    with pytest.raises(AttributeError): tap.install(lambda s: None, lambda: None)
    assert tap.inner._pre_action is before and sim.step == original_step
    assert tap.original_pre is None and tap.original_steps == {}


def test_missing_physical_step_does_not_install_pre_hook():
    tap = tap_for(NS())
    before = tap.inner._pre_action
    with pytest.raises(GMOInputError, match='physical step unavailable'):
        tap.install(lambda s: None, lambda: None)
    assert tap.inner._pre_action is before
