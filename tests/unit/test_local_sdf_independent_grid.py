"""Development grid contracts without model training or sampling."""

from argparse import Namespace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.pipeline import configuration_grid, main
from backend.experiments.local_sdf_independent.prepare_banks import IndependentDetector
from backend.experiments.local_sdf_independent.score_context import ClassBank


def settings(**overrides):
    return Namespace(**(dict(anchors=50, alpha=.05, unsafe_alpha=.5, k=5,
                             reference_budget=3000, regime='obstacle') | overrides))


def test_grid_cartesian_and_legacy_fallback():
    assert configuration_grid(settings()) == (False, 5, 5, [(50, .05, .5, 'handcrafted')])
    grid, ks, ku, configs = configuration_grid(settings(anchors_grid=[30, 50], alpha_grid=[.05, .1],
                                                        k_safe=10, k_unsafe=1))
    assert (grid, ks, ku) == (True, 10, 1)
    assert configs == [(n, a, .5, 'handcrafted') for n in (30, 50) for a in (.05, .1)]
    assert configuration_grid(settings(regime='clear', k_safe=3))[:3] == (False, 3, None)


@pytest.mark.parametrize('overrides', [dict(context_grid=[]), dict(context_grid=['sdf', 'sdf']),
                                      dict(context='unknown'), dict(anchors_grid=[3, 50], k_safe=10), dict(alpha_grid=[.05, .05]),
                                      dict(unsafe_alpha_grid=[float('nan')]), dict(anchors_grid=list(range(5, 70))),
                                      dict(regime='clear', k_unsafe=1), dict(regime='clear', unsafe_alpha_grid=[.5])])
def test_grid_rejects_invalid_axes(overrides):
    with pytest.raises(ValueError):
        configuration_grid(settings(**overrides))


def test_context_mode_grid_crosses_all_axes_and_preserves_legacy_default():
    grid, ks, ku, configs = configuration_grid(settings(context_grid=['handcrafted', 'sdf'],
                                                        anchors_grid=[100, 150, 200],
                                                        alpha_grid=[.05, .075, .1, .15],
                                                        unsafe_alpha_grid=[.05, .2, .5, .9]))
    assert grid and (ks, ku) == (5, 5) and len(configs) == 96
    assert len(set(configs)) == 96
    assert configs[:2] == [(100, .05, .05, 'handcrafted'), (100, .05, .05, 'sdf')]
    assert configuration_grid(settings(context='sdf'))[-1] == [(50, .05, .5, 'sdf')]
    assert configuration_grid(settings(regime='clear', context_grid=['handcrafted', 'sdf']))[-1] == [
        (50, .05, .5, 'handcrafted'), (50, .05, .5, 'sdf')]


@pytest.mark.parametrize('flags', [['--anchors', '30', '--anchors-grid', '50'],
                                   ['--context', 'sdf', '--context-grid', 'handcrafted']])
def test_scalar_and_grid_flags_are_exclusive(tmp_path, flags):
    with pytest.raises(SystemExit) as error:
        main(['--training-dataset', str(tmp_path / 'data'), '--checkpoint', str(tmp_path / 'model'),
              '--output', str(tmp_path / 'out'), '--sha256', 'unused', *flags])
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_nested_banks_preserve_mixed_quotas_order_and_fixed_probes():
    def bank(ids):
        n = len(ids)
        return ClassBank(tuple(ids), tuple(ids), np.arange(n*8).reshape(n, 8), np.arange(n).reshape(n, 1, 1))
    safe = bank(['d0', 'd1', 'd2', 'n0', 'n1', 'n2'])
    unsafe = bank([f'u{i}' for i in range(6)])
    refs = [SimpleNamespace(scene_id=key, scene=SimpleNamespace(scenario='nonblocking' if key[0] == 'n' else 'detour'))
            for key in safe.ids + unsafe.ids]
    cfg = SimpleNamespace(dataset=SimpleNamespace(include_nonblocking=True))
    detector = IndependentDetector(None, cfg, np.zeros((1, 1)), np.zeros(1), safe, unsafe, 2, 1)
    small, large = detector.subset(3, refs), detector.subset(5, refs)
    assert small.safe.ids == ('d0', 'd1', 'n0') and large.safe.ids == ('d0', 'd1', 'd2', 'n0', 'n1')
    assert small.unsafe.ids == ('u0', 'u1', 'u2') and set(small.safe.ids) < set(large.safe.ids)
    assert small.states is detector.states and small.times is detector.times
    assert (small.k, small.k_unsafe) == (2, 1)
    np.testing.assert_array_equal(small.safe.signatures, safe.signatures[[0, 1, 3]])
    assert not small.safe.signatures.flags.writeable


def test_nested_mixed_banks_keep_clear_quota():
    ids = ('d0', 'c0', 'n0', 'c1', 'd1', 'c2', 'n1', 'c3')
    safe = ClassBank(ids, ids, np.zeros((8, 9)), np.zeros((8, 1, 1)))
    unsafe = ClassBank(tuple(f'u{i}' for i in range(8)), (None,)*8,
                       np.zeros((8, 9)), np.zeros((8, 1, 1)))
    names = {'d': 'detour', 'n': 'nonblocking', 'c': 'clear', 'u': 'detour'}
    refs = [SimpleNamespace(scene_id=key, scene=SimpleNamespace(scenario=names[key[0]]))
            for key in safe.ids + unsafe.ids]
    cfg = SimpleNamespace(dataset=SimpleNamespace(include_nonblocking=True))
    detector = IndependentDetector(None, cfg, np.zeros((1, 1)), np.zeros(1), safe, unsafe, 2,
                                   include_clear=True)
    small = detector.subset(4, refs)
    assert small.safe.ids == ('d0', 'c0', 'n0', 'c1')
    assert len(small.unsafe.ids) == 4 and small.states is detector.states
