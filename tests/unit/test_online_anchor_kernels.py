"""Online kernel equivalence and scalar selection safeguards."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from backend.src.trajectory_flow.adaptive_anchors import (
    build_anchor_bank,
    score_anchor_banks,
)
from backend.src.trajectory_flow.batched_mixed_steering import (
    run_batched_mixed_steering,
)
from backend.src.trajectory_flow.mixed_steering import (
    SteeringAnchor,
    run_mixed_steering,
)
from backend.src.trajectory_flow.prepared_flow import prepare_condition
from backend.src.trajectory_flow.resident_anchor_scores import ResidentAnchorScorer
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling

pytestmark = pytest.mark.unit


class Field(nn.Module):
    """Small conditional MLP with the checkpoint's public inference ABI."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(17)
        self.codec = SimpleNamespace(dimension=6)
        self.target_mean = torch.zeros(1)
        self.scene_net = nn.Linear(1, 4)
        self.guidance_net = nn.Linear(1, 4)
        self.null_scene = nn.Parameter(torch.zeros(4))
        self.null_guidance = nn.Parameter(torch.zeros(4))
        self.flow_net = nn.Sequential(nn.Linear(15, 16), nn.SiLU(), nn.Linear(16, 2))
        self.eval().requires_grad_(False)

    def assert_frozen(self):
        assert not self.training and not any(p.requires_grad for p in self.parameters())

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor([*context[:4], *rng.standard_normal(2)], dtype=torch.float32)

    def drift_batch(self, x, t, contexts, names, *, drop_mask=None):
        scene = self.scene_net(x.new_tensor([[c[4]] for c in contexts]))
        guide = self.guidance_net(x.new_tensor([[float(n)] for n in names]))
        if drop_mask is not None:
            scene = torch.where(drop_mask[:, None], self.null_scene, scene)
            guide = torch.where(drop_mask[:, None], self.null_guidance, guide)
        a = 2 * torch.pi * t
        clock = torch.cat((t, a.sin(), a.cos(), (2*a).sin(), (2*a).cos()), -1)
        return torch.cat((torch.zeros_like(x[:, :4]), self.flow_net(torch.cat((x[:, 4:], clock, scene, guide), -1))), -1)

    def drift(self, x, t, c, a):
        return self.drift_batch(x[None], x.new_tensor([[t]]), [c], [a])[0]

    def baseline(self, x, t):
        return self.drift_batch(x[None], x.new_tensor([[t]]), [(0.,)*5], ['0'],
                                drop_mask=torch.ones(1, dtype=torch.bool))[0]

    def decode(self, x):
        return x.clone()


@pytest.mark.parametrize('configuration', ['fixed', 'pair_mean', 'leace'])
@pytest.mark.parametrize('method', ['euclidean', 'anchor_static'])
def test_resident_scores_match_original(configuration, method):
    rng = np.random.default_rng(3)
    s = rng.normal(size=(20, 3, 5))
    u = rng.normal(size=s.shape)
    extra = rng.normal(size=(5, 3, 5))
    bank = build_anchor_bank(s, u, tuple(f's{i}' for i in range(20)),
                            tuple(f'u{i}' for i in range(20)), k=4, method=method, rcond=1e-10,
                            extra_safe=extra, extra_safe_ids=tuple(f'e{i}' for i in range(5)))
    q = rng.normal(size=(7, 3, 5))
    expected = score_anchor_banks(bank, q)[configuration]
    result = ResidentAnchorScorer(bank, configuration).score(q)
    np.testing.assert_allclose(result.safe, expected.safe, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result.unsafe, expected.unsafe, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(result.safe_indices, expected.safe_indices)
    np.testing.assert_array_equal(result.unsafe_indices, expected.unsafe_indices)


@pytest.mark.parametrize('solver', ['euler', 'heun'])
@pytest.mark.parametrize('mode', ['literal', 'transported'])
@pytest.mark.parametrize('prepared', [False, True])
def test_batched_trace_matches_scalar(solver, mode, prepared):
    model = Field()
    q, a = (1.,2.,3.,4.,.5), (5.,6.,7.,8.,-.3)
    settings = dict(steps=8, solver=solver, count=5)
    trace = run_signature_sampling(model, a, '1', seed=19, **settings)
    anchor = SteeringAnchor('a', a, '1', 19, torch.tensor(trace.states[0], dtype=torch.float32),
                            torch.tensor(trace.states[-1], dtype=torch.float32))
    initial = model.initialize(q, np.random.default_rng(7), None)
    qc = prepare_condition(model, q, '0', initial) if prepared else None
    ac = prepare_condition(model, a, '1', anchor.initial) if prepared else None
    strengths = (0., .3, .8, 1.)
    batch = run_batched_mixed_steering(model, q, '0', anchor, seed=7, **settings,
                strengths=strengths, mode=mode, check_deadline=lambda: None,
                query_condition=qc, anchor_condition=ac)
    for i, strength in enumerate(strengths):
        scalar = run_mixed_steering(model, q, '0', anchor, seed=7, **settings, strength=strength, mode=mode)
        np.testing.assert_allclose(batch.signatures[i], scalar.signature, atol=2e-6, rtol=0)
        np.testing.assert_allclose(batch.terminal[i].numpy(), scalar.states[-1], atol=2e-6, rtol=0)
    assert len(model.scene_net._forward_hooks) == len(model.guidance_net._forward_hooks) == 0


def test_deadline_is_checked_before_integration():
    model = Field()
    context = (0.,)*5
    anchor = SteeringAnchor('a', context, '0', 0, torch.zeros(6), torch.zeros(6))
    def expired():
        raise TimeoutError
    with pytest.raises(TimeoutError):
        run_batched_mixed_steering(model, context, '0', anchor, seed=1, steps=8,
                solver='heun', count=3, strengths=(.5, 1.), mode='transported', check_deadline=expired)


@pytest.mark.parametrize('strict', [True, False])
def test_online_engine_accepts_first_grid_strength_and_abstains_on_physical_failure(monkeypatch, strict):
    from dataclasses import dataclass

    from backend.experiments.trajectory_flow import online_anchor_repair as online
    from backend.experiments.trajectory_flow.mixed_anchor_selection import (
        SafeAnchorRecord,
    )

    @dataclass
    class Track:
        layout: str = 'test'

    model = Field()
    model.architecture = SimpleNamespace(track={'layout': 'test'})
    q, a = (1., 2., 3., 4., .5), (5., 6., 7., 8., -.3)
    settings = dict(steps=8, solver='heun', count=5)
    nominal = run_signature_sampling(model, q, '0', seed=7, **settings)
    safe = run_signature_sampling(model, a, '0', seed=19, **settings)
    anchor = SteeringAnchor('a', a, '0', 19, torch.tensor(safe.states[0], dtype=torch.float32),
                            torch.tensor(safe.states[-1], dtype=torch.float32))
    mid = run_mixed_steering(model, q, '0', anchor, seed=7, **settings, strength=.5)
    bank = build_anchor_bank(mid.signature[None], nominal.signature[None], ('a',), ('u',),
                            k=1, method='euclidean', rcond=1e-10)
    observation = {'track': {'layout': 'test'}, 'obstacles': []}
    scene = SimpleNamespace(track=Track(), to_record=lambda: observation)
    record = SafeAnchorRecord('a', observation, '0', 19, safe.sample.reference)
    inputs = SimpleNamespace(feature='trajectory_signature', bank=bank, model=model,
                             config=SimpleNamespace(guidance=[SimpleNamespace(name='0')]),
                             steps=8, solver='heun', signature_count=5)
    monkeypatch.setattr(online, 'context_from_scene', lambda *_: q)
    monkeypatch.setattr(online, 'replay_anchor', lambda *_: anchor)
    monkeypatch.setattr(online, 'label_generated_reference', lambda *_: {'label': 'safe'})
    separation = np.linalg.norm(mid.signature - nominal.signature) / np.sqrt(5)
    engine = online.OnlineRepairEngine(inputs, {'a': record},
             {'r_safe': separation/4, 'r_unsafe': separation/4}, 'fixed',
             intervals=2, batch_size=1, strict=strict)
    result = online.run_online_repair(engine, scene, '0', seed=7, budget_ms=5000.)
    assert result.status == 'accepted' and result.strength == .5
    assert result.evaluated == 2 and result.reference is not None
    assert not result.cache_hit
    monkeypatch.setattr(online, 'label_generated_reference', lambda *_: {'label': 'unsafe'})
    result = online.run_online_repair(engine, scene, '0', seed=7, budget_ms=5000.)
    assert result.status == 'physical_rejection' and result.reference is None and result.cache_hit
    with engine.lock:
        assert online.run_online_repair(engine, scene, '0', seed=7, budget_ms=5000.).status == 'busy'
    assert online.run_online_repair(engine, scene, '0', seed=7, budget_ms=1e-9).status == 'timeout'
