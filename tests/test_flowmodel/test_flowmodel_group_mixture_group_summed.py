"""
The group-summed density of the group mixture (``group_summed``) and the
cell router: one canonical flow whose draws are sent into one fixed
fundamental domain (a cell) of the group, without element weights.
"""

import math

import pytest
import torch

from nessai.flowmodel.group_mixture import (
    DiscreteGroupMixtureFlowWrapper,
    cell_router_installed,
    group_mixture_wrappers,
)
from nessai.flows.circular import CircularNeuralSplineFlow

TWO_PI = 2.0 * math.pi
K = 4  # Z4: a -> a + m / 2 (mod 2) on a in [-1, 1)


@pytest.fixture(autouse=True)
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def _wrap(t):
    return torch.remainder(t + math.pi, TWO_PI) - math.pi


def quarter_shift(point_dict, modes, inverse=False):
    m = torch.as_tensor(modes).to(point_dict["a"])
    if inverse:
        m = -m
    a = torch.remainder(point_dict["a"] + 1.0 + 0.5 * m, 2.0) - 1.0
    return {"a": a, "s": point_dict["s"], "y": point_dict["y"]}


def quarter_domain(point_dict):
    """The proposal's fundamental domain: a in [-1, -0.5)."""
    return point_dict["a"] < -0.5


class AngleOfA:
    """``a in [-1, -0.5) -> t in [-pi, pi)``: the quotient circle."""

    def forward(self, canon):
        t = canon.clone()
        t[:, 0] = _wrap(4 * math.pi * (canon[:, 0] + 1.0) - math.pi)
        return t, canon.new_full((canon.shape[0],), math.log(4 * math.pi))

    def inverse(self, t):
        canon = t.clone()
        canon[:, 0] = (_wrap(t[:, 0]) + math.pi) / (4 * math.pi) - 1.0
        return canon, t.new_full((t.shape[0],), -math.log(4 * math.pi))


#: the target cell: a in [C0, C0 + 0.5) (mod 2), off the proposal's seams
C0 = -0.3


def in_cell(a):
    return torch.remainder(a - C0, 2.0) < 0.5


def router(canon):
    """The element sending each canonical point into the cell."""
    out = torch.full((canon.shape[0],), -1, dtype=torch.long)
    for m in range(K):
        a = torch.remainder(canon[:, 0] + 1.0 + 0.5 * m, 2.0) - 1.0
        out[in_cell(a) & (out < 0)] = m
    return out


def make_wrapper(group_summed=True, **kwargs):
    torch.manual_seed(0)
    base = CircularNeuralSplineFlow(
        3, 16, 4, 1, circular_features=[0], mask_seed=0
    )
    torch.manual_seed(3)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.3 * torch.randn_like(p))
    base.eval()
    return DiscreteGroupMixtureFlowWrapper(
        base,
        3,
        group_action_fn=quarter_shift,
        group_size=K,
        param_names=["a", "s", "y"],
        prime_space_action=quarter_shift,
        prime_space_in_domain=quarter_domain,
        canonical_transform=AngleOfA(),
        circular_parameters=["a"],
        group_summed=group_summed,
        **kwargs,
    )


def points(n=3000, seed=1):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand(n, generator=g) * 2 - 1
    s = 0.3 * torch.randn(n, generator=g)
    y = 1.0 + 0.5 * torch.randn(n, generator=g)
    return torch.stack([a, s, y], dim=1)


def _set_weights(wrapper, w):
    wrapper.set_branch_weights(torch.as_tensor(w))


@torch.no_grad()
def test_group_summed_density_is_the_orbit_sum_of_the_mixture():
    """sum_g q_mix(g x) over the orbit = the group-summed density at x,
    whatever the element weights."""
    x = points()
    mix = make_wrapper(group_summed=False)
    summed = make_wrapper(group_summed=True)
    for w in (mix, summed):
        w.update_base_standardisation(x)
        _set_weights(w, [0.55, 0.05, 0.3, 0.1])
    orbit = torch.stack(
        [
            mix.log_prob(
                torch.stack(
                    list(quarter_shift(
                        {"a": x[:, 0], "s": x[:, 1], "y": x[:, 2]},
                        torch.full((len(x),), m),
                    ).values()),
                    dim=1,
                )
            )
            for m in range(K)
        ]
    )
    torch.testing.assert_close(
        torch.logsumexp(orbit, dim=0), summed.log_prob(x), rtol=0, atol=1e-9
    )
    # the weights do not enter it
    _set_weights(summed, [0.25, 0.25, 0.25, 0.25])
    torch.testing.assert_close(
        torch.logsumexp(orbit, dim=0), summed.log_prob(x), rtol=0, atol=1e-9
    )


@torch.no_grad()
def test_without_a_router_the_draws_are_canonical():
    summed = make_wrapper()
    summed.update_base_standardisation(points())
    x, log_q = summed.sample_and_log_prob(2000)
    assert bool((x[:, 0] < -0.5).all())
    torch.testing.assert_close(log_q, summed.log_prob(x), rtol=0, atol=1e-8)


@pytest.mark.parametrize("path", ["sample", "truncated", "inverse"])
@torch.no_grad()
def test_routed_draws_land_in_the_cell_with_their_density(path):
    summed = make_wrapper(truncate_base_to_domain=path != "sample")
    summed.update_base_standardisation(points())
    _set_weights(summed, [0.7, 0.1, 0.1, 0.1])
    with cell_router_installed(summed, router) as installed:
        assert installed == [summed]
        if path == "inverse":
            z = summed.sample_latent_distribution(3000)
            x, log_j = summed.inverse(z)
            log_q = summed.base_distribution_log_prob(z) - log_j
        else:
            x, log_q = summed.sample_and_log_prob(3000)
    assert summed.cell_router is None
    ok = torch.isfinite(log_q)
    assert int(ok.sum()) > 2900
    x, log_q = x[ok], log_q[ok]
    assert bool(in_cell(x[:, 0]).all())
    # every element is used: the cell straddles the proposal's seams
    assigned, _, _ = summed._assign_branch(x)
    assert set(assigned.tolist()) == {1, 2}
    torch.testing.assert_close(log_q, summed.log_prob(x), rtol=0, atol=1e-8)


@torch.no_grad()
def test_the_router_covers_the_cell_once():
    """Each point of the cell is the routed image of its own canonical
    point: the draws cover the cell exactly once (the density is exact)."""
    summed = make_wrapper()
    x = points()
    x = x[in_cell(x[:, 0])]
    assigned, pre, _ = summed._assign_branch(x)
    canon = pre[assigned, torch.arange(len(x))]
    assert torch.equal(router(canon), assigned)


@torch.no_grad()
def test_routed_draws_have_the_density_they_are_scored_with():
    """E_Q[h / Q] = 1 for h uniform on a box B inside the cell: the routed
    draws' density is the one returned (normalisation included). The same
    draws unrouted give the same estimate on the box's canonical image (the
    router is a measure-preserving bijection of the domain onto the cell)."""
    summed = make_wrapper()
    summed.update_base_standardisation(points())

    def estimate(routed, seed, n=200_000):
        torch.manual_seed(seed)
        if routed:
            with cell_router_installed(summed, router):
                x, log_q = summed.sample_and_log_prob(n)
            box = in_cell(x[:, 0])
        else:
            x, log_q = summed.sample_and_log_prob(n)
            box = x[:, 0] < -0.5
        box &= torch.isfinite(log_q)
        box &= (x[:, 1].abs() < 0.3) & ((x[:, 2] - 1.0).abs() < 0.5)
        ratio = torch.exp(-log_q) / (0.5 * 0.6 * 1.0)
        return float(torch.where(box, ratio, torch.zeros_like(ratio)).mean())

    routed = [estimate(True, s) for s in range(6)]
    canonical = [estimate(False, s) for s in range(6)]
    assert routed == pytest.approx(canonical, abs=1e-9)
    assert sum(routed) / len(routed) == pytest.approx(1.0, abs=0.04)


def test_group_summed_refuses_a_mode_shift():
    with pytest.raises(ValueError, match="no mode_shift"):
        make_wrapper(mode_shift=["y"])


def test_wrappers_are_found_in_a_model():
    summed = make_wrapper()
    module = torch.nn.ModuleList([summed, torch.nn.Linear(1, 1)])
    assert group_mixture_wrappers(module) == [summed]
    assert group_mixture_wrappers(None) == []
