"""Zero-weight draws: points on the unit hypercube's upper face and the
training subsample / training ESS they used to turn into NaN."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from nessai.livepoint import empty_structured_array
from nessai.model import Model
from nessai.proposal.importance_levels import LevelFlowProposal
from nessai.samplers.importancesampler import (
    ImportanceNestedSampler,
    _keep_log_prob,
)


def test_keep_log_prob_zero_weights():
    """-inf log-weights get p = 0; the rest match the all-finite answer."""
    rng = np.random.default_rng(0)
    lw = rng.normal(size=1000)
    ref = _keep_log_prob(lw, 300, 1.0)
    lw_z = np.concatenate([lw, [-np.inf] * 5])
    out = _keep_log_prob(lw_z, 300, 1.0)
    assert np.all(np.isneginf(out[-5:]))
    np.testing.assert_allclose(out[:-5], ref)
    assert np.isclose(np.exp(out).sum(), 300)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_keep_log_prob_bad_weights_raise(bad):
    with pytest.raises(ValueError):
        _keep_log_prob(np.array([0.0, 1.0, bad]), 1, 1.0)


def test_training_ess_nan_raises():
    """A NaN training ESS would pass ``ess < min_training_ess``."""
    sampler = MagicMock(spec=ImportanceNestedSampler)
    sampler._training_ess = MagicMock(return_value=np.nan)
    with pytest.raises(RuntimeError, match="non-finite"):
        ImportanceNestedSampler.training_ess(sampler, 0.0)
    sampler._training_ess = MagicMock(return_value=12.0)
    assert ImportanceNestedSampler.training_ess(sampler, 0.0) == 12.0


class _Cube(Model):
    names = ["a", "b"]
    bounds = {"a": [0, 1], "b": [0, 1]}

    def log_prior(self, x):
        return np.zeros(x.size)

    def log_likelihood(self, x):
        return np.zeros(x.size)

    def to_unit_hypercube(self, x):
        return x

    def from_unit_hypercube(self, x):
        return x


def test_to_unit_drops_upper_face():
    """A coordinate exactly 1 is in in_unit_hypercube but has zero prior."""
    model = _Cube()
    x = empty_structured_array(3, names=model.names)
    x["a"] = [0.2, 1.0, 0.5]
    x["b"] = [0.3, 0.4, 0.0]
    prop = MagicMock(spec=LevelFlowProposal)
    prop.model = model
    prop.dtype = x.dtype
    prop._physical = lambda s: (s, np.zeros(len(s)))
    out = LevelFlowProposal._to_unit(prop, x)
    assert len(out) == 2
    assert np.all(out["a"] < 1)
    assert np.all(np.isfinite(model.log_prior_unit_hypercube(out)))
