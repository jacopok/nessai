"""i-nessai levels trained below their threshold (``training_margin``) and
the per-level Pareto k-hat record (``history["khat"]``)."""

import logging

import numpy as np
import pytest

from nessai.samplers.importancesampler import (
    ImportanceNestedSampler,
    OrderedSamples,
)

from .test_level_proposal_held_out import _structured
from .test_level_proposal_sampling import UniformGaussian, _ess_gain_sampler


def test_training_margin_is_validated(tmp_path):
    with pytest.raises(ValueError, match="training_margin must be positive"):
        _ess_gain_sampler(tmp_path, training_margin=0.0)
    with pytest.raises(ValueError, match="exclusive"):
        _ess_gain_sampler(
            tmp_path, training_margin=1.0, training_fresh_only=True
        )


def test_margin_training_set_weights(monkeypatch):
    """Every sample with a factor above exp(-30), weighted by
    logW + beta min(0, ln L - ln L*)."""
    rng = np.random.default_rng(0)
    n = 2000
    ns = ImportanceNestedSampler.__new__(ImportanceNestedSampler)
    ts = OrderedSamples(strict_threshold=True)
    ts.update_log_likelihood_threshold(-np.inf)
    logl = np.sort(rng.uniform(-80, 5, size=n))
    x = _structured(logl)
    x["logW"] = rng.normal(size=n)
    ts.add_initial_samples(x, np.zeros((n, 2)))
    ns.training_samples = ts
    ns.log_likelihood_threshold = 0.0
    ns.training_margin = 0.5
    ns.min_samples = 10
    ns.training_max_samples = None
    ns.replace_all = False
    ns.weighted_kl = False
    ns.plot_training_data = False
    ns.iid_samples = None
    ns.history = {}
    ns.iteration = 3
    ns.training_time = __import__("datetime").timedelta()
    seen = {}

    class Proposal:
        def train(self, samples, **kwargs):
            seen["samples"] = samples.copy()

    ns.proposal = Proposal()
    ns.add_new_proposal()
    s = ts.samples
    f = 0.5 * np.minimum(0.0, s["logL"])
    keep = f > -30
    np.testing.assert_array_equal(seen["samples"]["logL"], s["logL"][keep])
    np.testing.assert_allclose(seen["samples"]["logW"], s["logW"][keep] + f[keep])
    assert (seen["samples"]["logL"] < 0).any()
    it, t, k_above, k_set, k_iid, k_post = ns.history["khat"][0]
    assert np.isfinite(k_set)
    assert it == 3 and t == 0.0 and np.isnan(k_iid) and np.isnan(k_post)


@pytest.mark.slow_integration_test
def test_margin_levels_run(tmp_path, caplog):
    """Levels trained with a margin: logged, k-hat recorded per level, the
    evidence unbiased."""
    caplog.set_level(logging.INFO)
    fs = _ess_gain_sampler(tmp_path, training_margin=1.0)
    fs.run(plot=False, save=False)
    assert "Training margin beta 1" in caplog.text
    assert "Pareto k-hat" in caplog.text
    khat = np.array(fs.ns.history["khat"], dtype=float)
    assert len(khat) >= 1
    assert np.isfinite(khat[:, 2:4]).any()
    err = max(fs.log_evidence_error, 0.02)
    model = UniformGaussian([1.0, -2.0])
    assert abs(fs.log_evidence - model.log_evidence()) < 4 * err
