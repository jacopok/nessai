"""i-nessai's quality decisions on held-out draws (``decision_samples``) and
levels trained only on fresh draws (``training_fresh_only``)."""

import logging

import numpy as np
import pytest
from scipy.special import logsumexp

from nessai.livepoint import empty_structured_array
from nessai.samplers.importancesampler import (
    ImportanceNestedSampler,
    OrderedSamples,
)
from nessai.utils.stats import effective_sample_size

from .test_level_proposal_sampling import UniformGaussian, _ess_gain_sampler


def _structured(logl, logu=None, it=None):
    from numpy.lib import recfunctions as rfn

    x = empty_structured_array(len(logl), names=["x0"])
    extra = [f for f in ("logU", "logW", "logQ") if f not in x.dtype.names]
    if extra:
        x = rfn.append_fields(
            x, extra, [np.zeros(len(logl))] * len(extra), usemask=False
        )
    x["logL"] = logl
    x["logU"] = 0.0 if logu is None else logu
    x["logW"] = 0.0
    x["logQ"] = 0.0
    if it is not None:
        x["it"] = it
    return x


def test_rounds_follow_insertion_and_thinning():
    """Each sample keeps the round it was drawn in through the sorted
    insertion and through thinning."""
    ordered = OrderedSamples(strict_threshold=True)
    ordered.update_log_likelihood_threshold(-np.inf)
    ordered.add_initial_samples(_structured([0.0, 2.0, 4.0]), np.zeros((3, 1)))
    ordered.current_round = 1
    ordered.add_samples(_structured([1.0, 3.0]), np.zeros((2, 1)))
    ordered.current_round = 2
    ordered.add_samples(_structured([5.0, -1.0]), np.zeros((2, 1)))
    by_logl = dict(zip(ordered.samples["logL"], ordered.rounds))
    assert by_logl == {-1.0: 2, 0.0: 0, 1.0: 1, 2.0: 0, 3.0: 1, 4.0: 0, 5.0: 2}
    keep = ordered.samples["logL"] != 3.0
    ordered.thin(np.zeros(ordered.samples.size), keep)
    by_logl = dict(zip(ordered.samples["logL"], ordered.rounds))
    assert 3.0 not in by_logl and by_logl[1.0] == 1 and by_logl[5.0] == 2


def test_fresh_training_weights_use_the_round_mixture():
    """The round's samples above the threshold, weighted against the
    mixture of the levels drawn from in the round (draw counts)."""
    rng = np.random.default_rng(0)
    n = 12
    ns = ImportanceNestedSampler.__new__(ImportanceNestedSampler)
    ts = OrderedSamples(strict_threshold=True)
    ts.update_log_likelihood_threshold(-np.inf)
    logl = np.sort(rng.normal(size=n))
    logu = rng.normal(scale=0.1, size=n)
    # columns: prior, level 0, level 1
    log_q = rng.normal(size=(n, 3))
    ts.add_initial_samples(_structured(logl, logu), log_q)
    ts.rounds = np.array([0, 2, 1, 2, 2, 0, 2, 1, 2, 2, 0, 2])
    ns.training_samples = ts
    ns.training_round = 2
    ns.sample_counts = {-1: 100, 0: 50, 1: 30}
    ns._round_start_counts = {-1: 100, 0: 20}
    threshold = logl[3]
    rows, log_w, log_Q, levels = ns._fresh_training(threshold)
    expect = np.flatnonzero((ts.rounds == 2) & (logl >= threshold))
    np.testing.assert_array_equal(rows, expect)
    assert levels == [0, 1]
    # round counts: level 0 drew 30, level 1 drew 30
    np.testing.assert_allclose(
        log_Q, logsumexp(log_q[expect][:, [1, 2]] + np.log(0.5), axis=1)
    )
    np.testing.assert_allclose(log_w, logu[expect] - log_Q)


@pytest.mark.slow_integration_test
def test_fresh_only_levels_run(tmp_path, caplog):
    """Levels trained on their round's draws only: every level after the
    first says so and the evidence stays unbiased."""
    caplog.set_level(logging.INFO)
    fs = _ess_gain_sampler(tmp_path, training_fresh_only=True)
    fs.run(plot=False, save=False)
    assert "samples of round" in caplog.text
    assert fs.ns.training_round == len(fs.ns.proposal.levels)
    err = max(fs.log_evidence_error, 0.02)
    model = UniformGaussian([1.0, -2.0])
    assert abs(fs.log_evidence - model.log_evidence()) < 4 * err


@pytest.mark.slow_integration_test
def test_iid_decisions_run(tmp_path):
    """Decisions on the i.i.d. draws: the ESS test reads them and the
    evidence stays unbiased."""
    fs = _ess_gain_sampler(tmp_path, decision_samples="iid")
    fs.run(plot=False, save=False)
    ns = fs.ns
    s = ns.iid_samples.samples
    t = ns.log_likelihood_threshold
    assert np.isclose(
        ns.training_ess(t), effective_sample_size(s["logW"][s["logL"] >= t])
    )
    err = max(fs.log_evidence_error, 0.02)
    model = UniformGaussian([1.0, -2.0])
    assert abs(fs.log_evidence - model.log_evidence()) < 4 * err


@pytest.mark.slow_integration_test
def test_both_switches_run(tmp_path):
    fs = _ess_gain_sampler(
        tmp_path, decision_samples="iid", training_fresh_only=True
    )
    fs.run(plot=False, save=False)
    err = max(fs.log_evidence_error, 0.02)
    model = UniformGaussian([1.0, -2.0])
    assert abs(fs.log_evidence - model.log_evidence()) < 4 * err


def test_decision_samples_is_validated(tmp_path):
    with pytest.raises(ValueError, match="decision_samples"):
        _ess_gain_sampler(tmp_path, decision_samples="training_set")
    with pytest.raises(ValueError, match="draw_iid_live"):
        _ess_gain_sampler(
            tmp_path, decision_samples="iid", draw_iid_live=False
        )
