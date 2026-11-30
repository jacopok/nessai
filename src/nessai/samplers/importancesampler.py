# -*- coding: utf-8 -*-
"""
Importance nested sampler.
"""

import datetime
import logging
import os
from typing import Any, Callable, List, Literal, Optional, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp

from .. import config
from ..evidence import _INSIntegralState, log_evidence_from_ins_samples
from ..livepoint import (
    add_extra_parameters_to_live_points,
    get_dtype,
)
from ..model import Model
from ..plot import nessai_style, plot_1d_comparison
from ..posterior import draw_posterior_samples
from ..proposal.importance import ImportanceFlowProposal
from ..utils.hist import auto_bins
from ..utils.information import differential_entropy
from ..utils.optimise import optimise_meta_proposal_weights
from ..utils.stats import (
    effective_sample_size,
    pareto_khat,
    weighted_quantile,
)
from ..utils.structures import get_inverse_indices, get_subset_arrays
from .base import BaseNestedSampler
from .progress import (
    estimate_importance_progress,
    format_importance_progress,
)

logger = logging.getLogger(__name__)


def _keep_log_prob(log_w: np.ndarray, n: int, beta: float) -> np.ndarray:
    """log p_i = min(0, beta (log w_i - log c)), with log c such that
    sum(p_i) = n (bisection: the sum falls as c grows).

    Zero weights (log w = -inf) get p = 0 and the bisection runs over the
    others: an infinite bracket would make every p NaN. A NaN or +inf
    weight is an error upstream and raises."""
    log_w = np.asarray(log_w, dtype=float)
    if np.isnan(log_w).any() or np.isposinf(log_w).any():
        raise ValueError("Keep probabilities of NaN or +inf log-weights")
    finite = np.isfinite(log_w)
    if not finite.any():
        raise ValueError("Keep probabilities with every weight zero")
    lw = log_w[finite]
    lo, hi = lw.min() - 50 / beta, lw.max() + 50 / beta
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        s = np.exp(np.minimum(0, beta * (lw - mid))).sum()
        lo, hi = (mid, hi) if s > n else (lo, mid)
    log_p = np.full(log_w.shape, -np.inf)
    log_p[finite] = np.minimum(0, beta * (lw - hi))
    return log_p


class OrderedSamples:
    """Samples ordered by log-likelihood.

    Parameters
    ----------
    strict_threshold
        If true, when adding new samples, only those above the current
        log-likelihood threshold will be added to the live points.
    replace_all
        If true, all samples will be remove when calling :code:`remove_samples`
    save_log_q
        If true, :code:`log_q` will be saved when the instance is pickled. This
        makes resuming faster but increases the disk usage. If false, the
        values will not be saved and must be recomputed.
    """

    def __init__(
        self,
        strict_threshold: bool = False,
        replace_all: bool = False,
        save_log_q: bool = False,
    ) -> None:
        self.samples = None
        self.log_q = None
        self.live_points_indices = None
        self.nested_samples_indices = np.empty(0, dtype=int)
        self.strict_threshold = strict_threshold
        self.replace_all = replace_all
        self.state = _INSIntegralState()
        self.log_likelihood_threshold = None
        self.save_log_q = save_log_q
        # log 1/p of each sample, p its survival probability under thinning
        self.log_r = None
        # the training round each sample was drawn in: the number of levels
        # trained before it was drawn (``training_fresh_only``)
        self.rounds = None
        self.current_round = 0

    @property
    def thinned(self) -> bool:
        log_r = getattr(self, "log_r", None)
        return log_r is not None and bool(np.any(log_r != 0))

    @property
    def log_n_draws(self) -> Optional[float]:
        """log of the number of draws the store holds or held (exact), or
        None when nothing was thinned."""
        if not self.thinned:
            return None
        return float(np.log(self.samples.size + self.n_dropped))

    def _log_r(self, indices=None):
        """log 1/p of the samples (all, or those at ``indices``), or None
        when nothing was thinned."""
        if not self.thinned:
            return None
        return self.log_r if indices is None else self.log_r[indices]

    def thin(self, log_p: np.ndarray, keep: np.ndarray) -> None:
        """Drop the samples not in ``keep``; the kept ones stand for 1/p
        draws: their prior weight (logU, and so logW) and their count
        (log_r) gain -log p."""
        if getattr(self, "log_r", None) is None:
            self.log_r = np.zeros(self.samples.size)
        new_index = np.cumsum(keep) - 1
        self.n_dropped = getattr(self, "n_dropped", 0) + int((~keep).sum())

        def remap(indices):
            if indices is None:
                return None
            indices = indices[keep[indices]]
            return new_index[indices]

        self.live_points_indices = remap(self.live_points_indices)
        self.nested_samples_indices = remap(self.nested_samples_indices)
        self.samples = self.samples[keep]
        self.log_q = self.log_q[keep]
        self.log_r = self.log_r[keep] - log_p[keep]
        if getattr(self, "rounds", None) is not None:
            self.rounds = self.rounds[keep]
        self.samples["logU"] -= log_p[keep]
        self.samples["logW"] -= log_p[keep]

    @property
    def live_points(self) -> np.ndarray:
        """The current set of live points"""
        if self.live_points_indices is None:
            return None
        else:
            return self.samples[self.live_points_indices]

    @live_points.setter
    def live_points(self, value):
        if value is not None:
            raise ValueError("Can only set live points to None!")
        self.live_points_indices = None

    @property
    def nested_samples(self) -> np.ndarray:
        """The current set of discarded points"""
        if self.nested_samples_indices is None:
            return None
        else:
            return self.samples[self.nested_samples_indices]

    def update_log_likelihood_threshold(self, threshold: float) -> None:
        """Update the log-likelihood threshold.

        Only relevant if using :code:`strict_threshold=True`.

        Parameters
        ----------
        threshold : float
            New log-likelihood threshold
        """
        self.log_likelihood_threshold = threshold

    def sort_samples(self, samples: np.ndarray, *args) -> np.ndarray:
        """Correctly sort new live points.

        Parameters
        ----------
        x
            Array to sort
        args
            Any extra iterables to sort in the same way as x.
        """
        idx = np.argsort(samples, order="logL")
        if len(args):
            return get_subset_arrays(idx, samples, *args)
        else:
            return samples[idx]

    def add_initial_samples(
        self, samples: np.ndarray, log_q: np.ndarray
    ) -> None:
        self.samples, self.log_q = self.sort_samples(samples, log_q)
        self.live_points_indices = np.arange(self.samples.size, dtype=int)
        self.log_r = np.zeros(self.samples.size)
        self.rounds = np.full(
            self.samples.size, getattr(self, "current_round", 0), dtype=int
        )

    def add_samples(self, samples: np.ndarray, log_q: np.ndarray) -> None:
        """Add samples the existing samples"""
        # Insert samples into existing samples
        samples, log_q = self.sort_samples(samples, log_q)
        indices = np.searchsorted(self.samples["logL"], samples["logL"])
        if getattr(self, "rounds", None) is None:
            # a collection from before draw rounds were kept: all round 0
            self.rounds = np.zeros(self.samples.size, dtype=int)
        self.rounds = np.insert(
            self.rounds, indices, getattr(self, "current_round", 0)
        )
        self.samples = np.insert(self.samples, indices, samples)
        self.log_q = np.insert(self.log_q, indices, log_q, axis=0)
        if getattr(self, "log_r", None) is not None:
            self.log_r = np.insert(self.log_r, indices, 0.0)

        if self.strict_threshold:
            n = np.argmax(
                self.samples["logL"] >= self.log_likelihood_threshold
            )
            indices = np.arange(len(self.samples))
            self.nested_samples_indices = indices[:n]
            self.live_points_indices = indices[n:]
        else:
            # Indices after insertion are indices + n before
            new_indices = indices + np.arange(len(indices))

            # Indices of all previous samples
            old_indices = get_inverse_indices(self.samples.size, new_indices)

            if len(old_indices) != (self.samples.size - samples.size):
                raise RuntimeError("Mismatch in updated_indices!")

            # Updated indices of nested samples
            self.nested_samples_indices = old_indices[
                self.nested_samples_indices
            ]

            if self.live_points_indices is None:
                self.live_points_indices = new_indices
            else:
                self.live_points_indices = old_indices[
                    self.live_points_indices
                ]
                insert_indices = np.searchsorted(
                    self.live_points_indices, new_indices
                )
                self.live_points_indices = np.insert(
                    self.live_points_indices,
                    insert_indices,
                    new_indices,
                )

    def add_to_nested_samples(self, indices: np.ndarray) -> None:
        """Move a set of samples from the live points to the nested samples"""
        sort_indices = np.searchsorted(self.nested_samples_indices, indices)
        self.nested_samples_indices = np.insert(
            self.nested_samples_indices,
            sort_indices,
            indices,
        )

    def remove_samples(self) -> int:
        """Remove samples all samples below the current log-likelihood
        threshold.

        Returns
        -------
        n : int
            The number of samples removed
        """
        if self.replace_all:
            n = len(self.live_points_indices)
            self.add_to_nested_samples(self.live_points_indices)
            self.live_points_indices = None
        else:
            n = np.argmax(
                self.live_points["logL"] >= self.log_likelihood_threshold
            )
            self.add_to_nested_samples(self.live_points_indices[:n])
            self.live_points_indices = np.delete(
                self.live_points_indices, np.s_[:n]
            )
        return n

    def update_evidence(self) -> None:
        """Update the evidence estimate given the current samples"""
        thinned = self.thinned
        self.state.update_evidence(
            nested_samples=self.nested_samples,
            live_points=self.live_points,
            log_r_ns=(
                self.log_r[self.nested_samples_indices] if thinned else None
            ),
            log_r_lp=(
                self.log_r[self.live_points_indices]
                if thinned and self.live_points_indices is not None
                else None
            ),
            log_n_draws=self.log_n_draws if thinned else None,
        )

    def finalise(self) -> None:
        """Finalise the samples by consuming all of the live points"""
        self.add_to_nested_samples(self.live_points_indices)
        self.live_points = None
        if self.thinned:
            self.state.update_evidence(
                self.samples,
                log_r_ns=self._log_r(),
                log_n_draws=self.log_n_draws,
            )
        else:
            self.state.update_evidence(self.samples, log_r_ns=None)

    def compute_importance(self, importance_ratio: float = 0.5):
        """Compute the importance

        Parameters
        ----------
        importance_factor :
            Relative importance of the posterior versus the evidence. 1 is
            only the posterior and 0 is only the evidence.

        Returns
        -------
        dict
            Dictionary containing the total, posterior and evidence importance
            as a function of iteration.
        """
        log_imp_post = -np.inf * np.ones(self.log_q.shape[1])
        log_imp_z = -np.inf * np.ones(self.log_q.shape[1])
        for i, it in enumerate(range(-1, self.log_q.shape[-1] - 1)):
            sidx = np.where(self.samples["it"] == it)[0]
            zidx = np.where(self.samples["it"] >= it)[0]
            if len(sidx):
                log_imp_post[i] = logsumexp(
                    self.samples["logL"][sidx] + self.samples["logW"][sidx]
                ) - np.log(len(sidx))
            if len(zidx):
                log_imp_z[i] = logsumexp(
                    self.samples["logL"][zidx] + self.samples["logW"][zidx]
                ) - np.log(len(zidx))
        imp_z = np.exp(log_imp_z - logsumexp(log_imp_z))
        imp_post = np.exp(log_imp_post - logsumexp(log_imp_post))
        imp = (1 - importance_ratio) * imp_z + importance_ratio * imp_post
        return {"total": imp, "posterior": imp_post, "evidence": imp_z}

    def compute_evidence_ratio(
        self, threshold: Optional[float] = None
    ) -> float:
        """Compute the evidence ratio given the current log-likelihood
        threshold.

        Parameters
        ----------
        threshold
            Log-likelihood threshold to use instead of the current value.
        """
        if threshold is None:
            threshold = self.log_likelihood_threshold
        above_threshold = self.samples["logL"] >= threshold
        log_z_above = log_evidence_from_ins_samples(
            self.samples[above_threshold],
            log_r=self._log_r(above_threshold),
        )
        return log_z_above - self.state.log_evidence

    def __getstate__(self):
        d = self.__dict__
        exclude = {"log_q"}
        state = {k: d[k] for k in d.keys() - exclude}
        if self.save_log_q:
            state["log_q"] = self.log_q
        else:
            state["log_q"] = None
        return state


class ImportanceNestedSampler(BaseNestedSampler):
    """

    Parameters
    ----------
    model
        User-defined model.
    nlive
        Number of live points.
    tolerance
        Tolerance for determining when to stop the sampler.
    stopping_criterion
        Choice of stopping criterion to use.
    check_criteria
        If using multiple stopping criteria determines whether any or all
        criteria must be met.
    threshold_method
        Method for determining new likelihood threshold.
    threshold_kwargs
        Keyword arguments for function that determines the likelihood
        threshold.
    draw_constant
        If specified the sampler will always add a constant number of samples
        from each proposal whilst removing a variable amount. If False, the
        the number will depend on the level method chosen. Note that this will
        override the choice of live points. The number of points draw is set
        by the live points.
    min_training_ess
        If set, once the next threshold is chosen (as without it), the
        latest level draws more batches of ``nlive`` until the samples
        above that threshold, the next level's training set, have at least
        this effective sample size (Kish, of their importance weights), at
        most ``min_training_ess_max_batches`` batches per threshold. The
        extra draws count with their level in the meta-proposal.
    min_training_ess_max_batches
        See ``min_training_ess``.
    min_training_ess_retrain_after
        If set (with ``min_training_ess``): after this many top-up batches
        of the latest level without reaching the target, the level counts
        as stalled -- its flow does not fit the region above the threshold,
        likely because its own training set missed part of it -- and the
        threshold does not advance: the next iteration trains a new level
        (warm-started from the stalled one) on the samples above the same
        threshold, which now include all of the stalled level's draws, and
        draws from it; the threshold is then chosen again and the new level
        topped up. Nothing is discarded (the stalled level stays in the
        meta-proposal). At most ``min_training_ess_max_retrains`` new levels
        per threshold, then the top-ups continue as without it.
    min_training_ess_max_retrains
        See ``min_training_ess_retrain_after``. None: no limit (with
        ``min_training_ess_retrain_rule="measured"``).
    min_training_ess_retrain_rule
        When a stalled level is retrained. ``"fixed"`` (default): after
        every ``min_training_ess_retrain_after`` top-ups, up to
        ``min_training_ess_max_retrains`` times per threshold.
        ``"measured"``: after every block of
        ``min_training_ess_retrain_after`` top-ups the first retrain at a
        threshold is always made; later ones only while the last retrain
        raised the ESS faster (per second of wall time, measured above the
        threshold it was meant to reach, since the new level moves the next
        one) than the last block of top-ups did; otherwise the top-ups
        continue and the comparison is repeated after the next block. A
        retrain that gained less than 2% of ``min_training_ess`` makes the
        next one cold (a fresh copy of the untrained proposal instead of
        the stalled level's flow).
    min_training_ess_top_up
        Which level each top-up batch of ``min_training_ess`` draws from.
        ``"latest"`` (default): the latest level. ``"ess_gain"``: the level
        whose draws are expected to raise the ESS above the threshold the
        most. Each draw from level j raises n_j, and so the meta-proposal Q
        where q_j is large, lowering the weights there; to first order in one
        draw the change of sum w is the same for every level and that of
        sum w^2 is (2 S2 - sum_i w_i^2 rho_ij (2 - 1/r_i)) / N, sums over the
        samples above the threshold, rho_ij = q_j(x_i) / Q(x_i), r_i the
        samples' thinning counts (1/p). The batch goes to the level with the
        largest sum_i w_i^2 rho_ij (2 - 1/r_i): usually the latest, but an
        earlier level when samples only it covers hold the largest weights
        (a region the later levels miss, whose weights would otherwise grow
        with every draw of the latest level). The level drawn from is the one
        thinned (``level_max_samples``).
    training_max_samples
        If set, a training set larger than this is subsampled: sample i is
        kept with probability p_i = min(1, (w_i / c) ** training_accept_power),
        c set so that sum(p_i) equals this, and the survivors' weights
        become w_i / p_i, so the subsample stands for the same target in
        expectation. Only the training set is subsampled: every sample stays
        in the evidence and posterior.
    training_accept_power
        The power beta in ``training_max_samples``: 1 maximises the expected
        ESS for the size; lower values keep more of the light samples.
    level_max_samples
        If set, after each batch drawn from the latest level (its first
        draws and every top-up), that level's samples are thinned back to
        this many in expectation: sample i is kept with p_i = min(1, s_i/c)
        and from then on stands for 1/p_i draws in the evidence, the
        posterior and the stopping criterion (Horvitz-Thompson), so the
        estimates stay unbiased; a sample thinned again multiplies its
        1/p. Other levels are not touched (an earlier level topped up with
        ``min_training_ess_top_up = "ess_gain"`` is thinned in the same way
        after its batch). The level counts in the
        meta-proposal remain the numbers drawn, and the evidence divides by
        the exact number of draws.
    level_thin_score
        s_i in ``level_max_samples``: "weight" (w_i) or "capped"
        (w_i min(L_i, L*), which also drops the samples below the
        threshold L* by their posterior weight).
    decision_samples
        The samples the sampler's own quality decisions are made on: the
        ESS test of ``min_training_ess``, the scores of
        ``min_training_ess_top_up = "ess_gain"`` and the retrain rule's
        measured gains. ``"training"`` (default): the training samples.
        ``"iid"`` (needs ``draw_iid_live``): the i.i.d. samples, which no
        level was trained on. The levels' flows fit their training samples
        more closely than fresh draws of the same distribution (the flows'
        tails generalise worse than their bulk), and the training samples
        are reused by every later level above their threshold, so the
        meta-proposal is inflated exactly there: an ESS measured on the
        training samples overstates the coverage, and the decisions never
        see the regions the levels miss, which only fresh draws reveal.
    training_fresh_only
        If true, each level is trained only on the training samples drawn
        since the previous level was trained (in its training round),
        weighted against the mixture of the levels they were drawn from in
        that round (counts of draws, thinning included through ``logU``),
        instead of every training sample above the threshold weighted
        against the full meta-proposal. No sample then trains more than one
        level. With ``min_training_ess`` (and ``decision_samples =
        "training"``) the ESS test is made on that set.
    training_margin
        If set (beta > 0), each level is trained on every training sample,
        not only those above the threshold L*, with the target
        prior * min(1, (L / L*) ** beta): the weights logW + beta *
        min(0, ln L - ln L*) (samples whose factor is below exp(-30)
        dropped), then thinned as ``training_max_samples`` says. The level
        then also learns the region just below its threshold, as nessai's
        flows do from their dead points (``memory``). The ESS test of
        ``min_training_ess`` stays on the samples above the threshold.
    threshold_step_scale
        Fraction in (0, 1] of the threshold method's step in ln X taken at
        each level: the weighted fraction of the samples kept above the new
        threshold is ``K**threshold_step_scale``, ``K`` the method's.
    min_samples
        Minimum number of samples that are used for training the next
        normalising flow.
    min_remove
        Minimum number of samples that can be removed when creating the next
        level. If less than one, the sampler will stop if the level method
        determines no samples should be removed.
    max_samples
        The maximum number of samples at any given iteration. If not specified,
        then there is no limit to the number of samples.
    plot_likelihood_levels
        Enable or disable plotting the likelihood levels.
    trace_plot_kwargs
        Keyword arguments for the trace plot.
    strict_threshold : bool
        If true, when drawing new samples, only those with likelihoods above
        the current threshold will be added to the live points. If false, all
        new samples are added to the live points.
    save_log_q : bool
        Boolean that determines if the log_q array is saved when checkpointing.
        If False, this can help reduce the disk usage.
    proposal_class : Optional[Union[str, type]]
        The proposal class: ``None`` or ``"flows"`` for
        :class:`~nessai.proposal.importance.ImportanceFlowProposal`,
        ``"levels"`` for
        :class:`~nessai.proposal.importance_levels.LevelFlowProposal`, or a
        class taking the model and the output directory.
    proposal_kwargs : Optional[dict]
        Keyword arguments of the proposal class, on top of the sampler's
        own proposal keyword arguments.
    """

    def __init__(
        self,
        model: Model,
        nlive: int = 5000,
        n_initial: Optional[int] = None,
        output: Optional[str] = None,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        checkpointing: bool = True,
        checkpoint_interval: int = 600,
        checkpoint_on_iteration: bool = False,
        checkpoint_callback: Optional[Callable] = None,
        save_existing_checkpoint: bool = False,
        save_log_q: bool = False,
        logging_interval: int = None,
        log_on_iteration: bool = True,
        resume_file: Optional[str] = None,
        plot: bool = True,
        plotting_frequency: int = 5,
        min_iteration: Optional[int] = None,
        max_iteration: Optional[int] = None,
        min_samples: int = 500,
        min_remove: int = 1,
        max_samples: Optional[int] = None,
        stopping_criterion: str = "ratio",
        tolerance: float = 0.0,
        n_update: Optional[int] = None,
        plot_pool: bool = False,
        plot_level_cdf: bool = False,
        plot_trace: bool = True,
        plot_likelihood_levels: bool = True,
        plot_training_data: bool = False,
        plot_extra_state: bool = False,
        trace_plot_kwargs: Optional[dict] = None,
        replace_all: bool = False,
        threshold_method: Literal["entropy", "quantile"] = "entropy",
        threshold_kwargs: Optional[dict] = None,
        n_pool: Optional[int] = None,
        pool: Optional[Any] = None,
        check_criteria: Literal["any", "all"] = "any",
        weighted_kl: bool = False,
        draw_constant: bool = True,
        train_final_flow: bool = False,
        bootstrap: bool = False,
        close_pool: bool = False,
        strict_threshold: bool = False,
        draw_iid_live: bool = True,
        threshold_step_scale: float = 1.0,
        min_training_ess: Optional[float] = None,
        min_training_ess_max_batches: int = 10,
        min_training_ess_retrain_after: Optional[int] = None,
        min_training_ess_max_retrains: Optional[int] = 3,
        min_training_ess_retrain_rule: str = "fixed",
        min_training_ess_top_up: str = "latest",
        training_max_samples: Optional[int] = None,
        training_accept_power: float = 1.0,
        level_max_samples: Optional[int] = None,
        level_thin_score: str = "weight",
        decision_samples: str = "training",
        training_fresh_only: bool = False,
        training_margin: Optional[float] = None,
        proposal_class: Optional[Union[str, type]] = None,
        proposal_kwargs: Optional[dict] = None,
        **kwargs: Any,
    ):
        self.add_fields()
        self.proposal_class = proposal_class
        self.proposal_kwargs = dict(proposal_kwargs or {})

        super().__init__(
            model,
            nlive,
            output=output,
            seed=seed,
            rng=rng,
            checkpointing=checkpointing,
            checkpoint_interval=checkpoint_interval,
            checkpoint_on_iteration=checkpoint_on_iteration,
            checkpoint_callback=checkpoint_callback,
            logging_interval=logging_interval,
            log_on_iteration=log_on_iteration,
            resume_file=resume_file,
            plot=plot,
            n_pool=n_pool,
            pool=pool,
        )

        self._posterior_samples = None
        self.initialised = False
        self.finalised = False
        self.history = None
        self.live_points_ess = np.nan
        self.tolerance = None
        self.criterion = None
        self._stop_any = None
        self._current_proposal_entropy = None
        self.importance = dict(total=None, posterior=None, evidence=None)

        self.draw_iid_live = draw_iid_live

        self.n_initial = self.nlive if n_initial is None else n_initial
        self.min_samples = min_samples
        self.min_remove = min_remove
        self.max_samples = max_samples
        self.n_update = n_update
        self.plot_pool = plot_pool
        self._plot_level_cdf = plot_level_cdf
        self._plot_trace = plot_trace
        self._plot_likelihood_levels = plot_likelihood_levels
        self._plot_extra_state = plot_extra_state
        self.trace_plot_kwargs = (
            {} if trace_plot_kwargs is None else trace_plot_kwargs
        )
        self.plot_training_data = plot_training_data
        self.plotting_frequency = plotting_frequency
        self.replace_all = replace_all
        self.threshold_method = threshold_method
        self.threshold_kwargs = (
            {} if threshold_kwargs is None else threshold_kwargs
        )
        self.strict_threshold = strict_threshold
        if not 0 < threshold_step_scale <= 1:
            raise ValueError("`threshold_step_scale` must be in (0, 1]")
        self.threshold_step_scale = float(threshold_step_scale)
        self.min_training_ess = (
            None if min_training_ess is None else float(min_training_ess)
        )
        self.min_training_ess_max_batches = int(min_training_ess_max_batches)
        if min_training_ess_retrain_after is not None and (
            int(min_training_ess_retrain_after) < 1
        ):
            raise ValueError("min_training_ess_retrain_after must be >= 1")
        self.min_training_ess_retrain_after = (
            None
            if min_training_ess_retrain_after is None
            else int(min_training_ess_retrain_after)
        )
        self.min_training_ess_max_retrains = (
            None
            if min_training_ess_max_retrains is None
            else int(min_training_ess_max_retrains)
        )
        if min_training_ess_retrain_rule not in ("fixed", "measured"):
            raise ValueError(
                "min_training_ess_retrain_rule must be 'fixed' or 'measured'"
            )
        if (
            min_training_ess_retrain_rule == "fixed"
            and self.min_training_ess_max_retrains is None
        ):
            raise ValueError(
                "min_training_ess_max_retrains=None needs "
                "min_training_ess_retrain_rule='measured'"
            )
        self.min_training_ess_retrain_rule = min_training_ess_retrain_rule
        self._retrain_pending = None
        self._last_retrain = None
        self._next_level_cold = False
        if min_training_ess_top_up not in ("latest", "ess_gain"):
            raise ValueError(
                "min_training_ess_top_up must be 'latest' or 'ess_gain'"
            )
        self.min_training_ess_top_up = min_training_ess_top_up
        if not 0 < training_accept_power <= 1:
            raise ValueError("training_accept_power must be in (0, 1]")
        self.training_max_samples = (
            None if training_max_samples is None else int(training_max_samples)
        )
        self.training_accept_power = float(training_accept_power)
        self.level_max_samples = (
            None if level_max_samples is None else int(level_max_samples)
        )
        if level_thin_score not in ("weight", "capped"):
            raise ValueError("level_thin_score must be 'weight' or 'capped'")
        self.level_thin_score = level_thin_score
        if decision_samples not in ("training", "iid"):
            raise ValueError("decision_samples must be 'training' or 'iid'")
        if decision_samples == "iid" and not draw_iid_live:
            raise ValueError("decision_samples='iid' needs draw_iid_live")
        self.decision_samples = decision_samples
        self.training_fresh_only = bool(training_fresh_only)
        if training_margin is not None and not float(training_margin) > 0:
            raise ValueError("training_margin must be positive")
        if training_margin is not None and training_fresh_only:
            raise ValueError(
                "training_margin and training_fresh_only are exclusive"
            )
        self.training_margin = (
            None if training_margin is None else float(training_margin)
        )
        self.training_round = 0
        self._round_start_counts = {}
        self.logX = 0.0
        self.log_likelihood_threshold = -np.inf
        self.logL_pre = -np.inf
        self.logL = -np.inf
        self.draw_constant = draw_constant
        self._train_final_flow = train_final_flow
        self.bootstrap = bootstrap
        self.bootstrap_log_evidence = None
        self.bootstrap_log_evidence_error = None
        self.weighted_kl = weighted_kl
        self.save_existing_checkpoint = save_existing_checkpoint
        self.save_log_q = save_log_q

        self._final_samples = None
        self.sample_counts = {}

        self.proposal = self.get_proposal(**kwargs)
        self.configure_iterations(min_iteration, max_iteration)

        self.configure_stopping_criterion(
            stopping_criterion,
            tolerance,
            check_criteria,
        )

        self.training_samples = OrderedSamples(
            strict_threshold=self.strict_threshold,
            replace_all=self.replace_all,
            save_log_q=self.save_log_q,
        )
        if self.draw_iid_live:
            self.iid_samples = OrderedSamples(
                strict_threshold=self.strict_threshold,
                replace_all=self.replace_all,
                save_log_q=self.save_log_q,
            )
        else:
            self.iid_samples = None

        self.training_time = datetime.timedelta()
        self.draw_samples_time = datetime.timedelta()
        self.add_and_update_samples_time = datetime.timedelta()
        self.draw_final_samples_time = datetime.timedelta()

        if self.replace_all:
            logger.warning("Replace all is experimental")

        if close_pool:
            logger.critical(
                "ImportanceNestedSampler will NOT close the multiprocessing "
                "pool automatically. This must be done manually."
            )

        self.check_configuration()

    @property
    def log_evidence(self) -> float:
        return self.state.logZ

    @property
    def log_evidence_error(self) -> float:
        return self.state.compute_uncertainty()

    @property
    def final_log_evidence(self) -> float:
        if self.final_state:
            return self.final_state.log_evidence
        else:
            return None

    @property
    def final_log_evidence_error(self) -> float:
        if self.final_state:
            return self.final_state.log_evidence_error
        else:
            return None

    @property
    def final_log_posterior_weights(self) -> float:
        if self.final_state:
            return self.final_state.log_posterior_weights
        else:
            return None

    @property
    def posterior_effective_sample_size(self) -> float:
        """The effective sample size of the posterior distribution.

        Returns the value for the posterior samples from the resampling step if
        they are available, otherwise falls back to the samples from the
        initial sampling.
        """
        if self.final_state:
            return self.final_state.effective_n_posterior_samples
        else:
            return self.state.effective_n_posterior_samples

    @property
    def samples_entropy(self) -> float:
        """Differential entropy of all of the samples (nested + live).

        Notes
        -----
        Compute the Monte Carlo approximation of

        .. math::
            -\\int W(x) \\log W(x) dx

        where :math:`W(x) = \\pi(x)/Q(x)`.
        """
        return differential_entropy(self.samples_unit["logW"])

    @property
    def current_proposal_entropy(self) -> float:
        """Differential entropy of the current proposal"""
        return self._current_proposal_entropy

    @property
    def _ordered_samples(self) -> OrderedSamples:
        """The set of ordered samples to treat as the 'main' samples.

        If :code:`draw_iid_live=True` these will be the i.i.d samples. If it
        is False, then it will be the training samples.
        """
        if self.draw_iid_live:
            return self.iid_samples
        else:
            return self.training_samples

    @property
    def samples_unit(self) -> np.ndarray:
        return self._ordered_samples.samples

    @property
    def samples(self) -> np.ndarray:
        return self.model.from_unit_hypercube(self.samples_unit)

    @property
    def log_posterior_weights(self) -> np.ndarray:
        return self._ordered_samples.state.log_posterior_weights

    @property
    def log_q(self) -> np.ndarray:
        return self._ordered_samples.log_q

    @property
    def live_points_unit(self) -> np.ndarray:
        """The current set of live points"""
        return self._ordered_samples.live_points

    @live_points_unit.setter
    def live_points_unit(self, samples) -> None:
        if samples is not None:
            raise RuntimeError("Cannot set live points")

    @property
    def live_points(self) -> np.ndarray:
        return self.model.from_unit_hypercube(self.live_points_unit)

    @live_points.setter
    def live_points(self, samples) -> None:
        if samples is not None:
            raise RuntimeError("Cannot set live points")

    @property
    def nested_samples_unit(self) -> np.ndarray:
        """The current set of discarded points"""
        return self._ordered_samples.nested_samples

    @property
    def nested_samples(self) -> np.ndarray:
        return self.model.from_unit_hypercube(self.nested_samples_unit)

    @property
    def state(self) -> _INSIntegralState:
        return self._ordered_samples.state

    @property
    def final_samples_unit(self) -> np.ndarray:
        if self._final_samples is not None:
            return self._final_samples.samples
        elif self.iid_samples is not None:
            return self.iid_samples.samples
        else:
            return None

    @property
    def final_samples(self) -> np.ndarray:
        return self.model.from_unit_hypercube(self.final_samples_unit)

    @property
    def final_state(self) -> _INSIntegralState:
        if self._final_samples is not None:
            return self._final_samples.state
        elif self.iid_samples is not None:
            return self.iid_samples.state
        else:
            return None

    @property
    def reached_tolerance(self) -> bool:
        """Indicates if tolerance has been reached.

        Checks if any or all of the criteria have been met, this depends on the
        value of :code:`check_criteria`.
        """
        return self.combined_criterion.is_met(self.criterion)

    @property
    def stopping_criteria(self) -> List[str]:
        """The stopping criteria used by the sampler"""
        return self.combined_criterion.names

    @staticmethod
    def add_fields():
        """Add extra fields logW, logQ, logU"""
        add_extra_parameters_to_live_points(["logW", "logQ", "logU"])

    def configure_stopping_criterion(
        self,
        stopping_criterion: Union[str, List[str]],
        tolerance: Union[float, List[float]],
        check_criteria: Literal["any", "all"],
    ) -> None:
        """Configure the stopping criterion"""
        from ..stopping_criteria import (
            CriterionGroup,
            StoppingCriterionRegistry,
        )

        if isinstance(stopping_criterion, str):
            stopping_criterion = [stopping_criterion]

        if isinstance(tolerance, list):
            self.tolerance = [float(t) for t in tolerance]
        else:
            self.tolerance = [float(tolerance)]

        criteria = []
        for c, t in zip(stopping_criterion, self.tolerance):
            criterion = StoppingCriterionRegistry.get(c, tolerance=t)
            criteria.append(criterion)

        self.combined_criterion = CriterionGroup(
            criteria,
            mode="and" if check_criteria == "all" else "or",
        )
        self.criterion = {k: np.nan for k in self.combined_criterion.names}

        logger.info(f"Stopping criteria: {self.combined_criterion}")

    def get_proposal(self, subdir: str = "levels", **kwargs):
        """Configure the proposal."""
        output = os.path.join(self.output, subdir, "")
        ProposalClass = getattr(self, "proposal_class", None)
        if ProposalClass in (None, "flows"):
            ProposalClass = ImportanceFlowProposal
        elif ProposalClass == "levels":
            from ..proposal.importance_levels import LevelFlowProposal

            ProposalClass = LevelFlowProposal
        elif isinstance(ProposalClass, str):
            raise ValueError(f"Unknown proposal class: {ProposalClass}")
        kwargs.update(getattr(self, "proposal_kwargs", None) or {})
        if ProposalClass is not ImportanceFlowProposal:
            kwargs.setdefault("rng", self.rng)
        proposal = ProposalClass(self.model, output, **kwargs)
        return proposal

    def update_output(self, output: str) -> None:
        super().update_output(output)
        if self.proposal is not None:
            # ImportanceFlowProposal uses a subdirectory
            subdir = os.path.basename(os.path.normpath(self.proposal.output))
            self.proposal.update_output(os.path.join(output, subdir, ""))

    def configure_iterations(
        self,
        min_iteration: Optional[int] = None,
        max_iteration: Optional[int] = None,
    ) -> None:
        """Configure the minimum and maximum iterations.

        Note: will override any existing values when called.
        """
        if min_iteration is None:
            self.min_iteration = -1
        else:
            self.min_iteration = int(min_iteration)
        if max_iteration is None:
            self.max_iteration = np.inf
        else:
            self.max_iteration = int(max_iteration)

    def check_configuration(self) -> bool:
        """Check sampler configuration is valid.

        Returns true if all checks pass.
        """
        if self.min_samples > self.nlive:
            raise ValueError("`min_samples` must be less than `nlive`")
        if self.min_remove > self.nlive:
            raise ValueError("`min_remove` must be less than `nlive`")
        logger.debug("Sampler configuration is valid")
        return True

    def populate_live_points(self) -> None:
        """Draw the initial live points from the prior.

        The live points are automatically sorted and assigned the iteration
        number -1.
        """
        if self.draw_iid_live:
            target = int(2 * self.n_initial)
        else:
            target = self.n_initial
        live_points = np.empty(target, dtype=get_dtype(self.model.names))
        n = 0
        logger.debug(f"Drawing {self.n_initial} initial points")
        while n < target:
            points = self.model.sample_unit_hypercube(target)
            points["logP"] = self.model.batch_evaluate_log_prior(
                points, unit_hypercube=True
            )
            accept = np.isfinite(points["logP"])
            n_it = accept.sum()
            m = min(n_it, target - n)
            live_points[n : (n + m)] = points[accept][:m]
            n += m

        live_points["logL"] = self.model.batch_evaluate_log_likelihood(
            live_points, unit_hypercube=True
        )
        if not np.isfinite(live_points["logL"]).all():
            logger.warning("Found infinite values in the log-likelihood")

        if np.any(live_points["logL"] == np.inf):
            raise RuntimeError("Live points contain +inf log-likelihoods")

        live_points["it"] = -np.ones(live_points.size)
        # Since log_Q is computed in the unit-cube
        live_points["logQ"] = np.zeros(live_points.size)
        live_points["logU"] = (
            self.model.batch_evaluate_log_prior_unit_hypercube(live_points)
        )
        live_points["logW"] = live_points["logU"] - live_points["logQ"]
        log_q = np.zeros([live_points.size, 1])

        if self.draw_iid_live:
            live_points, iid_samples = (
                live_points[: self.n_initial],
                live_points[self.n_initial :],
            )
            log_q, iid_log_q = (
                log_q[: self.n_initial, ...],
                log_q[self.n_initial :, ...],
            )
            self.iid_samples.add_initial_samples(iid_samples, iid_log_q)

        self.training_samples.add_initial_samples(live_points, log_q)
        self.sample_counts[-1] = self.n_initial

    def initialise(self) -> None:
        """Initialise the nested sampler.

        Draws live points, initialises the proposal.
        """
        if self.initialised:
            logger.warning("Nested sampler has already been initialised!")
        if self.live_points_unit is None:
            self.populate_live_points()

        self.initialise_history()
        self.proposal.initialise()
        self.initialised = True

    def initialise_history(self) -> None:
        """Initialise the dictionary to store history"""
        if self.history is None:
            super().initialise_history()
            self.history.update(
                dict(
                    min_log_likelihood=[],
                    max_log_likelihood=[],
                    logL_threshold=[],
                    logX=[],
                    gradients=[],
                    median_logL=[],
                    leakage_live_points=[],
                    leakage_new_points=[],
                    logZ=[],
                    logdZ=[],
                    n_live=[],
                    n_added=[],
                    n_removed=[],
                    n_post=[],
                    live_points_ess=[],
                    pool_entropy=[],
                    samples_entropy=[],
                    proposal_entropy=[],
                    sampling_time=[],
                    n_samples=[],
                    log_prior_volume=[],
                    stopping_criteria={k: [] for k in self.stopping_criteria},
                )
            )
        else:
            logger.debug("History dictionary already initialised")

    def update_history(self) -> None:
        """Update the history dictionary"""
        self.history["min_log_likelihood"].append(
            np.min(self.live_points_unit["logL"])
        )
        self.history["max_log_likelihood"].append(
            np.max(self.live_points_unit["logL"])
        )
        self.history["median_logL"].append(
            np.median(self.live_points_unit["logL"])
        )
        self.history["logL_threshold"].append(self.log_likelihood_threshold)
        self.history["logX"].append(self.logX)
        self.history["gradients"].append(self.gradient)
        self.history["logZ"].append(self.state.logZ)
        self.history["logdZ"].append(self.state.difference_log_evidence)
        self.history["n_post"].append(self.state.effective_n_posterior_samples)
        self.history["samples_entropy"].append(self.samples_entropy)
        self.history["proposal_entropy"].append(self.current_proposal_entropy)
        self.history["live_points_ess"].append(self.live_points_ess)
        self.history["likelihood_evaluations"].append(
            self.model.likelihood_evaluations
        )
        # (missing from the history of a checkpoint from before them)
        self.history.setdefault("sampling_time", []).append(
            self.current_sampling_time.total_seconds()
        )
        self.history.setdefault("n_samples", []).append(
            sum(self.sample_counts.values())
        )
        # ln X as logged (logX above is the live points' unnormalised sum)
        self.history.setdefault("log_prior_volume", []).append(
            self.log_prior_volume()
        )

        for name in self.stopping_criteria:
            self.history["stopping_criteria"][name].append(
                getattr(self.state, name, np.nan)
            )

    def determine_threshold_quantile(
        self,
        samples: np.ndarray,
        q: float = 0.8,
        include_likelihood: bool = False,
    ) -> int:
        """Determine where the next likelihood threshold should be located.

        Computes the q'th quantile based on log-likelihood and log-weights.

        Parameters
        ----------
        samples : np.ndarray
            An array of samples
        q : float
            Quantile to use. Defaults to 0.8
        include_likelihood : bool
            If True, the likelihood is included in the weights.

        Returns
        -------
        int
            The number of live points to discard.
        """
        logger.debug(f"Determining {q:.3f} quantile")
        a = samples["logL"]
        if include_likelihood:
            log_weights = samples["logW"] + samples["logL"]
        else:
            log_weights = samples["logW"].copy()
        cutoff = weighted_quantile(
            a, q, log_weights=log_weights, values_sorted=True
        )
        if not np.isfinite(cutoff):
            raise RuntimeError("Could not determine valid quantile")
        n = np.argmax(a >= cutoff)
        logger.debug(f"{q:.3} quantile is logL ={cutoff}")
        return int(n)

    def determine_threshold_entropy(
        self,
        samples: np.ndarray,
        q: float = 0.5,
        include_likelihood: bool = False,
        use_log_weights: bool = True,
    ) -> int:
        """Determine where the next likelihood threshold should be located
        using the entropy method.

        Parameters
        ----------
        q
            Fraction by which to shrink the current level.
        include_likelihood
            Boolean to indicate whether the likelihood is included in the
            weights for each samples.
        use_log_weights
            Boolean to determine if the CDF is computed using the weights or
            log-weights.
        """
        if include_likelihood:
            log_weights = samples["logW"] + samples["logL"]
        else:
            log_weights = samples["logW"]
        if use_log_weights:
            p = log_weights
        else:
            p = np.exp(log_weights)
        cdf = np.cumsum(p)
        if cdf.sum() == 0:
            cdf = np.arange(len(p), dtype=float)
        cdf /= cdf[-1]
        n = np.argmax(cdf >= q)
        if self.plot and self._plot_level_cdf:
            output = os.path.join(
                self.output, "levels", f"level_{self.iteration}"
            )
            os.makedirs(output, exist_ok=True)
            self.plot_level_cdf(
                samples["logL"],
                cdf,
                threshold=samples["logL"][n],
                q=q,
                filename=os.path.join(output, "cdf.png"),
            )
        return int(n)

    @nessai_style
    def plot_level_cdf(
        self,
        log_likelihood_values: np.ndarray,
        cdf: np.ndarray,
        threshold: float,
        q: float,
        filename: Optional[str] = None,
    ) -> Union[matplotlib.figure.Figure, None]:
        """Plot the CDF of the log-likelihood

        Parameters
        ----------
        log_likelihood_values : np.ndarray
            The log-likelihood values for the CDF
        cdf : np.ndarray
            The CDF to plot
        filename : Optional[str]
            Filename for saving the figure. If not specified the figure will
            be returned instead.

        Returns
        -------
        matplotlib.figure.Figure
            Level CDF figure. Only returned when the filename is not
            specified.
        """
        fig = plt.figure()
        plt.plot(log_likelihood_values, cdf)
        plt.xlabel("Log-likelihood")
        plt.title("CDF")
        plt.axhline(q, c="C1")
        plt.axvline(threshold, c="C1")

        if filename is not None:
            fig.savefig(filename)
            plt.close()
        else:
            return fig

    def determine_log_likelihood_threshold(
        self,
        samples: np.ndarray,
        method: Literal["entropy", "quantile"] = "entropy",
        **kwargs,
    ) -> int:
        """Determine the next likelihood threshold

        Parameters
        ----------
        samples : numpy.ndarray
            An array of samples
        method : Literal["entropy", "quantile"]
            The method to use
        kwargs :
            Keyword arguments passed to the function for the chosen method.


        Returns
        -------
        float
            The log-likelihood threshold
        """
        if method == "quantile":
            n = self.determine_threshold_quantile(samples, **kwargs)
        elif method == "entropy":
            n = self.determine_threshold_entropy(samples, **kwargs)
        else:
            raise ValueError(method)
        if getattr(self, "threshold_step_scale", 1.0) != 1.0:
            n = self._scale_threshold_step(samples, n)
        logger.debug(f"Next iteration should remove {n} points")
        if n == 0:
            if self.min_remove < 1:
                return 0
            else:
                n = 1
        if (samples.size - n) < self.min_samples:
            logger.warning(
                f"Cannot remove {n} from {samples.size}, "
                f"min_samples={self.min_samples}"
            )
            n = max(0, samples.size - self.min_samples)
        elif n < self.min_remove:
            logger.warning(
                f"Cannot remove less than {self.min_remove} samples"
            )
            n = self.min_remove

        if (
            self.draw_constant
            and self.max_samples
            and ((samples.size - n) + self.nlive) > self.max_samples
        ):
            n = samples.size - self.max_samples + self.nlive
            logger.warning(
                "Next level would have more than max samples, "
                f"removing {n} samples"
            )

        threshold = samples[n]["logL"].copy()
        return threshold

    def top_up_latest_level(self, n: int) -> None:
        """``n`` more draws from the latest level (see :meth:`top_up_level`)."""
        self.top_up_level(n)

    def top_up_level(self, n: int, level: Optional[int] = None) -> None:
        """``n`` more draws from ``level`` (default the latest): its count
        rises, so every sample's meta-proposal (and weight) is recomputed;
        no new level."""
        st = datetime.datetime.now()
        latest = max(self.sample_counts)
        it = latest if level is None else int(level)
        if it not in self.sample_counts or (it < 0 and it != latest):
            raise ValueError(f"No level {it} to top up")
        self.sample_counts[it] += n
        n_total = sum(self.sample_counts.values())
        self.proposal.update_proposal_weights(
            {k: v / n_total for k, v in self.sample_counts.items()}
        )
        sets = [self.training_samples]
        if self.draw_iid_live:
            sets.append(self.iid_samples)
        for ordered in sets:
            if getattr(ordered, "log_likelihood_threshold", None) is None:
                ordered.update_log_likelihood_threshold(
                    self.log_likelihood_threshold
                )
            if it < 0:  # before the first level: the initial prior draws
                new, log_q = self.proposal.draw_from_prior(n)
                new["logL"] = self.model.batch_evaluate_log_likelihood(
                    new, unit_hypercube=True
                )
            elif it == latest:
                new, log_q = self.draw_n_samples(n)
            else:
                new, log_q = self.draw_n_samples(n, flow_number=it)
            new["it"] = it
            ordered.samples["logQ"] = (
                self.proposal.compute_meta_proposal_from_log_q(ordered.log_q)
            )
            ordered.samples["logW"] = (
                ordered.samples["logU"] - ordered.samples["logQ"]
            )
            ordered.add_samples(new, log_q)
        self.history.setdefault("top_ups", []).append((self.iteration, n, it))
        self.add_and_update_samples_time += datetime.datetime.now() - st
        logger.debug(
            f"Topped up level {it} with {n} draws: "
            f"{self.live_points_unit.size} live points"
        )

    def _upgrade_top_up_history(self) -> None:
        """``top_ups`` entries of a checkpoint from before the level was
        recorded, ``(iteration, n)``, as ``(iteration, n, iteration - 1)``:
        those top-ups all drew from the latest level, the one before the
        iteration's (a mixed list does not save to HDF5)."""
        tops = self.history.get("top_ups") if self.history else None
        if tops and any(len(t) == 2 for t in tops):
            self.history["top_ups"] = [
                (t[0], t[1], t[0] - 1) if len(t) == 2 else tuple(t)
                for t in tops
            ]

    def top_up_level_scores(self, threshold: float) -> dict:
        """log of each level's ESS-gain score for a top-up draw (see
        ``min_training_ess_top_up``): log sum_i w_i^2 rho_ij (2 - 1/r_i)
        over the training samples at or above ``threshold``; the largest
        lowers sum w^2, and so raises the ESS, the most."""
        levels = sorted(k for k in self.sample_counts if k >= 0)
        fresh = getattr(self, "training_fresh_only", False)
        ts = self.iid_samples if self._decision_iid() else self.training_samples
        if not levels or ts.samples is None or ts.log_q is None:
            return {}
        if fresh and ts is self.training_samples:
            # the next level's training set and its round mixture
            rows, log_w, log_Q, _ = self._fresh_training(threshold)
            if not len(rows):
                return {}
            above = np.zeros(ts.samples.size, dtype=bool)
            above[rows] = True
            log_q = ts.log_q[rows]
        else:
            above = ts.samples["logL"] >= threshold
            if not above.any():
                return {}
            log_q = ts.log_q[above]
            log_Q = self.proposal.compute_meta_proposal_from_log_q(log_q)
            log_w = ts.samples["logW"][above]
        log_r = getattr(ts, "log_r", None)
        log_r = np.zeros(log_w.size) if log_r is None else log_r[above]
        base = 2 * log_w + np.log(2 - np.exp(-log_r))
        # column k + 1 holds level k (column 0 the prior)
        cols = log_q[:, [k + 1 for k in levels]]
        cols = np.where(np.isnan(cols), -np.inf, cols)
        scores = logsumexp(base[:, None] + cols - log_Q[:, None], axis=0)
        return dict(zip(levels, scores.tolist()))

    def _choose_top_up_level(self, threshold: float) -> int:
        """The level the next top-up batch draws from."""
        latest = max(self.sample_counts)
        if getattr(self, "min_training_ess_top_up", "latest") != "ess_gain":
            return latest
        scores = self.top_up_level_scores(threshold)
        if not scores:
            return latest
        best = max(scores, key=scores.get)
        # ties (and non-finite scores) go to the latest level
        if not np.isfinite(scores[best]) or scores.get(latest, -np.inf) >= (
            scores[best]
        ):
            return latest
        return best

    def _decision_iid(self) -> bool:
        """Whether the quality decisions use the i.i.d. samples."""
        return (
            getattr(self, "decision_samples", "training") == "iid"
            and self.draw_iid_live
            and self.iid_samples is not None
            and self.iid_samples.samples is not None
        )

    def _fresh_training(self, threshold: float):
        """The training samples drawn in the current training round (since
        the latest level was trained) at or above ``threshold``:
        ``(rows, log_w, log_Q, levels)``, ``log_w = logU - log_Q`` with
        ``log_Q`` the mixture of the levels drawn from in the round
        (weights their draw counts), ``levels`` those levels."""
        ts = self.training_samples
        rounds = getattr(ts, "rounds", None)
        if rounds is None:
            rounds = np.zeros(ts.samples.size, dtype=int)
        rnd = getattr(self, "training_round", 0)
        rows = np.flatnonzero(
            (rounds == rnd) & (ts.samples["logL"] >= threshold)
        )
        start = getattr(self, "_round_start_counts", None) or {}
        counts = {
            j: n - start.get(j, 0)
            for j, n in self.sample_counts.items()
            if n - start.get(j, 0) > 0
        }
        if not len(rows) or not counts:
            return rows, np.empty(0), np.empty(0), list(counts)
        levels = sorted(counts)
        n = np.array([counts[j] for j in levels], dtype=float)
        log_q = ts.log_q[rows][:, [j + 1 for j in levels]]
        if np.isnan(log_q).any():
            raise RuntimeError(
                "training_fresh_only needs the ln q of every level drawn "
                "from in the round at its samples (no partial mixture)"
            )
        log_Q = logsumexp(log_q, b=n / n.sum(), axis=1)
        log_w = ts.samples["logU"][rows] - log_Q
        return rows, log_w, log_Q, levels

    def _expected_training_ess(self, log_w: np.ndarray) -> float:
        """ESS of ``log_w``, the expected ESS once subsampled with
        ``training_max_samples``."""
        n_max = getattr(self, "training_max_samples", None)
        if n_max is not None and log_w.size > n_max:
            log_p = self._training_keep_log_prob(log_w, n_max)
            return float(
                np.exp(2 * logsumexp(log_w) - logsumexp(2 * log_w - log_p))
            )
        return effective_sample_size(log_w)

    def training_ess(self, threshold: float) -> float:
        """:meth:`_training_ess`, checked: a NaN would pass every
        ``ess < min_training_ess`` comparison, so it raises."""
        ess = self._training_ess(threshold)
        if not np.isfinite(ess):
            raise RuntimeError(
                f"Training ESS above logL {threshold} is {ess}: "
                "non-finite sample weights"
            )
        return ess

    def _training_ess(self, threshold: float) -> float:
        """ESS of the live points at or above ``threshold``, the expected ESS
        after subsampling with ``training_max_samples``; with
        ``decision_samples = "iid"`` the ESS of the i.i.d. samples at or
        above it, with ``training_fresh_only`` that of the next level's
        training set (the round's samples, their round weights)."""
        if self._decision_iid():
            s = self.iid_samples.samples
            log_w = s["logW"][s["logL"] >= threshold]
            return effective_sample_size(log_w) if log_w.size else 0.0
        if getattr(self, "training_fresh_only", False):
            rows, log_w, _, _ = self._fresh_training(threshold)
            return self._expected_training_ess(log_w) if len(rows) else 0.0
        samples = self.training_samples.samples
        if samples is None:
            return 0.0
        above = samples[samples["logL"] >= threshold]
        if not len(above):
            return 0.0
        log_w = above["logW"]
        n_max = getattr(self, "training_max_samples", None)
        if n_max is not None and log_w.size > n_max:
            # expected ESS once subsampled for training
            log_p = self._training_keep_log_prob(log_w, n_max)
            return float(
                np.exp(2 * logsumexp(log_w) - logsumexp(2 * log_w - log_p))
            )
        return effective_sample_size(log_w)

    def _choose_threshold(self) -> float:
        """The next threshold, and with ``min_training_ess`` the latest
        level topped up until the samples above it have that ESS."""
        threshold = self.determine_log_likelihood_threshold(
            self.live_points_unit,
            method=self.threshold_method,
            **self.threshold_kwargs,
        )
        target = getattr(self, "min_training_ess", None)
        if not target:
            return threshold
        ess = self.training_ess(threshold)
        k = 0
        level = max(self.sample_counts)
        st = datetime.datetime.now()
        retrain_after = getattr(self, "min_training_ess_retrain_after", None)
        current = self.log_likelihood_threshold
        if getattr(self, "_retrain_threshold", None) != current:
            self._retrain_threshold, self._retrain_count = current, 0
            self._retrain_pending = self._last_retrain = None
        self._measure_retrain(current)
        block_start = (ess, st)
        while ess < target and k < self.min_training_ess_max_batches:
            if (
                retrain_after is not None
                and k >= retrain_after
                and level >= 0
            ):
                retrain, cold, why = self._retrain_decision(
                    k, ess, block_start, retrain_after
                )
                if retrain:
                    self._retrain_count += 1
                    self.history.setdefault("retrains", []).append(
                        (self.iteration, level, float(current), float(ess), k)
                    )
                    self._retrain_pending = dict(
                        threshold=float(threshold),
                        ess=float(ess),
                        start=datetime.datetime.now(),
                        cold=bool(cold),
                    )
                    self._next_level_cold = bool(cold)
                    cap = getattr(self, "min_training_ess_max_retrains", 3)
                    logger.info(
                        f"Level {level} stalled (training ESS {ess:.0f} / "
                        f"{target:.0f} above logL {threshold:.3f} after {k} "
                        f"top-up(s)): a new {'cold ' if cold else ''}level at "
                        f"the same threshold logL {current:.3f} (retrain "
                        f"{self._retrain_count} / "
                        f"{'-' if cap is None else cap}{why})"
                    )
                    return current
                if why:
                    logger.info(f"Level {level}: no retrain{why}")
                if k % retrain_after == 0:
                    block_start = (ess, datetime.datetime.now())
            source = self._choose_top_up_level(threshold)
            self.top_up_level(self.nlive, source)
            self._thin_level(threshold, source)
            ess = self.training_ess(threshold)
            k += 1
            src = (
                ""
                if source == level
                else f" (drawn from level {source}, now "
                f"{self.sample_counts[source]} draws)"
            )
            logger.info(
                f"Level {level} top-up {k}: training ESS {ess:.0f} / "
                f"{target:.0f}, {self.sample_counts[level]} draws{src}, "
                f"{(datetime.datetime.now() - st).total_seconds():.0f} s"
            )
        if k:
            thinned = [
                h for h in self.history.get("thinned", [])
                if h[0] == self.iteration
            ]
            if thinned:
                level = thinned[-1][1]
                logger.info(
                    f"Level {level} keeps {thinned[-1][3]} samples of "
                    f"{self.sample_counts[level]} draws"
                )
            msg = (
                f"Training ESS {ess:.0f} above logL {threshold:.3f} after "
                f"{k} extra batch(es) of {self.nlive} (target {target:.0f})"
            )
            if ess < target:
                logger.warning(msg + ": batch limit reached")
            else:
                logger.info(msg)
        return threshold

    def _record_khat(self, k_above: float, k_set: float) -> None:
        """Pareto k-hat (:func:`nessai.utils.stats.pareto_khat`) at a new
        level, logged and kept in ``history["khat"]`` as (iteration,
        threshold, training samples above it, the training set before its
        subsample (with ``training_margin`` the samples below the threshold
        too), i.i.d. samples above it, i.i.d. posterior weights L w): the
        tail of the weights the level learns from, and that of the
        evidence and posterior estimates. Above 0.5 the weights' variance
        is infinite and the ESS and evidence error are unreliable; above
        0.7 the estimates themselves are."""
        k_iid = k_post = np.nan
        iid = getattr(self, "iid_samples", None)
        if iid is not None and iid.samples is not None and iid.samples.size:
            s = iid.samples
            k_iid = pareto_khat(
                s["logW"][s["logL"] >= self.log_likelihood_threshold]
            )
            k_post = pareto_khat(s["logL"] + s["logW"])
        self.history.setdefault("khat", []).append(
            (
                self.iteration,
                float(self.log_likelihood_threshold),
                float(k_above),
                float(k_set),
                float(k_iid),
                float(k_post),
            )
        )
        flag = " (unreliable)" if max(
            np.nan_to_num(k, nan=0.0) for k in (k_above, k_iid, k_post)
        ) > 0.7 else ""
        logger.info(
            f"Pareto k-hat: training above the threshold {k_above:.2f}, "
            f"training set {k_set:.2f}, i.i.d. above it {k_iid:.2f}, "
            f"posterior weights {k_post:.2f}{flag}"
        )

    def _measure_retrain(self, current: float) -> None:
        """The ESS gain of the retrain made at the last call (above the
        threshold it was meant to reach) and its rate per second, from the
        retrain's decision to now (training, the new level's draw)."""
        pending = getattr(self, "_retrain_pending", None)
        if pending is None:
            return
        self._retrain_pending = None
        if getattr(self, "_retrain_threshold", None) != current:
            return
        gain = self.training_ess(pending["threshold"]) - pending["ess"]
        dt = max(
            (datetime.datetime.now() - pending["start"]).total_seconds(), 1e-3
        )
        self._last_retrain = dict(gain=float(gain), rate=float(gain / dt))
        self.history.setdefault("retrain_gains", []).append(
            (self.iteration, float(gain), float(dt), int(pending["cold"]))
        )
        logger.info(
            f"Retrain {'(cold) ' if pending['cold'] else ''}gained "
            f"{gain:+.0f} training ESS above logL {pending['threshold']:.3f} "
            f"in {dt:.0f} s ({60 * gain / dt:+.1f} / min)"
        )

    def _retrain_decision(self, k, ess, block_start, retrain_after):
        """(retrain, cold, reason) after ``k`` top-ups at this threshold;
        see ``min_training_ess_retrain_rule``."""
        cap = getattr(self, "min_training_ess_max_retrains", 3)
        if cap is not None and self._retrain_count >= cap:
            return False, False, ""
        if getattr(self, "min_training_ess_retrain_rule", "fixed") == "fixed":
            return True, False, ""
        if k % retrain_after:
            return False, False, ""
        last = getattr(self, "_last_retrain", None)
        if self._retrain_count == 0 or last is None:
            return True, False, ""
        ess0, t0 = block_start
        dt = max((datetime.datetime.now() - t0).total_seconds(), 1e-3)
        top_rate = (ess - ess0) / dt
        why = (
            f"; last retrain {60 * last['rate']:+.1f} / min, top-ups "
            f"{60 * top_rate:+.1f} / min"
        )
        if last["rate"] <= top_rate:
            return False, False, why
        cold = last["gain"] < 0.02 * self.min_training_ess
        return True, cold, why

    def _scale_threshold_step(self, samples: np.ndarray, n: int) -> int:
        """``n`` (points below the next threshold, ``samples`` sorted by
        logL) moved so that the step in ln X is ``threshold_step_scale`` of
        the method's: the weighted fraction kept above the threshold becomes
        ``K**s`` instead of ``K``."""
        s = getattr(self, "threshold_step_scale", 1.0)
        if s == 1.0 or n <= 0:
            return n
        log_w = samples["logW"] - logsumexp(samples["logW"])
        # log of the weighted fraction at or above each index
        log_above = np.logaddexp.accumulate(log_w[::-1])[::-1]
        target = s * log_above[n]
        # the highest index still keeping at least the target fraction
        m = int(np.flatnonzero(log_above >= target)[-1])
        logger.debug(f"Threshold step x{s}: removing {m} instead of {n}")
        return min(m, n)

    def update_log_likelihood_threshold(self, threshold: float) -> None:
        self.log_likelihood_threshold = threshold
        self.training_samples.update_log_likelihood_threshold(
            self.log_likelihood_threshold
        )
        if self.iid_samples:
            self.iid_samples.update_log_likelihood_threshold(
                self.log_likelihood_threshold
            )

    def _training_keep_log_prob(
        self, log_w: np.ndarray, n: int
    ) -> np.ndarray:
        """log p_i = min(0, beta (log w_i - log c)), log c such that
        sum(p_i) = n (bisection: the sum falls as c grows)."""
        return _keep_log_prob(log_w, n, self.training_accept_power)

    def _thin_latest_level(self, threshold: float) -> None:
        """:meth:`_thin_level` on the latest level."""
        self._thin_level(threshold)

    def _thin_level(self, threshold: float, level: Optional[int] = None) -> None:
        """With ``level_max_samples``: thin ``level``'s samples (default the
        latest; in the training set, and the iid set with ``draw_iid_live``)
        back to that many in expectation."""
        m = getattr(self, "level_max_samples", None)
        if m is None:
            return
        if level is None:
            level = max(self.sample_counts)
        sets = [self.training_samples]
        if self.draw_iid_live and self.iid_samples is not None:
            sets.append(self.iid_samples)
        for ordered in sets:
            pool = ordered.samples["it"] == level
            n_pool = int(pool.sum())
            if n_pool <= m:
                continue
            s = ordered.samples["logW"][pool].copy()
            if self.level_thin_score == "capped" and np.isfinite(threshold):
                s += np.minimum(ordered.samples["logL"][pool], threshold)
            log_p = np.zeros(ordered.samples.size)
            log_p[pool] = _keep_log_prob(s, m, 1.0)
            keep = np.log(np.random.rand(log_p.size)) < log_p
            ordered.thin(log_p, keep)
            logger.debug(
                f"Thinned level {level} from {n_pool} to "
                f"{int(keep[pool].sum())} samples"
            )
            if ordered is self.training_samples:
                self.history.setdefault("thinned", []).append(
                    (self.iteration, level, n_pool, int(keep[pool].sum()))
                )

    def add_new_proposal(self):
        """Add a new proposal to the meta proposal"""
        st = datetime.datetime.now()

        # Implicitly includes all samples
        # Ensure at least min_samples are used for training
        # This reduces the likelihood threshold but avoids issues with training
        # with e.g. 1 point.
        n_train = min(
            np.argmax(
                self.training_samples.samples["logL"]
                >= self.log_likelihood_threshold
            ),
            self.training_samples.samples.size - self.min_samples,
        )
        self.current_training_samples = self.training_samples.samples[
            n_train:
        ].copy()
        self.current_training_log_q = self.training_samples.log_q[
            n_train:, :
        ].copy()

        if getattr(self, "training_fresh_only", False):
            rows, log_w, _, levels = self._fresh_training(
                self.log_likelihood_threshold
            )
            if len(rows) >= self.min_samples:
                self.current_training_samples = (
                    self.training_samples.samples[rows].copy()
                )
                self.current_training_samples["logW"] = log_w
                self.current_training_log_q = (
                    self.training_samples.log_q[rows].copy()
                )
                logger.info(
                    f"Training on the {len(rows)} samples of round "
                    f"{self.training_round} (drawn from levels {levels}), "
                    f"ESS {effective_sample_size(log_w):.0f}"
                )
            else:
                logger.warning(
                    f"Only {len(rows)} samples of round {self.training_round} "
                    f"above the threshold (minimum {self.min_samples}): "
                    "training on every sample above it"
                )

        k_above = pareto_khat(self.current_training_samples["logW"])
        k_set = k_above
        beta = getattr(self, "training_margin", None)
        if beta is not None:
            s = self.training_samples.samples
            log_f = beta * np.minimum(
                0.0, s["logL"] - self.log_likelihood_threshold
            )
            keep = log_f > -30.0
            log_w = s["logW"][keep] + log_f[keep]
            below = s["logL"][keep] < self.log_likelihood_threshold
            frac = np.exp(logsumexp(log_w[below]) - logsumexp(log_w))
            self.current_training_samples = s[keep].copy()
            self.current_training_samples["logW"] = log_w
            self.current_training_log_q = self.training_samples.log_q[
                keep
            ].copy()
            k_set = pareto_khat(log_w)
            logger.info(
                f"Training margin beta {beta:g}: {keep.sum()} samples "
                f"({below.sum()} below the threshold, {frac:.1%} of the "
                f"weight), ESS {effective_sample_size(log_w):.0f}"
            )

        n_max = getattr(self, "training_max_samples", None)
        if n_max is not None and len(self.current_training_samples) > n_max:
            log_w = self.current_training_samples["logW"]
            log_p = self._training_keep_log_prob(log_w, n_max)
            keep = np.log(np.random.rand(log_w.size)) < log_p
            ess_full = effective_sample_size(log_w)
            # expected ESS of the w / p subsample: (sum w)^2 / sum(w^2 / p)
            ess_exp = np.exp(
                2 * logsumexp(log_w) - logsumexp(2 * log_w - log_p)
            )
            self.current_training_samples = self.current_training_samples[
                keep
            ].copy()
            self.current_training_samples["logW"] -= log_p[keep]
            self.current_training_log_q = self.current_training_log_q[keep]
            logger.info(
                f"Training set subsampled to {keep.sum()} of {keep.size} "
                f"(power {self.training_accept_power}): ESS {ess_full:.0f} "
                f"-> expected {ess_exp:.0f}, drawn "
                f"{effective_sample_size(self.current_training_samples['logW']):.0f}"
            )

        logger.info(
            "Training next proposal with "
            f"{len(self.current_training_samples)} samples"
        )
        self._record_khat(k_above, k_set)

        logger.debug("Updating the contour")
        logger.debug(
            "Training data ESS: "
            f"{effective_sample_size(self.current_training_samples['logW'])}"
        )

        if self.replace_all:
            if getattr(self.proposal, "mixture_block", None) is not None:
                raise ValueError("replace_all needs the full mixture")
            weights = -np.exp(self.current_training_log_q[:, -1])
        elif self.weighted_kl:
            log_w = self.current_training_samples["logW"].copy()
            log_w -= logsumexp(log_w)
            weights = np.exp(log_w)
        else:
            weights = None

        extra = {}
        if getattr(self.proposal, "kernel_threshold", None) is not None:
            # every sample and the threshold, for LevelFlowProposal's
            # heavy-sample kernels (which look past the training set)
            extra = dict(
                all_samples=self.training_samples.samples,
                log_likelihood_threshold=self.log_likelihood_threshold,
            )
        if getattr(self, "_next_level_cold", False):
            extra["cold"] = True
            self._next_level_cold = False
        self.proposal.train(
            self.current_training_samples,
            plot=self.plot_training_data,
            weights=weights,
            **extra,
        )
        # a new training round: the samples drawn from now on are fresh
        self.training_round = getattr(self, "training_round", 0) + 1
        self._round_start_counts = dict(getattr(self, "sample_counts", {}))
        for ordered in (self.training_samples, getattr(self, "iid_samples", None)):
            if ordered is not None:
                ordered.current_round = self.training_round
        self.training_time += datetime.datetime.now() - st

    def draw_n_samples(self, n: int, **kwargs):
        """Draw n samples from the current proposal

        Includes computing the log-likelihood of the samples

        Parameters
        ----------
        n : int
            Number of samples to draw
        kwargs :
            Keyword arguments passed to the :code:`draw` method of the proposal
            class.

        """
        st = datetime.datetime.now()
        logger.debug(f"Drawing {n} samples from the proposal")
        new_points, log_q = self.proposal.draw(n, **kwargs)
        logger.debug("Evaluating likelihood for new points")
        new_points["logL"] = self.model.batch_evaluate_log_likelihood(
            new_points,
            unit_hypercube=True,
        )
        logger.debug(
            f"Min. log-likelihood of new samples: {np.min(new_points['logL'])}"
        )
        if not np.isfinite(new_points["logL"]).all():
            logger.warning("Log-likelihood contains infs")

        if np.any(new_points["logL"] == -np.inf):
            logger.warning("New points contain points with zero likelihood")

        self.draw_samples_time += datetime.datetime.now() - st
        return new_points, log_q

    def compute_leakage(
        self, samples: np.ndarray, weights: bool = True
    ) -> float:
        """Compute the leakage for a number of samples.

        Parameters
        ----------
        samples : numpy.ndarray
            Array of samples.
        weights : bool
            If True, the weight of each sample is accounted for in the
            calculation.

        Returns
        -------
        float
            The leakage as a fraction of the total number of samples
            (or effective sample size if weights is True).
        """
        if weights:
            return (
                np.sum(
                    samples["logW"][
                        samples["logL"] < self.log_likelihood_threshold
                    ]
                )
                / samples["logW"].sum()
            )
        else:
            return (
                samples["logL"] < self.log_likelihood_threshold
            ).sum() / samples.size

    def _log_meta(self, log_q, weights):
        """ln Q from the components' ln q and the mixture weights (the
        proposal's partial mixture, when it has one)."""
        if getattr(self.proposal, "mixture_block", None) is not None:
            return self.proposal.compute_meta_proposal_from_log_q(
                log_q, weights=weights
            )
        return logsumexp(log_q, b=weights, axis=1)

    def add_and_update_points(self, n: int):
        """Add new points to the current set of live points.

        Parameters
        ----------
        n : int
            The number of points to add.
        """
        st = datetime.datetime.now()
        logger.info(f"Drawing {n} new samples from the new proposal")
        new_samples, log_q = self.draw_n_samples(n)
        new_samples["it"] = self.iteration

        self.history["leakage_new_points"].append(
            self.compute_leakage(new_samples)
        )

        self._current_proposal_entropy = differential_entropy(-log_q[:, -1])

        logger.debug(
            f"New samples ESS: {effective_sample_size(new_samples['logW'])}"
        )

        if self.plot and self.plot_pool:
            plot_1d_comparison(
                self.current_training_samples,
                new_samples,
                filename=os.path.join(
                    self.output, "levels", f"pool_{self.iteration}.png"
                ),
            )

        self.training_samples.log_q = self.proposal.update_log_q(
            self.training_samples.samples, self.training_samples.log_q
        )

        self.training_samples.samples["logQ"] = (
            self.proposal.compute_meta_proposal_from_log_q(
                self.training_samples.log_q
            )
        )
        self.training_samples.samples["logW"] = (
            self.training_samples.samples["logU"]
            - self.training_samples.samples["logQ"]
        )

        self.training_samples.add_samples(new_samples, log_q)

        if self.draw_iid_live:
            iid_samples, iid_log_q = self.draw_n_samples(n)
            iid_samples["it"] = self.iteration

            self.iid_samples.log_q = self.proposal.update_log_q(
                self.iid_samples.samples, self.iid_samples.log_q
            )
            self.iid_samples.samples["logQ"] = (
                self.proposal.compute_meta_proposal_from_log_q(
                    self.iid_samples.log_q
                )
            )
            self.iid_samples.samples["logW"] = (
                self.iid_samples.samples["logU"]
                - self.iid_samples.samples["logQ"]
            )
            self.iid_samples.add_samples(iid_samples, iid_log_q)

        self.history["n_added"].append(new_samples.size)

        self.history["n_live"].append(self.live_points_unit.size)
        self.live_points_ess = effective_sample_size(
            self.live_points_unit["logW"]
        )
        self.history["leakage_live_points"].append(
            self.compute_leakage(self.live_points_unit)
        )
        logger.info(f"Current n samples: {self.live_points_unit.size}")
        logger.debug(f"Current live points ESS: {self.live_points_ess:.2f}")

        self.add_and_update_samples_time += datetime.datetime.now() - st

    def remove_samples(self) -> int:
        """Remove samples from the current set of live points."""
        n_removed = self.training_samples.remove_samples()
        if self.draw_iid_live:
            n_removed = self.iid_samples.remove_samples()
        self.history["n_removed"].append(n_removed)
        return n_removed

    def adjust_final_samples(self, n_batches=5):
        """Adjust the final samples"""
        if getattr(self.training_samples, "thinned", False) is True:
            raise RuntimeError("adjust_final_samples needs an unthinned store")
        orig_n_total = len(self.samples_unit)
        its, counts = np.unique(self.samples_unit["it"], return_counts=True)
        assert counts.sum() == orig_n_total
        weights = counts / orig_n_total
        original_unnorm_weight = counts.copy()
        norm_weight = original_unnorm_weight / original_unnorm_weight.sum()

        logger.debug(f"Final counts: {counts}")
        logger.debug(f"Final weights: {weights}")
        logger.debug(f"Final its: {list(self.proposal.n_requested.keys())}")

        sort_idx = np.argsort(self.samples_unit, order="it")
        samples = self.samples_unit.copy()[sort_idx]
        log_q = self.log_q[sort_idx]
        n_total = len(samples)

        # This changes the proposal because the number of samples changes
        log_evidences = np.empty(n_batches)
        log_evidence_errors = np.empty(n_batches)
        proposal = self.proposal
        for i in range(n_batches):
            new_counts = self.rng.multinomial(
                orig_n_total,
                weights,
            )
            logger.debug(f"New counts: {new_counts}")
            logger.debug(new_counts.sum())

            # Draw missing samples
            for it, c, nc in zip(its, counts, new_counts):
                if nc > c:
                    logger.debug(f"Drawing {nc - c} samples from {it}")
                    if it == -1:
                        new_samples, new_log_q = proposal.draw_from_prior(
                            nc - c
                        )
                    else:
                        new_samples, new_log_q = proposal.draw(
                            n=(nc - c),
                            flow_number=it,
                            update_counts=False,
                        )
                    new_samples["it"] = it
                    new_samples["logL"] = (
                        self.model.batch_evaluate_log_likelihood(
                            new_samples, unit_hypercube=True
                        )
                    )
                    new_loc = np.searchsorted(samples["it"], new_samples["it"])
                    samples = np.insert(samples, new_loc, new_samples)
                    log_q = np.insert(log_q, new_loc, new_log_q, axis=0)
                    n_total = samples.size
                    counts = np.unique(samples["it"], return_counts=True)[1]
                    logger.debug(f"Updated counts: {counts}")

            idx_keep = np.zeros(n_total, dtype=bool)
            cc = 0
            for it, c, nc in zip(its, counts, new_counts):
                assert c >= nc
                idx = self.rng.choice(
                    np.arange(cc, cc + c), size=nc, replace=False
                )
                idx_keep[idx] = True
                assert np.all(samples[idx]["it"] == it)
                cc += c

            batch_samples = samples[idx_keep]
            batch_log_q = log_q[idx_keep]
            assert batch_samples.size == orig_n_total

            log_Q = self._log_meta(batch_log_q, norm_weight)
            # Weights are normalised because the total number of samples is the
            # same.
            batch_samples["logQ"] = log_Q
            batch_samples["logW"] = batch_samples["logU"] - log_Q
            state = _INSIntegralState()
            state.log_meta_constant = 0.0
            state.update_evidence(batch_samples)
            log_evidences[i] = state.log_evidence
            log_evidence_errors[i] = state.log_evidence_error
            logger.debug(f"Log-evidence batch {i} = {log_evidences[i]:.3f}")

        mean_log_evidence = np.mean(log_evidences)
        standard_error = np.std(log_evidences, ddof=1)

        logger.info(f"Mean log evidence: {mean_log_evidence:.3f}")
        logger.info(f"SE log evidence: {standard_error:.3f}")
        self.bootstrap_log_evidence = mean_log_evidence
        self.bootstrap_log_evidence_error = standard_error

    def finalise(self) -> None:
        """Finalise the sampling process."""
        if self.finalised:
            logger.warning("Sampler already finalised")
            return
        logger.info("Finalising")

        if self._train_final_flow:
            self.train_final_flow()

        self.training_samples.finalise()
        if self.draw_iid_live:
            self.iid_samples.finalise()

        if self.bootstrap:
            self.adjust_final_samples()

        final_kl = self.kl_divergence(self.samples_unit)

        logger.info(
            f"Final log Z: {self.state.logZ:.3f} "
            f"+/- {self.state.compute_uncertainty():.3f}"
        )
        logger.info(f"Final KL divergence: {final_kl:.3f}")
        logger.info(
            f"Final ESS: {self.state.effective_n_posterior_samples:.3f}"
        )
        self.finalised = True
        self.checkpoint(periodic=True, force=True)
        self.produce_plots()

    def add_level_post_sampling(self, samples: np.ndarray, n: int) -> None:
        """Add a level to the nested sampler after initial sampling has \
            completed.
        """
        self.proposal.train(samples)
        new_samples, log_q = self.draw_n_samples(n)
        log_q = self.update_live_points(new_samples, log_q)
        self.update_nested_samples()
        self.add_to_nested_samples(new_samples)
        self.state.update_evidence(self.nested_samples_unit)

    def compute_stopping_criterion(self) -> List[float]:
        """Compute the stopping criterion.

        The method used will depend on how the sampler was configured.
        """
        values = {
            name: getattr(self.state, name)
            for name in self.combined_criterion.names
        }

        logger.info(
            f"Stopping criteria: {values} "
            f"- Tolerances: {self.combined_criterion.tolerances}"
        )
        return values

    def checkpoint(self, periodic: bool = False, force: bool = False):
        """Checkpoint the sampler."""
        if periodic is False:
            logger.warning(
                "Importance Sampler cannot checkpoint mid iteration"
            )
            return
        super().checkpoint(
            periodic=periodic,
            force=force,
            save_existing=self.save_existing_checkpoint,
        )

    def _compute_gradient(self) -> None:
        self.logX_pre = self.logX
        self.logX = logsumexp(self.live_points_unit["logW"])
        self.logL_pre = self.logL
        self.logL = logsumexp(
            self.live_points_unit["logL"] - self.live_points_unit["logQ"]
        )
        self.dlogX = self.logX - self.logX_pre
        self.dlogL = self.logL - self.logL_pre
        self.gradient = self.dlogL / self.dlogX

    def log_prior_volume(self) -> float:
        """ln X above the current likelihood threshold: the importance
        weights of all the samples above it over the number of samples."""
        samples = self.training_samples.samples
        if samples is None or not len(samples):
            return 0.0
        above = samples["logL"] >= self.log_likelihood_threshold
        if not above.any():
            return -np.inf
        return float(logsumexp(samples["logW"][above]) - np.log(samples.size))

    def log_progress(self):
        """Log the -logX at which the run is expected to stop and the time
        to get there (:func:`~nessai.samplers.progress.estimate_importance_progress`)."""
        try:
            logger.info(
                format_importance_progress(estimate_importance_progress(self))
            )
        except Exception:
            logger.debug("Progress estimate failed", exc_info=True)

    def log_state(self):
        """Log the state of the sampler"""
        logger.info(
            f"Update {self.iteration} - "
            f"log Z: {self.log_evidence:.3f} +/- "
            f"{self.log_evidence_error:.3f} "
            f"log X: {self.log_prior_volume():.2f} "
            f"ESS: {self.state.ess:.1f} "
            f"logL min: {self.live_points_unit['logL'].min():.3f} "
            f"logL median: {np.nanmedian(self.live_points_unit['logL']):.3f} "
            f"logL max: {self.live_points_unit['logL'].max():.3f}"
        )

    def update_evidence(self):
        self.training_samples.update_evidence()
        if self.draw_iid_live:
            self.iid_samples.update_evidence()

    def compute_importance(self, **kwargs):
        if self.draw_iid_live:
            importance = self.iid_samples.compute_importance(**kwargs)
        else:
            importance = self.training_samples.compute_importance(**kwargs)
        return importance

    def update_proposal_weights(self):
        """Update the proposal weights based on the current sample counts.

        Uses the values from :code:`sample_counts`.

        See also: code:`update_sample_counts`.
        """
        n_total = sum(self.sample_counts.values())
        new_weights = {k: v / n_total for k, v in self.sample_counts.items()}
        self.proposal.update_proposal_weights(new_weights)

    def update_sample_counts(self) -> None:
        """Update the sample counts for each proposal based on the current
        samples.

        Uses the samples from :code:`samples_unit`

        See also: :code:`update_proposal_weights`.
        """
        counts = np.bincount(
            self.samples_unit["it"] + 1,
            minlength=(self.proposal.n_proposals),
        )
        self.sample_counts = {it - 1: c for it, c in enumerate(counts)}

    def add_new_proposal_weight(self, iteration: int, n_new: int) -> None:
        """Set the weights for a new proposal.

        Samples cannot have been drawn from the proposal already.
        """
        if (
            iteration in self.sample_counts
            and self.sample_counts[iteration] != 0
        ):
            raise RuntimeError(
                f"Samples already drawn from proposal {iteration}"
            )
        n_total = sum(self.sample_counts.values()) + n_new
        self.sample_counts[iteration] = n_new
        new_weights = {k: v / n_total for k, v in self.sample_counts.items()}
        self.proposal.update_proposal_weights(new_weights)

    def nested_sampling_loop(self):
        """Main nested sampling loop."""
        if self.finalised:
            logger.warning("Sampler has already finished sampling! Aborting")
            return self.log_evidence, self.nested_samples_unit
        self.initialise()
        logger.info("Starting the nested sampling loop")

        while True:
            if self.reached_tolerance and self.iteration >= self.min_iteration:
                break

            self._compute_gradient()

            if self.n_update is None:
                threshold = self._choose_threshold()
            else:
                threshold = self.live_points_unit[self.n_update]["logL"].copy()

            logger.info(f"Log-likelihood threshold: {threshold}")
            self.update_log_likelihood_threshold(threshold)

            n_removed = self.remove_samples()

            self.add_new_proposal()

            if self.draw_constant or self.replace_all:
                n_add = self.nlive
            else:
                n_add = n_removed

            self.add_new_proposal_weight(self.iteration, n_add)

            self.add_and_update_points(n_add)

            self._thin_latest_level(self.log_likelihood_threshold)

            self.update_evidence()

            self.importance = self.compute_importance(importance_ratio=0.5)

            self.criterion = self.compute_stopping_criterion()

            self.log_state()

            self.update_history()
            self.log_progress()
            self.iteration += 1
            if not self.iteration % self.plotting_frequency:
                self.produce_plots()
            if self.checkpointing:
                self.checkpoint(periodic=True)
            if self.iteration >= self.max_iteration:
                break

        logger.info(
            f"Finished nested sampling loop after {self.iteration} iterations "
            f"with {self.criterion}"
        )
        self.finalise()
        logger.info(f"Training time: {self.training_time}")
        logger.info(f"Draw samples time: {self.draw_samples_time}")
        logger.info(
            f"Add and update samples time: {self.add_and_update_samples_time}"
        )
        logger.info(f"Log-likelihood time: {self.likelihood_evaluation_time}")
        return self.log_evidence, self.samples

    def draw_posterior_samples(
        self,
        sampling_method: str = "rejection_sampling",
        n: Optional[int] = None,
        use_final_samples: bool = True,
    ) -> np.ndarray:
        """Draw posterior samples from the current nested samples."""

        if use_final_samples and self.final_samples_unit is not None:
            samples = self.final_samples
            log_w = self.final_state.log_posterior_weights
        else:
            samples = self.samples
            log_w = self.state.log_posterior_weights

        posterior_samples, indices = draw_posterior_samples(
            samples,
            log_w=log_w,
            method=sampling_method,
            n=n,
            return_indices=True,
        )

        # TODO: check this is correct
        log_p = log_w[indices] - log_w[indices].max()
        h = differential_entropy(log_p)
        logger.debug(f"Information in the posterior: {h:.3f} nats")

        logger.info(f"Produced {posterior_samples.size} posterior samples.")
        return posterior_samples

    @staticmethod
    def kl_divergence(samples: np.ndarray) -> float:
        """Compute the KL divergence between the meta-proposal and posterior.

        Uses all samples drawn from the meta-proposal
        """
        if not len(samples):
            return np.inf
        # logQ is computed on the unit hyper-cube where the prior is 1/1^n
        # so logP = 0
        return np.mean(
            2 * samples["logQ"]
            + samples["logP"]
            + np.log(samples.size)
            - samples["logL"]
        )

    def draw_more_nested_samples(self, n: int) -> np.ndarray:
        """Draw more nested samples from g"""
        samples = self.proposal.draw_from_flows(n)
        samples["logL"] = self.model.batch_evaluate_log_likelihood(
            samples, unit_hypercube=True
        )
        state = _INSIntegralState()
        state.update_evidence(samples)
        logger.info(
            "Evidence in new nested samples: "
            f"{state.logZ:3f} +/- {state.compute_uncertainty():.3f}"
        )
        logger.info(
            "Effective number of posterior samples: "
            f"{state.effective_n_posterior_samples:3f}"
        )
        return samples

    def draw_final_samples(
        self,
        n_post: Optional[int] = None,
        n_draw: Optional[int] = None,
        max_its: int = 1000,
        max_batch_size: int = 20_000,
        max_samples_ratio: Optional[float] = 1.0,
        use_counts: bool = False,
        optimise_weights: bool = False,
        optimise_kwargs: Optional[dict] = None,
        optimisation_method: Literal["evidence", "kl"] = "kl",
    ):
        """Draw final unbiased samples until a desired ESS is reached.

        The number of samples drawn is based on the efficiency of the existing
        nested samples up to a maximum size determined by
        :code:`max_batch_size` or on the value of :code:`n_draw. The number
        is increased by 1% to account for samples being rejected.

        Returns nested samples, NOT posterior samples.

        Restarts the multiprocessing pool for evaluations the likelihood.

        Parameters
        ----------
        n_post
            Target effective sample size for the posterior distribution. May
            not be reached if max_its is reached first. If not specified then
            the number of samples drawn will match the nested samples.
        n_draw
            Number of samples to draw from the meta proposal. Should only be
            specified if not specifying :code:`n_post`.
        max_its
            Maximum number of iterations before stopping.
        max_batch_size
            Maximum number of samples to draw in a single batch.
        max_samples_ratio
            Maximum number of samples in terms of the number of samples drawn
            during sampling. For example if :code:`max_samples=1`, up to half
            the initial number of samples will be drawn. If None, no limit is
            set.
        optimise_weights
            If True, the weights for each proposal are optimised before
            redrawing the samples.
        optimise_kwargs
            Keyword arguments passed to the optimiser function.
        use_counts
            Use the exact counts for each proposal rather than the weights.
            Not recommended. Ignored if :code:`optimise_weights` is True.

        Returns
        -------
        log_evidence
            The log evidence for the new samples
        samples
            Structured array with the new nested samples.
        """
        logger.info("Drawing final samples")
        if n_post and n_draw:
            raise RuntimeError("Specify either `n_post` or `n_draw`")
        start_time = datetime.datetime.now()

        if self._final_samples:
            logger.warning("Existing final samples will be overridden")
        elif self.iid_samples:
            logger.warning("Already have i.i.d samples")

        final_samples = OrderedSamples()

        eff = (
            self.state.effective_n_posterior_samples
            / self.nested_samples_unit.size
        )
        max_samples = int(max_samples_ratio * self.nested_samples_unit.size)

        max_log_likelihood = np.max(self.samples_unit["logL"])

        logger.debug(f"Expected efficiency: {eff:.3f}")
        if not any([n_post, n_draw]):
            n_draw = self.samples_unit.size

        if n_post:
            n_draw = int(n_post / eff)
            logger.info(f"Redrawing samples with target ESS: {n_post:.1f}")
            logger.info(f"Expect to draw approximately {n_draw:.0f} samples")
            if n_draw > max_samples:
                logger.warning(
                    f"Expected number of samples ({n_draw}) is greater than "
                    f"the maximum number of samples ({max_samples}). Final "
                    "ESS will most likely be less than the specified value."
                )
        else:
            logger.info(f"Drawing at least {n_draw} final samples")

        batch_size = int(1.05 * n_draw)
        while batch_size > max_batch_size:
            if batch_size <= 1:
                raise RuntimeError(
                    "Could not determine a valid batch size. "
                    "Consider changing the maximum batch size."
                )
            batch_size //= 2

        logger.debug(f"Batch size: {batch_size}")

        if optimise_weights:
            weights = self.imp_post
            if optimisation_method == "evidence":
                pass
            elif optimisation_method == "kl":
                if optimise_kwargs is None:
                    optimise_kwargs = {}
                weights = optimise_meta_proposal_weights(
                    self.nested_samples_unit,
                    self._log_q_ns,
                    initial_weights=weights,
                    **optimise_kwargs,
                )
            else:
                raise ValueError(optimisation_method)
            target_counts = None
        elif use_counts:
            logger.warning("Using counts is not recommended!")
            target_counts = np.array(
                np.fromiter(self.proposal.unnormalised_weights.values(), int)
                * (batch_size / self.proposal.normalisation_constant),
                dtype=int,
            )
            batch_size = target_counts.sum()
            weights = target_counts / target_counts.sum()
        else:
            weights = np.fromiter(
                self.proposal.unnormalised_weights.values(), float
            )
            weights /= weights.sum()
            target_counts = None

        n_models = self.proposal.n_proposals
        samples = np.empty([0], dtype=self.proposal.dtype)
        log_q = np.empty([0, n_models])
        counts = np.zeros(n_models)

        it = 0
        ess = 0

        while True:
            if n_post and (ess > n_post):
                break
            if it >= max_its:
                logger.warning("Reached maximum number of iterations.")
                logger.warning("Stopping drawing final samples.")
                break
            if n_post is None and (samples.size > n_draw):
                break
            if max_samples_ratio and (len(samples) > max_samples):
                logger.warning(
                    f"Reached maximum number of samples: {max_samples}"
                )
                logger.warning("Stopping")
                break

            it_samples = np.empty([0], dtype=self.proposal.dtype)
            # Target counts will be None if use_counts is False
            it_samples, new_log_q, new_counts = self.proposal.draw_from_flows(
                batch_size,
                counts=target_counts,
                weights=weights,
            )
            log_q = np.concatenate([log_q, new_log_q], axis=0)
            counts += new_counts

            it_samples["logL"] = self.model.batch_evaluate_log_likelihood(
                it_samples,
                unit_hypercube=True,
            )

            if np.any(it_samples["logL"] > max_log_likelihood):
                logger.warning(
                    f"Max logL increased from {max_log_likelihood:.3f} to "
                    f"{it_samples['logL'].max():.3f}"
                )

            samples = np.concatenate([samples, it_samples])

            log_Q = self._log_meta(log_q, weights)

            if np.isposinf(log_Q).any():
                logger.warning("Log meta proposal contains +inf")

            samples["logQ"] = log_Q
            samples["logW"] = samples["logU"] - log_Q

            final_samples.state.update_evidence(samples)
            ess = final_samples.state.effective_n_posterior_samples
            logger.debug(f"Sample count: {samples.size}")
            logger.debug(f"Current ESS: {ess}")
            it += 1
            logger.info(f"Drawn {samples.size} - ESS: {ess:2f}")

        logger.debug(f"Original weights: {self.proposal.unnormalised_weights}")
        logger.debug(f"New weights: {counts}")

        logger.info(f"Drew {samples.size} final samples")
        logger.info(
            f"Final log-evidence: {final_samples.state.log_evidence:.3f} "
            f"+/- {final_samples.state.log_evidence_error:.3f}"
        )
        logger.info(f"Final ESS: {ess:.1f}")
        final_samples.samples = samples
        final_samples.log_q = log_q
        self._final_samples = final_samples
        self.draw_final_samples_time += datetime.datetime.now() - start_time
        return self.final_state.logZ, samples

    def train_final_flow(self):
        """Train a final flow using all of the nested samples"""
        logger.warning("Training final flow")
        from ..flowmodel import FlowModel

        weights = np.exp(self.state.log_posterior_weights)
        weights /= weights.sum()
        samples, log_j = self.proposal.rescale(self.nested_samples_unit)
        flow = FlowModel(
            output=os.path.join(self.output, "levels", "final_level", ""),
            config=self.proposal.flow_config,
        )
        flow.initialise()
        flow.train(samples, weights=weights)

        x_p_out, log_prob = flow.sample_and_log_prob(
            self.nested_samples_unit.size
        )
        x_out, log_j_out = self.proposal.inverse_rescale(x_p_out)
        x_out["logQ"] = log_prob - log_j_out
        x_out["logW"] = x_out["logU"] - x_out["logQ"]
        x_out["logL"] = self.model.batch_evaluate_log_likelihood(
            x_out, unit_hypercube=True
        )

        state = _INSIntegralState(normalised=False)
        state.log_meta_constant = 0.0
        state.update_evidence(x_out)

    @nessai_style()
    def plot_state(
        self, filename: Optional[str] = None
    ) -> Optional[matplotlib.figure.Figure]:
        """
        Produce plots with the current state of the nested sampling run.
        Plots are saved to the output directory specified at initialisation.

        Parameters
        ----------
        filename
            If specified the figure will be saved, otherwise the figure is
            returned.
        """
        n_subplots = 8

        fig, ax = plt.subplots(n_subplots, 1, sharex=True, figsize=(15, 15))
        ax = ax.ravel()
        its = np.arange(self.iteration)

        for a in ax:
            a.vlines(self.history["checkpoint_iterations"], 0, 1, color="C2")

        # Counter for each plot
        m = 0

        ax[m].plot(
            its,
            self.history["min_log_likelihood"],
            label="Min. Log L",
        )
        ax[m].plot(
            its,
            self.history["max_log_likelihood"],
            label="Max. Log L",
        )
        ax[m].plot(
            its,
            self.history["median_logL"],
            label="Median Log L",
        )
        ax[m].set_ylabel("Log-likelihood")
        ax[m].legend()

        m += 1

        ax[m].plot(
            its,
            self.history["logL_threshold"],
        )
        ax[m].set_ylabel(r"$\log L_t$")
        m += 1

        ax[m].plot(
            its,
            self.history["logZ"],
            label="Log Z",
        )
        ax[m].set_ylabel("Log-evidence")
        ax[m].legend()

        ax_dz = plt.twinx(ax[m])
        ax_dz.plot(
            its,
            self.history["logdZ"],
            label="log dZ",
            c="C1",
            ls=config.plotting.line_styles[1],
        )
        ax_dz.set_ylabel("log dZ")
        ax_dz.set_yscale("log")
        handles, labels = ax[m].get_legend_handles_labels()
        handles_dz, labels_dz = ax_dz.get_legend_handles_labels()
        ax[m].legend(handles + handles_dz, labels + labels_dz)

        m += 1

        ax[m].plot(its, self.history["likelihood_evaluations"])
        ax[m].set_ylabel("# likelihood \n evaluations")

        m += 1

        ax[m].plot(
            its,
            self.history["n_post"],
            label="Posterior",
        )
        ax[m].plot(
            its,
            self.history["live_points_ess"],
            label="Live points",
        )
        ax[m].set_ylabel("ESS")
        ax[m].legend()

        m += 1

        ax[m].plot(its, self.importance["total"][1:], label="Total")
        ax[m].plot(its, self.importance["posterior"][1:], label="Posterior")
        ax[m].plot(its, self.importance["evidence"][1:], label="Evidence")
        ax[m].legend()
        ax[m].set_ylabel("Level importance")

        m += 1

        ax[m].plot(
            its,
            self.history["n_removed"],
            label="Removed",
        )
        ax[m].plot(its, self.history["n_added"], label="Added")
        ax[m].plot(its, self.history["n_live"], label="Total")
        ax[m].set_ylabel("# samples")
        ax[m].legend()

        ax[m].legend()
        m += 1

        for i, crit in enumerate(self.combined_criterion.criteria):
            ax[m].plot(
                its,
                self.history["stopping_criteria"][crit.name],
                label=crit.name,
                c=f"C{i}",
                ls=config.plotting.line_styles[i],
            )
            ax[m].axhline(crit.tolerance, ls=":", c=f"C{i}")
        ax[m].legend()
        ax[m].set_ylabel("Stopping criterion")

        ax[-1].set_xlabel("Iteration")

        fig.suptitle(
            f"Sampling time: {self.current_sampling_time}", fontsize=16
        )

        fig.tight_layout()
        fig.subplots_adjust(top=0.95)
        if filename is not None:
            fig.savefig(filename)
            plt.close(fig)
        else:
            return fig

    @nessai_style
    def plot_extra_state(
        self,
        filename: Optional[str] = None,
    ) -> Union[matplotlib.figure.Figure, None]:
        """Produce a state plot that contains extra tracked statistics.

        Parameters
        ----------
        filename : Optional[str]
            Filename name for the plot when saved. If specified the figure will
            be saved, otherwise the figure is returned.

        Returns
        -------
        Union[matplotlib.figure.Figure, None]
            Returns the figure if a filename name is not given.
        """
        n_subplots = 4

        fig, ax = plt.subplots(n_subplots, 1, sharex=True, figsize=(15, 15))
        ax = ax.ravel()
        its = np.arange(self.iteration)

        for a in ax:
            a.vlines(self.checkpoint_iterations, 0, 1, color="C2")

        # Counter for each plot
        m = 0

        ax[m].plot(its, self.history["logX"])
        ax[m].set_ylabel("Log X")

        m += 1

        ax[m].plot(its, self.history["gradients"])
        ax[m].set_ylabel("dlogL/dlogX")

        m += 1

        ax[m].plot(
            its,
            self.history["leakage_live_points"],
            label="Total leakage",
        )
        ax[m].plot(
            its,
            self.history["leakage_new_points"],
            label="New leakage",
        )
        ax[m].set_ylabel("Leakage")
        ax[m].legend()

        m += 1

        ax[m].plot(
            its,
            self.history["samples_entropy"],
            label="Overall",
        )
        ax[m].plot(
            its,
            self.history["proposal_entropy"],
            label="Current",
        )
        ax[m].set_ylabel("Differential\n entropy")
        ax[m].legend()

        m += 1

        ax[-1].set_xlabel("Iteration")

        fig.suptitle(
            f"Sampling time: {self.current_sampling_time}", fontsize=16
        )

        fig.tight_layout()
        fig.subplots_adjust(top=0.95)
        if filename is not None:
            fig.savefig(filename)
            plt.close(fig)
        else:
            return fig

    @nessai_style()
    def plot_trace(
        self,
        enable_colours: bool = True,
        filename: Optional[str] = None,
    ) -> Union[matplotlib.figure.Figure, None]:
        """Produce a trace-like plot of the nested samples.

        Parameters
        ----------
        enable_colours : bool
            If True, the iteration will be plotted on the colour axis. If
            False, the points will be plotted with a single colour.
        filename : Optional[str]
            Filename for saving the figure. If not specified the figure will
            be returned instead.

        Returns
        -------
        matplotlib.figure.Figure
            Trace plot figure. Only returned when the filename is not
            specified.
        """

        parameters = list(self.samples_unit.dtype.names)
        for p in ["logW"]:
            parameters.remove(p)
        n = len(parameters)

        fig, axs = plt.subplots(n, 1, sharex=True, figsize=(5, 2 * n))

        if enable_colours:
            colour_kwargs = dict(
                c=self.samples_unit["it"],
                vmin=-1,
                vmax=self.samples_unit["it"].max(),
            )
        else:
            colour_kwargs = {}

        for ax, p in zip(axs, parameters):
            ax.scatter(
                self.samples_unit["logW"],
                self.samples_unit[p],
                s=1.0,
                **colour_kwargs,
            )
            ax.set_ylabel(p)
        axs[-1].set_xlabel("Log W")

        fig.tight_layout()

        if filename is not None:
            fig.savefig(filename)
            plt.close(fig)
        else:
            return fig

    @nessai_style(line_styles=False)
    def plot_likelihood_levels(
        self,
        filename: Optional[str] = None,
        cmap: str = "viridis",
        max_bins: int = 50,
    ) -> Optional[matplotlib.figure.Figure]:
        """Plot the distribution of the likelihood at each level.

        Parameters
        ----------
        filename
            Name of the file for saving the figure. If not specified, then
            the figure is returned.
        cmap
            Name of colourmap to use. Must be a valid colourmap in matplotlib.
        max_bins
            The maximum number of bins allowed.
        """
        its = np.unique(self.samples_unit["it"])
        colours = plt.get_cmap(cmap)(np.linspace(0, 1, len(its)))
        vmax = np.max(self.samples_unit["logL"])
        vmin = np.ma.masked_invalid(
            self.samples_unit["logL"][self.samples_unit["it"] == its[-1]]
        ).min()

        fig, axs = plt.subplots(1, 2)
        for it, c in zip(its, colours):
            data = self.samples_unit["logL"][self.samples_unit["it"] == it]
            data = data[np.isfinite(data)]
            if not len(data):
                continue
            bins = auto_bins(data, max_bins=max_bins)
            for ax in axs:
                ax.hist(
                    data,
                    bins,
                    histtype="step",
                    color=c,
                    density=True,
                )
                ax.set_xlabel("Log-likelihood")

        axs[0].set_ylabel("Density")
        axs[1].set_xlim(vmin, vmax)
        plt.tight_layout()

        if filename is not None:
            fig.savefig(filename)
            plt.close(fig)
        else:
            return fig

    def produce_plots(self, override: bool = False) -> None:
        """Produce all of the relevant plots.

        Checks if plotting is enabled.

        Parameters
        ----------
        force : bool
            Override the plotting setting and force the plots to be produced.
        """
        if self.plot or override:
            logger.debug("Producing plots")
            self.plot_state(os.path.join(self.output, "state.png"))
            if self._plot_trace:
                self.plot_trace(
                    filename=os.path.join(self.output, "trace.png"),
                    **self.trace_plot_kwargs,
                )
            if self._plot_likelihood_levels:
                self.plot_likelihood_levels(
                    os.path.join(self.output, "likelihood_levels.png")
                )
            if self._plot_extra_state:
                self.plot_extra_state(
                    os.path.join(self.output, "state_extra.png")
                )
        else:
            logger.debug("Skipping plots")

    def get_result_dictionary(self):
        """Get a dictionary contain the main results from the sampler."""
        d = super().get_result_dictionary()
        d["history"] = self.history
        d["training_samples"] = self.model.from_unit_hypercube(
            self.training_samples.samples
        )
        d["training_log_evidence"] = self.training_samples.state.log_evidence
        d["training_log_evidence_error"] = (
            self.training_samples.state.log_evidence_error
        )
        d["training_log_posterior_weights"] = (
            self.training_samples.state.log_posterior_weights
        )
        # Will all be None if the final samples haven't been drawn
        d["bootstrap_log_evidence"] = self.bootstrap_log_evidence
        d["bootstrap_log_evidence_error"] = self.bootstrap_log_evidence_error
        if self.iid_samples:
            d["iid_log_evidence"] = self.iid_samples.state.log_evidence
            d["iid_log_evidence_error"] = (
                self.iid_samples.state.log_evidence_error
            )
        d["samples"] = self.final_samples
        d["log_posterior_weights"] = self.final_log_posterior_weights
        d["log_evidence"] = self.final_log_evidence
        d["log_evidence_error"] = self.final_log_evidence_error

        d["training_time"] = self.training_time.total_seconds()
        d["draw_samples_time"] = self.draw_samples_time.total_seconds()
        d["add_and_update_samples_time"] = (
            self.add_and_update_samples_time.total_seconds()
        )
        d["draw_final_samples_time"] = (
            self.draw_final_samples_time.total_seconds()
        )
        d["proposal_importance"] = self.importance

        return d

    @classmethod
    def resume_from_pickled_sampler(
        cls, sampler, model, flow_config=None, weights_path=None, **kwargs
    ):
        """Resume from a pickled sampler.

        Parameters
        ----------
        sampler : Any
            Pickled sampler.
        model : :obj:`nessai.model.Model`
            User-defined model
        flow_config : Optional[dict]
            Dictionary for configuring the flow
        weights_path : Optional[dict]
            Path to the weights files that will override the value stored in
            the proposal.
        kwargs :
            Keyword arguments passed to the parent class's method.

        Returns
        -------
        Instance of ImportanceNestedSampler
        """
        cls.add_fields()
        obj = super(ImportanceNestedSampler, cls).resume_from_pickled_sampler(
            sampler, model, **kwargs
        )
        logger.info(f"Resuming sampler at iteration {obj.iteration}")
        logger.info(f"Current number of samples: {len(obj.nested_samples)}")
        logger.info(
            f"Current log-evidence: {obj.log_evidence:3f} "
            f"+/- {obj.log_evidence_error:.3f}"
        )
        obj._upgrade_top_up_history()
        if flow_config is None:
            flow_config = {}
        obj.proposal.resume(model, flow_config, weights_path=weights_path)

        if obj.training_samples.log_q is None:
            logger.info("Recomputing log_q")
            (
                _,
                obj.training_samples.log_q,
            ) = obj.proposal.compute_meta_proposal_samples(
                obj.training_samples.samples
            )
        if obj.iid_samples and obj.iid_samples.log_q is None:
            logger.info("Recomputing log_q for i.i.d samples")
            (
                _,
                obj.iid_samples.log_q,
            ) = obj.proposal.compute_meta_proposal_samples(
                obj.iid_samples.samples
            )
        logger.info("Finished resuming sampler")
        return obj

    def __getstate__(self):
        d = self.__dict__
        exclude = {
            "model",
            "proposal",
            "checkpoint_callback",
            "training_samples",
            "iid_samples",
        }
        state = {k: d[k] for k in d.keys() - exclude}
        if d.get("model") is not None:
            state["_previous_likelihood_evaluations"] = d[
                "model"
            ].likelihood_evaluations
            state["_previous_likelihood_evaluation_time"] = d[
                "model"
            ].likelihood_evaluation_time.total_seconds()
        else:
            state["_previous_likelihood_evaluations"] = 0
            state["_previous_likelihood_evaluation_time"] = 0
        return state, self.proposal, self.training_samples, self.iid_samples

    def __setstate__(self, state):
        self.__dict__.update(state[0])
        self.proposal = state[1]
        self.training_samples = state[2]
        self.iid_samples = state[3]
