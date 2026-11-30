# -*- coding: utf-8 -*-
"""
Utilities related to statistics.
"""

import numpy as np
from scipy.special import betainc, logsumexp


def effective_sample_size(log_w):
    """Compute Kish's effective sample size.

    Parameters
    ----------
    log_w : array_like
        Log-weights.

    Returns
    -------
    float
        The effective sample size.
    """
    log_w = np.array(log_w)
    log_w -= logsumexp(log_w)
    n = np.exp(-logsumexp(2 * log_w))
    return n


def pareto_khat(log_w):
    """Pareto tail index k-hat of importance weights (PSIS, Vehtari et al.
    2024): a generalised Pareto distribution fitted to the largest
    ``min(n / 5, 3 sqrt n)`` weights with the Zhang & Stephens (2009)
    estimator and its weakly informative prior on k. Below 0.5 the weights
    have a finite variance; between 0.5 and 0.7 a finite mean but an
    infinite variance (the estimates converge slowly, ESS and error
    estimates are unreliable); above 0.7 the importance-sampling estimates
    are unreliable. ``nan`` for fewer than 500 finite weights (a tail of
    fewer than 67), or for ties: half the tail tied with its cutoff, fewer
    than 10 distinct values in it or a repeated largest weight (e.g.
    capped weights).

    Parameters
    ----------
    log_w : array_like
        Log-weights (any normalisation).

    Returns
    -------
    float
        k-hat.
    """
    log_w = np.asarray(log_w, dtype=float)
    log_w = log_w[np.isfinite(log_w)]
    n = log_w.size
    if n < 500:
        return np.nan
    m = int(min(n / 5, 3 * np.sqrt(n)))
    s = np.sort(log_w) - log_w.max()
    x = np.exp(s[-m:]) - np.exp(s[-m - 1])
    # ties (capped or thinned weights) are no tail: half the tail tied with
    # the cutoff, too few distinct values or a repeated largest weight (a
    # cap) leave the fit undetermined
    # exceedances at round-off level are ties with the cutoff weight
    pos = x > 1e-9 * x[-1]
    if (
        pos.sum() < m / 2
        or len(np.unique(x[pos])) < 10
        or np.sum(x >= x[-1] * (1 - 1e-12)) > 1
    ):
        return np.nan
    x = x[pos]
    m = x.size
    # Zhang & Stephens (2009), as in PSIS
    m_est = 30 + int(np.sqrt(m))
    b = 1 - np.sqrt(m_est / (np.arange(1, m_est + 1) - 0.5))
    b /= 3 * x[int(m / 4 + 0.5) - 1]
    b += 1 / x[-1]
    k = np.log1p(-b[:, None] * x).mean(axis=1)
    len_scale = m * (np.log(-(b / k)) - k - 1)
    weights = 1 / np.exp(len_scale - len_scale[:, None]).sum(axis=1)
    ok = weights >= 10 * np.finfo(float).eps
    weights, b = weights[ok], b[ok]
    weights /= weights.sum()
    b_post = np.sum(b * weights)
    k_post = np.log1p(-b_post * x).mean()
    return float((m * k_post + 10 * 0.5) / (m + 10))


def rolling_mean(x, N=10):
    """Compute the rolling mean with a given window size.

    Based on this answer from StackOverflow: \
        https://stackoverflow.com/a/47490020

    Parameters
    ----------
    x : :obj:`numpy.ndarray`
        Array of samples
    N : int
        Size of the window over which the rolling mean is computed.

    Returns
    -------
    :obj:`numpy.ndarray`
        Array containing the moving average.
    """
    # np.cumsum is faster but doesn't work with infs in the data.
    return np.convolve(
        np.pad(x, (N // 2, N - 1 - N // 2), mode="edge"),
        np.ones(N) / N,
        mode="valid",
    )


def weighted_quantile(
    values, quantiles, log_weights=None, values_sorted=False
):
    """Compute quantiles for an array of values.

    Uses the Harrell-Davis quantile estimator.

    Parameters
    ----------
    values : array_like
        Array of values
    quantiles : float or array_like
        Quantiles to compute
    log_weights : array_like, optional
        Array of log-weights
    values_sorted : bool
        If the values are pre-sorted or not

    Returns
    -------
    np.ndarray
        Array of values for each quantile.

    Raises
    ------
    ValueError
        If the effective sample size is not finite.
    """
    values = np.asarray(values)
    quantiles = np.asarray(quantiles)
    if log_weights is None:
        log_weights = np.zeros(len(values))
    log_weights = np.asarray(log_weights)

    if not (np.all(quantiles >= 0) and np.all(quantiles <= 1)):
        raise ValueError("Quantiles should be in [0, 1]")

    if not values_sorted:
        idx = np.argsort(values)
        values = values[idx]
        log_weights = log_weights[idx]

    log_weights = log_weights - logsumexp(log_weights)
    neff = np.exp(-logsumexp(2 * log_weights))
    weights = np.exp(log_weights)
    if not np.isfinite(neff):
        raise ValueError(
            "Effective sample size is not finite, cannot compute weighted "
            "quantile."
        )
    a = quantiles * (neff + 1)
    b = (1 - quantiles) * (neff + 1)

    end_points = np.zeros((len(weights) + 1, 1), dtype=weights.dtype)
    np.cumsum(weights, out=end_points[1:, 0], axis=0)
    end_points /= end_points[-1]

    # Regularised incomplete beta function
    b_li = betainc(a, b, end_points[:-1])
    b_ri = betainc(a, b, end_points[1:])

    w_star = b_ri - b_li
    if values.ndim == 1:
        values = np.expand_dims(values, -1)
    q_p = np.sum(w_star * values, axis=0)

    return q_p
