"""
ensemble_stats.py
=================

Reach-scale inference for per-transect migration results.

Transects are generated at a fixed along-valley spacing that is usually much
finer than the channel width or meander wavelength, so neighbouring transects
sample the same bend and are not independent.  Treating N transects as N
independent samples narrows every ensemble confidence interval, and running N
per-transect significance tests at alpha = 0.05 yields about 0.05 N false
positives by construction.  This module provides the three corrections used in
the PyRiverShift workflow:

    bh_fdr                    Benjamini-Hochberg (1995) false discovery rate
                              q-values, plus a Bonferroni comparison.
    decorrelation_length      Along-valley lag at which the autocorrelation of
                              a per-transect quantity first falls below 1/e,
                              and the implied effective number of samples.
    block_bootstrap_ci        Moving-block bootstrap (Kuensch, 1989) confidence
                              interval for any statistic of an along-valley
                              ordered sequence.

Author: Manudeo Singh
"""

import numpy as np


def bh_fdr(p_values, alpha=0.05):
    """Benjamini-Hochberg adjusted p-values (q-values).

    NaN p-values are passed through as NaN and excluded from the number of
    tests.  Returns (q, reject) where reject = q <= alpha.
    """
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q, np.zeros_like(p, dtype=bool)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qv = np.empty(m)
    qv[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = qv
    return q, np.where(ok, q <= alpha, False)


def bonferroni(p_values, alpha=0.05):
    """Bonferroni rejection mask, NaN-aware."""
    p = np.asarray(p_values, dtype=float)
    m = int(np.isfinite(p).sum())
    return np.where(np.isfinite(p), p <= alpha / max(m, 1), False)


def along_valley_acf(values, positions, spacing, max_lag_m, rank=True):
    """Autocorrelation of ``values`` as a function of along-valley lag.

    Positions need not be regular: values are placed on a regular grid of the
    given spacing and pairs separated by k grid steps are correlated, using
    only pairs where both are finite.  Returns (lags_m, acf, n_pairs).

    ``rank=True`` (default) correlates ranks (Spearman form).  Per-transect
    migration rates are heavy-tailed, and a Pearson autocorrelation is then
    set by the few most extreme transects: on the Zambezi reach it falls to
    0.13 at one transect spacing while the rank form is 0.73.
    """
    v = np.asarray(values, dtype=float)
    if rank:
        from scipy.stats import rankdata
        fin = np.isfinite(v)
        r = np.full_like(v, np.nan)
        r[fin] = rankdata(v[fin])
        v = r
    x = np.asarray(positions, dtype=float)
    idx = np.round((x - np.nanmin(x)) / spacing).astype(int)
    grid = np.full(idx.max() + 1, np.nan)
    grid[idx] = v
    mu, sd = np.nanmean(grid), np.nanstd(grid)
    z = (grid - mu) / sd if sd > 0 else grid * np.nan
    max_k = int(max_lag_m // spacing)
    lags, acf, npair = [], [], []
    for k in range(0, max_k + 1):
        a, b = z[: len(z) - k], z[k:]
        m = np.isfinite(a) & np.isfinite(b)
        lags.append(k * spacing)
        npair.append(int(m.sum()))
        acf.append(float(np.mean(a[m] * b[m])) if m.sum() > 10 else np.nan)
    return np.asarray(lags), np.asarray(acf), np.asarray(npair)


def decorrelation_length(values, positions, spacing, max_lag_m=20000.0,
                         threshold=np.exp(-1.0), rank=True):
    """First along-valley lag (m) at which the ACF falls below ``threshold``.

    Linear interpolation between grid lags.  Also returns the effective number
    of independent samples, reach_length / L, and the ACF itself.
    """
    lags, acf, npair = along_valley_acf(values, positions, spacing, max_lag_m, rank=rank)
    L = np.nan
    for k in range(1, len(acf)):
        if np.isfinite(acf[k]) and acf[k] < threshold:
            a0, a1 = acf[k - 1], acf[k]
            frac = (a0 - threshold) / (a0 - a1) if a0 != a1 else 0.0
            L = float(lags[k - 1] + frac * (lags[k] - lags[k - 1]))
            break
    span = float(np.nanmax(positions) - np.nanmin(positions))
    n_eff = span / L if np.isfinite(L) and L > 0 else np.nan
    return dict(L_m=L, n_eff=n_eff, lags_m=lags, acf=acf, n_pairs=npair)


def block_bootstrap_ci(values, block_len, stat=np.nanmedian, n_boot=5000,
                       ci=0.95, seed=0):
    """Moving-block bootstrap CI for ``stat`` of an ordered 1-D sequence.

    ``values`` must already be ordered along the valley.  Blocks of
    ``block_len`` consecutive elements are drawn with replacement and
    concatenated to the original length.  ``block_len = 1`` reduces to the
    ordinary i.i.d. bootstrap.  Returns (point, lo, hi).
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan
    b = int(max(1, min(block_len, n)))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / b))
    starts_max = n - b + 1
    out = np.empty(n_boot)
    for i in range(n_boot):
        s = rng.integers(0, starts_max, n_blocks)
        sample = np.concatenate([v[j:j + b] for j in s])[:n]
        out[i] = stat(sample)
    a = (1.0 - ci) / 2.0
    return float(stat(v)), float(np.quantile(out, a)), float(np.quantile(out, 1 - a))
