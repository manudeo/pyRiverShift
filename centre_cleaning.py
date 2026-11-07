"""
centre_cleaning.py
===================

Cleaning and quality control for a fitted channel-centre time series, applied
after channel_tracker.fit_channel_position (via parallel_fits.run_parallel_fits)
and before migration-rate regression (channel_tracker.compute_migration_rate,
build_migration_table).

Three independent problems are addressed, each targeting a different failure
mode, and each optional so they can be inspected or skipped individually:

    resolve_dominant_thread   WHICH candidate is the true channel, when a
                              two-Gaussian fit found two components and the
                              raw mass criterion (amplitude x sigma) picked
                              an unrelated feature -- a separate pond, oxbow,
                              or floodplain wet patch -- over the true
                              channel. Needs real (x, y) coordinates for the
                              spatial/temporal geometric check; see its own
                              docstring for the full diagnosis and the
                              validation numbers behind its defaults.

    clean_centre_series       Flags and masks remaining POSITION outliers
                              (a persistent lock-on across many years) and
                              STEP outliers (a single implausible year-on-year
                              jump), via per-transect MAD-based screens.

    interpolate_gaps          Fills genuine data gaps -- FAILED or OCCLUDED
    (+ _table wrapper)        observations -- by interpolation bracketed by
                              trustworthy neighbouring years, capped at a
                              5-year gap so positional error does not grow
                              unbounded.

clean_position_series runs all three in the order each one needs the one
before it; see its docstring for exactly why that order matters. Each
function also works standalone, exactly as before, for anyone who wants to
inspect or customise one step without running the others.

Author: Manudeo Singh
"""

import numpy as np
import pandas as pd


# ====================================================================
# 1.  Gap filling (single-transect series)
# ====================================================================

def interpolate_gaps(centroid_series, flag_series):
    """
    Fill OCCLUDED and FAILED positions by linear interpolation.

    OCCLUDED : interpolate, capped at 5-year gaps (limit=5 both directions).
               Longer gaps are left unfilled to avoid large position errors.
    FAILED   : interpolate only if bracketed by HIGH or CONTINUITY (LOW)
               flags within 5 steps on both sides.
    CONTINUITY (LOW with pinned centre) : used as valid bracket endpoints
               for FAILED interpolation (position is a forward propagation
               of the last HIGH fit, not a spurious estimate).

    Returns
    -------
    centre_filled : array with gaps filled
    interp_mask   : boolean array, True where interpolated
    gap_type      : str array, 'OCCLUDED_FILL' | 'FAILED_FILL' | ''
    """
    flags    = np.array(flag_series)
    centre   = pd.Series(centroid_series, dtype=float)
    filled   = centre.copy()
    gap_type = np.full(len(centre), "", dtype=object)

    occ = flags == "OCCLUDED"
    if occ.any():
        tmp = centre.copy()
        tmp[occ] = np.nan
        # limit=5: cap OCCLUDED interpolation at 5-year gaps.
        # Beyond 5 years the position uncertainty exceeds typical annual
        # migration signal; leave as NaN rather than extrapolate blindly.
        tmp = tmp.interpolate(method="linear", limit_direction="both", limit=5)
        filled[occ]   = tmp[occ]
        gap_type[occ] = "OCCLUDED_FILL"

    fail     = flags == "FAILED"
    # HIGH and CONTINUITY (LOW with pinned centre) both act as valid brackets.
    # CONTINUITY positions are forward-propagated estimates of the true channel
    # centre and are reliable enough to anchor linear interpolation.
    bracket_idx = np.where((flags == "HIGH") | (flags == "LOW"))[0]
    for i in np.where(fail)[0]:
        left  = bracket_idx[bracket_idx < i]
        right = bracket_idx[bracket_idx > i]
        if (len(left) > 0 and len(right) > 0
                and (i - left[-1]) <= 5 and (right[0] - i) <= 5):
            il, ir = int(left[-1]), int(right[0])
            alpha  = (i - il) / (ir - il)
            filled.iloc[i] = (centre.iloc[il] * (1 - alpha)
                              + centre.iloc[ir] * alpha)
            gap_type[i] = "FAILED_FILL"

    interp_mask = gap_type != ""
    return filled.values, interp_mask, gap_type


# ====================================================================
# 2.  Two-Gaussian dominant-thread resolution (spatiotemporal)
# ====================================================================

def resolve_dominant_thread(
    df_fits,
    transect_id_col="transect_id",
    along_valley_col="along_valley_m",
    year_col="year",
    flag_col="flag",
    n_channels_col="n_channels",
    centre_m_col="centre_m",
    sigma_m_col="sigma_m",
    amplitude_col="amplitude",
    mass_col="mass",
    centre_x_col="centre_x",
    centre_y_col="centre_y",
    secondary_centre_m_col="secondary_centre_m",
    secondary_sigma_m_col="secondary_sigma_m",
    secondary_amplitude_col="secondary_amplitude",
    secondary_mass_col="secondary_mass",
    secondary_x_col="secondary_x",
    secondary_y_col="secondary_y",
    max_sigma_m=None,
    dominant_far_apart_k=3.0,
    dominant_pin_frac=0.995,
    dominant_amp_margin=0.15,
    spatial_window=6,
    spatial_min_anchors=3,
    temporal_window=3,
    temporal_min_anchors=2,
    valid_flags=("HIGH", "LOW"),
):
    """Resolve two-Gaussian dominant-thread selection using spatiotemporal
    geometry, for reaches where the raw mass criterion is unreliable.

    Background. fit_channel_position selects the "dominant" thread of a
    two-Gaussian fit by mass = amplitude x sigma, which is a defensible proxy
    for hydraulic significance between two threads of a genuine braid, but
    fails whenever the two components are not threads of the same braid at
    all: a river channel and a separate, unrelated water body (a floodplain
    pond, an oxbow, a different loop of a sinuous channel) that both happen to
    fall inside the same wide valley-floor search window. Since search_radius_m
    continuity is only enforced when prev_centre_m is supplied, and
    run_parallel_fits does not currently supply it (every transect-year is fit
    independently, every year, against the full valley-floor search window),
    this failure mode can affect a large and widespread fraction of a reach:
    on the Zambezi validation reach, 79-82% of all transect-years returned a
    two-Gaussian fit, with a MEDIAN separation between the two components of
    3-4.5 km, far beyond any plausible braid-thread spacing.

    fit_channel_position selects by mass alone. This function first applies
    a local, per-row correction (dominant_far_apart_k, dominant_pin_frac,
    dominant_amp_margin): a component whose sigma is pinned at max_sigma_m is
    demoted outright when the pair is far apart, otherwise the
    higher-amplitude component wins. That
    local correction is necessary but not sufficient: on the same validation
    reach it corrected roughly half of the identifiable errors, leaving a
    residual set where the competing feature is close enough in size and
    brightness to the true channel that no single-transect statistic can
    disambiguate them (in a repeated synthetic test, no per-transect rule
    exceeded about 75% accuracy on these residual cases).

    This function is the second, geometric layer. For every row not already
    resolved with high confidence, it builds an expected position from
    independently-trustworthy neighbours in two directions: SPATIAL (nearby
    transects, same year) and TEMPORAL (the same transect, nearby years). Both
    are genuinely independent evidence: a same-year neighbourhood can be
    ambiguous as a whole (an isolated pond does not respect transect
    boundaries), but the same transect in a different year is a different fit
    against different imagery, so an unrelated feature would have to
    coincide with the true channel's location across multiple different years
    to fool the temporal check the way it can fool a same-year-only check.
    Combining both, on the same validation reach, raised the resolvable
    fraction of ambiguous rows from 85.6% (spatial alone) to 91.9%.

    Design note: an earlier iterative version of this idea, which rebuilt each
    row's neighbour prediction from the MOST RECENTLY corrected neighbour
    values and repeated to convergence, did not converge: entire stretches of
    consecutive transects can be simultaneously ambiguous, so an iterative
    "vote with your neighbours" scheme can oscillate indefinitely between two
    states rather than settle (confirmed directly: a persistent 2-cycle
    remained in ~145 rows after 5 iterations, alongside several thousand rows
    still changing every pass). This function is deliberately single-pass:
    the neighbour prediction is built ONLY from rows that are independently
    trustworthy on their own terms (single-Gaussian, or two-Gaussian with a
    clear pin/amplitude basis), never from another row this same function is
    also trying to resolve, which removes the feedback loop by construction
    and makes the result deterministic.

    What this function does NOT do: it does not re-fit anything. It selects
    between the ALREADY-COMPUTED primary and secondary candidates, so
    centre_m_resolved, sigma_m_resolved, and amplitude_resolved for a row
    where the secondary candidate wins are exactly the geometry that was
    already computed for the secondary Gaussian. r2_local and centre_m_std
    were computed relative to a local window centred on whichever component
    was ORIGINALLY primary, so they are not valid for a row that flips; use
    resolution_path to identify such rows and, if downstream analysis needs a
    correct r2_local/centre_m_std/flag, re-fit those specific transect-years
    (e.g. with centre_zone tightened around centre_x_resolved,
    centre_y_resolved) rather than trusting the original values.

    Parameters
    ----------
    df_fits : pandas.DataFrame
        One row per transect-year, as produced by run_parallel_fits, with the
        columns named by the *_col arguments below. Column names are all
        configurable so this function works unchanged on any reach or any
        column-naming convention; the defaults match PyRiverShift's own
        output.
    max_sigma_m : float or None
        The max_sigma_m used at fit time. If None (default), it is inferred
        as the maximum observed sigma_m in the data: whenever any fit hit the
        ceiling (common; 12-14% of rows on the validation reach), that maximum
        equals the true ceiling exactly. Passing it explicitly is safer when
        the reach has few or no pinned fits, since inference would then
        understate it.
    dominant_far_apart_k, dominant_pin_frac, dominant_amp_margin : float
        As in fit_channel_position, plus dominant_amp_margin: the minimum
        relative amplitude gap, |a1-a2|/max(a1,a2), for a far-apart pair with
        neither component pinned to be treated as confidently resolved by
        amplitude alone rather than passed to the spatial/temporal check.
        0.15 was sufficient on the validation reach to avoid handing clearly
        one-sided cases to the more expensive geometric check.
    spatial_window, temporal_window : int
        Number of neighbouring transects (same year) / neighbouring years
        (same transect) considered on each side. Independent of any physical
        transect spacing or year cadence, so this generalises to any spacing
        or any (possibly gapped) year sequence unchanged.
    spatial_min_anchors, temporal_min_anchors : int
        Minimum number of qualifying anchors within the window before that
        axis contributes a prediction; below this the axis is skipped (not
        forced), which is what allows the function to abstain rather than
        guess when a whole neighbourhood is untrustworthy.
    valid_flags : tuple of str
        Flags eligible to act as anchors (default excludes FAILED).

    Returns
    -------
    pandas.DataFrame
        A copy of df_fits with these columns added:

        centre_m_resolved, sigma_m_resolved, amplitude_resolved,
        centre_x_resolved, centre_y_resolved
            The selected candidate's geometry. Equal to the original primary
            columns except where this function overrides the selection.
        resolution_path : str
            One of "single_gaussian" (no ambiguity existed), "confident"
            (resolved locally, by pin/amplitude, without needing neighbours),
            "spatial_temporal_anchor" (resolved using this function's
            geometric check), or "unresolved" (two-Gaussian, not confident,
            and no qualifying anchors in either direction -- flag for manual
            review or for a source-level fix, e.g. supplying prev_centre_m
            continuity at fit time).
        resolved_flip : bool
            True where the secondary candidate was selected over the
            (originally reported) primary.
    """
    df = df_fits.copy().reset_index(drop=True)
    n = len(df)

    tid  = df[transect_id_col].to_numpy()
    av   = df[along_valley_col].to_numpy() if along_valley_col in df.columns else tid
    yr   = df[year_col].to_numpy()
    flag = df[flag_col].to_numpy()
    n_ch = df[n_channels_col].to_numpy()

    c1 = df[centre_m_col].to_numpy(dtype=float)
    s1 = df[sigma_m_col].to_numpy(dtype=float)
    a1 = df[amplitude_col].to_numpy(dtype=float)
    m1 = df[mass_col].to_numpy(dtype=float)
    cx1 = df[centre_x_col].to_numpy(dtype=float) if centre_x_col in df.columns else np.full(n, np.nan)
    cy1 = df[centre_y_col].to_numpy(dtype=float) if centre_y_col in df.columns else np.full(n, np.nan)

    c2 = df[secondary_centre_m_col].to_numpy(dtype=float)
    s2 = df[secondary_sigma_m_col].to_numpy(dtype=float)
    a2 = df[secondary_amplitude_col].to_numpy(dtype=float)
    m2 = df[secondary_mass_col].to_numpy(dtype=float)
    cx2 = df[secondary_x_col].to_numpy(dtype=float) if secondary_x_col in df.columns else np.full(n, np.nan)
    cy2 = df[secondary_y_col].to_numpy(dtype=float) if secondary_y_col in df.columns else np.full(n, np.nan)

    if not np.isfinite(cx1).any():
        raise ValueError(
            f"resolve_dominant_thread needs primary (x, y) coordinates "
            f"({centre_x_col}/{centre_y_col}); none were found or all are NaN."
        )

    n2 = (n_ch == 2) & np.isfinite(c2)
    if n2.any() and not np.isfinite(cx2[n2]).any():
        # There ARE two-Gaussian rows, but none carry secondary coordinates,
        # so ambiguity exists that this function cannot resolve. A dataset
        # with NO two-Gaussian rows at all (n2.all() False, e.g. a genuinely
        # single-thread reach) needs no secondary coordinates and is fine.
        raise ValueError(
            f"{n2.sum()} rows have n_channels == 2 (an ambiguous pair to "
            f"resolve) but none carry secondary coordinates "
            f"({secondary_x_col}/{secondary_y_col} are all NaN). Without them "
            "only along-transect position (centre_m) is available, which is "
            "not comparable across different transects and cannot support "
            "the spatial check."
        )
    if max_sigma_m is None:
        finite_sigma = s1[np.isfinite(s1)]
        max_sigma_m = float(finite_sigma.max()) if finite_sigma.size else np.nan

    # ------------------------------------------------------------------
    # 1. Local resolution: identical logic to fit_channel_position's own
    #    dominant-thread selection, applied here so the "confident" / "needs
    #    geometry" split is available even on data fit before that patch.
    # ------------------------------------------------------------------
    sep = np.hypot(cx1 - cx2, cy1 - cy2)
    have_pair_xy = np.isfinite(sep)
    sep_fallback = np.abs(c1 - c2)
    sep = np.where(have_pair_xy, sep, sep_fallback)

    far = sep > dominant_far_apart_k * max_sigma_m
    pin1 = s1 >= dominant_pin_frac * max_sigma_m
    pin2 = s2 >= dominant_pin_frac * max_sigma_m
    amp_gap = np.abs(a1 - a2) / np.maximum(a1, a2)

    confident_local = far & (pin1 ^ pin2)
    confident_local |= far & ~(pin1 | pin2) & (amp_gap > dominant_amp_margin)
    confident_local |= ~far  # close pair: mass is a defensible criterion here

    prefer1_local = np.where(
        ~far, m1 >= m2,
        np.where(pin1 & ~pin2, False, np.where(pin2 & ~pin1, True, a1 >= a2)),
    )
    # Rows with no valid secondary at all (single-Gaussian fits, or any row
    # where n_channels != 2) must always keep the primary: there is nothing
    # to compare it against, and every comparison above (m1 >= m2, a1 >= a2,
    # the pin checks) involves a NaN secondary value on these rows, which
    # numpy silently evaluates as False rather than raising -- so without
    # this override, EVERY single-Gaussian row would have prefer1_local
    # forced to False and centre_m_resolved wrongly set to the nonexistent
    # secondary (NaN). This is not a hypothetical edge case: on the Zambezi
    # validation data it silently wiped all 12,972 single-Gaussian rows to
    # NaN, and their now-NaN anchor position would then have silently
    # contaminated the neighbour-median prediction for any ambiguous row
    # whose spatial or temporal window happened to include one of them.
    prefer1_local = np.where(n2, prefer1_local, True)

    anchor_ok = ((n_ch != 2) | confident_local) & np.isin(flag, list(valid_flags))
    anchor_x = np.where(prefer1_local, cx1, cx2)
    anchor_y = np.where(prefer1_local, cy1, cy2)

    # ------------------------------------------------------------------
    # 2. Spatiotemporal geometric resolution for the residual ambiguous rows.
    #    Anchors are drawn ONLY from anchor_ok rows -- never from another row
    #    this function is also trying to resolve -- so this is single-pass
    #    and deterministic; see the design note in the docstring for why.
    # ------------------------------------------------------------------
    ambiguous = n2 & ~confident_local

    order = np.lexsort((av, yr))
    year_groups = {}
    for y in np.unique(yr):
        idx = np.flatnonzero(yr == y)
        year_groups[y] = idx[np.argsort(av[idx])]

    tr_groups = {}
    for t in np.unique(tid):
        idx = np.flatnonzero(tid == t)
        tr_groups[t] = idx[np.argsort(yr[idx])]

    def _local_anchor_indices(row_i, pos_arr, rank, k):
        """Anchor-ok row indices within +-k positions of row_i in pos_arr,
        ordered by `rank` (already sorted), excluding row_i itself."""
        pos = rank[row_i]
        lo, hi = max(0, pos - k), min(len(pos_arr), pos + k + 1)
        w = np.r_[pos_arr[lo:pos], pos_arr[pos + 1:hi]]
        return w[anchor_ok[w]]

    # Rank of each row within its own year-group / transect-group, needed to
    # look up a row's neighbours in O(1) rather than re-searching each time.
    year_rank = np.zeros(n, dtype=int)
    for y, idx in year_groups.items():
        year_rank[idx] = np.arange(len(idx))
    tr_rank = np.zeros(n, dtype=int)
    for t, idx in tr_groups.items():
        tr_rank[idx] = np.arange(len(idx))

    combined_x = np.full(n, np.nan)
    combined_y = np.full(n, np.nan)
    have_any_anchor = np.zeros(n, dtype=bool)

    # Only the ambiguous rows need this (potentially expensive) neighbour pool;
    # confidently-resolved and single-Gaussian rows never call it.
    for i in np.flatnonzero(ambiguous):
        y_idx = year_groups[yr[i]]
        sp = _local_anchor_indices(i, y_idx, year_rank, spatial_window)
        t_idx = tr_groups[tid[i]]
        tp = _local_anchor_indices(i, t_idx, tr_rank, temporal_window)

        pooled = []
        if sp.size >= spatial_min_anchors:
            pooled.append(sp)
        if tp.size >= temporal_min_anchors:
            pooled.append(tp)
        if not pooled:
            continue
        w = np.concatenate(pooled)
        combined_x[i] = np.median(anchor_x[w])
        combined_y[i] = np.median(anchor_y[w])
        have_any_anchor[i] = True

    d1 = np.hypot(cx1 - combined_x, cy1 - combined_y)
    d2 = np.hypot(cx2 - combined_x, cy2 - combined_y)
    prefer1_geo = d1 <= d2

    resolvable = ambiguous & have_any_anchor
    unresolved = ambiguous & ~have_any_anchor

    # ------------------------------------------------------------------
    # 3. Assemble the final selection and an auditable resolution path.
    # ------------------------------------------------------------------
    prefer1_final = prefer1_local.copy()
    prefer1_final[resolvable] = prefer1_geo[resolvable]

    path = np.full(n, "single_gaussian", dtype=object)
    path[n2 & confident_local] = "confident"
    path[resolvable] = "spatial_temporal_anchor"
    path[unresolved] = "unresolved"

    df["centre_m_resolved"]    = np.where(prefer1_final, c1, c2)
    df["sigma_m_resolved"]     = np.where(prefer1_final, s1, s2)
    df["amplitude_resolved"]   = np.where(prefer1_final, a1, a2)
    df["centre_x_resolved"]    = np.where(prefer1_final, cx1, cx2)
    df["centre_y_resolved"]    = np.where(prefer1_final, cy1, cy2)
    df["resolution_path"]      = path
    df["resolved_flip"]        = n2 & ~prefer1_final

    return df


# ====================================================================
# 3.  Pre-regression position cleaning (position envelope + step rate)
# ====================================================================

def clean_centre_series(
    df_fits,
    transect_id_col="transect_id",
    year_col="year",
    centre_col="centre_m",
    flag_col="flag",
    include_low=True,
    pos_mad_k=3.0,
    pos_min_obs=5,
    step_mad_k=4.5,
    step_min_steps=6,
):
    """
    Flag and mask position outliers in a per-observation fit table before
    migration rate regression.

    Two non-overlapping screens are applied per transect, each targeting a
    different failure mode:

    1. **Position envelope** (screen 1, *spatial*) — observations whose
       ``centre_m`` lies more than ``pos_mad_k × MAD`` from the per-transect
       median position across the full time series.  Targets cases where the
       tracker locked onto the wrong feature for an extended period (e.g.
       ox-bow, secondary channel) or a persistent bias places the reported
       centre well outside the channel's historical range.  The reference
       median and MAD are computed from HIGH (and optionally LOW) observations,
       making them resistant to the very outliers the screen is designed to
       catch.
    2. **Step-rate screen** (screen 2, *temporal*) — year-on-year position
       changes (|Δcentre / Δyear|, m/yr) that are extreme relative to the
       distribution of all inter-annual steps for that transect.  Targets
       single large jumps — avulsion events or sudden tracker relocations —
       that may occupy a position within the historical envelope (passing
       screen 1) but arrived there via an implausibly large single-year move.
       When a step is flagged, the *later* of the two bounding observations
       is marked as the outlier (the earlier position is known-good).

    The two screens catch complementary failure modes: a position can be within
    the historical envelope (pass screen 1) yet reached via an implausible jump
    (fail screen 2), or vice versa.  Running both prevents either mode from
    distorting the OLS slope.

    Both screens add explicit boolean columns rather than silently dropping
    rows, making every cleaning decision auditable.  The combined clean centre
    is stored as ``centre_m_clean`` (NaN wherever either flag is True), which
    is the column passed to ``compute_migration_rate`` by ``build_migration_table``.

    Parameters
    ----------
    df_fits         : pd.DataFrame
        Long-form per-(transect, year) table from the fitting pipeline.
    transect_id_col : str, default "transect_id"
        Column identifying each transect.
    year_col        : str, default "year"
        Observation year column.
    centre_col      : str, default "centre_m"
        Channel-centre position (m).
    flag_col        : str, default "flag"
        Per-observation quality flag. Used to select reference observations
        for the position envelope.
    include_low     : bool, default True
        If True, both HIGH and LOW observations contribute to the position
        envelope reference set. If False, only HIGH observations are used.
        LOW observations are less reliable but provide more envelope stability
        on sparse time series.
    pos_mad_k       : float, default 3.0
        Half-width of the position envelope in units of the raw MAD (no
        1.4826 factor), so 3.0 ≈ ±2σ for normally distributed scatter; for a
        steady trend across a range R the MAD is R/4 and the envelope (±0.75R)
        contains the whole series.  Decrease to 2.5 for tighter rejection.  Transects
        with fewer than ``pos_min_obs`` reference observations are skipped
        (no position screen applied).
    pos_min_obs     : int, default 5
        Minimum number of reference observations (HIGH or LOW) required to
        compute a reliable position envelope.
    step_mad_k      : float, default 4.5
        Outlier multiplier for the step-rate screen.  A step is flagged when
        its absolute annual displacement rate exceeds
        ``median_step_rate + step_mad_k × 1.4826 × MAD_step_rate``.
        The factor 1.4826 converts MAD to a consistent σ estimate for a
        Gaussian distribution, so ``step_mad_k`` is approximately an N-sigma
        threshold.  At 4.5 it rejects only extreme jumps while leaving
        rapid-but-genuine migration intact; decrease toward 3.0 on highly
        stable systems where even moderate jumps are implausible.  When the
        MAD of step rates collapses to zero (all steps nearly identical), the
        screen falls back to the 95th-percentile step rate as the cap.
        Transects with fewer than ``step_min_steps`` finite steps are skipped.
    step_min_steps  : int, default 6
        Minimum number of finite adjacent step rates required to estimate
        robust step-rate statistics for the step-rate screen.

    Returns
    -------
    pd.DataFrame
        Copy of ``df_fits`` with three added columns:

        position_outlier : bool
            True if the observation failed the position envelope screen.
        step_outlier : bool
            True if the observation's incoming step rate failed the
            step-rate screen (flagged on the later of the two observations
            bounding the outlier step).
        centre_m_clean : float
            ``centre_m`` value where neither flag is True, NaN otherwise.
            This is the column passed to ``compute_migration_rate`` by
            ``build_migration_table``.
    """
    df = df_fits.copy()
    df["position_outlier"] = False
    df["step_outlier"]     = False

    for tid, grp in df.groupby(transect_id_col):
        grp = grp.sort_values(year_col)
        idx     = grp.index
        centres = grp[centre_col].values.astype(float)
        years   = grp[year_col].values.astype(float)

        # ── Screen 1: position envelope ───────────────────────────────────────
        # Reference set: HIGH (and optionally LOW) observations only.
        # OCCLUDED/FAILED centres are unreliable (no convergent fit or
        # canopy interference) and must not skew the envelope we intend
        # to use as a quality benchmark.
        if include_low:
            ref_mask = grp[flag_col].isin(["HIGH", "LOW"])
        else:
            ref_mask = grp[flag_col] == "HIGH"

        ref_centres = grp.loc[ref_mask, centre_col].dropna()

        if len(ref_centres) >= pos_min_obs:
            # med_c: the channel's typical lateral position over the record,
            #        estimated robustly from the reference set.
            # mad_c: spread of those positions; reflects genuine migration
            #        range plus measurement noise combined.
            med_c = float(ref_centres.median())
            mad_c = float((ref_centres - med_c).abs().median())
            # Skip when all reference observations share the same position
            # (mad_c ≈ 0): zero spread gives no scale against which to
            # judge outlier candidates — the envelope would be meaningless.
            if mad_c >= 1e-6:
                half    = pos_mad_k * mad_c
                pos_out = np.isfinite(centres) & (np.abs(centres - med_c) > half)
                df.loc[idx[pos_out], "position_outlier"] = True

        # ── Screen 2: step-rate outliers ──────────────────────────────────────
        # Divide by dyear to get m/yr so multi-year gaps and annual steps
        # are on the same scale before computing the outlier threshold.
        dyear   = np.diff(years)
        dcentre = np.diff(centres)
        # Require dyear > 0 to guard against duplicate-year rows, and both
        # arrays finite so NaN positions (FAILED/OCCLUDED) do not produce
        # spurious steps.
        ok      = (np.isfinite(dyear) & (np.abs(dyear) > 0)
                   & np.isfinite(dcentre))

        if int(ok.sum()) >= step_min_steps:
            step_rates = np.abs(dcentre[ok] / dyear[ok])
            med_sr     = float(np.nanmedian(step_rates))
            mad_sr     = float(np.nanmedian(np.abs(step_rates - med_sr)))
            # 1.4826 × MAD is the bias-corrected σ equivalent for a Gaussian
            # distribution, giving step_mad_k an approximate N-sigma meaning.
            rob_sig    = 1.4826 * mad_sr

            if np.isfinite(rob_sig) and rob_sig > 0:
                cap = med_sr + step_mad_k * rob_sig
            else:
                # MAD collapsed: nearly all step rates are identical (very
                # stable channel).  The 95th-percentile cap sits just above
                # the typical rate and avoids masking valid observations.
                q95 = float(np.nanpercentile(step_rates, 95))
                cap = q95 if (np.isfinite(q95) and q95 > 0) else np.inf

            step_out_flag = np.zeros(len(centres), dtype=bool)
            # ok_diff_idx: positions in the diff arrays (0..N−2) where both
            # dyear and dcentre are valid and the step can be evaluated.
            ok_diff_idx   = np.where(ok)[0]
            for diff_i in ok_diff_idx:
                rate = abs(dcentre[diff_i] / dyear[diff_i])
                if rate > cap:
                    # Flag the *later* observation (diff_i + 1 in centres).
                    # The earlier position is known-good; only the arrival
                    # point of the implausible jump is marked as an outlier.
                    step_out_flag[diff_i + 1] = True
            df.loc[idx, "step_outlier"] = step_out_flag

    # ── Build centre_m_clean ─────────────────────────────────────────────────
    is_out = df["position_outlier"] | df["step_outlier"]
    df["centre_m_clean"] = df[centre_col].copy()
    df.loc[is_out, "centre_m_clean"] = np.nan

    n_pos    = int(df["position_outlier"].sum())
    n_step   = int(df["step_outlier"].sum())
    n_either = int(is_out.sum())
    n_total  = int(np.isfinite(df[centre_col]).sum())
    print(f"clean_centre_series : {n_either} / {n_total} observations masked "
          f"({100 * n_either / max(n_total, 1):.1f}%)")
    print(f"  Position envelope outliers : {n_pos}")
    print(f"  Step-rate outliers         : {n_step}")

    return df


# ====================================================================
# 4.  Table-level gap filling, and the full pipeline
# ====================================================================

def interpolate_gaps_table(
    df,
    transect_id_col="transect_id",
    year_col="year",
    centre_col="centre_m",
    flag_col="flag",
):
    """Table-level wrapper around interpolate_gaps: applies it per transect
    across a full fit-records table and returns the augmented table.

    interpolate_gaps itself works on one transect's arrays at a time (a
    single centre/flag series); this loops it over every transect, exactly as
    clean_centre_series already does its own per-transect grouping.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per (transect, year) observation.
    transect_id_col, year_col, centre_col, flag_col : str
        Column names, as in clean_centre_series and resolve_dominant_thread.

    Returns
    -------
    pandas.DataFrame
        Copy of df with three columns added: centre_m_filled, gap_filled
        (bool), gap_type ("OCCLUDED_FILL", "FAILED_FILL", or "").
    """
    df = df.copy()
    filled_col = np.full(len(df), np.nan)
    gap_type_col = np.full(len(df), "", dtype=object)

    for tid, grp in df.groupby(transect_id_col):
        grp = grp.sort_values(year_col)
        idx = grp.index
        filled, mask, gtype = interpolate_gaps(
            grp[centre_col].to_numpy(), grp[flag_col].to_numpy()
        )
        filled_col[df.index.get_indexer(idx)] = filled
        gap_type_col[df.index.get_indexer(idx)] = gtype

    df["centre_m_filled"] = filled_col
    df["gap_filled"] = gap_type_col != ""
    df["gap_type"] = gap_type_col

    n_filled = int((gap_type_col != "").sum())
    print(f"interpolate_gaps_table : {n_filled} observations filled "
          f"({(gap_type_col == 'OCCLUDED_FILL').sum()} OCCLUDED, "
          f"{(gap_type_col == 'FAILED_FILL').sum()} FAILED)")
    return df


# ====================================================================
# Pipeline orchestrator
# ====================================================================

def clean_position_series(
    df_fits,
    transect_id_col="transect_id",
    along_valley_col="along_valley_m",
    year_col="year",
    flag_col="flag",
    n_channels_col="n_channels",
    centre_m_col="centre_m",
    sigma_m_col="sigma_m",
    amplitude_col="amplitude",
    mass_col="mass",
    centre_x_col="centre_x",
    centre_y_col="centre_y",
    secondary_centre_m_col="secondary_centre_m",
    secondary_sigma_m_col="secondary_sigma_m",
    secondary_amplitude_col="secondary_amplitude",
    secondary_mass_col="secondary_mass",
    secondary_x_col="secondary_x",
    secondary_y_col="secondary_y",
    run_resolve=True,
    run_clean=True,
    run_gap_fill=True,
    resolve_kwargs=None,
    clean_kwargs=None,
):
    """Full centre-series cleaning pipeline, in the order each step needs the
    one before it.

        1. resolve_dominant_thread   Fix WHICH candidate is correct, for
                                     two-Gaussian fits where the raw mass
                                     criterion picked an unrelated feature
                                     (a separate pond, oxbow, or floodplain
                                     wet patch) over the true channel.
        2. clean_centre_series        Flag and mask remaining position
                                     outliers and implausible year-on-year
                                     jumps, once the series is no longer
                                     contaminated by step 1's failure mode.
        3. interpolate_gaps_table     Fill genuine data gaps (FAILED,
                                     OCCLUDED) by bracketed interpolation.

    Order matters, and running these out of order silently produces worse
    results than running only one of them. clean_centre_series's position
    envelope is the median and MAD of the transect's HIGH/LOW positions: if
    some of those positions are still locked onto a competing feature, the
    reference statistics themselves are contaminated, and the reach may
    wrongly look like a period of genuine channel presence there rather than
    a fitting error, especially where a lock-on persists across several
    consecutive years (SR7/step-rate screen 2 alone does not reliably catch
    this, since a *sustained* lock-on can look like a stable plateau rather
    than a single flagged jump). Resolving thread selection first removes
    that contamination at the source. Gap-filling runs last so that
    interpolated gaps are bracketed by resolved, cleaned, trustworthy values
    on both sides, not by a value that was itself later masked as an outlier.

    Each step is independently optional (run_resolve, run_clean,
    run_gap_fill), so a caller can skip resolve_dominant_thread when x, y
    coordinates are not available, or inspect one step's output before
    deciding whether to proceed to the next, exactly as the individual
    functions can already be called by hand for the same reason. Skipping
    resolve_dominant_thread does not disable clean_centre_series's own
    protections; it simply means clean_centre_series sees the original,
    possibly thread-ambiguous centre_m rather than a resolved one.

    Parameters
    ----------
    df_fits : pandas.DataFrame
        One row per (transect, year) observation, as produced by
        run_parallel_fits. Column names are configurable via the *_col
        arguments; defaults match PyRiverShift's own output, so this
        function works unchanged on any reach using the same naming
        convention, and with renamed columns for any other pipeline that
        produces an equivalent table.
    run_resolve, run_clean, run_gap_fill : bool
        Enable or disable each of the three steps. All default to True.
        Set run_resolve=False if x, y coordinates are unavailable (see
        resolve_dominant_thread's own error message if you are unsure).
    resolve_kwargs, clean_kwargs : dict or None
        Extra keyword arguments forwarded to resolve_dominant_thread and
        clean_centre_series respectively (e.g. spatial_window, pos_mad_k).
        None uses each function's own defaults.

    Returns
    -------
    pandas.DataFrame
        Copy of df_fits with columns added by whichever steps ran:

        From resolve_dominant_thread (if run_resolve):
            centre_m_resolved, sigma_m_resolved, amplitude_resolved,
            centre_x_resolved, centre_y_resolved, resolution_path,
            resolved_flip
        From clean_centre_series (if run_clean), applied to centre_m_resolved
        when step 1 ran, otherwise to the original centre_m:
            position_outlier, step_outlier, centre_m_clean
        From interpolate_gaps_table (if run_gap_fill), applied to
        centre_m_clean when step 2 ran, otherwise to whatever the pipeline
        produced up to that point:
            centre_m_filled, gap_filled, gap_type

        The column actually recommended for downstream use (migration-rate
        regression, plotting) is whichever of centre_m_filled /
        centre_m_clean / centre_m_resolved / centre_m is present, in that
        preference order -- i.e. the output of the LAST step that ran.
    """
    resolve_kwargs = dict(resolve_kwargs or {})
    clean_kwargs = dict(clean_kwargs or {})

    df = df_fits
    working_centre_col = centre_m_col

    if run_resolve:
        df = resolve_dominant_thread(
            df,
            transect_id_col=transect_id_col,
            along_valley_col=along_valley_col,
            year_col=year_col,
            flag_col=flag_col,
            n_channels_col=n_channels_col,
            centre_m_col=centre_m_col,
            sigma_m_col=sigma_m_col,
            amplitude_col=amplitude_col,
            mass_col=mass_col,
            centre_x_col=centre_x_col,
            centre_y_col=centre_y_col,
            secondary_centre_m_col=secondary_centre_m_col,
            secondary_sigma_m_col=secondary_sigma_m_col,
            secondary_amplitude_col=secondary_amplitude_col,
            secondary_mass_col=secondary_mass_col,
            secondary_x_col=secondary_x_col,
            secondary_y_col=secondary_y_col,
            **resolve_kwargs,
        )
        working_centre_col = "centre_m_resolved"

    if run_clean:
        df = clean_centre_series(
            df,
            transect_id_col=transect_id_col,
            year_col=year_col,
            centre_col=working_centre_col,
            flag_col=flag_col,
            **clean_kwargs,
        )
        working_centre_col = "centre_m_clean"

    if run_gap_fill:
        df = interpolate_gaps_table(
            df,
            transect_id_col=transect_id_col,
            year_col=year_col,
            centre_col=working_centre_col,
            flag_col=flag_col,
        )

    return df

