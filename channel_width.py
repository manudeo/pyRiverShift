"""
channel_width.py
===================

Final river-width measurement from year-specific channel-centreline transects.

The workflow is deliberately separated from channel position detection:

1. ``channel_tracker.fit_channel_position`` fits the original valley
   centreline-based transects and returns channel centres.
2. HIGH-quality centres are projected to map coordinates and connected into a
   year-specific channel centreline.
3. New perpendicular transects are generated from that centreline.
4. The water-index data are resampled along those new transects.
5. ``fit_channel_width`` fits a Gaussian with the centre fixed at the detected
   channel centre and reports FWHM plus profile-derived physical width.

This avoids measuring width on the fixed valley transect, which can become
oblique to a migrating/sinuous channel and therefore mixes channel geometry
with the geometry of the valley reference transect.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

from channel_geometry import (
    transect_angle_from_geometry,
    sampling_spacing,
    transect_distances,
    width_half_length,
    build_width_transects_by_year,
)



# ---- Width-fitting primitives (kept in width module by design) ---------

def _zero_crossings_x(x, y):
    """Approximate x-locations where y crosses zero using linear interpolation."""
    xs = []
    for i in range(len(y) - 1):
        y0 = float(y[i])
        y1 = float(y[i + 1])
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue

        if y0 == 0.0:
            xs.append(float(x[i]))
            continue

        if y0 * y1 < 0.0:
            denom = y1 - y0
            if denom == 0.0:
                continue
            t = -y0 / denom
            xs.append(float(x[i] + t * (x[i + 1] - x[i])))
    return xs


def _threshold_crossing_from_centre(x, y, centre_m, level):
    """
    Find left/right level crossings by walking away from centre.
    Returns (x_left, x_right); NaN where not found.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or len(y) != len(x):
        return np.nan, np.nan

    i_c = int(np.argmin(np.abs(x - float(centre_m))))

    x_left = np.nan
    for i in range(i_c - 1, -1, -1):
        y0, y1 = float(y[i]), float(y[i + 1])
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if (y0 - level) * (y1 - level) <= 0.0 and y1 != y0:
            t = (level - y0) / (y1 - y0)
            x_left = float(x[i] + t * (x[i + 1] - x[i]))
            break

    x_right = np.nan
    for i in range(i_c, len(x) - 1):
        y0, y1 = float(y[i]), float(y[i + 1])
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if (y0 - level) * (y1 - level) <= 0.0 and y1 != y0:
            t = (level - y0) / (y1 - y0)
            x_right = float(x[i] + t * (x[i + 1] - x[i]))
            break

    return x_left, x_right


def _physical_width_from_inflections(
    x,
    y,
    centre_m,
    sigma_m,
    amplitude,
    baseline,
    search_nsigma=3.0,
    smooth_alpha=0.2,
    min_points=9,
    fallback_f=0.10,
    smooth_min_pixels=2.5,
    pixel_size=30.0,
):
    """
    Estimate physical width from second-derivative inflection points.

    Primary method: second-derivative (inflection-point) width, with
    inflections chosen closest to centre ± sigma.
    Fallback method: Full Width at Tenth Maximum (FWTM), computed as the
    distance between the two crossings of level = baseline + 0.1 * amplitude
    (i.e. fallback_f = 0.10).  For a pure Gaussian, FWTM = 4.292 * sigma.
    Search is restricted to [centre - search_nsigma*sigma, centre + ...].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    out = {
        "physical_width_m": np.nan,
        "width_asymmetry_m": np.nan,
        "left_width_m": np.nan,
        "right_width_m": np.nan,
        "physical_width_method": "FAILED",
        "physical_width_smooth_m": np.nan,
    }

    if len(x) < 5 or len(y) != len(x):
        return out
    if not (np.isfinite(centre_m) and np.isfinite(sigma_m) and sigma_m > 0):
        return out

    n_sig = float(search_nsigma) if np.isfinite(search_nsigma) and search_nsigma > 0 else 3.0
    x_lo = float(centre_m - n_sig * sigma_m)
    x_hi = float(centre_m + n_sig * sigma_m)

    in_win = np.isfinite(x) & np.isfinite(y) & (x >= x_lo) & (x <= x_hi)
    if int(in_win.sum()) < int(min_points):
        if np.isfinite(amplitude) and np.isfinite(baseline):
            level = float(baseline + float(fallback_f) * float(amplitude))
            xl, xr = _threshold_crossing_from_centre(x, y, centre_m, level)
            if np.isfinite(xl) and np.isfinite(xr) and xr > xl:
                out["physical_width_m"] = float(xr - xl)
                out["width_asymmetry_m"] = float(0.5 * (xl + xr) - centre_m)
                out["left_width_m"]  = float(centre_m - xl)
                out["right_width_m"] = float(xr - centre_m)
                out["physical_width_method"] = "FWTM_FALLBACK"
        return out

    xw = x[in_win]
    yw = y[in_win]
    if len(xw) < 5:
        return out

    dx_local = float(np.nanmedian(np.diff(xw))) if len(xw) > 1 else np.nan
    if not np.isfinite(dx_local) or dx_local <= 0:
        return out

    # Smoothing window, expressed in metres and then converted to samples.
    #
    # The previous form took smooth_alpha * sigma and floored the RESULT at five
    # samples, so the physical length of the window depended on the sampling
    # spacing: five samples is 150 m at 30 m spacing but only 25 m at 5 m
    # spacing.  Measured against a known cross-section, the inflection width
    # held at -15 to -16 percent for spacings of 30, 21, 15, 10 and 7.5 m and
    # then collapsed to -33 percent at 5 m and below, purely from that floor.
    #
    # The window is now a physical length with its own floor, so it no longer
    # changes with the sampling.  smooth_min_pixels * pixel_size sets that
    # floor; 2.5 pixels is 75 m for Landsat, which is five samples at the
    # width-stage spacing of pixel_size / 2 and therefore achievable exactly.
    smooth_len_m = max(max(float(smooth_alpha), 0.05) * float(sigma_m),
                       float(smooth_min_pixels) * float(pixel_size))
    w = _ensure_odd(int(round(smooth_len_m / dx_local)))
    if w < 5:
        w = 5    # SG with polyorder 2 needs five points; the window is then
                 # longer than requested and that is recorded below
    out["physical_width_smooth_m"] = float(w * dx_local)
    if w >= len(yw):
        w = len(yw) if (len(yw) % 2 == 1) else (len(yw) - 1)
    if w < 5:
        if np.isfinite(amplitude) and np.isfinite(baseline):
            level = float(baseline + float(fallback_f) * float(amplitude))
            xl, xr = _threshold_crossing_from_centre(x, y, centre_m, level)
            if np.isfinite(xl) and np.isfinite(xr) and xr > xl:
                out["physical_width_m"] = float(xr - xl)
                out["width_asymmetry_m"] = float(0.5 * (xl + xr) - centre_m)
                out["left_width_m"]  = float(centre_m - xl)
                out["right_width_m"] = float(xr - centre_m)
                out["physical_width_method"] = "FWTM_FALLBACK"
        return out

    ys = savgol_filter(yw, window_length=w, polyorder=2, mode="interp")
    d2 = np.gradient(np.gradient(ys, xw), xw)

    i_c = int(np.argmin(np.abs(xw - float(centre_m))))
    if i_c <= 1 or i_c >= len(xw) - 2:
        return out

    left_x = _zero_crossings_x(xw[:i_c + 1], d2[:i_c + 1])
    right_x = _zero_crossings_x(xw[i_c:], d2[i_c:])

    x_left = np.nan
    x_right = np.nan
    if left_x:
        target_l = float(centre_m - sigma_m)
        x_left = float(min(left_x, key=lambda xx: abs(xx - target_l)))
    if right_x:
        target_r = float(centre_m + sigma_m)
        x_right = float(min(right_x, key=lambda xx: abs(xx - target_r)))

    if (not np.isfinite(x_left) or not np.isfinite(x_right) or x_right <= x_left):
        if np.isfinite(amplitude) and np.isfinite(baseline):
            level = float(baseline + float(fallback_f) * float(amplitude))
            xl, xr = _threshold_crossing_from_centre(x, y, centre_m, level)
            if np.isfinite(xl) and np.isfinite(xr) and xr > xl:
                out["physical_width_m"] = float(xr - xl)
                out["width_asymmetry_m"] = float(0.5 * (xl + xr) - centre_m)
                out["left_width_m"]  = float(centre_m - xl)
                out["right_width_m"] = float(xr - centre_m)
                out["physical_width_method"] = "FWTM_FALLBACK"
        return out

    out["physical_width_m"] = float(x_right - x_left)
    out["width_asymmetry_m"] = float(0.5 * (x_left + x_right) - centre_m)
    # Half-widths measured from the fitted centre outwards.  The centre is the
    # wetness maximum, so these are the distances to each bank from the wettest
    # (deepest) point and are unequal at asymmetric sections.
    out["left_width_m"]  = float(centre_m - x_left)
    out["right_width_m"] = float(x_right - centre_m)
    out["physical_width_method"] = "INFLECTION"
    return out


# ====================================================================


def _gaussian_1d(x, amplitude, centre, sigma, baseline):
    """Single 1-D Gaussian."""
    return baseline + amplitude * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def _ensure_odd(n):
    """Return n coerced to a positive odd integer."""
    n = int(max(1, n))
    return n if n % 2 else n + 1


def fit_channel_width(
    dists_m,
    index_vals,
    centre_m,
    index_type="NDWI",
    pixel_size=30.0,
    transect_angle_deg=None,
    min_amplitude=0.10,
    max_sigma_m=750.0,
    min_r2=0.30,
    min_fwhm_samples_high=2.0,
    psf_support_m=None,
    physical_width_search_nsigma=3.0,
    physical_width_smooth_alpha=0.2,
    physical_width_min_points=9,
    physical_width_fallback_f=0.10,
    physical_width_smooth_min_pixels=2.5,
    local_r2_window_k=2.5,
    local_r2_min_samples=7,
    ndvi_vals=None,
    ndvi_canopy_thresh=0.35,
    occlusion_thresh=-0.1,
    canopy_frac_thresh=0.40,
    canopy_edge_margin_px=1.0,
    canopy_edge_margin_frac=0.6,
):
    """Fit the channel width on a centreline-derived transect.

    ``centre_m`` is fixed to the independently accepted HIGH position.
    The width fit estimates amplitude, sigma and baseline only.

    The function does not re-estimate channel position. Thus positional and
    width uncertainty remain conceptually separate.

    Canopy occlusion (ndvi_vals, ndvi_canopy_thresh, occlusion_thresh,
    canopy_frac_thresh) mirrors fit_channel_position's mechanism but is not a
    copy of it: canopy_frac here is weighted toward the fitted BANK
    locations (the physical-width inflection points), not the channel
    centre. Position's centre-weighted canopy_frac asks whether the
    channel's core signal is masked; a canopy overhanging just the margins
    -- a common riparian pattern -- would bias a width measurement without
    ever registering there, since the centre itself can be perfectly clear
    while both banks sit under cover. Width needs its own, independently
    computed check for exactly that reason, not a value inherited from the
    position stage: a transect can be HIGH at the position stage (clear
    centre) and still have its width compromised by occlusion the position
    stage never had a reason to see.

    canopy_edge_margin_px, canopy_edge_margin_frac : float
        left_width_m/right_width_m (the inflection points the search is
        centred on) systematically UNDERESTIMATE the true bank distance,
        because they inherit both the sensor PSF/pixel-footprint blur and
        the inflection-detection algorithm's own truncation. Measured
        directly against the forward model (Landsat PSF, 30 m pixels,
        noise_sd=0.03): the bias is near zero AT the resolution limit
        (fitted width ~= one pixel) and grows roughly linearly above it,
        median slope 0.6, reaching ~0.9 pixels of bias at FWHM=200 m and
        ~1.6 pixels at FWHM=350 m. A first version of this margin used a
        flat fraction of the fitted width with no offset; checked against
        the same measurement, it over-shifted narrow channels where the
        true bias is near zero or slightly negative, making detection
        WORSE there while helping wide channels -- the offset below is
        what fixes that direction error, not just the coefficient. The
        search centre is shifted outward, beyond the fitted inflection
        point, by max(0, canopy_edge_margin_frac * (left_or_right_width_m
        - canopy_edge_margin_px * dx_eff)): zero margin at or below the
        resolution scale, growing proportionally above it. These are
        reasonable, measured-but-not-universal defaults from one synthetic
        sensor/noise configuration, not a physical constant; recalibrate
        against real NDVI ground truth for a given reach if available. A
        check centred exactly on the fitted point spends part of its
        reach looking toward the channel, where canopy is irrelevant,
        instead of toward the true margin where it actually matters --
        this shift corrects that direction, it does not just widen the
        search indiscriminately.
    """
    out = dict(
        width_fit_flag="FAILED",
        width_fit_reason="FAILED",
        width_centre_m=float(centre_m),
        width_amplitude=np.nan,
        width_sigma_m=np.nan,
        width_fwhm_m=np.nan,
        width_physical_m=np.nan,
        width_asymmetry_m=np.nan,
        width_left_m=np.nan,
        width_right_m=np.nan,
        width_r2=np.nan,
        width_local_r2=np.nan,
        width_local_r2_n=0,
        width_baseline=np.nan,
        width_noise_std=np.nan,
        width_snr=np.nan,
        width_physical_method="FAILED",
        canopy_frac=np.nan,
        ndvi_peak=np.nan,
    )

    x = np.asarray(dists_m, dtype=float)
    y = np.asarray(index_vals, dtype=float)
    nv = np.asarray(ndvi_vals, dtype=float) if ndvi_vals is not None else None
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if nv is not None:
        nv = nv[mask] if len(nv) == len(mask) else None

    if len(x) < 6 or not np.isfinite(centre_m):
        out["width_fit_reason"] = "INSUFFICIENT_DATA"
        return out

    order = np.argsort(x)
    x, y = x[order], y[order]
    if nv is not None:
        nv = nv[order]

    if centre_m < x[0] or centre_m > x[-1]:
        out["width_fit_reason"] = "CENTRE_OUTSIDE_TRANSECT"
        return out

    base = float(np.median(y))
    mad = float(np.median(np.abs(y - base)))
    mad_floor = 0.05 if str(index_type).upper() == "AWEI" else 0.01
    mad = max(mad, mad_floor)

    amp_max = 2.5 if str(index_type).upper() == "AWEI" else 1.0
    amp0 = max(float(np.max(y) - base), min_amplitude)
    amp0 = min(amp0, amp_max * 0.95)

    dx = float(np.nanmedian(np.diff(x))) if len(x) > 1 else float(pixel_size)

    dx_grid = float(pixel_size)
    if transect_angle_deg is not None and np.isfinite(transect_angle_deg):
        theta = np.deg2rad(float(transect_angle_deg))
        denom = abs(np.cos(theta)) + abs(np.sin(theta))
        if denom > 0:
            dx_grid = float(pixel_size) / denom

    dx_psf = (
        float(psf_support_m)
        if psf_support_m is not None
        and np.isfinite(psf_support_m)
        and psf_support_m > 0
        else 0.0
    )
    dx_eff = max(dx, dx_grid, dx_psf)
    sigma_lb = max(0.25 * dx_eff, 1.0)

    half_level = base + 0.5 * max(amp0, 1e-6)

    # Estimate initial sigma from the contiguous half-height region containing
    # the fixed centre, rather than from unrelated peaks elsewhere on the line.
    i_c = int(np.argmin(np.abs(x - float(centre_m))))
    if y[i_c] >= half_level:
        left = i_c
        while left > 0 and y[left - 1] >= half_level:
            left -= 1
        right = i_c
        while right < len(y) - 1 and y[right + 1] >= half_level:
            right += 1

        sigma0 = (
            (x[right] - x[left]) / 2.355
            if right > left else dx_eff
        )
    else:
        sigma0 = dx_eff

    sigma0 = float(np.clip(sigma0, sigma_lb, max_sigma_m))

    amp_lb = max(float(min_amplitude), 0.001)
    if amp_lb >= amp_max or max_sigma_m <= sigma_lb:
        out["width_fit_reason"] = "INVALID_FIT_BOUNDS"
        return out

    bounds = (
        [amp_lb, sigma_lb, base - 3.0 * mad],
        [amp_max, max_sigma_m, base + 3.0 * mad],
    )

    p0 = np.clip(
        np.asarray([amp0, sigma0, base], dtype=float),
        np.asarray(bounds[0], dtype=float),
        np.asarray(bounds[1], dtype=float),
    )

    def _fixed_centre(xx, amp, sigma, baseline):
        return _gaussian_1d(
            xx, amp, float(centre_m), sigma, baseline
        )

    try:
        popt, _ = curve_fit(
            _fixed_centre,
            x,
            y,
            p0=p0,
            bounds=bounds,
            maxfev=4000,
        )
    except (RuntimeError, ValueError):
        out["width_fit_reason"] = "CONVERGENCE_FAILED"
        return out

    amp, sig, baseline = map(float, popt)
    pred = _fixed_centre(x, *popt)
    residuals = y - pred
    rss = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - rss / ss_tot) if ss_tot > 0 else np.nan
    noise = (
        float(np.std(residuals, ddof=1))
        if len(residuals) > 1 else np.nan
    )
    snr = (
        float(amp / noise)
        if np.isfinite(noise) and noise > 0 else np.nan
    )

    phys = _physical_width_from_inflections(
        x=x,
        y=y,
        centre_m=float(centre_m),
        sigma_m=sig,
        amplitude=amp,
        baseline=baseline,
        search_nsigma=physical_width_search_nsigma,
        smooth_alpha=physical_width_smooth_alpha,
        min_points=physical_width_min_points,
        fallback_f=physical_width_fallback_f,
        smooth_min_pixels=physical_width_smooth_min_pixels,
        pixel_size=pixel_size,
    )

    # Local R2 for the width stage.  The position stage gates on a window set by
    # max_sigma_m; here the transect half-length is already scaled to the
    # channel, so the window is scaled to the FITTED sigma instead and therefore
    # follows the channel at hand.  A wide floodplain, or a clipping polygon
    # that fails to bite, no longer drags the fit quality down through structure
    # far from the bank.
    _lw = np.abs(x - float(centre_m)) <= float(local_r2_window_k) * sig
    if int(_lw.sum()) >= int(local_r2_min_samples):
        _yl = y[_lw]
        _fl = _fixed_centre(x[_lw], amp, sig, baseline)
        _sst = float(np.sum((_yl - np.mean(_yl)) ** 2))
        local_r2 = (1.0 - float(np.sum((_yl - _fl) ** 2)) / _sst) if _sst > 0 else np.nan
    else:
        local_r2 = np.nan
    out["width_local_r2"] = local_r2
    out["width_local_r2_n"] = int(_lw.sum())
    r2_gate = local_r2 if np.isfinite(local_r2) else r2

    # Bank-weighted canopy occlusion.  Weighted toward the LEFT and RIGHT
    # inflection locations (phys["left_width_m"]/["right_width_m"], i.e.
    # centre -/+ that distance), not the channel centre -- see the
    # docstring for why a centre-weighted check would miss exactly the
    # occlusion pattern that matters for a width measurement.  Falls back
    # to the fitted sigma as the bump scale on either side when an
    # inflection point was not resolved (phys width NaN), so the check
    # still runs, just centred on the generic +-1 sigma bank estimate.
    canopy_frac = np.nan
    ndvi_peak = np.nan
    if nv is not None and len(nv) == len(x):
        lw = phys.get("left_width_m", np.nan)
        rw = phys.get("right_width_m", np.nan)
        lw = lw if np.isfinite(lw) and lw > 0 else sig
        rw = rw if np.isfinite(rw) and rw > 0 else sig
        # Shift the search centre OUTWARD from the fitted inflection point,
        # since that point underestimates the true bank distance (see the
        # canopy_edge_margin_px/_frac docstring entry above); a check
        # centred exactly on the fitted point wastes half its reach looking
        # back toward the channel instead of toward the true margin.
        margin_l = max(0.0, canopy_edge_margin_frac * (lw - canopy_edge_margin_px * dx_eff))
        margin_r = max(0.0, canopy_edge_margin_frac * (rw - canopy_edge_margin_px * dx_eff))
        lw_search = lw + margin_l
        rw_search = rw + margin_r
        d = x - float(centre_m)
        bump_sigma_l = max(0.5 * lw, dx_eff)
        bump_sigma_r = max(0.5 * rw, dx_eff)
        w_left = np.exp(-0.5 * ((d + lw_search) / bump_sigma_l) ** 2)
        w_right = np.exp(-0.5 * ((d - rw_search) / bump_sigma_r) ** 2)
        weights = w_left + w_right
        is_canopy = (nv >= ndvi_canopy_thresh) & (y <= occlusion_thresh)
        w_sum = float(weights.sum())
        canopy_frac = float((weights * is_canopy).sum() / w_sum) if w_sum > 0 else np.nan
        bank_zone = (np.abs(d + lw_search) < bump_sigma_l) | (np.abs(d - rw_search) < bump_sigma_r)
        if bank_zone.any():
            ndvi_peak = float(nv[bank_zone].max())
    out["canopy_frac"] = canopy_frac
    out["ndvi_peak"] = ndvi_peak

    occluded = np.isfinite(canopy_frac) and canopy_frac >= canopy_frac_thresh

    high = (
        not occluded
        and np.isfinite(r2_gate)
        and r2_gate >= min_r2
        and amp >= min_amplitude
        and np.isfinite(snr)
        and snr >= 2.0
        and sig >= (min_fwhm_samples_high * dx_eff / 2.355)
        and sig <= max_sigma_m
    )

    out.update({
        "width_fit_flag": "OCCLUDED" if occluded else ("HIGH" if high else "LOW"),
        "width_fit_reason": "OCCLUDED" if occluded else ("" if high else "LOW_FIT"),
        "width_amplitude": amp,
        "width_sigma_m": sig,
        "width_fwhm_m": 2.355 * sig,
        "width_physical_m": phys["physical_width_m"],
        "width_asymmetry_m": phys["width_asymmetry_m"],
        "width_left_m": phys["left_width_m"],
        "width_right_m": phys["right_width_m"],
        "width_r2": r2,
        "width_baseline": baseline,
        "width_noise_std": noise,
        "width_snr": snr,
        "width_physical_method": phys["physical_width_method"],
        "physical_width_smooth_m": phys.get("physical_width_smooth_m", np.nan),
    })
    return out

def compute_width_for_high_positions(
    position_df,
    valley_transects_gdf,
    clip_poly,
    ds,
    years,
    half_length,
    spacing_m=10.0,
    tangent_half_span_m=5.0,
    ndwi_var="NDWI",
    ndvi_var=None,
    x_dim="x",
    y_dim="y",
    max_workers=None,
    use_shared_memory=True,
    cache_path=None,
    resample="bilinear",
    fit_kwargs=None,
):
    """Complete HIGH-centre -> width-transect -> sampling -> width-fit pipeline.

    The extraction and fitting engines are the user's existing parallel
    implementations:

    ``transect_sampler.extract_transect_profiles``
        parallel bilinear/nearest raster sampling, with optional shared memory.

    ``parallel_fits_clean.run_parallel_width_fits``
        parallel fixed-centre Gaussian width fitting.

    This function only orchestrates geometry between those two stages.
    """
    from transect_sampler import extract_transect_profiles
    from parallel_fits import run_parallel_width_fits

    if fit_kwargs is None:
        fit_kwargs = {}

    width_transects = build_width_transects_by_year(
        position_df=position_df,
        valley_transects_gdf=valley_transects_gdf,
        clip_poly=clip_poly,
        half_length=half_length,
        tangent_half_span_m=tangent_half_span_m,
    )

    if width_transects.empty:
        return width_transects

    years = np.asarray(years)

    # Every year-specific transect has a unique ID, so the supplied sampler's
    # dictionary output can safely contain all years simultaneously.
    x_arrays = {
        tid: np.arange(
            0.0,
            float(geom.length) + 0.5 * float(spacing_m),
            float(spacing_m),
        )
        for tid, geom in zip(
            width_transects["transect_id"],
            width_transects.geometry,
        )
    }

    ndwi_profiles, ndvi_profiles = extract_transect_profiles(
        ds=ds,
        transects=width_transects,
        x_arrays=x_arrays,
        years=years,
        transect_id_col="transect_id",
        ndwi_var=ndwi_var,
        ndvi_var=ndvi_var,
        x_dim=x_dim,
        y_dim=y_dim,
        max_workers=max_workers,
        use_shared_memory=use_shared_memory,
        cache_path=cache_path,
        resample=resample,
    )

    records = run_parallel_width_fits(
        transects=width_transects,
        years_arr=years,
        x_arrays=x_arrays,
        ndwi_profiles=ndwi_profiles,
        ndvi_profiles=ndvi_profiles,
        FIT_PARAMS=fit_kwargs,
        max_workers=max_workers,
    )

    return gpd.GeoDataFrame(
        records,
        geometry="geometry",
        crs=valley_transects_gdf.crs,
    )
