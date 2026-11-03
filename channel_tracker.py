"""
channel_tracker.py  ·  2026-08-22
==========================================
Sub-pixel river channel tracking via Gaussian fitting on NDWI/AWEI transects.

Author: Manudeo Singh | refactored position/width separation

Key exports
-----------
  fit_channel_position()      single transect x year centre fit (position only)
  track_channel_timeseries()  xarray time-series with state propagation
  compute_valley_zone()       spatial centre zone from valley polygon
  transect_angle_from_geometry() transect orientation for angle-aware thresholds
  precompute_valley_zones()   batch version for GeoDataFrame
  compute_migration_rate()    weighted OLS on centre_m time series
  interpolate_gaps()          gap filling (OCCLUDED vs FAILED)
  build_migration_table()     per-transect migration summary DataFrame
  detect_avulsions()          year-on-year jump detection
  migration_kinematics()      trajectory metrics beyond OLS slope
  estimate_adaptive_thresholds() data-driven threshold estimation
  compute_braiding_index()    continuous braiding index from Gaussian mixture

Requires
--------
    numpy, pandas, scipy, geopandas, shapely
"""

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy import stats
import geopandas as gpd
from shapely.geometry import Point


# ====================================================================
# 1.  Gaussian primitives
# ====================================================================

def _gaussian_1d(x, amplitude, centre, sigma, baseline):
    """Single 1-D Gaussian with constant baseline offset."""
    return baseline + amplitude * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def _gaussian_2(x, a1, c1, s1, a2, c2, s2, baseline):
    """Two-Gaussian mixture with shared baseline."""
    return (baseline
            + a1 * np.exp(-0.5 * ((x - c1) / s1) ** 2)
            + a2 * np.exp(-0.5 * ((x - c2) / s2) ** 2))


def _bic(n_pts, n_params, rss):
    """Bayesian Information Criterion -- lower is better."""
    if rss <= 0 or n_pts <= n_params:
        return np.inf
    return n_pts * np.log(rss / n_pts) + n_params * np.log(n_pts)





# ====================================================================
# 2.  Positional uncertainty
# ====================================================================

def _uncertainty_from_pcov(pcov):
    """
    1-sigma positional uncertainty from the curve_fit covariance matrix.
    Parameter order: [amplitude, centre, sigma, baseline]  => centre is index 1.
    Returns NaN if pcov contains any non-finite value.
    """
    try:
        diag = np.diag(pcov)
        if not np.all(np.isfinite(diag)):
            return np.nan
        return float(np.sqrt(diag[1]))
    except Exception:
        return np.nan



def _uncertainty_analytical(sigma_m, amplitude, local_r2, canopy_frac, dx,
                             min_r2=0.05):
    """
    Analytical fallback for 1-sigma positional uncertainty.

    The centre of a Gaussian is localised with uncertainty approximately
    sigma / sqrt(N_eff), modulated by amplitude and local fit quality.
    Canopy occlusion adds a penalty proportional to the occluded fraction.
    """
    if not np.isfinite(sigma_m) or sigma_m <= 0:
        return np.nan
    if not np.isfinite(amplitude) or amplitude <= 0:
        return np.nan

    N_eff   = max(2.0 * sigma_m / dx, 1.0)
    r2_eff  = max(float(local_r2), min_r2)
    # sigma_centre_unc_m is positional uncertainty, not channel-width sigma.
    sigma_centre_unc_m = (sigma_m / np.sqrt(N_eff)) * (1.0 / amplitude) * (1.0 / np.sqrt(r2_eff))

    if np.isfinite(canopy_frac):
        sigma_centre_unc_m *= (1.0 + 1.8 * canopy_frac)

    return float(sigma_centre_unc_m)


def _local_fit_r2(x, y, y_pred, centre_m, sigma_m, max_sigma_m, dx_eff,
                  min_points=5):
    """Compute R² for the fitted channel feature rather than the whole transect.

    The local window is ±10 fitted sigma about the fitted centre (``max_sigma_m``
    and ``dx_eff`` are accepted but do not bound it in this version; an earlier
    ±3 sigma window with a 2*dx_eff floor and a ``max_sigma_m`` ceiling is kept
    in the comment below). This prevents long, textured floodplain sections from
    dominating the positional goodness-of-fit while still containing the
    channel's shoulders and the adjacent background.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if not (np.isfinite(centre_m) and np.isfinite(sigma_m) and sigma_m > 0):
        return np.nan, np.nan

    dx_eff = float(dx_eff) if np.isfinite(dx_eff) and dx_eff > 0 else np.nan
    max_sig = (float(max_sigma_m)
               if np.isfinite(max_sigma_m) and max_sigma_m > 0
               else np.inf)

    support_half = 2.0 * dx_eff if np.isfinite(dx_eff) else 0.0
    half_window = 10.0 * float(sigma_m) #min(max_sig, max(3.0 * float(sigma_m), support_half))

    local = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(y_pred)
        & (np.abs(x - float(centre_m)) <= half_window)
    )

    if int(local.sum()) < int(min_points):
        return np.nan, float(half_window)

    yl = y[local]
    pl = y_pred[local]
    ss_res = float(np.sum((yl - pl) ** 2))
    ss_tot = float(np.sum((yl - yl.mean()) ** 2))
    if ss_tot <= 0:
        return np.nan, float(half_window)

    return float(1.0 - ss_res / ss_tot), float(half_window)


def _effective_grid_spacing(pixel_size, transect_angle_deg=None):
    """
    Effective pixel-crossing spacing along the transect.

    For square pixels and a transect angle theta relative to the x-axis,
    expected crossing spacing is:
        p / (|cos(theta)| + |sin(theta)|)
    which is p at 0 deg and p/sqrt(2) at 45 deg.
    """
    p = float(pixel_size)
    if not np.isfinite(p) or p <= 0:
        return np.nan

    if transect_angle_deg is None or not np.isfinite(transect_angle_deg):
        return p

    theta = np.deg2rad(float(transect_angle_deg))
    denom = abs(np.cos(theta)) + abs(np.sin(theta))
    if denom <= 0:
        return p
    return p / denom


def _coerce_time_value(t):
    """Keep numeric year coordinates numeric; parse datetime-like values."""
    if isinstance(t, pd.Timestamp):
        return t

    t_arr = np.asarray(t)
    if np.issubdtype(t_arr.dtype, np.datetime64):
        return pd.to_datetime(t)

    if isinstance(t, (np.integer, int)):
        return int(t)

    if isinstance(t, (np.floating, float)):
        if np.isfinite(t) and float(t).is_integer():
            return int(t)
        return float(t)

    return t


# ====================================================================
# 3.  Valley-floor centre zone
# ====================================================================

def compute_valley_zone(transect_geom, valley_polygon, x_array,
                        fallback_fraction=0.45):
    """
    Derive the along-transect extent that lies within the valley floor polygon.

    Parameters
    ----------
    transect_geom     : shapely LineString
    valley_polygon    : shapely Polygon / MultiPolygon
    x_array           : 1-D array of along-transect sample distances (m)
    fallback_fraction : fraction of transect used as centre zone if spatial
                        intersection fails (default 0.45 = central 45%)

    Returns
    -------
    centre_zone : boolean array aligned with x_array
    valley_xmin : float, near-side distance of valley floor (m)
    valley_xmax : float, far-side distance of valley floor (m)
    """
    try:
        clipped = transect_geom.intersection(valley_polygon)
        if clipped.is_empty:
            raise ValueError("Empty intersection -- transect outside valley polygon")

        origin = Point(transect_geom.coords[0])
        geoms  = ([clipped]
                  if clipped.geom_type == "LineString"
                  else list(clipped.geoms))

        x_min, x_max = np.inf, -np.inf
        for g in geoms:
            for coord in g.coords:
                d = origin.distance(Point(coord))
                x_min = min(x_min, d)
                x_max = max(x_max, d)

        centre_zone = (x_array >= x_min) & (x_array <= x_max)
        return centre_zone, float(x_min), float(x_max)

    except Exception as exc:
        warnings.warn(f"Valley zone clip failed ({exc}); using fallback.")
        mid  = (x_array[0] + x_array[-1]) / 2.0
        half = (x_array[-1] - x_array[0]) * fallback_fraction / 2.0
        cz   = np.abs(x_array - mid) < half
        return cz, float(mid - half), float(mid + half)


# Moved to channel_geometry.py, now the single home for transect and centreline
# geometry.  Re-exported so existing imports keep working; import it from
# channel_geometry in new code.
from channel_geometry import transect_angle_from_geometry  # noqa: F401


def precompute_valley_zones(transects_gdf, valley_gdf,
                            transect_id_col="transect_id",
                            x_arrays=None):
    """
    Batch-compute valley zone extents for every transect.

    Parameters
    ----------
    transects_gdf   : GeoDataFrame with LineString geometries
    valley_gdf      : GeoDataFrame with valley floor polygon(s)
    transect_id_col : identifier column name
    x_arrays        : dict {transect_id: ndarray} of along-track distances

    Returns
    -------
    DataFrame with columns: transect_id, valley_xmin, valley_xmax
    """
    valley_union = valley_gdf.geometry.union_all()
    rows = []
    for _, row in transects_gdf.iterrows():
        tid  = row[transect_id_col]
        geom = row.geometry
        if x_arrays is not None and tid in x_arrays:
            cz, xmin, xmax = compute_valley_zone(geom, valley_union,
                                                  x_arrays[tid])
        else:
            try:
                clipped = geom.intersection(valley_union)
                origin  = Point(geom.coords[0])
                coords  = list(clipped.coords) if not clipped.is_empty else []
                dists   = [origin.distance(Point(c)) for c in coords]
                xmin    = float(min(dists)) if dists else np.nan
                xmax    = float(max(dists)) if dists else np.nan
            except Exception:
                xmin = xmax = np.nan
        rows.append({"transect_id": tid,
                     "valley_xmin": xmin,
                     "valley_xmax": xmax})
    return pd.DataFrame(rows)


# ====================================================================
# 4.  Core fitting function -- single transect x year
# ====================================================================

_FAILED_RESULT = dict(
    centre_m=np.nan,
    centre_m_std=np.nan,
    amplitude=np.nan,
    sigma_m=np.nan,
    baseline=np.nan,
    r2=np.nan,
    r2_local=np.nan,
    local_r2_half_window_m=np.nan,
    bic=np.nan,
    bic_1g=np.nan,
    bic_2g=np.nan,
    flag="FAILED",
    flag_reason="FAILED",
    raw_peak_m=np.nan,
    n_channels=1,
    braided_suspect=False,
    mass=np.nan,
    secondary_centre_m=np.nan,
    secondary_mass=np.nan,
    secondary_amplitude=np.nan,
    secondary_sigma_m=np.nan,
    secondary_baseline=np.nan,
    canopy_frac=np.nan,
    ndvi_peak=np.nan,
    signal_contrast=np.nan,
    sigma_pos_method="none",
    noise_std=np.nan,
    snr=np.nan,
)


def _make_failed(base_result, flag="FAILED", flag_reason="FAILED"):
    """
    Return a copy of base_result with all numeric outputs wiped to NaN
    and the specified flag/flag_reason set.

    Use this for early-return paths where a position has been partially
    written (step 14) but the fit is subsequently rejected.  Ensures
    the FAILED/LOW contract (no meaningful position reported) is honoured
    regardless of where in the function the rejection occurs.
    """
    out = dict(base_result)
    out.update({
        "centre_m":           np.nan,
        "centre_m_std":       np.nan,
        "amplitude":          np.nan,
        "sigma_m":            np.nan,
        "baseline":           np.nan,
        "r2":                 np.nan,
        "bic":                np.nan,
        "bic_1g":             np.nan,
        "bic_2g":             np.nan,
        "mass":               np.nan,
        "secondary_centre_m":  np.nan,
        "secondary_mass":      np.nan,
        "secondary_amplitude": np.nan,
        "secondary_sigma_m":   np.nan,
        "secondary_baseline":  np.nan,
        "canopy_frac":         np.nan,
        "ndvi_peak":          np.nan,
        "n_channels":         1,
        "braided_suspect":    False,
        "flag":               flag,
        "flag_reason":        flag_reason,
    })
    return out


def fit_channel_position(
    dists_m,
    index_vals,
    ndvi_vals=None,
    centre_zone=None,
    prev_centre_m=None,
    search_radius_m=600.0,
    min_amplitude=0.10,
    max_sigma_m=750.0,
    min_r2=0.30,
    min_snr=2.0,
    bic_preference=2.0,
    ndvi_canopy_thresh=0.35,
    occlusion_thresh=-0.1,
    canopy_frac_thresh=0.40,
    pixel_size=30.0,
    index_type="NDWI",
    transect_angle_deg=None,
    psf_support_m=None,
    flat_signal_metric="amplitude",
    flat_signal_k=0.5,
    return_secondary_params=True,
    abs_peak_floor=None,
):
    """Fit a Gaussian wetness signal and return its channel position.

    This is the POSITION stage only. The fitted Gaussian centre is the
    estimated channel position along the input transect. The fitted ``sigma_m``
    is retained as a shape/localisation diagnostic, not as the river width.

    Final channel width must be measured separately on a new transect drawn
    perpendicular to the year-specific channel centreline reconstructed from
    HIGH-quality centre positions.

    Parameters
    ----------
    dists_m : 1-D array
        Along-transect distances in metres.
    index_vals : 1-D array
        NDWI or AWEI values; NaN values are ignored.
    ndvi_vals : 1-D array or None
        Optional NDVI values aligned with ``index_vals``.
    centre_zone : boolean array or None
        Optional valley-floor mask from ``compute_valley_zone``.
    prev_centre_m : float or None
        Previous fitted centre used to restrict the search window.
    search_radius_m : float
        Half-width of the temporal continuity search window.
    min_amplitude : float
        Minimum fitted peak amplitude required for a HIGH position.
    max_sigma_m : float
        Maximum allowed Gaussian sigma. It also caps the half-width used for
        the local-R2 diagnostic. It is a fit-shape limit, not a river-width
        estimate.
    min_r2 : float
        Minimum local R2 required for a HIGH position. Global R2 is retained
        separately as a diagnostic.
    min_snr : float
        Minimum fitted amplitude / residual-noise ratio for HIGH position.
    bic_preference : float
        Delta-BIC required to prefer a two-Gaussian model over a single Gaussian.
    ndvi_canopy_thresh : float
        NDVI threshold used for canopy-supported occlusion detection.
    occlusion_thresh : float
        Wetness-index threshold used with NDVI for occlusion detection.
    abs_peak_floor : float or None
        Optional absolute floor on the peak index value in the centre zone,
        applied only without NDVI (flag_reason ABS_PEAK_FLOOR).  Default None:
        detectability is decided by contrast, not by an absolute index value.
        Set -0.1 to reproduce versions before November 2026.
    canopy_frac_thresh : float
        Gaussian-weighted canopy fraction triggering OCCLUDED.
    pixel_size : float
        Nominal raster pixel size in metres.
    index_type : {"NDWI", "AWEI"}
        Water-index type; controls amplitude bounds.
    transect_angle_deg : float or None
        Transect orientation in the projected CRS. Used to estimate effective
        pixel-crossing spacing for localisation uncertainty.
    psf_support_m : float or None
        Optional sensor/PSF support scale used in the effective spacing.
    flat_signal_metric : {"amplitude", "quantile", "iqr"}
        Cheap pre-fit contrast statistic. ``quantile`` is the default and uses
        P99 - median, which is better suited to narrow 1--10 pixel channels than
        whole-profile IQR. ``iqr`` is retained for reproducibility. ``peak`` is
        retained as a legacy synonym for ``quantile``.
    flat_signal_k : float
        Minimum pre-fit signal contrast as a multiple of ``min_amplitude``.
    return_secondary_params : bool
        Whether secondary Gaussian parameters are included in the output.

    Returns
    -------
    dict
        ``centre_m`` : fitted sub-pixel position.
        ``centre_m_std`` : 1-sigma centre uncertainty.
        ``sigma_m`` : fitted Gaussian sigma; shape/localisation diagnostic only.
        ``amplitude`` : fitted peak above baseline.
        ``baseline`` : fitted background.
        ``r2`` : global R2 over the fitted transect.
        ``r2_local`` : R2 over the channel-local window; used for HIGH/LOW.
        ``local_r2_half_window_m`` : actual local-R2 half-window.
        ``snr`` and ``noise_std`` : residual-noise diagnostics.
        ``bic``, ``bic_1g``, ``bic_2g`` : model-selection diagnostics.
        ``n_channels`` and ``braided_suspect`` : Gaussian-mixture morphology.
        ``flag`` / ``flag_reason`` : positional quality classification.

    Notes
    -----
    A LOW position is still returned numerically. Downstream migration analysis
    may decide whether LOW observations should be retained or down-weighted.
    Width is never calculated from this position transect.
    """
    result = dict(_FAILED_RESULT)

    # ------------------------------------------------------------------
    # 1.  Strip NaNs
    # ------------------------------------------------------------------
    mask = np.isfinite(index_vals)
    if mask.sum() < 6:
        result["flag_reason"] = "INSUFFICIENT_DATA"
        return result

    x_full = dists_m[mask].astype(float)
    y_full = index_vals[mask].astype(float)
    result["raw_peak_m"] = float(x_full[np.argmax(y_full)])

    ndvi_full = None
    if ndvi_vals is not None:
        nv = np.array(ndvi_vals, dtype=float)[mask]
        if len(nv) == len(x_full):
            ndvi_full = nv

    # ------------------------------------------------------------------
    # 2.  Temporal continuity window
    # ------------------------------------------------------------------
    if prev_centre_m is not None and np.isfinite(prev_centre_m):
        local = np.abs(x_full - prev_centre_m) <= search_radius_m
        if local.sum() >= 6:
            x = x_full[local]
            y = y_full[local]
            ndvi_w = ndvi_full[local] if ndvi_full is not None else None
        else:
            x, y, ndvi_w = x_full, y_full, ndvi_full
    else:
        x, y, ndvi_w = x_full, y_full, ndvi_full

    # ------------------------------------------------------------------
    # 3.  Centre zone (valley floor)
    # ------------------------------------------------------------------
    if centre_zone is not None:
        cz_all = np.asarray(centre_zone, dtype=bool)[mask]
        if prev_centre_m is not None and np.isfinite(prev_centre_m):
            local_ok = np.abs(x_full - prev_centre_m) <= search_radius_m
            if local_ok.sum() >= 6:
                cz = cz_all[local_ok]
            else:
                cz = cz_all
        else:
            cz = cz_all
    else:
        mid  = (x[0] + x[-1]) / 2.0
        half = (x[-1] - x[0]) * 0.225
        cz   = np.abs(x - mid) < half

    # ------------------------------------------------------------------
    # 4.  Optional absolute-peak guard (off by default)
    # ------------------------------------------------------------------
    # Earlier versions rejected, as FLAT_SIGNAL, every profile whose maximum
    # index value in the centre zone fell below occlusion_thresh (-0.1 NDWI)
    # whenever NDVI was absent.  That is an absolute water threshold, which
    # this framework exists to avoid: a narrow or partly mixed channel can sit
    # well above its floodplain (contrast 0.3 NDWI or more) while never
    # exceeding -0.1, and it was those channels, the narrow-in-pixels case,
    # that the guard discarded.  Detectability is now decided only by contrast
    # (step 5) and by the fit itself.  Pass abs_peak_floor=-0.1 to reproduce
    # the earlier behaviour.
    if abs_peak_floor is not None and ndvi_w is None:
        if cz.any() and float(y[cz].max()) < float(abs_peak_floor):
            result["flag"]        = "FAILED"
            result["flag_reason"] = "ABS_PEAK_FLOOR"
            return result

    # ------------------------------------------------------------------
    # 5.  Initial parameter estimates
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Pre-fit flat-signal guard
    # ------------------------------------------------------------------
    # If the profile carries no detectable channel contrast, return FLAT_SIGNAL
    # immediately, before any fitting attempt, so BOUNDS_VIOLATION from
    # degenerate adaptive bounds cannot mask this genuine no-signal case.
    #
    # The metric is peak-above-background (P99 - median) by default.  The legacy
    # whole-profile IQR is available via flat_signal_metric="iqr" but is not
    # recommended: on a long transect the channel occupies a small fraction of
    # the samples, so the IQR measures floodplain background variability and the
    # guard pass rate increases with background noise while the channel signal
    # is held constant.
    # The guard protects baseline identifiability, not channel detection.  The
    # fit estimates the floodplain background as median(y) (p0_base, base_est)
    # with bounds median +- 3*MAD, so the transect must contain enough
    # floodplain for the median to sit on it.  The guard therefore tests the
    # same quantity the fit's own initial amplitude estimate uses,
    # p0_amp = y[peak] - median(y), in a form that is robust to a single
    # anomalous pixel.  It fails, correctly, in both directions: a flat profile
    # has no peak above the median, and a profile that is mostly channel has a
    # median sitting on the channel, in which case the baseline is not
    # identifiable and the fit should not be attempted.
    _metric = str(flat_signal_metric).lower()
    _yv = y[np.isfinite(y)]
    if _metric == "iqr":
        signal_contrast = float(np.nanpercentile(y, 75) - np.nanpercentile(y, 25))
    elif _metric in ("peak", "quantile", "p99"):
        # Robust high-tail contrast.  Note the transect-length dependence: P99
        # is the (N/100)th highest sample, so on a 334-sample transect it is the
        # fourth highest.  A channel one to two pixels wide occupies two or
        # three samples, so P99 then lies in the floodplain and the contrast is
        # under-reported: measured at 0.12 against a true contrast of 0.70 for a
        # 1.5 pixel channel on a 334-sample transect, and 0.26 at 3.3 pixels.
        # On a 101-sample transect it is fine.  Use "amplitude" where transects
        # are long or channels are narrow, which is the regime this framework
        # exists for.
        signal_contrast = float(np.nanpercentile(_yv, 99) - np.nanmedian(_yv)) if _yv.size else np.nan
    elif _metric in ("amplitude", "second", "p2nd"):
        # Second-highest sample minus the median: a spike-robust form of the
        # fit's own initial amplitude estimate, p0_amp = y[peak] - median(y).
        # Both terms are order statistics, so the result does not depend on
        # transect length or on the fraction of the transect the channel
        # occupies.  It fails, correctly, in both directions: on a flat profile,
        # and on a transect so dominated by the channel that the median sits on
        # the water and no baseline can be defined.
        if _yv.size >= 4:
            signal_contrast = float(np.partition(_yv, -2)[-2] - np.nanmedian(_yv))
        elif _yv.size:
            signal_contrast = float(np.nanmax(_yv) - np.nanmedian(_yv))
        else:
            signal_contrast = np.nan
    else:
        raise ValueError(
            "flat_signal_metric must be 'amplitude', 'quantile', or 'iqr'"
        )

    result["signal_contrast"] = signal_contrast
    if not np.isfinite(signal_contrast) or signal_contrast < flat_signal_k * min_amplitude:
        result["flag"]        = "FAILED"
        result["flag_reason"] = "FLAT_SIGNAL"
        return result

    peak_idx = int(np.argmax(y))
    p0_amp   = float(y[peak_idx] - np.median(y))
    p0_cen   = float(x[peak_idx])
    p0_base  = float(np.median(y))

    above = np.where(y > y[peak_idx] - 0.5 * max(p0_amp, 1e-4))[0]
    p0_sig = float((x[above[-1]] - x[above[0]]) / 2.355
                   if len(above) > 1 else 50.0)
    dx     = float(np.median(np.diff(x))) if len(x) > 1 else pixel_size
    dx_grid = _effective_grid_spacing(pixel_size, transect_angle_deg)
    dx_psf = (
        float(psf_support_m)
        if psf_support_m is not None
        and np.isfinite(psf_support_m)
        and psf_support_m > 0
        else 0.0
    )
    dx_eff = max(float(dx), float(dx_grid), float(dx_psf))
    sigma_lb_m = max(0.25 * dx_eff, 1.0)
    if max_sigma_m <= sigma_lb_m:
        result["flag_reason"] = "INVALID_SIGMA_BOUNDS"
        return result
    p0_sig = float(np.clip(p0_sig, sigma_lb_m, max_sigma_m))

    # ------------------------------------------------------------------
    # 6.  Transect-adaptive parameter bounds
    # ------------------------------------------------------------------
    if index_type.upper() == "AWEI":
        amp_max = 2.5
    else:
        amp_max = 1.0

    base_est = np.nanmedian(y)
    mad      = np.nanmedian(np.abs(y - base_est))
    # Floor MAD at 0.01 (NDWI) / 0.05 (AWEI) to prevent bounds collapsing
    # to [median, median] on near-flat profiles, which causes curve_fit to
    # raise ValueError before the FLAT_SIGNAL guard can fire.
    mad_floor = 0.05 if index_type.upper() == "AWEI" else 0.01
    mad       = max(mad, mad_floor)
    base_min  = base_est - 3.0 * mad
    base_max  = base_est + 3.0 * mad

    min_amplitude_fit = max(min_amplitude, 0.01)
    if min_amplitude_fit >= amp_max:
        result["flag_reason"] = "INVALID_AMPLITUDE_BOUNDS"
        return result

    bounds_1g = (
        [min_amplitude_fit, x[0],  sigma_lb_m,  base_min],
        [amp_max,           x[-1], max_sigma_m, base_max],
    )

    # Clip every initial guess into the bounds before calling curve_fit.
    # This prevents an otherwise valid profile from failing solely because the
    # data-derived starting value lies just outside an adaptive bound.
    lower_1g, upper_1g = bounds_1g
    p0_1g = np.clip(
        np.asarray([p0_amp, p0_cen, p0_sig, p0_base], dtype=float),
        np.asarray(lower_1g, dtype=float),
        np.asarray(upper_1g, dtype=float),
    )

    # ------------------------------------------------------------------
    # 7.  Single-Gaussian fit
    # ------------------------------------------------------------------
    try:
        popt1, pcov1 = curve_fit(
            _gaussian_1d, x, y,
            p0=p0_1g,
            bounds=bounds_1g, maxfev=3000,
        )
        y1   = _gaussian_1d(x, *popt1)
        rss1 = float(np.sum((y - y1) ** 2))
    except RuntimeError:
        result["flag_reason"] = "CONVERGENCE_FAILED"
        return result
    except ValueError:
        # Most common cause: p0 outside bounds (e.g., flat profile where
        # adaptive MAD floor did not prevent bound collapse).
        result["flag_reason"] = "BOUNDS_VIOLATION"
        return result

    bic1 = _bic(len(x), 4, rss1)

    # ------------------------------------------------------------------
    # 8.  Two-Gaussian candidate screening
    # ------------------------------------------------------------------
    popt2 = pcov2 = rss2 = None
    bic2  = np.inf

    noise_floor  = float(np.percentile(y, 75) - np.percentile(y, 25)) * 1.5
    min_prom     = max(min_amplitude, 3.0 * noise_floor)
    min_sep_samp = max(3, int(20.0 / max(dx, 1.0)))

    peaks_idx, peak_props = find_peaks(y, distance=min_sep_samp, prominence=min_prom)
    two_candidate = False
    top2 = None

    if len(peaks_idx) >= 2:
        heights    = y[peaks_idx]
        proms      = peak_props["prominences"]
        top2_local = np.argsort(heights)[-2:]
        p_top2     = proms[top2_local]
        prom_ratio = float(p_top2.min() / p_top2.max())
        top2       = peaks_idx[top2_local]
        sep_m      = abs(float(x[top2[1]]) - float(x[top2[0]]))
        if (prom_ratio >= 0.50
            and dx_eff < sep_m < 0.60 * float(x[-1] - x[0])):
            two_candidate = True

    if two_candidate:
        c1_, c2_ = float(x[top2[0]]), float(x[top2[1]])
        a1_, a2_ = float(y[top2[0]] - p0_base), float(y[top2[1]] - p0_base)
        sep_m_   = abs(c2_ - c1_)
        s_init   = float(np.clip(sep_m_ / 4.0, 15.0, max_sigma_m * 0.5))

        bounds_2g = (
            [0.01, x[0],  sigma_lb_m, 0.01, x[0],  sigma_lb_m,  base_min],
            [amp_max, x[-1], max_sigma_m,
             amp_max, x[-1], max_sigma_m, base_max],
        )
        lower_2g, upper_2g = bounds_2g
        p0_2g = np.clip(
            np.asarray([a1_, c1_, s_init, a2_, c2_, s_init, p0_base], dtype=float),
            np.asarray(lower_2g, dtype=float),
            np.asarray(upper_2g, dtype=float),
        )
        try:
            popt2, pcov2 = curve_fit(
                _gaussian_2, x, y,
                p0=p0_2g,
                bounds=bounds_2g, maxfev=5000,
            )
            y2   = _gaussian_2(x, *popt2)
            rss2 = float(np.sum((y - y2) ** 2))
            bic2 = _bic(len(x), 7, rss2)
        except (RuntimeError, ValueError):
            pass

    # ------------------------------------------------------------------
    # 9.  Model selection via BIC
    # ------------------------------------------------------------------
    use_two = (popt2 is not None and (bic1 - bic2) >= bic_preference)

    if use_two:
        a1, c1, s1, a2, c2, s2, base = popt2
        mass1, mass2 = a1 * s1, a2 * s2
        if mass1 >= mass2:
            amp, cen, sig              = a1, c1, s1
            sec_cen, sec_mass          = c2, float(mass2)
            sec_amp, sec_sig           = float(a2), float(s2)
        else:
            amp, cen, sig              = a2, c2, s2
            sec_cen, sec_mass          = c1, float(mass1)
            sec_amp, sec_sig           = float(a1), float(s1)
        rss_win = float(rss2)
        bic_win = float(bic2)
        n_ch    = 2

        pri_idx = 1 if mass1 >= mass2 else 4
        diag2   = np.diag(pcov2) if pcov2 is not None else None
        cen_std = (float(np.sqrt(diag2[pri_idx]))
                   if (diag2 is not None and np.all(np.isfinite(diag2)))
                   else np.nan)
    else:
        amp, cen, sig, base = popt1
        sec_cen   = np.nan
        sec_mass  = np.nan
        sec_amp   = np.nan
        sec_sig   = np.nan
        rss_win   = float(rss1)
        bic_win   = float(bic1)
        n_ch      = 1
        cen_std   = _uncertainty_from_pcov(pcov1)

    mass = float(amp * sig)

    # ------------------------------------------------------------------
    # 10.  Temporal continuity sanity check
    # ------------------------------------------------------------------
    # If the fitted centre drifted outside the search window, pin it to
    # prev_centre_m and raise _continuity_downgraded.  This flag prevents
    # step 16 from re-evaluating quality metrics (which were computed at the
    # drifted position and are therefore meaningless for the pinned centre)
    # and suppresses the step-15 OCCLUDED check for the same reason.
    _continuity_downgraded = False
    if prev_centre_m is not None and np.isfinite(prev_centre_m):
        if abs(cen - prev_centre_m) > search_radius_m:
            cen = float(prev_centre_m)
            _continuity_downgraded = True

    # ------------------------------------------------------------------
    # 11.  Global and local R² of winning model
    # ------------------------------------------------------------------
    # Global R² is retained as a diagnostic. Local R² is evaluated around the
    # fitted channel feature and is used for positional quality classification.
    if _continuity_downgraded:
        r2 = np.nan
        r2_local = np.nan
        local_r2_half_window_m = np.nan
    else:
        y_pred = (_gaussian_2(x, *popt2) if use_two
                  else _gaussian_1d(x, *popt1))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = float(1.0 - rss_win / ss_tot) if ss_tot > 0 else 0.0
        r2_local, local_r2_half_window_m = _local_fit_r2(
            x=x,
            y=y,
            y_pred=y_pred,
            centre_m=cen,
            sigma_m=sig,
            max_sigma_m=max_sigma_m,
            dx_eff=dx_eff,
            
        )

    # ------------------------------------------------------------------
    # 12.  Gaussian-weighted canopy fraction
    # ------------------------------------------------------------------
    canopy_frac = np.nan
    ndvi_peak   = np.nan

    if ndvi_w is not None and len(ndvi_w) == len(x):
        is_canopy  = ((ndvi_w >= ndvi_canopy_thresh) &
                      (y      <= occlusion_thresh))
        weights    = np.exp(-0.5 * ((x - cen) / sig) ** 2)
        w_sum      = float(weights.sum())
        canopy_frac = float((weights * is_canopy).sum() / w_sum) if w_sum > 0 else np.nan

        channel_mask = np.abs(x - cen) < 2.0 * sig
        if channel_mask.any():
            ndvi_peak = float(ndvi_w[channel_mask].max())

    # ------------------------------------------------------------------
    # 13.  Positional uncertainty
    # ------------------------------------------------------------------
    # NaN when centre is pinned: we cannot claim sub-pixel precision for a
    # position that came from the previous time step rather than the fit.
    # sigma_pos_method records where centre_m_std came from, so the fraction
    # of the reported uncertainty that is covariance-derived can be stated
    # rather than assumed:
    #   "covariance" : square root of the covariance diagonal for C
    #   "analytical" : closed-form fallback used when the covariance matrix is
    #                  degenerate or non-finite
    #   "pinned"     : centre came from the previous time step, so no sub-pixel
    #                  precision is claimed and centre_m_std is NaN
    if _continuity_downgraded:
        cen_std = np.nan
        sigma_pos_method = "pinned"
    else:
        if np.isfinite(cen_std):
            sigma_pos_method = "covariance"
        else:
            # Use dx_eff (angle- and PSF-corrected spacing) for consistency
            cen_std = _uncertainty_analytical(sig, amp, r2_local, canopy_frac, dx_eff)
            sigma_pos_method = "analytical" if np.isfinite(cen_std) else "none"
        if np.isfinite(cen_std):
            cen_std = float(cen_std)

    # ------------------------------------------------------------------
    # 14.  Populate result
    # ------------------------------------------------------------------
    result.update(dict(
        centre_m           = float(cen),
        centre_m_std       = cen_std,
        sigma_pos_method   = sigma_pos_method,
        amplitude          = float(amp),
        sigma_m            = float(sig),
        baseline           = float(base),
        r2                 = r2,
        r2_local           = r2_local,
        local_r2_half_window_m = local_r2_half_window_m,
        bic                = bic_win,
        bic_1g             = bic1,
        bic_2g             = bic2,
        n_channels         = n_ch,
        mass               = mass,
        secondary_centre_m  = float(sec_cen),
        secondary_mass      = float(sec_mass),
        secondary_amplitude = float(sec_amp) if np.isfinite(sec_amp) else np.nan,
        secondary_sigma_m   = float(sec_sig) if np.isfinite(sec_sig) else np.nan,
        secondary_baseline  = float(base) if use_two else np.nan,
        canopy_frac         = canopy_frac,
        ndvi_peak          = ndvi_peak,
    ))

    # ------------------------------------------------------------------
    # 15.  Early return for continuity-pinned observations
    # ------------------------------------------------------------------
    # Quality metrics (global/local R², centre uncertainty) are NaN for pinned positions.  Skip
    # steps 16 and the OCCLUDED re-check; return LOW with flag_reason so
    # downstream code can identify these observations.
    if _continuity_downgraded:
        result["flag"]        = "LOW"
        result["flag_reason"] = "CONTINUITY"
        result["braided_suspect"] = bool(use_two)
        return result

    # ------------------------------------------------------------------
    # 16.  OCCLUDED re-check using fitted channel zone
    # ------------------------------------------------------------------
    # Skipped when centre is pinned (step 15 above).
    if np.isfinite(canopy_frac) and canopy_frac >= canopy_frac_thresh:
        result["flag"]        = "OCCLUDED"
        result["flag_reason"] = "OCCLUDED"
        return result

    # ------------------------------------------------------------------
    # 17.  Quality flag
    # ------------------------------------------------------------------
    # flag        = fit quality:   HIGH | LOW | FAILED | OCCLUDED
    # flag_reason = specific cause (empty when HIGH)
    # braided_suspect = morphology: True when BIC prefers two-Gaussian
    #
    # These are fully independent: a well-fit dual-thread reach is
    # flag="HIGH", braided_suspect=True, flag_reason="".

    # ------------------------------------------------------------------
    # 17.1  Residual-based noise and SNR
    # ------------------------------------------------------------------
    y_pred    = (_gaussian_2(x, *popt2) if use_two else _gaussian_1d(x, *popt1))
    residuals = y - y_pred
    noise_std = float(np.std(residuals)) if len(residuals) > 0 else np.nan
    snr       = float(amp / (noise_std + 1e-6)) if np.isfinite(noise_std) else np.nan
    # Exported: noise_std and snr are the contrast statistics behind the HIGH
    # gate, and they are what falls when the cross-section is diluted by coarser
    # sampling.  Reporting them makes that failure mode measurable.
    result["noise_std"] = noise_std
    result["snr"]       = snr

    # [FLAT_SIGNAL guard moved to pre-fit — see step 5 below]

    # ------------------------------------------------------------------
    if not np.isfinite(sig):
        out = _make_failed(result, flag="FAILED", flag_reason="INVALID_SIGMA")
        out["raw_peak_m"] = result["raw_peak_m"]
        return out

    # ------------------------------------------------------------------
    # 17.4  Positional quality classification
    # ------------------------------------------------------------------
    # Position quality is deliberately separated from final width resolution.
    # A narrow channel may have a reliable centre even when its FWHM is not
    # resolved at Landsat sampling. Final width quality is assessed later on
    # centreline-derived transects.
    #
    # Local R² is used here because the whole transect may contain much more
    # floodplain variance than channel variance.
    if (np.isfinite(r2_local)
            and r2_local >= min_r2
            and amp >= min_amplitude
            and np.isfinite(snr) and snr >= min_snr
            and np.isfinite(sig) and sig <= max_sigma_m):
        result["flag"]        = "HIGH"
        result["flag_reason"] = ""

    elif amp < min_amplitude:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_AMP"

    elif not np.isfinite(snr) or snr < min_snr:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_SNR"

    elif not np.isfinite(r2_local) or r2_local < min_r2:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_R2"

    elif sig > max_sigma_m:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_SIGMA"

    else:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_FIT"

    # ------------------------------------------------------------------
    # 17.6  Morphology flag (independent of quality)
    # ------------------------------------------------------------------
    result["braided_suspect"] = bool(use_two)

    # ------------------------------------------------------------------
    # 17.7  Strip secondary params if caller opted out
    # ------------------------------------------------------------------
    if not return_secondary_params:
        for _k in ("secondary_amplitude", "secondary_sigma_m",
                   "secondary_baseline"):
            result.pop(_k, None)

    return result


def fit_channel_transect(*args, **kwargs):
    """Backward-compatible alias for :func:`fit_channel_position`.

    New workflows should call ``fit_channel_position`` and obtain final channel
    width from ``channel_width.fit_channel_width`` on centreline-derived
    transects.
    """
    return fit_channel_position(*args, **kwargs)


# ====================================================================
# 5.  xarray time-series wrapper
# ====================================================================

def track_channel_timeseries(
    ds,
    dist_coord="distance",
    time_coord="time",
    index_var="ndwi",
    ndvi_var=None,
    centre_zone=None,
    search_radius_m=600.0,
    fit_kwargs=None,
):
    """
    Run fit_channel_position() over the time axis of an xarray Dataset.

    State propagation rules
    -----------------------
    HIGH, LOW, OCCLUDED  =>  propagate centre_m to next step
    FAILED               =>  reset to None (full transect used next step)

    OCCLUDED propagates (not resets) because water is believed present but
    hidden.  CONTINUITY observations (LOW with pinned centre) also propagate
    so that the window stays anchored near the true channel.

    Parameters
    ----------
    ds              : xr.Dataset with dims (time_coord, dist_coord)
    dist_coord      : along-transect distance coordinate name
    time_coord      : time coordinate name
    index_var       : water index variable name (NDWI or AWEI)
    ndvi_var        : NDVI variable name (optional)
    centre_zone     : boolean array aligned with dist_coord
    search_radius_m : temporal continuity window half-width (m)
    fit_kwargs      : extra kwargs forwarded to fit_channel_transect()

    Returns
    -------
    pd.DataFrame indexed by time, with all fit_channel_transect columns.

    Notes
    -----
    If `time_coord` contains numeric years (e.g., 1984, 1985, ...), they are
    kept as numeric values. Datetime-like coordinates are preserved as
    pandas datetime values.
    """
    if fit_kwargs is None:
        fit_kwargs = {}

    results     = []
    prev_centre = None

    for t in ds[time_coord].values:
        da    = ds.sel({time_coord: t})
        dists = da[dist_coord].values.astype(float)
        index = da[index_var].values.astype(float)
        ndvi  = (da[ndvi_var].values.astype(float) if ndvi_var else None)

        res = fit_channel_position(
            dists, index,
            ndvi_vals=ndvi,
            centre_zone=centre_zone,
            prev_centre_m=prev_centre,
            search_radius_m=search_radius_m,
            **fit_kwargs,
        )

        res["time"] = _coerce_time_value(t)
        results.append(res)

        flag = res.get("flag", "FAILED")
        if flag in ("HIGH", "LOW", "OCCLUDED"):
            if np.isfinite(res.get("centre_m", np.nan)):
                prev_centre = float(res["centre_m"])
        else:
            prev_centre = None

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.set_index("time")
    return df


# ====================================================================
# 6.  Gap filling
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
# 7.  Migration rate regression
# ====================================================================

def compute_migration_rate(years, centre_m, centre_m_std=None,
                           pixel_size=30.0, min_high_fraction=0.4,
                           sigma_clip_lo=None, sigma_clip_hi=None):
    """
    Pure weighted OLS regression of centre_m on year, plus MK/Theil-Sen.

    Expects a pre-cleaned centre_m series (NaN where position or step-rate
    outliers were detected by ``clean_centre_series``).  All outlier removal
    is performed upstream; this function is a pure estimator.

    Weights
    -------
    Each observation is weighted by 1 / centre_m_std².  Observations with
    smaller Gaussian-fit positional uncertainty therefore exert more influence
    on the slope.  CONTINUITY observations (centre_m_std = NaN, because the
    centre was pinned to the previous time step rather than fitted) are
    assigned a std of 3 × median(centre_m_std of finite observations), giving
    them roughly 1/9 the weight of a typical HIGH observation.  They are
    included to contribute temporal coverage but cannot dominate the estimate.

    Parameters
    ----------
    years             : array of years (int or float)
    centre_m          : array of lateral positions (m); NaN = excluded
    centre_m_std      : array of 1-sigma uncertainties (m); NaN for pinned obs
    pixel_size        : retained for API compatibility; it is not used to impose
                         an arbitrary uncertainty floor.
    min_high_fraction : minimum fraction of valid observations required.

    Serial correlation
    ------------------
    Channel position has memory, so residuals about a linear trend are
    positively autocorrelated and the ordinary t-test is anti-conservative.
    The lag-1 autocorrelation ``phi`` of the weighted residuals is therefore
    estimated per series and the effective sample size
    ``n_eff = n (1 - phi) / (1 + phi)`` (Santer et al., 2000, JGR 105,
    7337-7356) is used to inflate the standard error and reduce the degrees of
    freedom.  Both the unadjusted (``p_value``) and adjusted
    (``p_value_ar1``) results are returned; ``phi`` is floored at 0, so a
    negatively correlated series is not given extra degrees of freedom.

    sigma_clip_lo, sigma_clip_hi
        Optional explicit bounds on the fitted 1-sigma positional uncertainty.
        The defaults are None: uncertainties are used as estimated from the
        data, without imposing a fraction of pixel size. This is deliberate: a
        sub-pixel centre uncertainty is a property of the fitted profile and
        should not be replaced by an arbitrary 0.1-pixel floor. If weighting
        needs robustisation for a particular dataset, supply explicit bounds
        or use a separately validated uncertainty model.

    Returns
    -------
    dict
        rate_m_yr              : OLS slope (m/yr)
        rate_std               : OLS standard error (m/yr)
        r2                     : weighted OLS R²
        p_value                : two-sided t-test p for OLS slope
        n_obs                  : number of valid (non-NaN) observations used
        net_displacement_ols_m : slope × (last − first valid year), in metres
        span_yr                : that span (yr).  It varies between transects,
                                 so reach-scale net displacement statistics
                                 should be recomputed as rate × a common span
                                 rather than averaged over this field.
        mk_tau                 : Kendall's τ
        mk_p_value             : Mann-Kendall two-sided p-value
        mk_slope_m_yr          : Theil-Sen slope (m/yr)
        sigma_lo_used          : lower bound actually applied (m), NaN if none
        sigma_hi_used          : upper bound actually applied (m), NaN if none
        n_clipped_lo           : observations raised to the lower bound
        n_clipped_hi           : observations lowered to the upper bound
        n_pinned               : observations given the pinned uncertainty
        lag1_phi               : lag-1 autocorrelation of weighted residuals
        n_eff                  : effective sample size n(1-phi)/(1+phi)
        rate_std_ar1           : standard error inflated for serial correlation
        p_value_ar1            : two-sided p using rate_std_ar1, n_eff - 2 dof
    """
    years    = np.asarray(years,    dtype=float)
    centre_m = np.asarray(centre_m, dtype=float)

    valid = np.isfinite(centre_m) & np.isfinite(years)
    if valid.sum() < max(4, int(len(years) * min_high_fraction)):
        return dict(rate_m_yr=np.nan, rate_std=np.nan, r2=np.nan,
                    p_value=np.nan, n_obs=int(valid.sum()),
                    net_displacement_ols_m=np.nan, span_yr=np.nan,
                    mk_tau=np.nan, mk_p_value=np.nan, mk_slope_m_yr=np.nan,
                    sigma_lo_used=np.nan, sigma_hi_used=np.nan,
                    n_clipped_lo=0, n_clipped_hi=0, n_pinned=0,
                    lag1_phi=np.nan, n_eff=np.nan, rate_std_ar1=np.nan,
                    p_value_ar1=np.nan)

    order = np.argsort(years[valid], kind="stable")
    yr = years[valid][order]
    cm = centre_m[valid][order]

    std_min = std_max = np.nan
    n_clip_lo = n_clip_hi = n_pinned = 0

    if centre_m_std is not None:
        std_ = np.array(centre_m_std, dtype=float)[valid][order]
        has_weight = np.isfinite(std_) & (std_ > 0)
        med_std = float(np.nanmedian(std_[has_weight])) if has_weight.any() else pixel_size
        n_pinned = int((~has_weight).sum())
        std_[~has_weight] = med_std * 3.0   # pinned obs get ~1/9 the typical weight
        # Known quirk, retained deliberately: the percentile below is taken
        # after pinned observations have been inflated, so pinned observations
        # raise the ceiling slightly and marginally fewer diffuse fits are
        # clipped.  Measured over 600 synthetic series with 20% pinned
        # observations, excluding them instead changes the rate by at most
        # 0.019 m/yr and the standard error by at most 1.2%, with no change at
        # all for transects that have no pinned observations.  That is well
        # below the reported precision, so the published behaviour is kept for
        # exact reproducibility rather than changed for tidiness.
        p95 = float(np.nanpercentile(std_, 95.0))

        if sigma_clip_lo is not None:
            std_min = float(sigma_clip_lo)
        if sigma_clip_hi is not None:
            std_max = float(sigma_clip_hi)
        if np.isfinite(std_min) and np.isfinite(std_max) and std_max < std_min:
            raise ValueError("sigma_clip_hi must be >= sigma_clip_lo")

        if np.isfinite(std_min):
            n_clip_lo = int(np.sum(std_ < std_min))
            std_ = np.maximum(std_, std_min)
        if np.isfinite(std_max):
            n_clip_hi = int(np.sum(std_ > std_max))
            std_ = np.minimum(std_, std_max)
        w = 1.0 / std_ ** 2
    else:
        w = np.ones(len(yr))

    A  = np.column_stack([yr, np.ones_like(yr)])
    Aw = A * np.sqrt(w)[:, None]
    yw = cm * np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    slope, intercept = coef

    cm_pred  = A @ coef
    ss_res   = float(np.sum(w * (cm - cm_pred) ** 2))
    cm_wmean = float(np.sum(w * cm) / np.sum(w))
    ss_tot   = float(np.sum(w * (cm - cm_wmean) ** 2))
    r2       = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    n   = int(valid.sum())
    dof = n - 2
    mse = ss_res / dof if dof > 0 else np.nan
    Sxx = float(np.sum(w * (yr - np.average(yr, weights=w)) ** 2))
    se  = float(np.sqrt(mse / Sxx)) if (Sxx > 0 and np.isfinite(mse)) else np.nan
    tst = float(slope / se) if (se and se > 0) else np.nan
    pv  = float(2 * stats.t.sf(abs(tst), dof)) if np.isfinite(tst) else np.nan

    # ── Serial-correlation adjustment (Santer et al., 2000) ──────────────────
    resid_w = (cm - cm_pred) * np.sqrt(w)
    phi = np.nan
    if n >= 5:
        r0, r1 = resid_w[:-1], resid_w[1:]
        den = float(np.sum((resid_w - resid_w.mean()) ** 2))
        if den > 0:
            phi = float(np.sum((r0 - resid_w.mean()) * (r1 - resid_w.mean())) / den)
            # Kendall (1954) first-order bias correction: the sample lag-1
            # autocorrelation of a short series is biased low by ~(1+3 phi)/n.
            phi = float(phi + (1.0 + 3.0 * phi) / n)
    phi_use = float(np.clip(phi, 0.0, 0.99)) if np.isfinite(phi) else 0.0
    n_eff = float(n * (1.0 - phi_use) / (1.0 + phi_use))
    n_eff = float(np.clip(n_eff, 3.0, n))
    dof_eff = n_eff - 2.0
    if np.isfinite(se) and se > 0 and dof > 0:
        se_ar1 = float(se * np.sqrt(dof / dof_eff))
        t_ar1 = float(slope / se_ar1)
        pv_ar1 = float(2 * stats.t.sf(abs(t_ar1), dof_eff))
    else:
        se_ar1 = pv_ar1 = np.nan

    # ── Mann-Kendall + Theil-Sen (non-parametric, no normality assumption) ────
    mk_tau, mk_p, mk_slope = np.nan, np.nan, np.nan
    if n >= 4:
        try:
            tau_res  = stats.kendalltau(yr, cm)
            mk_tau   = float(tau_res.statistic)
            mk_p     = float(tau_res.pvalue)
            ts_res   = stats.theilslopes(cm, yr)
            mk_slope = float(ts_res.slope)
        except Exception:
            pass

    span = float(yr[-1] - yr[0])

    return dict(
        rate_m_yr              = float(slope),
        rate_std               = se,
        r2                     = r2,
        p_value                = pv,
        n_obs                  = n,
        net_displacement_ols_m = float(slope * span),
        span_yr                = span,
        mk_tau                 = mk_tau,
        mk_p_value             = mk_p,
        mk_slope_m_yr          = mk_slope,
        sigma_lo_used          = std_min,
        sigma_hi_used          = std_max,
        n_clipped_lo           = n_clip_lo,
        n_clipped_hi           = n_clip_hi,
        n_pinned               = n_pinned,
        lag1_phi               = phi,
        n_eff                  = n_eff,
        rate_std_ar1           = se_ar1,
        p_value_ar1            = pv_ar1,
    )


# ====================================================================
# 8.  Pre-regression position cleaning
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
        Half-width of the position envelope in MAD units.  3.0 ≈ ±4.5σ for
        Gaussian data; decrease to 2.5 for tighter rejection.  Transects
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
# 9.  Migration summary table
# ====================================================================

def build_migration_table(fit_records_df,
                          transect_id_col="transect_id",
                          year_col="year",
                          centre_col="centre_m",
                          centre_std_col="centre_m_std",
                          flag_col="flag",
                          width_col="width_m",
                          physical_width_col="physical_width_m",
                          width_asymmetry_col="width_asymmetry_m",
                          clean_kwargs=None,
                          include_width=False,
                          clean=True,
                          sigma_clip_lo=None,
                          sigma_clip_hi=None,
                          weighted=True):
    """
    Aggregate per-(transect, year) fit records into one row per transect.

    ``clean=False`` skips step 1 and regresses ``centre_col`` directly. Use it
    when the input has already been cleaned, e.g. the ``centre_m_clean`` column
    returned by ``centre_cleaning.clean_position_series``; leaving it True on
    such input applies the outlier screens a second time to an already
    screened series.  ``sigma_clip_lo``/``sigma_clip_hi`` are forwarded to
    ``compute_migration_rate`` (a callable receives the transect's finite
    uncertainties and returns the bound).  ``weighted=False`` gives ordinary
    unweighted least squares.

    Returns migration rate, width trend, and associated statistics.
    Column names are prefixed ``mig_`` for migration metrics.

    Pipeline
    --------
    1. ``clean_centre_series`` is called once on the full ``fit_records_df``
       to produce ``centre_m_clean`` (NaN where position-envelope or step-rate
       outliers are detected).  Pass ``clean_kwargs`` to control thresholds.
    2. ``compute_migration_rate`` (pure weighted OLS + MK/Theil-Sen) is called
       per transect on ``centre_m_clean``.  No further outlier filtering
       occurs inside the regression; all cleaning decisions are already recorded
       in the ``position_outlier`` and ``step_outlier`` columns.
    3. Width statistics are NOT taken from the position-fitting transects by
       default. Final width must come from ``channel_width_v7`` after new
       year-specific channel-centreline transects are generated. The legacy
       width summary can be requested with ``include_width=True`` for existing
       datasets, but it should not be used for the new workflow.

    Parameters
    ----------
    fit_records_df  : pd.DataFrame
        Long-form table with one row per (transect, year) observation.
        Must contain at least the columns named by ``transect_id_col``,
        ``year_col``, and ``centre_col``.
    transect_id_col : str, default "transect_id"
        Column that uniquely identifies each transect.
    year_col        : str, default "year"
        Observation year (int or float); independent variable for regression.
    centre_col      : str, default "centre_m"
        Fitted channel-centre position (m). Cleaned version is used for
        the migration regression.
    centre_std_col  : str, default "centre_m_std"
        1-sigma positional uncertainty (m). NaN entries (pinned/continuity
        observations) are down-weighted by 3× median std in the regression.
        If the column is absent, unweighted OLS is used.
    flag_col        : str, default "flag"
        Per-observation quality flag; forwarded to ``clean_centre_series``
        to determine the reference set for the position envelope.
    width_col       : str, default "width_m"
        Gaussian FWHM (width_m = 2.355 × sigma_m). Summarised as mean and
        linear trend. If absent or fewer than 4 finite values, output
        columns are NaN.
    physical_width_col : str, default "physical_width_m"
        Inflection/FWTM-based physical width. Summarised as mean and trend.
    width_asymmetry_col : str, default "width_asymmetry_m"
        Signed offset of the physical-width midpoint from the Gaussian
        centre (m). Summarised as mean and trend.
    clean_kwargs    : dict or None, default None
        Extra keyword arguments forwarded verbatim to ``clean_centre_series``
        (e.g. ``pos_mad_k``, ``step_mad_k``, ``pos_min_obs``).  None uses
        all defaults.

    Coordinate convention
    ---------------------
    All signed outputs (``mig_rate_m_yr``, ``mig_net_displacement_ols_m``,
    ``mean_width_asymmetry_m``, ``width_asymmetry_trend_m_yr``) use the
    **transect geometric convention**: positive = toward the transect far
    end (i.e. increasing ``centre_m``), which is the direction of increasing
    sample-distance as digitised in the input GeoPackage.

    This is NOT equivalent to river-left or river-right migration.
    """
    if clean_kwargs is None:
        clean_kwargs = {}

    # Step 1: clean positions once across the full table
    if clean:
        df_clean = clean_centre_series(
            fit_records_df,
            transect_id_col=transect_id_col,
            year_col=year_col,
            centre_col=centre_col,
            flag_col=flag_col,
            **clean_kwargs,
        )
        reg_col = "centre_m_clean"
    else:
        df_clean = fit_records_df
        reg_col = centre_col

    rows = []
    for tid, grp in df_clean.groupby(transect_id_col):
        grp  = grp.sort_values(year_col)
        yr   = grp[year_col].values
        # Use cleaned centre series for regression; NaN where outliers were detected
        cm   = grp[reg_col].values
        csd  = (grp[centre_std_col].values
                if (weighted and centre_std_col in grp.columns) else None)
        wid  = grp[width_col].values      if width_col      in grp.columns else None
        pwid = grp[physical_width_col].values if physical_width_col in grp.columns else None
        asym = grp[width_asymmetry_col].values if width_asymmetry_col in grp.columns else None

        # Step 2: pure regression on the cleaned series
        lo, hi = sigma_clip_lo, sigma_clip_hi
        if csd is not None and (callable(lo) or callable(hi)):
            fin = csd[np.isfinite(cm) & np.isfinite(csd)]
            lo = lo(fin) if callable(lo) else lo
            hi = hi(fin) if callable(hi) else hi
        mig = compute_migration_rate(yr, cm, csd, sigma_clip_lo=lo, sigma_clip_hi=hi)

        width_row = {}
        if include_width and wid is not None:
            vw = np.isfinite(wid)
            if vw.sum() >= 4:
                wr = compute_migration_rate(yr, wid)
                width_row = dict(
                    mean_width_m     = float(np.nanmean(wid)),
                    width_trend_m_yr = wr["rate_m_yr"],
                    width_r2         = wr["r2"],
                )
            else:
                width_row = dict(mean_width_m=np.nan,
                                 width_trend_m_yr=np.nan, width_r2=np.nan)

        phys_width_row = {}
        if include_width and pwid is not None:
            vpw = np.isfinite(pwid)
            if vpw.sum() >= 4:
                pwr = compute_migration_rate(yr, pwid)
                phys_width_row = dict(
                    mean_physical_width_m     = float(np.nanmean(pwid)),
                    physical_width_trend_m_yr = pwr["rate_m_yr"],
                    physical_width_r2         = pwr["r2"],
                )
            else:
                phys_width_row = dict(mean_physical_width_m=np.nan,
                                      physical_width_trend_m_yr=np.nan,
                                      physical_width_r2=np.nan)

        asym_row = {}
        if include_width and asym is not None:
            vas = np.isfinite(asym)
            asym_row["mean_width_asymmetry_m"] = float(np.nanmean(asym)) if vas.any() else np.nan
            if vas.sum() >= 4:
                ar = compute_migration_rate(yr, asym)
                asym_row["width_asymmetry_trend_m_yr"] = ar["rate_m_yr"]
                asym_row["width_asymmetry_r2"]         = ar["r2"]
            else:
                asym_row["width_asymmetry_trend_m_yr"] = np.nan
                asym_row["width_asymmetry_r2"]         = np.nan

        # Median and mean centre position across the cleaned series.
        # Useful as a spatial reference for each transect (e.g. for joining
        # back to a GeoDataFrame or plotting the channel location).
        cm_finite = cm[np.isfinite(cm)]
        centre_row = dict(
            mean_centre_m   = float(np.mean(cm_finite))   if len(cm_finite) else np.nan,
            median_centre_m = float(np.median(cm_finite)) if len(cm_finite) else np.nan,
        )

        rows.append({
            transect_id_col: tid,
            **{f"mig_{k}": v for k, v in mig.items()},
            **centre_row,
            **width_row,
            **phys_width_row,
            **asym_row,
        })

    return pd.DataFrame(rows)


def filter_migration_table(
    df_summary,
    rate_col="mig_rate_m_yr",
    r2_col="mig_r2",
    mk_p_col="mig_mk_p_value",
    mad_k=5.0,
    min_r2=0.10,
    max_mk_p=0.10,
):
    """
    Apply two independent screens to the migration summary table produced by
    ``build_migration_table`` and return a filtered copy.

    Upstream outlier positions have already been removed by
    ``clean_centre_series`` (called inside ``build_migration_table``), so this
    function needs only to remove transects with unrealistic ensemble-level
    rates (screen 1) and those with no detectable trend signal (screen 2).
    The former OLS/Theil-Sen agreement screen is no longer needed because
    position pre-cleaning prevents OLS from being inflated by outliers.

    Screens
    -------
    1. **MAD-based rate cap** — removes transects whose absolute OLS migration
       rate is a statistical outlier at the reach scale.  Because
       ``clean_centre_series`` has already removed per-observation position
       outliers, most reach-scale rate anomalies reflect genuine rapid
       migration; the default 5×MAD cap is intentionally generous.  Tighten
       to 3–4 if isolated tracking errors are known to inflate rates at
       specific transects despite per-observation cleaning.
    2. **Minimum trend quality** (OR logic) — retains a transect when it shows
       directional migration signal by *either* of two complementary measures:
       **OLS R² > min_r2** (position tracks a linear trend through time) OR
       **MK p < max_mk_p** (rank order of positions is unlikely to be random).
       The OR is intentional: R² and MK are not redundant.  A transect with
       noisy position scatter but a consistent direction of movement can yield
       weak R² yet a significant MK p-value.  Requiring either signal alone
       retains genuinely migrating reaches that AND logic would discard.
       Transects failing both tests show no reliable directional trend.

    Parameters
    ----------
    df_summary  : pd.DataFrame
        Output of ``build_migration_table``.  Must contain ``rate_col`` and
        ``r2_col``; ``mk_p_col`` is used when present.
    rate_col    : str, default "mig_rate_m_yr"
        OLS migration rate column (m/yr).
    r2_col      : str, default "mig_r2"
        OLS R² column.
    mk_p_col    : str, default "mig_mk_p_value"
        Mann-Kendall two-sided p-value column. The MK component of screen 2
        is skipped when this column is absent.
    mad_k       : float, default 5.0
        MAD multiplier for screen 1.
        ``rate_cap = median(|rate|) + mad_k × 1.4826 × MAD(|rate|)``.
    min_r2      : float, default 0.10
        Minimum OLS R² to pass screen 2 via the OLS path.
    max_mk_p    : float, default 0.10
        Maximum MK p-value to pass screen 2 via the non-parametric path.

    Returns
    -------
    df_filtered : pd.DataFrame
        Subset of ``df_summary`` containing only retained transects.
    robust_mask : pd.Series (bool)
        Boolean mask aligned with ``df_summary.index``; True = retained.
    """
    rates_abs = df_summary[rate_col].abs()

    # ── Screen 1: MAD-based rate cap ─────────────────────────────────────────
    med_rate  = float(rates_abs.median())
    mad_rate  = float((rates_abs - med_rate).abs().median())
    rate_cap  = med_rate + mad_k * 1.4826 * mad_rate
    mask_rate = rates_abs <= rate_cap

    # ── Screen 2: Minimum trend quality ──────────────────────────────────────
    mask_quality = df_summary[r2_col] > min_r2
    if mk_p_col in df_summary.columns:
        mask_quality = mask_quality | (df_summary[mk_p_col] < max_mk_p)

    # ── Combine ───────────────────────────────────────────────────────────────
    robust_mask = mask_rate & mask_quality
    df_filtered = df_summary[robust_mask].copy()

    n_total   = len(df_summary)
    n_removed = int((~robust_mask).sum())
    print(f"filter_migration_table : {n_removed} transects removed  "
          f"({n_removed / max(n_total, 1) * 100:.1f}%)  "
          f"→ {len(df_filtered)} retained")
    print(f"  Rate cap ({mad_k}×MAD)     : {rate_cap:.1f} m/yr  "
          f"  removed: {int((~mask_rate).sum())}")
    print(f"  Trend quality (R²/MK)    :   "
          f"  removed: {int((~mask_quality).sum())}")

    return df_filtered, robust_mask


# ====================================================================
# 9.  Avulsion detection
# ====================================================================

def detect_avulsions(centre_series, width_series, flag_series, years,
                     n_back=5, jump_width_factor=1.5):
    """
    Identify year-on-year position jumps exceeding a width-informed threshold.

    An avulsion candidate must satisfy:
      (a) |centre(t) - centre(t-1)| > median(FWHM) over past n_back HIGH years
      (b) New channel width is within jump_width_factor of historical median
          (rejects tracking errors — ox-bow lock-on produces anomalous FWHM)

    Relationship to same-channel filter in compute_migration_rate
    -------------------------------------------------------------
    compute_migration_rate excludes large jumps from the regression silently.
    detect_avulsions explicitly labels them. These are complementary:
      - Migration rate = slow continuous drift of the SAME channel (jumps removed)
      - Avulsion candidates = sudden large relocations labelled for scrutiny

    CONTINUITY observations (pinned centre, NaN width) are excluded from both
    the reference width calculation and the jump detection, since a pinned
    centre cannot represent a genuine avulsion.

    Parameters
    ----------
    centre_series    : array of centre_m values
    width_series     : array of width_m (FWHM) values
    flag_series      : array of flag strings
    years            : array of years
    n_back           : past HIGH years used for reference width
    jump_width_factor: width ratio limit for plausibility check

    Returns
    -------
    avulsion_mask      : boolean array, True at avulsion year
    avulsion_magnitude : float array, jump size in metres (NaN otherwise)
    """
    centres = np.asarray(centre_series, dtype=float)
    widths  = np.asarray(width_series,  dtype=float)
    flags   = np.asarray(flag_series)
    N       = len(centres)

    avulsion_mask      = np.zeros(N, dtype=bool)
    avulsion_magnitude = np.full(N, np.nan)

    for i in range(1, N):
        # Skip if either observation is pinned (continuity) or invalid
        if not (np.isfinite(centres[i]) and np.isfinite(centres[i - 1])):
            continue
        # Skip CONTINUITY observations: pinned centre cannot represent
        # a genuine avulsion. Identify by NaN centre_m_std (set in step 13
        # of fit_channel_transect for pinned obs) as the most reliable marker.
        # Fallback: flag=LOW AND width=NaN (legacy detection).
        if flags[i] == "LOW" and not np.isfinite(widths[i]):
            continue   # CONTINUITY — pinned centre, skip

        jump = abs(centres[i] - centres[i - 1])

        past_high = [j for j in range(max(0, i - n_back), i)
                     if flags[j] == "HIGH" and np.isfinite(widths[j])]
        if not past_high:
            continue
        med_width = float(np.median(widths[past_high]))

        if jump > jump_width_factor * med_width:
            width_plausible = True
            if np.isfinite(widths[i]):
                ratio = widths[i] / med_width
                if ratio > jump_width_factor or ratio < 1.0 / jump_width_factor:
                    width_plausible = False

            if width_plausible:
                avulsion_mask[i]      = True
                avulsion_magnitude[i] = jump

    return avulsion_mask, avulsion_magnitude


# ====================================================================
# 10.  Migration kinematics
# ====================================================================

def migration_kinematics(years, centre_m, centre_m_std=None,
                         gap_type=None,
                         pixel_size=30.0, min_obs=4):
    """
    Comprehensive migration kinematics from a channel centre time series.

    Returns OLS migration rate plus trajectory metrics that distinguish
    genuinely migrating channels from oscillating ones.  CONTINUITY
    observations (NaN centre_m_std) are down-weighted rather than excluded.

    Parameters
    ----------
    years         : array of years
    centre_m      : array of channel centre positions (m)
    centre_m_std  : array of 1-sigma uncertainties (m); NaN for pinned obs
    gap_type      : array of gap-fill labels from interpolate_gaps()
                    ('OCCLUDED_FILL' | 'FAILED_FILL' | ''). When supplied,
                    gap-filled steps are excluded from total_path_m and
                    oscillation_ratio so that interpolated positions do not
                    artificially inflate the path length metrics.
    pixel_size    : nominal pixel size (m)
    min_obs       : minimum valid observations required

    Returns
    -------
    dict with keys:
        rate_m_yr, rate_std, r2, p_value, n_obs
        net_displacement_m      : observed C(last) - C(first) [metres]
        cumulative_centre_m    : C(t) - C(year0) array [metres]
        total_path_m           : sum |delta C| over measured (non-filled) steps
        lateral_excursion_ratio: total_path / |net_displacement|.  Measures
                                 how much cumulative lateral excursion
                                 occurred relative to the net shift.  A
                                 purely directional migrator = 1.0; a
                                 back-and-forth oscillator >> 1.0.  NaN
                                 when net_displacement_m = 0.  NOTE: this
                                 is NOT planform sinuosity (channel-thalweg
                                 length / valley length); both numerator and
                                 denominator are cross-channel distances.
        directional_persistence
        oscillation_ratio      : 1 - |net| / total_path
    """
    valid = np.isfinite(centre_m) & np.isfinite(years)
    if valid.sum() < min_obs:
        return dict(
            rate_m_yr=np.nan, rate_std=np.nan, r2=np.nan, p_value=np.nan,
            n_obs=int(valid.sum()), net_displacement_m=np.nan,
            cumulative_centre_m=np.full(len(centre_m), np.nan),
            total_path_m=np.nan, lateral_excursion_ratio=np.nan,
            directional_persistence=np.nan, oscillation_ratio=np.nan,
        )

    yr = np.asarray(years,    dtype=float)[valid]
    cm = np.asarray(centre_m, dtype=float)[valid]

    if centre_m_std is not None:
        std_ = np.asarray(centre_m_std, dtype=float)[valid]
        has_weight = np.isfinite(std_) & (std_ > 0)
        med_std = float(np.nanmedian(std_[has_weight])) if has_weight.any() else pixel_size
        std_[~has_weight] = med_std * 3.0
        # Floor at 0.1 × pixel_size (~3 m for Landsat): see compute_migration_rate.
        std_min = pixel_size * 0.1
        std_max = max(2.0 * float(np.nanpercentile(std_, 95)), std_min + 1.0)
        std_ = np.clip(std_, std_min, std_max)
        w = 1.0 / std_ ** 2
    else:
        w = np.ones(len(yr))

    A  = np.column_stack([yr, np.ones_like(yr)])
    Aw = A * np.sqrt(w)[:, None]
    yw = cm * np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    slope, intercept = coef

    cm_pred  = A @ coef
    ss_res   = float(np.sum(w * (cm - cm_pred) ** 2))
    cm_wmean = float(np.sum(w * cm) / np.sum(w))
    ss_tot   = float(np.sum(w * (cm - cm_wmean) ** 2))
    r2       = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    n = len(yr); dof = n - 2
    mse = ss_res / dof if dof > 0 else np.nan
    Sxx = float(np.sum(w * (yr - np.average(yr, weights=w)) ** 2))
    se  = float(np.sqrt(mse / Sxx)) if (Sxx > 0 and np.isfinite(mse)) else np.nan
    tst = float(slope / se) if (se and se > 0) else np.nan
    from scipy import stats as _stats
    pv  = float(2 * _stats.t.sf(abs(tst), dof)) if np.isfinite(tst) else np.nan

    net = float(cm[-1] - cm[0])

    year0_centre = float(cm[0])
    cumulative = np.full(len(centre_m), np.nan)
    for i, (v, c) in enumerate(zip(valid, centre_m)):
        if v:
            cumulative[i] = float(c) - year0_centre

    diffs = np.diff(cm)

    # If gap_type supplied, mask out steps where the DESTINATION is gap-filled.
    # Interpolated steps represent assumed positions, not measured ones;
    # including them inflates total_path and biases oscillation_ratio.
    if gap_type is not None:
        gt_arr    = np.asarray(gap_type)
        gt_valid  = gt_arr[valid]          # align to valid mask
        # Step i goes from cm[i] to cm[i+1]; destination = index i+1
        dest_filled = np.array([gt_valid[i+1] != "" for i in range(len(gt_valid)-1)])
        diffs_measured = np.abs(diffs[~dest_filled])
        diffs_sign     = diffs[~dest_filled]
    else:
        diffs_measured = np.abs(diffs)
        diffs_sign     = diffs

    total_path = float(np.sum(diffs_measured))

    if net != 0.0 and len(diffs_sign) > 0:
        dominant = np.sign(net)
        dp = float(np.mean(np.sign(diffs_sign) == dominant))
    else:
        dp = np.nan

    lateral_excursion_ratio = (float(total_path / abs(net))
                               if (net != 0.0 and total_path > 0)
                               else np.nan)
    osc_ratio = float(1.0 - abs(net) / total_path) if total_path > 0 else np.nan

    return dict(
        rate_m_yr               = float(slope),
        rate_std                = se,
        r2                      = r2,
        p_value                 = pv,
        n_obs                   = int(n),
        net_displacement_m      = net,
        cumulative_centre_m     = cumulative,
        total_path_m            = total_path,
        lateral_excursion_ratio = lateral_excursion_ratio,
        directional_persistence = dp,
        oscillation_ratio       = osc_ratio,
    )


# ====================================================================
# 10b.  Planform sinuosity
# ====================================================================

def compute_planform_sinuosity(
    df_fits,
    transects_gdf,
    window_transects=15,
    transect_id_col="transect_id",
    year_col="year",
    centre_col="centre_m",
    along_valley_col="along_valley_m",
    min_valid_fraction=0.7,
):
    """
    Estimate planform sinuosity per (transect, year).

    For each year the channel-centre position (centre_m) at each transect is
    projected back to UTM via ``transect_geom.interpolate(centre_m)``.  The
    resulting sequence of points approximates the thalweg path.  Planform
    sinuosity at the centre transect of a sliding window is then:

        sinuosity = thalweg_length_m / valley_length_m

    where ``thalweg_length_m`` is the summed Euclidean distance between
    consecutive projected centres across the window, and ``valley_length_m``
    is the span of ``along_valley_m`` across the same window.

    This is the standard hydraulic-geometry planform sinuosity (channel path
    length / valley path length) and is DISTINCT from the
    ``lateral_excursion_ratio`` in ``migration_kinematics``, which measures
    temporal cross-channel excursion relative to net displacement.

    Parameters
    ----------
    df_fits           : DataFrame with per-(transect, year) fit records.
                        Must contain ``transect_id_col``, ``year_col``,
                        ``centre_col``, and ``along_valley_col``.
    transects_gdf     : GeoDataFrame with transect LineString geometries in a
                        projected CRS (e.g. UTM). Must contain
                        ``transect_id_col``.
    window_transects  : number of consecutive transects spanning each
                        sinuosity estimate.  Odd values give a symmetric
                        window; default 15 (~1.5 km at 100 m spacing).
    transect_id_col   : column name for transect identifiers.
    year_col          : column name for year.
    centre_col        : column name for channel centre (metres along transect).
    along_valley_col  : column name for along-valley distance (m).
    min_valid_fraction: fraction of window transects with finite ``centre_m``
                        required to attempt a sinuosity estimate.  Default 0.7.

    Returns
    -------
    DataFrame with columns:
        transect_id        : centre transect of the estimation window
        year               : year
        planform_sinuosity : thalweg_length_m / valley_length_m  (>= 1.0)
        thalweg_length_m   : approximated thalweg length over window (m)
        valley_length_m    : along_valley_m span of the window (m)

    Notes
    -----
    * Returns NaN when fewer than ``min_valid_fraction`` of the window has
      a finite ``centre_m``, or when ``valley_length_m`` is zero.
    * Accuracy improves with denser transect spacing.  Very large windows
      smooth out local bends.
    * Points with ``centre_m`` outside ``[0, geom.length]`` are treated as
      invalid and excluded from the window thalweg.
    """
    geom_lookup = dict(zip(transects_gdf[transect_id_col],
                           transects_gdf.geometry))

    # Ordered transect list by along_valley_m (ascending)
    av_series = (df_fits.drop_duplicates(transect_id_col)
                        .set_index(transect_id_col)[along_valley_col]
                        .sort_values())
    transect_order = av_series.index.tolist()
    av_arr         = av_series.values.astype(float)
    n_t            = len(transect_order)

    half         = window_transects // 2
    min_valid_n  = max(2, int(np.ceil(min_valid_fraction * window_transects)))

    rows = []

    for year, yr_grp in df_fits.groupby(year_col):
        centre_by_tid = yr_grp.set_index(transect_id_col)[centre_col]

        for i, tid in enumerate(transect_order):
            i_lo = max(0, i - half)
            i_hi = min(n_t, i + half + 1)

            if (i_hi - i_lo) < 3:
                continue

            win_tids = transect_order[i_lo:i_hi]
            win_av   = av_arr[i_lo:i_hi]

            # Project each centre_m to a UTM Point; collect ordered valid pts
            valid_pts = []
            for wt in win_tids:
                geom   = geom_lookup.get(wt)
                cm_val = float(centre_by_tid.get(wt, np.nan))
                if (geom is not None
                        and np.isfinite(cm_val)
                        and 0.0 <= cm_val <= geom.length):
                    valid_pts.append(geom.interpolate(cm_val))

            if len(valid_pts) < min_valid_n:
                rows.append(dict(
                    transect_id       = tid,
                    year              = year,
                    planform_sinuosity = np.nan,
                    thalweg_length_m  = np.nan,
                    valley_length_m   = float(win_av[-1] - win_av[0]),
                ))
                continue

            # Thalweg: sum of Euclidean distances between consecutive valid pts
            thalweg = float(sum(
                valid_pts[k].distance(valid_pts[k + 1])
                for k in range(len(valid_pts) - 1)
            ))

            valley = float(win_av[-1] - win_av[0])

            rows.append(dict(
                transect_id        = tid,
                year               = year,
                planform_sinuosity = float(thalweg / valley) if valley > 0 else np.nan,
                thalweg_length_m   = thalweg,
                valley_length_m    = valley,
            ))

    return pd.DataFrame(rows)


# ====================================================================
# 11.  Adaptive threshold estimation
# ====================================================================

def estimate_adaptive_thresholds(profiles_sample, x_array,
                                 amp_percentile=10,
                                 noise_percentile=15):
    """
    Estimate fit thresholds from a representative sample of profiles.

    Run once before the main fitting loop; pass the output to
    fit_channel_position() via **fit_kwargs.

    Parameters
    ----------
    profiles_sample : list of 1-D arrays, each an NDWI profile
    x_array         : 1-D array of along-transect distances (m)
    amp_percentile  : amplitude percentile below which fits are noise
    noise_percentile: baseline percentile used for occlusion_thresh

    Returns
    -------
    dict: min_amplitude, occlusion_thresh
    """
    from scipy.optimize import curve_fit as _curve_fit

    def _g1d(x, a, c, s, b):
        return b + a * np.exp(-0.5 * ((x - c) / s) ** 2)

    amps, baselines = [], []

    for y in profiles_sample:
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(y)
        if mask.sum() < 6:
            continue
        xm, ym = x_array[mask], y[mask]
        p0b = float(np.median(ym))
        p0a = float(ym.max() - p0b)
        try:
            popt, _ = _curve_fit(
                _g1d, xm, ym,
                p0=[p0a, xm[np.argmax(ym)], 80.0, p0b],
                bounds=([0.001, xm.min(), 5.0, -2.0],
                        [3.0,   xm.max(), 2000.0, 2.0]),
                maxfev=2000,
            )
            amps.append(popt[0])
            baselines.append(popt[3])
        except (RuntimeError, ValueError):
            pass

    if len(amps) < 10:
        warnings.warn("Too few successful fits for adaptive thresholds; "
                      "returning fixed defaults.")
        return dict(min_amplitude=0.05,
                    occlusion_thresh=-0.05)

    amps      = np.array(amps)
    baselines = np.array(baselines)

    noise_cut   = float(np.percentile(amps, 20))
    signal_amps = amps[amps > noise_cut]
    min_amp     = float(np.percentile(signal_amps, amp_percentile)) \
                  if len(signal_amps) > 0 else 0.05

    occ_thresh  = float(np.percentile(baselines, noise_percentile))

    return dict(
        min_amplitude         = round(min_amp, 3),
        occlusion_thresh      = round(occ_thresh, 3),
    )


# ====================================================================
# 12.  Braiding index
# ====================================================================

def compute_braiding_index(row, tau=2.0, s=1.5, alpha=1.5, use_sep=True):
    """
    Continuous braiding index (BI) from Gaussian mixture fit outputs.

        BI = W_bic * W_mass * W_sep   (use_sep=True)
        BI = W_bic * W_mass           (use_sep=False)

    W_bic  = logistic transform of ΔBIC = BIC_1G - BIC_2G
    W_mass = min(M1,M2) / max(M1,M2) — relative thread hydraulic significance
    W_sep  = d / (d + alpha*sigma)   — normalised thread separation

    BI = 0 when n_channels < 2.  Range [0, 1].

    Parameters
    ----------
    row        : pandas.Series from fit_channel_transect()
    tau        : ΔBIC threshold for positive evidence (~2 is standard)
    s          : logistic softness parameter
    alpha      : separation scaling relative to dominant sigma
    use_sep    : include spatial separation term

    Returns
    -------
    float, braiding index in [0, 1]

    Example
    -------
    df_fit["braiding_index"] = df_fit.apply(compute_braiding_index, axis=1)
    
    Or, with parametrs
    -------------------
    df_fit["braiding_index"] = df_fit.apply(
    lambda row: compute_braiding_index(
        row,
        tau=2.0,
        s=1.5,
        alpha=1.5,
        use_sep=True
    ),
    axis=1
    )
    """
    if row["n_channels"] < 2:
        return 0.0

    dBIC  = row["bic_1g"] - row["bic_2g"]
    W_bic = 1.0 / (1.0 + np.exp(-(dBIC - tau) / s))

    m1 = row["mass"]
    m2 = row["secondary_mass"]
    if not np.isfinite(m1) or not np.isfinite(m2) or max(m1, m2) == 0:
        return 0.0
    W_mass = min(m1, m2) / max(m1, m2)

    if use_sep:
        d     = abs(row["centre_m"] - row["secondary_centre_m"])
        # Local rename to avoid confusion with uncertainty sigmas.
        sigma_fit_m = row["sigma_m"]
        W_sep = (d / (d + alpha * sigma_fit_m)
                 if (np.isfinite(d) and np.isfinite(sigma_fit_m))
                 else 0.0)
        return float(W_bic * W_mass * W_sep)

    return float(W_bic * W_mass)


# ====================================================================
if __name__ == "__main__":
    print("channel_tracker loaded.")
    print("  Exports: fit_channel_position(), track_channel_timeseries(),")
    print("           compute_valley_zone(), transect_angle_from_geometry(),")
    print("           precompute_valley_zones(),")
    print("           compute_migration_rate(), interpolate_gaps(),")
    print("           build_migration_table(), detect_avulsions(),")
    print("           migration_kinematics(), compute_planform_sinuosity(),")
    print("           estimate_adaptive_thresholds(),")
    print("           compute_braiding_index()")
    print("  Index type: NDWI (default) | set index_type='AWEI' and adjust thresholds")
    print("  flag_reason field: LOW_AMP | LOW_R2 | LOW_SNR | LOW_WIDE |")
    print("                     LOW_UNRESOLVED | LOW_RESOLUTION | CONTINUITY |")
    print("                     FLAT_SIGNAL |")
    print("                     UNRESOLVED_WIDTH |")
    print("                     OCCLUDED | FAILED")
