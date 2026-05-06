"""
channel_tracker.py  ·  2026-03-01
==========================================
Sub-pixel river channel tracking via Gaussian fitting on NDWI/AWEI transects.

Author: Manudeo Singh | Claude (Anthropic) & ChatGPT (refactored for production use)

Key exports
-----------
  fit_channel_transect()      single transect x year fit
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
from scipy.signal import find_peaks, savgol_filter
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


def _ensure_odd(n):
    """Return n coerced to a positive odd integer."""
    n = int(max(1, n))
    return n if (n % 2 == 1) else (n + 1)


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
    fallback_f=0.15,
):
    """
    Estimate physical width from second-derivative inflection points.

    Search is restricted to [centre - search_nsigma*sigma, centre + ...]
    and inflections are chosen closest to centre ± sigma.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    out = {
        "physical_width_m": np.nan,
        "width_asymmetry_m": np.nan,
        "physical_width_method": "FAILED",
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
                out["physical_width_method"] = "THRESHOLD_FALLBACK"
        return out

    xw = x[in_win]
    yw = y[in_win]
    if len(xw) < 5:
        return out

    dx_local = float(np.nanmedian(np.diff(xw))) if len(xw) > 1 else np.nan
    if not np.isfinite(dx_local) or dx_local <= 0:
        return out

    smooth_len_m = max(float(smooth_alpha), 0.05) * float(sigma_m)
    w = _ensure_odd(int(round(smooth_len_m / dx_local)))
    w = max(5, w)
    if w >= len(yw):
        w = len(yw) if (len(yw) % 2 == 1) else (len(yw) - 1)
    if w < 5:
        if np.isfinite(amplitude) and np.isfinite(baseline):
            level = float(baseline + float(fallback_f) * float(amplitude))
            xl, xr = _threshold_crossing_from_centre(x, y, centre_m, level)
            if np.isfinite(xl) and np.isfinite(xr) and xr > xl:
                out["physical_width_m"] = float(xr - xl)
                out["width_asymmetry_m"] = float(0.5 * (xl + xr) - centre_m)
                out["physical_width_method"] = "THRESHOLD_FALLBACK"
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
                out["physical_width_method"] = "THRESHOLD_FALLBACK"
        return out

    out["physical_width_m"] = float(x_right - x_left)
    out["width_asymmetry_m"] = float(0.5 * (x_left + x_right) - centre_m)
    out["physical_width_method"] = "INFLECTION"
    return out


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


def _uncertainty_analytical(sigma_m, amplitude, r2, canopy_frac, dx,
                             min_r2=0.05):
    """
    Analytical fallback for 1-sigma positional uncertainty.

    The centre of a Gaussian is localised with uncertainty approximately
    sigma / sqrt(N_eff), modulated by SNR (amplitude) and fit quality (R2).
    Canopy occlusion adds a penalty proportional to the occluded fraction.
    """
    if not np.isfinite(sigma_m) or sigma_m <= 0:
        return np.nan
    if not np.isfinite(amplitude) or amplitude <= 0:
        return np.nan

    N_eff   = max(2.0 * sigma_m / dx, 1.0)
    r2_eff  = max(float(r2), min_r2)
    # sigma_centre_unc_m is positional uncertainty, not channel-width sigma.
    sigma_centre_unc_m = (sigma_m / np.sqrt(N_eff)) * (1.0 / amplitude) * (1.0 / np.sqrt(r2_eff))

    if np.isfinite(canopy_frac):
        sigma_centre_unc_m *= (1.0 + 1.8 * canopy_frac)

    return float(sigma_centre_unc_m)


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


def _sigma_resolution_thresholds(
    pixel_size,
    dx,
    transect_angle_deg=None,
    min_fwhm_samples_high=2.0,
    min_fwhm_samples_low=1.0,
    psf_support_m=None,
    min_channel_width_m=None,
):
    """
    Build fit and classification sigma thresholds from effective support.

        Thresholds are based on effective along-transect independent spacing,
        combining:
            - observed sampling step (`dx`)
            - angle-adjusted pixel crossing spacing
            - optional PSF support term

        The returned sigma thresholds map FWHM sample-count rules into metres:
            sigma = (n_samples * dx_eff) / 2.355

    - sigma_opt_lb_m: numerical lower bound for optimization
    - sigma_resolve_low_m: below this width is treated as unresolved
    - sigma_highqual_min_m: minimum sigma for HIGH-quality classification
    - dx_eff: effective independent spacing along transect
    """
    dx_obs = float(dx) if np.isfinite(dx) and dx > 0 else float(pixel_size)
    dx_grid = _effective_grid_spacing(pixel_size, transect_angle_deg)
    dx_psf = float(psf_support_m) if (psf_support_m is not None and np.isfinite(psf_support_m) and psf_support_m > 0) else 0.0
    dx_eff = max(dx_obs, dx_grid, dx_psf)

    n_low = max(float(min_fwhm_samples_low), 0.5)
    n_high = max(float(min_fwhm_samples_high), n_low)

    # Resolution thresholds are sigma-space gates derived from FWHM sample
    # counts and effective support spacing along the transect.
    sigma_opt_lb_m = max(0.25 * dx_eff, 1.0)
    sigma_resolve_low_m = max((n_low * dx_eff) / 2.355, sigma_opt_lb_m)
    sigma_highqual_min_m = max((n_high * dx_eff) / 2.355, sigma_resolve_low_m)

    if min_channel_width_m is not None and np.isfinite(min_channel_width_m) and min_channel_width_m > 0:
        sigma_phys_m = float(min_channel_width_m) / 2.355
        sigma_resolve_low_m = max(sigma_resolve_low_m, sigma_phys_m)
        sigma_highqual_min_m = max(sigma_highqual_min_m, sigma_phys_m)

    return sigma_opt_lb_m, sigma_resolve_low_m, sigma_highqual_min_m, dx_eff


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


def transect_angle_from_geometry(transect_geom):
    """
    Return transect orientation angle (degrees) from a LineString.

    Angle is computed in the projected CRS (e.g., UTM) from first to last
    coordinate using arctan2(dy, dx), wrapped to [0, 180). This is suitable
    for angle-aware sampling support calculations.
    """
    coords = list(transect_geom.coords)
    if len(coords) < 2:
        return np.nan

    x0, y0 = coords[0][0], coords[0][1]
    x1, y1 = coords[-1][0], coords[-1][1]
    dx = float(x1 - x0)
    dy = float(y1 - y0)
    if dx == 0.0 and dy == 0.0:
        return np.nan

    return float(np.degrees(np.arctan2(dy, dx)) % 180.0)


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
    centre_m=np.nan,            centre_m_std=np.nan,
    amplitude=np.nan,           sigma_m=np.nan,
    width_m=np.nan,             baseline=np.nan,
    physical_width_m=np.nan,    width_asymmetry_m=np.nan,
    r2=np.nan,                  bic=np.nan,
    bic_1g=np.nan,              bic_2g=np.nan,
    flag="FAILED",              flag_reason="FAILED",
    raw_peak_m=np.nan,
    n_channels=1,
    braided_suspect=False,
    mass=np.nan,
    secondary_centre_m=np.nan,  secondary_mass=np.nan,
    secondary_amplitude=np.nan, secondary_sigma_m=np.nan,
    secondary_width_m=np.nan,   secondary_baseline=np.nan,
    canopy_frac=np.nan,         ndvi_peak=np.nan,
    physical_width_method="FAILED",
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
        "width_m":            np.nan,
        "physical_width_m":   np.nan,
        "width_asymmetry_m":  np.nan,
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
        "secondary_width_m":   np.nan,
        "secondary_baseline":  np.nan,
        "canopy_frac":         np.nan,
        "ndvi_peak":          np.nan,
        "physical_width_method": "FAILED",
        "n_channels":         1,
        "braided_suspect":    False,
        "flag":               flag,
        "flag_reason":        flag_reason,
    })
    return out


def fit_channel_transect(
    dists_m,
    index_vals,
    ndvi_vals=None,
    centre_zone=None,
    prev_centre_m=None,
    # ---- Temporal continuity -----------------------------------------
    search_radius_m=600.0,
    # ---- Detection thresholds (NDWI defaults) ------------------------
    min_amplitude=0.10,
    max_sigma_m=750.0,
    min_r2=0.30,
    bic_preference=2.0,
    ndvi_canopy_thresh=0.35,
    occlusion_thresh=-0.1,
    canopy_frac_thresh=0.40,
    typical_channel_sigma=None,
    pixel_size=30.0,
    index_type="NDWI",
    transect_angle_deg=None,
    min_fwhm_samples_high=2.0,
    min_fwhm_samples_low=1.0,
    psf_support_m=None,
    min_channel_width_m=None,
    physical_width_search_nsigma=3.0,
    physical_width_smooth_alpha=0.2,
    physical_width_min_points=9,
    physical_width_fallback_f=0.15,
    return_secondary_params=True,
):
    """
    Fit a 1-D Gaussian (or two-Gaussian mixture) to a water-index transect.

    Channel centre is recovered from the Gaussian peak position; channel width
    is derived from FWHM = 2.355 * sigma.  No binary water mask or centreline
    extraction is required.

    Parameters
    ----------
    dists_m             : 1-D array, along-transect distances (m)
    index_vals          : 1-D array, NDWI or AWEI values (NaN allowed)
    ndvi_vals           : 1-D array, NDVI aligned with index_vals (optional)
    centre_zone         : boolean array from compute_valley_zone()
    prev_centre_m       : channel centre from the previous time step (m).
                          Restricts fit to +- search_radius_m of this position.
    search_radius_m     : half-width of the temporal continuity window (m).
    min_amplitude       : minimum peak amplitude to accept as real water
    max_sigma_m         : maximum Gaussian sigma (m)
    min_r2              : R2 threshold for HIGH flag
    bic_preference      : delta-BIC required to prefer two-Gaussian model
    occlusion_thresh    : index value below which water signal is suppressed
    canopy_frac_thresh  : Gaussian-weighted canopy fraction for OCCLUDED flag
    typical_channel_sigma : expected sigma (m) for normal channel width.
                          Fits with sigma > 1.5x this are downgraded to LOW.
    pixel_size          : nominal pixel spacing (m)
    index_type          : "NDWI" or "AWEI"
    transect_angle_deg  : optional transect orientation angle (degrees, UTM grid)
                          used to compute effective pixel crossing spacing
    min_fwhm_samples_high : minimum effective samples across FWHM required
                            for HIGH quality classification
    min_fwhm_samples_low  : minimum effective samples across FWHM required
                            to avoid unresolved-width downgrade
    psf_support_m       : optional sensor blur support (m); folded into
                          effective spacing threshold
    min_channel_width_m : optional physical minimum channel width (m)
    physical_width_search_nsigma : half-window size in sigma units for
                          inflection search around fitted centre
    physical_width_smooth_alpha : smoothing scale as fraction of sigma
                          used by Savitzky-Golay before differentiation
    physical_width_min_points : minimum points in the sigma-window
                          required to attempt inflection width
    physical_width_fallback_f : fallback threshold level (fraction of
                          amplitude above baseline) if inflections fail

    Returns
    -------
    dict
        centre_m            sub-pixel channel centre (m along transect)
        centre_m_std        1-sigma positional uncertainty (m); NaN when pinned
        amplitude           peak above baseline (index units)
        sigma_m             Gaussian sigma (m)
        width_m             FWHM = 2.355 * sigma (m)
        physical_width_m    inflection-derived physical width (m)
        width_asymmetry_m   physical-midpoint offset from Gaussian centre (m)
        physical_width_method INFLECTION | THRESHOLD_FALLBACK | FAILED
        baseline            background index level
        r2                  R2 of winning model; NaN when centre is pinned
        bic                 BIC of winning model
        flag                HIGH | LOW | FAILED | OCCLUDED
        flag_reason         specific rejection reason (empty string when HIGH).
                    Includes LOW_UNRESOLVED / LOW_RESOLUTION /
                    UNRESOLVED_WIDTH for
                    resolution-limited fits.
        braided_suspect     True when BIC prefers two-Gaussian model
        raw_peak_m          argmax position (m)
        n_channels          1 or 2
        mass                amplitude * sigma
        secondary_centre_m  secondary thread centre (m) when n_channels=2
        secondary_mass      secondary thread mass when n_channels=2
        secondary_amplitude secondary thread peak amplitude when n_channels=2
        secondary_sigma_m   secondary thread Gaussian sigma (m) when n_channels=2
        secondary_width_m   secondary FWHM = 2.355 * secondary_sigma_m
        secondary_baseline  shared baseline (same as ``baseline``; included for
                            completeness when return_secondary_params=True)
        return_secondary_params : bool, default True
            When False the six ``secondary_*`` keys are stripped from the
            returned dict.  Use False for minimal-column output (e.g. when
            building a tidy summary table and secondary columns are unwanted).
        canopy_frac         Gaussian-weighted canopy fraction
        ndvi_peak           peak NDVI in 2-sigma channel zone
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
    # 4.  No-NDVI no-signal guard
    # ------------------------------------------------------------------
    # OCCLUDED should be reserved for canopy-supported evidence (NDVI-aware
    # path in step 16). Without NDVI, this branch can only indicate lack of
    # detectable water signal in the centre zone, not true channel occlusion.
    if ndvi_w is None:
        if cz.any() and float(y[cz].max()) < occlusion_thresh:
            result["flag"]        = "FAILED"
            result["flag_reason"] = "FLAT_SIGNAL"
            return result

    # ------------------------------------------------------------------
    # 5.  Initial parameter estimates
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Pre-fit flat-signal guard
    # ------------------------------------------------------------------
    # If the profile IQR is below half the minimum amplitude, there is no
    # detectable channel signal. Return FLAT_SIGNAL immediately, before any
    # fitting attempt, so BOUNDS_VIOLATION from degenerate adaptive bounds
    # cannot mask this genuine no-signal case.
    signal_iqr = float(np.nanpercentile(y, 75) - np.nanpercentile(y, 25))
    if not np.isfinite(signal_iqr) or signal_iqr < 0.5 * min_amplitude:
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
    sigma_opt_lb_m, sigma_resolve_low_m, sigma_highqual_min_m, dx_eff = _sigma_resolution_thresholds(
        pixel_size=pixel_size,
        dx=dx,
        transect_angle_deg=transect_angle_deg,
        min_fwhm_samples_high=min_fwhm_samples_high,
        min_fwhm_samples_low=min_fwhm_samples_low,
        psf_support_m=psf_support_m,
        min_channel_width_m=min_channel_width_m,
    )
    p0_sig = float(np.clip(p0_sig, sigma_opt_lb_m, max_sigma_m))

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

    bounds_1g = (
        [min_amplitude_fit, x[0],  sigma_opt_lb_m,  base_min],
        [amp_max,           x[-1], max_sigma_m, base_max],
    )

    # ------------------------------------------------------------------
    # 7.  Single-Gaussian fit
    # ------------------------------------------------------------------
    try:
        popt1, pcov1 = curve_fit(
            _gaussian_1d, x, y,
            p0=[p0_amp, p0_cen, p0_sig, p0_base],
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
            [0.01, x[0],  sigma_opt_lb_m, 0.01, x[0],  sigma_opt_lb_m,  base_min],
            [amp_max, x[-1], max_sigma_m,
             amp_max, x[-1], max_sigma_m, base_max],
        )
        try:
            popt2, pcov2 = curve_fit(
                _gaussian_2, x, y,
                p0=[a1_, c1_, s_init, a2_, c2_, s_init, p0_base],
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
    # 11.  R2 of winning model
    # ------------------------------------------------------------------
    # Computed from the winning fit parameters.  Marked NaN when the centre
    # has been pinned (the fit was at a different position, so this R2 does
    # not describe quality at the reported centre).
    if _continuity_downgraded:
        r2 = np.nan
    else:
        y_pred = (_gaussian_2(x, *popt2) if use_two
                  else _gaussian_1d(x, *popt1))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2     = float(1.0 - rss_win / ss_tot) if ss_tot > 0 else 0.0

    # ------------------------------------------------------------------
    # 11.5  Secondary physical width from profile inflections
    # ------------------------------------------------------------------
    if _continuity_downgraded:
        phys = {
            "physical_width_m": np.nan,
            "width_asymmetry_m": np.nan,
            "physical_width_method": "FAILED",
        }
    else:
        phys = _physical_width_from_inflections(
            x=x,
            y=y,
            centre_m=cen,
            sigma_m=sig,
            amplitude=amp,
            baseline=base,
            search_nsigma=physical_width_search_nsigma,
            smooth_alpha=physical_width_smooth_alpha,
            min_points=physical_width_min_points,
            fallback_f=physical_width_fallback_f,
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
    if _continuity_downgraded:
        cen_std = np.nan
    else:
        if not np.isfinite(cen_std):
            cen_std = _uncertainty_analytical(sig, amp, r2, canopy_frac, dx)
        if np.isfinite(cen_std):
            cen_std = float(max(cen_std, pixel_size / 2.0))

    # ------------------------------------------------------------------
    # 14.  Populate result
    # ------------------------------------------------------------------
    result.update(dict(
        centre_m           = float(cen),
        centre_m_std       = cen_std,
        amplitude          = float(amp),
        sigma_m            = float(sig),
        width_m            = float(2.355 * sig),
        physical_width_m   = float(phys["physical_width_m"]),
        width_asymmetry_m  = float(phys["width_asymmetry_m"]),
        physical_width_method = str(phys["physical_width_method"]),
        baseline           = float(base),
        r2                 = r2,
        bic                = bic_win,
        bic_1g             = bic1,
        bic_2g             = bic2,
        n_channels         = n_ch,
        mass               = mass,
        secondary_centre_m  = float(sec_cen),
        secondary_mass      = float(sec_mass),
        secondary_amplitude = float(sec_amp) if np.isfinite(sec_amp) else np.nan,
        secondary_sigma_m   = float(sec_sig) if np.isfinite(sec_sig) else np.nan,
        secondary_width_m   = float(2.355 * sec_sig) if np.isfinite(sec_sig) else np.nan,
        secondary_baseline  = float(base) if use_two else np.nan,
        canopy_frac         = canopy_frac,
        ndvi_peak          = ndvi_peak,
    ))

    # ------------------------------------------------------------------
    # 15.  Early return for continuity-pinned observations
    # ------------------------------------------------------------------
    # Quality metrics (r2, cen_std) are NaN for pinned positions.  Skip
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

    # [FLAT_SIGNAL guard moved to pre-fit — see step 5 below]

    # ------------------------------------------------------------------
    # 17.3  Width resolvability guard
    # ------------------------------------------------------------------
    # Keep centre estimation sub-pixel, but enforce a minimum resolved width
    # in effective samples (angle-aware + sampling-aware).
    if not np.isfinite(sig):
        out = _make_failed(result, flag="FAILED", flag_reason="UNRESOLVED_WIDTH")
        out["raw_peak_m"] = result["raw_peak_m"]
        return out

    # ------------------------------------------------------------------
    # 17.4  Core quality classification
    # ------------------------------------------------------------------
    # Sigma naming in this section:
    #   sig                  -> fitted channel-shape sigma from Gaussian fit
    #   sigma_resolve_low_m  -> unresolved-width cutoff
    #   sigma_highqual_min_m -> minimum sigma for HIGH eligibility
    if (r2 >= min_r2
            and amp >= min_amplitude
            and np.isfinite(snr) and snr >= 2.0
            and sigma_highqual_min_m <= sig <= max_sigma_m):
        result["flag"]        = "HIGH"
        result["flag_reason"] = ""

    elif sig < sigma_resolve_low_m:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_UNRESOLVED"

    elif sig < sigma_highqual_min_m:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_RESOLUTION"

    elif amp < min_amplitude:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_AMP"

    elif r2 < min_r2:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_R2"

    elif not np.isfinite(snr) or snr < 2.0:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_SNR"

    elif sig > max_sigma_m:
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_SIGMA"

    else:
        # Should not be reachable: all failure modes above are covered.
        # If reached, something is inconsistent — flag conservatively.
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_SNR"

    # ------------------------------------------------------------------
    # 17.5  Wide single-thread downgrade
    # ------------------------------------------------------------------
    if (result["flag"] in ("HIGH", "LOW")
            and typical_channel_sigma is not None
            and sig > 1.5 * typical_channel_sigma):
        result["flag"]        = "LOW"
        result["flag_reason"] = "LOW_WIDE"

    # ------------------------------------------------------------------
    # 17.6  Morphology flag (independent of quality)
    # ------------------------------------------------------------------
    result["braided_suspect"] = bool(use_two)

    # ------------------------------------------------------------------
    # 17.7  Strip secondary params if caller opted out
    # ------------------------------------------------------------------
    if not return_secondary_params:
        for _k in ("secondary_amplitude", "secondary_sigma_m",
                   "secondary_width_m",   "secondary_baseline"):
            result.pop(_k, None)

    return result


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
    Run fit_channel_transect() over the time axis of an xarray Dataset.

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

        res = fit_channel_transect(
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
                           channel_width_m=None,
                           max_jump_factor=1.5,
                           max_jump_rate_m_yr=None,
                           robust_jump_k=2.0,
                           robust_jump_min_steps=6,
                           pixel_size=30.0, min_high_fraction=0.4):
    """
    Weighted ordinary least-squares regression of centre_m on year.

    Same-channel filter
    -------------------
    If channel_width_m is supplied, any year-on-year position jump exceeding
    max_jump_factor × channel_width_m is treated as a non-migration event
    (avulsion or tracking error) and excluded from the regression. The goal
    is to track LATERAL MIGRATION of the same channel, not sudden relocations.

    Rationale: a real migrating channel moves continuously at rates typically
    << its own width per year. A jump of 3× channel width in a single year
    almost certainly represents either (a) an avulsion to a new channel, or
    (b) the Gaussian locking onto a different water body. Neither belongs in
    a migration rate estimate.

    Weights
    -------
    1 / sigma^2 from centre_m_std. CONTINUITY observations (NaN std) receive
    weight based on 3× median std — included but down-weighted.

    Parameters
    ----------
    years             : array of years (int or float)
    centre_m          : array of lateral positions (m)
    centre_m_std      : array of 1-sigma uncertainties (m); NaN for pinned obs
    channel_width_m   : scalar or array of FWHM channel widths (m).
                        If scalar, same threshold applied to all years.
                        If array, per-year threshold used (median over 5
                        preceding years recommended for stability).
    max_jump_factor   : maximum allowed year-on-year jump as multiple of
                        channel_width_m. Default 1.5.
                        Rule of thumb: most meandering rivers migrate <0.5×
                        their width per year; 1.5× leaves generous margin.
    max_jump_rate_m_yr: optional absolute cap on allowed migration rate
                        between adjacent observations (m/yr). If set, this
                        acts as an additional hard safety bound.
    robust_jump_k     : robust outlier multiplier for data-driven same-channel
                        continuity filtering. A step is rejected if its
                        per-year rate departs from the transect's robust
                        median step-rate by more than robust_jump_k × MAD.
    robust_jump_min_steps : minimum number of finite adjacent step rates
                        needed to estimate robust continuity statistics.
    pixel_size        : nominal pixel size (m)
    min_high_fraction : minimum fraction of valid obs required

    Returns
    -------
    dict: rate_m_yr, rate_std, r2, p_value, n_obs,
          net_displacement_ols_m, n_jumps_excluded
    """
    years    = np.asarray(years,    dtype=float)
    centre_m = np.asarray(centre_m, dtype=float)

    # ── Same-channel filter ───────────────────────────────────────────────────
    # Mask out position jumps that are too large to represent migration of the
    # SAME channel. This is distinct from avulsion detection: we do not label
    # the event, we simply exclude the observations on either side of the jump
    # from the migration regression so they cannot bias the rate estimate.
    n_jumps_excluded = 0
    use_rate_cap = (max_jump_rate_m_yr is not None
                    and np.isfinite(max_jump_rate_m_yr)
                    and float(max_jump_rate_m_yr) > 0)

    # Data-driven continuity envelope (method-based, per transect):
    # derive a robust central migration-step rate and spread from finite
    # adjacent rates; then reject jumps that are statistical outliers.
    robust_rate_cap = np.inf
    if np.isfinite(robust_jump_k) and float(robust_jump_k) > 0:
        dyear = np.diff(years)
        dcentre = np.diff(centre_m)
        ok_step = np.isfinite(dyear) & (np.abs(dyear) > 0) & np.isfinite(dcentre)
        if int(ok_step.sum()) >= int(max(3, robust_jump_min_steps)):
            step_rates = np.abs(dcentre[ok_step] / dyear[ok_step])
            if len(step_rates) > 0:
                med_rate = float(np.nanmedian(step_rates))
                mad_rate = float(np.nanmedian(np.abs(step_rates - med_rate)))
                robust_sigma = 1.4826 * mad_rate
                # If MAD collapses, fall back to upper quantile to avoid
                # zero-threshold behaviour on nearly constant series.
                if (not np.isfinite(robust_sigma)) or robust_sigma <= 0:
                    q95 = float(np.nanpercentile(step_rates, 95))
                    robust_rate_cap = q95 if np.isfinite(q95) and q95 > 0 else np.inf
                else:
                    robust_rate_cap = med_rate + float(robust_jump_k) * robust_sigma

    if channel_width_m is not None or use_rate_cap or np.isfinite(robust_rate_cap):
        cm_filtered = centre_m.copy()
        # Build per-year width threshold array
        if np.isscalar(channel_width_m):
            w_thresh = np.full(len(years), float(channel_width_m))
        elif channel_width_m is not None:
            w_thresh = np.asarray(channel_width_m, dtype=float)
            if len(w_thresh) != len(years):
                w_thresh = np.full(len(years), float(np.nanmedian(w_thresh)))
        else:
            w_thresh = np.full(len(years), np.inf)

        threshold_w = max_jump_factor * w_thresh   # per-step width threshold (m)

        for i in range(1, len(cm_filtered)):
            if not (np.isfinite(cm_filtered[i]) and np.isfinite(cm_filtered[i-1])):
                continue
            dt = abs(float(years[i] - years[i - 1]))
            if not np.isfinite(dt) or dt <= 0:
                continue
            jump = abs(cm_filtered[i] - cm_filtered[i-1])
            thr_w = threshold_w[i] if np.isfinite(threshold_w[i]) else np.inf
            thr_data = (robust_rate_cap * dt) if np.isfinite(robust_rate_cap) else np.inf
            thr_r = (float(max_jump_rate_m_yr) * dt) if use_rate_cap else np.inf
            thr = min(thr_w, thr_data, thr_r)
            if jump > thr:
                # Exclude the year AFTER the jump (the jumped-to position).
                # The year before is retained: it is a valid channel position.
                cm_filtered[i] = np.nan
                n_jumps_excluded += 1
        centre_m = cm_filtered

    valid = np.isfinite(centre_m) & np.isfinite(years)
    if valid.sum() < max(4, int(len(years) * min_high_fraction)):
        return dict(rate_m_yr=np.nan, rate_std=np.nan, r2=np.nan,
                    p_value=np.nan, n_obs=int(valid.sum()),
                    net_displacement_ols_m=np.nan,
                    n_jumps_excluded=n_jumps_excluded)

    yr = np.array(years,    dtype=float)[valid]
    cm = np.array(centre_m, dtype=float)[valid]

    if centre_m_std is not None:
        std_ = np.array(centre_m_std, dtype=float)[valid]
        # Exclude pinned (NaN std) observations from weighted regression
        has_weight = np.isfinite(std_) & (std_ > 0)
        if has_weight.any():
            med_std = float(np.nanmedian(std_[has_weight]))
        else:
            med_std = pixel_size
        std_[~has_weight] = med_std * 3.0   # penalise pinned obs with 3x median weight
        std_min = pixel_size / 2.0
        std_max = max(2.0 * float(np.nanpercentile(std_, 95)), std_min + 1.0)
        std_    = np.clip(std_, std_min, std_max)
        w       = 1.0 / std_ ** 2
    else:
        w = np.ones(valid.sum())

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

    n   = valid.sum()
    dof = n - 2
    mse = ss_res / dof if dof > 0 else np.nan
    Sxx = float(np.sum(w * (yr - np.average(yr, weights=w)) ** 2))
    se  = float(np.sqrt(mse / Sxx)) if (Sxx > 0 and np.isfinite(mse)) else np.nan
    tst = float(slope / se) if (se and se > 0) else np.nan
    pv  = float(2 * stats.t.sf(abs(tst), dof)) if np.isfinite(tst) else np.nan

    return dict(
        rate_m_yr              = float(slope),
        rate_std               = se,
        r2                     = r2,
        p_value                = pv,
        n_obs                  = int(n),
        # OLS-extrapolated net displacement = slope * (last_year - first_year).
        # Differs from observed C(last)-C(first) in migration_kinematics.
        net_displacement_ols_m = float(slope * (yr[-1] - yr[0])),
        n_jumps_excluded       = n_jumps_excluded,
    )


# ====================================================================
# 8.  Migration summary table
# ====================================================================

def build_migration_table(fit_records_df,
                          transect_id_col="transect_id",
                          year_col="year",
                          centre_col="centre_m",
                          centre_std_col="centre_m_std",
                          flag_col="flag",
                          width_col="width_m",
                          max_jump_factor=1.5,
                          max_jump_rate_m_yr=None,
                          robust_jump_k=4.5,
                          robust_jump_min_steps=6):
    """
    Aggregate per-(transect, year) fit records into one row per transect.

    Returns migration rate, width trend, and associated statistics.
    Column names are prefixed 'mig_' for migration metrics.
    """
    rows = []
    for tid, grp in fit_records_df.groupby(transect_id_col):
        grp = grp.sort_values(year_col)
        yr  = grp[year_col].values
        cm  = grp[centre_col].values
        csd = grp[centre_std_col].values if centre_std_col in grp.columns else None
        wid = grp[width_col].values      if width_col      in grp.columns else None

        # Pass channel_width_m to same-channel filter so large jumps are
        # excluded from migration regression. Use median FWHM of the
        # transect as a stable scalar threshold.
        med_width = float(np.nanmedian(wid)) if wid is not None else None

        mig = compute_migration_rate(
            yr,
            cm,
            csd,
            channel_width_m=med_width,
            max_jump_factor=max_jump_factor,
            max_jump_rate_m_yr=max_jump_rate_m_yr,
            robust_jump_k=robust_jump_k,
            robust_jump_min_steps=robust_jump_min_steps,
        )

        width_row = {}
        if wid is not None:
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

        rows.append({
            transect_id_col: tid,
            **{f"mig_{k}": v for k, v in mig.items()},
            **width_row,
        })

    return pd.DataFrame(rows)


def flag_temporal_outliers(
    df_fits,
    transect_id_col="transect_id",
    year_col="year",
    centre_col="centre_m",
    flag_col="flag",
    flag_reason_col="flag_reason",
    high_flag="HIGH",
    include_low=True,
    mad_multiplier=3.0,
    min_high_obs=5,
    output_outlier_col="temporal_outlier",
    output_envelope_col="temporal_envelope_m",
):
    """
    Flag transect-year observations whose centre_m falls outside the
    MAD-based envelope of the per-transect time series.

    The envelope is computed from HIGH (and optionally LOW) observations
    only, making it resistant to the very outliers it is designed to catch.
    Flagged observations are marked in output_outlier_col and their
    flag_reason is updated to TEMPORAL_OUTLIER; flag is downgraded to LOW
    rather than FAILED so that centre_m is retained for inspection but
    down-weighted in migration regression via the NaN centre_m_std path.

    Parameters
    ----------
    mad_multiplier  : envelope half-width in MAD units (default 3.0)
                      3.0 corresponds roughly to ±4.5σ for Gaussian data;
                      use 2.5 for tighter rejection on noisy systems
    min_high_obs    : minimum HIGH observations required to compute the
                      envelope; transects below this threshold are skipped
                      (no constraint applied)
    include_low     : if True, LOW observations also contribute to the
                      MAD calculation alongside HIGH

    Returns
    -------
    df_fits with added columns:
        temporal_outlier    : bool  — True if outside MAD envelope
        temporal_envelope_m : float — half-width of envelope (MAD × multiplier)
        centre_m_tcon       : float — centre_m where in-envelope, else NaN
    """
    df = df_fits.copy()
    df[output_outlier_col]  = False
    df[output_envelope_col] = np.nan
    df["centre_m_tcon"]     = df[centre_col].copy()

    for tid, grp in df.groupby(transect_id_col):

        # ── Compute envelope from HIGH (+ optionally LOW) observations ────────
        if include_low:
            ref_mask = grp[flag_col].isin([high_flag, "LOW"])
        else:
            ref_mask = grp[flag_col] == high_flag

        ref_centres = grp.loc[ref_mask, centre_col].dropna()

        if len(ref_centres) < min_high_obs:
            # Too few observations to form a reliable envelope — skip
            continue

        median_c = float(ref_centres.median())
        mad_c    = float((ref_centres - median_c).abs().median())

        # MAD = 0 means all observations are identical — skip
        # (perfectly stable transect OR all values the same artefact)
        if mad_c < 1e-6:
            continue

        half_width = mad_multiplier * mad_c
        lo = median_c - half_width
        hi = median_c + half_width

        # ── Apply to all observations for this transect ───────────────────────
        idx       = grp.index
        centres   = df.loc[idx, centre_col]
        has_val   = np.isfinite(centres)
        is_out    = has_val & ((centres < lo) | (centres > hi))

        df.loc[idx[is_out],  output_outlier_col]  = True
        df.loc[idx,          output_envelope_col] = half_width
        df.loc[idx[is_out],  "centre_m_tcon"]     = np.nan

        # Downgrade flag to LOW (not FAILED — preserve for inspection)
        # Only downgrade HIGH/LOW — do not touch OCCLUDED/FAILED
        downgradeable = is_out & df.loc[idx, flag_col].isin([high_flag, "LOW"])
        if flag_reason_col in df.columns:
            df.loc[idx[downgradeable], flag_reason_col] = "TEMPORAL_OUTLIER"

    n_flagged = df[output_outlier_col].sum()
    n_total   = np.isfinite(df[centre_col]).sum()
    print(f"Temporal outliers flagged : {n_flagged} of {n_total} "
          f"({100 * n_flagged / max(n_total, 1):.1f}%)")
    print(f"Per-transect envelope     : "
          f"median {df[output_envelope_col].median():.0f} m  "
          f"(MAD × {mad_multiplier})")

    return df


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
        net_displacement_m   : observed C(last) - C(first) [metres]
        cumulative_centre_m  : C(t) - C(year0) array [metres]
        total_path_m         : sum |delta C| over measured (non-filled) steps
        path_sinuosity       : total_path / |net_displacement|
        directional_persistence
        oscillation_ratio    : 1 - |net| / total_path
    """
    valid = np.isfinite(centre_m) & np.isfinite(years)
    if valid.sum() < min_obs:
        return dict(
            rate_m_yr=np.nan, rate_std=np.nan, r2=np.nan, p_value=np.nan,
            n_obs=int(valid.sum()), net_displacement_m=np.nan,
            cumulative_centre_m=np.full(len(centre_m), np.nan),
            total_path_m=np.nan, path_sinuosity=np.nan,
            directional_persistence=np.nan, oscillation_ratio=np.nan,
        )

    yr = np.asarray(years,    dtype=float)[valid]
    cm = np.asarray(centre_m, dtype=float)[valid]

    if centre_m_std is not None:
        std_ = np.asarray(centre_m_std, dtype=float)[valid]
        has_weight = np.isfinite(std_) & (std_ > 0)
        med_std = float(np.nanmedian(std_[has_weight])) if has_weight.any() else pixel_size
        std_[~has_weight] = med_std * 3.0
        std_min = pixel_size / 2.0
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

    sinuosity = float(total_path / abs(net)) if net != 0.0 else np.inf
    osc_ratio = float(1.0 - abs(net) / total_path) if total_path > 0 else np.nan

    return dict(
        rate_m_yr              = float(slope),
        rate_std               = se,
        r2                     = r2,
        p_value                = pv,
        n_obs                  = int(n),
        net_displacement_m     = net,
        cumulative_centre_m    = cumulative,
        total_path_m           = total_path,
        path_sinuosity         = sinuosity,
        directional_persistence = dp,
        oscillation_ratio      = osc_ratio,
    )


# ====================================================================
# 11.  Adaptive threshold estimation
# ====================================================================

def estimate_adaptive_thresholds(profiles_sample, x_array,
                                 amp_percentile=10,
                                 noise_percentile=15):
    """
    Estimate fit thresholds from a representative sample of profiles.

    Run once before the main fitting loop; pass the output to
    fit_channel_transect() via **fit_kwargs.

    Parameters
    ----------
    profiles_sample : list of 1-D arrays, each an NDWI profile
    x_array         : 1-D array of along-transect distances (m)
    amp_percentile  : amplitude percentile below which fits are noise
    noise_percentile: baseline percentile used for occlusion_thresh

    Returns
    -------
    dict: min_amplitude, typical_channel_sigma, occlusion_thresh
    """
    from scipy.optimize import curve_fit as _curve_fit

    def _g1d(x, a, c, s, b):
        return b + a * np.exp(-0.5 * ((x - c) / s) ** 2)

    amps, sigmas, baselines = [], [], []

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
            sigmas.append(popt[2])
            baselines.append(popt[3])
        except (RuntimeError, ValueError):
            pass

    if len(amps) < 10:
        warnings.warn("Too few successful fits for adaptive thresholds; "
                      "returning fixed defaults.")
        return dict(min_amplitude=0.05,
                    typical_channel_sigma=None,
                    occlusion_thresh=-0.05)

    amps      = np.array(amps)
    sigmas    = np.array(sigmas)
    baselines = np.array(baselines)

    noise_cut   = float(np.percentile(amps, 20))
    signal_amps = amps[amps > noise_cut]
    min_amp     = float(np.percentile(signal_amps, amp_percentile)) \
                  if len(signal_amps) > 0 else 0.05

    typical_sig = float(np.median(sigmas))
    occ_thresh  = float(np.percentile(baselines, noise_percentile))

    return dict(
        min_amplitude         = round(min_amp, 3),
        typical_channel_sigma = round(typical_sig, 1),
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
    print("channel_tracker v6.2 loaded.")
    print("  Exports: fit_channel_transect(), track_channel_timeseries(),")
    print("           compute_valley_zone(), transect_angle_from_geometry(),")
    print("           precompute_valley_zones(),")
    print("           compute_migration_rate(), interpolate_gaps(),")
    print("           build_migration_table(), detect_avulsions(),")
    print("           migration_kinematics(), estimate_adaptive_thresholds(),")
    print("           compute_braiding_index()")
    print("  Index type: NDWI (default) | set index_type='AWEI' and adjust thresholds")
    print("  flag_reason field: LOW_AMP | LOW_R2 | LOW_SNR | LOW_WIDE |")
    print("                     LOW_UNRESOLVED | LOW_RESOLUTION | CONTINUITY |")
    print("                     FLAT_SIGNAL |")
    print("                     UNRESOLVED_WIDTH |")
    print("                     OCCLUDED | FAILED")
