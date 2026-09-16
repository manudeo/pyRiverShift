# ============================================================================
# SENSITIVITY ANALYSIS — channel_tracker
# Upper Zambezi / Luanginga · Real Landsat NDWI data
# @Manudeo Singh (2026), refactored by Claude (Anthropic)
# ============================================================================
# We need to run it AFTER following variables exist:
#
#   ds               xarray Dataset  (year, y, x)  NDWI + NDVI
#   transects        GeoDataFrame    N transects, cols: transect_id,
#                                    along_valley_m, geometry  [UTM 32734]
#   valley_union     shapely geometry of valley floor polygon
#   x_arrays         dict{transect_id → np.ndarray}  along-track dists (m)
#   FIT_PARAMS       dict  — our calibrated thresholds from §2
#   TRANSECT_ID_COL  "transect_id"
#   ALONG_VALLEY_COL "along_valley_m"
#   YEARS_IN_DS      np.ndarray of integer years in ds
#   FIGURE_DIR       Path  — where paper figures are saved
#
# All sensitivity figures are saved to FIGURE_DIR / "sensitivity/".
#
# Requires channel_tracker.py on the Python path, plus numpy, pandas,
# matplotlib, shapely, and tqdm.
# ============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

from channel_tracker import (
    build_migration_table,
    compute_valley_zone,
    fit_channel_position,
    transect_angle_from_geometry,
)
from channel_width import fit_channel_width
from transect_sampler import extract_transect_profiles
from parallel_fits import run_parallel_fits

# ---------------------------------------------------------------------------
# Width-fitting wrapper.  channel_tracker.fit_channel_position (position
# only) replaced fit_channel_transect (position+width combined) when the
# module was split for the channel-frame width stage (Section III-B).  The
# SR blocks below still expect the pre-split fields width_m, physical_width_m
# and width_asymmetry_m on the fit result dict, so this wrapper calls
# fit_channel_position, then fit_channel_width on the SAME (valley-frame)
# transect using the fitted centre, and merges the width fields back in
# under their pre-split names.
#
# This gives an apparent, valley-frame width, not the channel-frame width
# the final published results use (A8, Supp. S9).  For sensitivity analysis,
# comparing how a threshold change moves an estimate relative to itself,
# that difference does not matter: every SR block below is a relative
# comparison across a swept parameter, never an absolute width claim.  Do
# not use SR-block widths as the reported figures.
# ---------------------------------------------------------------------------
WIDTH_KWARG_NAMES = {
    "index_type", "pixel_size", "transect_angle_deg", "min_amplitude",
    "max_sigma_m", "min_r2", "min_fwhm_samples_high", "psf_support_m",
}


def fit_channel_transect(dists_m, index_vals, ndvi_vals=None, centre_zone=None,
                         **params):
    """Position + apparent width, for the sensitivity blocks below.

    Thin wrapper: fit_channel_position for position, fit_channel_width for
    width on the same profile and the fitted centre, merged under the
    pre-split field names (width_m, physical_width_m, width_asymmetry_m,
    width_left_m, width_right_m) so downstream code needs no further changes.
    See the module-level note above for what this width is and is not.
    """
    r = fit_channel_position(dists_m, index_vals, ndvi_vals=ndvi_vals,
                             centre_zone=centre_zone, **params)
    r["width_m"] = np.nan
    r["physical_width_m"] = np.nan
    r["width_asymmetry_m"] = np.nan
    r["width_left_m"] = np.nan
    r["width_right_m"] = np.nan
    if r.get("flag") in ("HIGH", "LOW") and np.isfinite(r.get("centre_m", np.nan)):
        wkw = {k: v for k, v in params.items() if k in WIDTH_KWARG_NAMES}
        wkw.setdefault("min_r2", 0.30)
        try:
            w = fit_channel_width(dists_m, index_vals, centre_m=r["centre_m"], **wkw)
            r["width_m"] = w.get("width_fwhm_m", np.nan)
            r["physical_width_m"] = w.get("width_physical_m", np.nan)
            r["width_asymmetry_m"] = w.get("width_asymmetry_m", np.nan)
            r["width_left_m"] = w.get("width_left_m", np.nan)
            r["width_right_m"] = w.get("width_right_m", np.nan)
        except Exception:
            pass
    return r



def _resolve_max_workers(max_workers):
    """Choose a safe default worker count when none is provided."""
    if max_workers is not None:
        return max(1, int(max_workers))

    n_cpu = os.cpu_count() or 1
    if n_cpu <= 2:
        return 1
    if n_cpu <= 16:
        return max(1, n_cpu - 1)
    return min(n_cpu, 20)


def _nearest_index(values, target):
    arr = np.asarray(values, dtype=float)
    return int(np.argmin(np.abs(arr - float(target))))


def _build_x_arrays_from_transects(transects_gdf, spacing_m, transect_id_col):
    """Build along-transect distance arrays from geometry only.

    This enables profile extraction at arbitrary spacing (e.g., coarse pixels)
    without relying on precomputed native-resolution x_arrays.
    """
    spacing_m = float(max(1.0, spacing_m))
    out = {}
    for _, row in transects_gdf.iterrows():
        tid = row[transect_id_col]
        length_m = float(row.geometry.length)
        if not np.isfinite(length_m) or length_m <= 0:
            continue
        d = np.arange(0.0, length_m + 0.5 * spacing_m, spacing_m, dtype=float)
        if d.size < 2:
            d = np.array([0.0, length_m], dtype=float)
        out[tid] = d
    return out


def plot_methods_sensitivity_composite(core_stats, fit_params, site_name, output_path, paper_dpi=300):
    """Composite sensitivity figure: 4 metric rows × parameter columns.

    Rows: Fraction HIGH | Median |Δcentre| (m) | Median FWHM (m) | Migration rate (m/yr)
    Cols: min_amplitude | min_r2 | canopy_frac_thresh | max_sigma_m | pixel_size (if present)
    """
    # Threshold-sweep parameter columns (x = threshold value)
    SWEEP_PARAMS = [
        ("min_amplitude",      "min_amplitude",      "NDWI amplitude"),
        ("min_r2",             "min_r2",             "Min R²"),
        ("canopy_frac_thresh", "canopy_frac_thresh",  "Canopy fraction"),
        ("max_sigma_m",        "max_sigma_m",         "σ ceiling (m)"),
    ]
    active = [(k, fk, lbl) for k, fk, lbl in SWEEP_PARAMS if k in core_stats]
    has_pixel = "pixel_size_m" in core_stats
    n_cols = len(active) + (1 if has_pixel else 0)
    if n_cols == 0:
        return None

    # 4 metric rows
    METRICS = [
        ("high_fraction",      "HIGH fraction",            "#2166ac"),
        ("centre_shift_median","Median |Δpos| (m)",         "#d6604d"),
        ("width_median",       "Median FWHM (m)",           "#4dac26"),
        ("mig_rate_median",    "Migration rate (m yr⁻¹)",   "#762a83"),
    ]
    n_rows = len(METRICS)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.2 * n_cols, 2.6 * n_rows),
        squeeze=False,
    )
    fig.suptitle(f"Sensitivity composite · {site_name}", fontweight="bold", fontsize=10)

    # Helper: render one metric panel
    def _panel(ax, x, y, color, cur_x=None, q25=None, q75=None):
        y = np.asarray(y, dtype=float)
        ax.plot(x, y, color=color, lw=1.5)
        if q25 is not None and q75 is not None:
            q25 = np.asarray(q25, dtype=float)
            q75 = np.asarray(q75, dtype=float)
            if len(q25) == len(x) and len(q75) == len(x):
                ax.fill_between(x, q25, q75, color=color, alpha=0.18)
        if cur_x is not None and np.isfinite(cur_x):
            ax.axvline(cur_x, color="red", lw=1.1, ls="--")

    for col_idx, (param_key, fit_key, param_label) in enumerate(active):
        entry = core_stats[param_key]
        x     = np.asarray(entry["thresholds"], dtype=float)
        cur   = float(fit_params.get(fit_key, np.nan))

        for row_idx, (metric_key, row_ylabel, color) in enumerate(METRICS):
            ax = axes[row_idx, col_idx]
            if row_idx == 0:
                ax.set_title(param_label, fontsize=8)
            if col_idx == 0:
                ax.set_ylabel(row_ylabel, fontsize=8)
            if row_idx == n_rows - 1:
                ax.set_xlabel(param_label, fontsize=8)
            ax.tick_params(labelsize=8)

            if metric_key not in entry:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, color="#aaa", fontsize=8)
                continue

            y_vals = np.asarray(entry[metric_key], dtype=float)
            if np.all(np.isnan(y_vals)):
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, color="#aaa", fontsize=8)
                continue

            if metric_key == "mig_rate_median":
                # Use coarse migration x-axis if available
                plot_x = np.asarray(entry.get("mig_thresholds", x), dtype=float)
                if len(plot_x) != len(y_vals):
                    plot_x = x
                _panel(ax, plot_x, y_vals, color, cur,
                       q25=entry.get("mig_rate_q25"), q75=entry.get("mig_rate_q75"))
            elif metric_key == "width_median":
                _panel(ax, x, y_vals, color, cur,
                       q25=entry.get("width_q25"), q75=entry.get("width_q75"))
            else:
                _panel(ax, x, y_vals, color, cur)

    # Pixel size column
    if has_pixel:
        col_idx  = len(active)
        ps_entry = core_stats["pixel_size_m"]
        ps_x     = np.asarray(ps_entry["pixel_sizes"], dtype=float)
        # Pixel-size column maps metric rows differently (centre_std instead of shift)
        PS_KEYS = ["high_fraction", "centre_std_median", "width_median", "mig_rate_median"]

        for row_idx, ((_, row_ylabel, color), ps_key) in enumerate(zip(METRICS, PS_KEYS)):
            ax = axes[row_idx, col_idx]
            if row_idx == 0:
                ax.set_title("Pixel size", fontsize=8)
            if row_idx == n_rows - 1:
                ax.set_xlabel("Pixel size (m)", fontsize=8)
            ax.tick_params(labelsize=8)

            y_vals = np.asarray(ps_entry.get(ps_key,
                                              np.full(len(ps_x), np.nan)), dtype=float)
            if not np.all(np.isnan(y_vals)):
                ax.plot(ps_x, y_vals, marker="o", color=color, lw=1.5, ms=4)
                if ps_key == "mig_rate_median":
                    _panel(ax, ps_x, y_vals, color, 30.0,
                           q25=ps_entry.get("mig_rate_q25"),
                           q75=ps_entry.get("mig_rate_q75"))
                else:
                    ax.axvline(30.0, color="red", lw=1.1, ls="--")
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, color="#aaa", fontsize=8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=paper_dpi, bbox_inches="tight")
    plt.show()
    return output_path


def print_methods_sensitivity_stats(core_stats, fit_params):
    """Print concise manuscript-ready sensitivity diagnostics for core parameters."""
    print("\n--- Methods-focused sensitivity stats ---")
    if not core_stats:
        print("No core sensitivity stats available.")
        return

    if "min_amplitude" in core_stats:
        s = core_stats["min_amplitude"]
        idx = _nearest_index(s["thresholds"], fit_params["min_amplitude"])
        print(
            f"min_amplitude={fit_params['min_amplitude']:.4f}: "
            f"HIGH fraction={s['high_fraction'][idx]:.3f} "
            f"(sampled transects={s['n_transects']})"
        )

    if "min_r2" in core_stats:
        s = core_stats["min_r2"]
        idx = _nearest_index(s["thresholds"], fit_params["min_r2"])
        print(
            f"min_r2={fit_params['min_r2']:.4f}: "
            f"HIGH fraction={s['high_fraction'][idx]:.3f}"
        )

    if "canopy_frac_thresh" in core_stats:
        s = core_stats["canopy_frac_thresh"]
        idx = _nearest_index(s["thresholds"], fit_params["canopy_frac_thresh"])
        print(
            f"canopy_frac_thresh={fit_params['canopy_frac_thresh']:.4f}: "
            f"HIGH fraction={s['high_fraction'][idx]:.3f}, "
            f"OCCLUDED fraction={s['occluded_fraction'][idx]:.3f}"
        )

    if "max_sigma_m" in core_stats:
        s = core_stats["max_sigma_m"]
        idx = _nearest_index(s["thresholds"], fit_params["max_sigma_m"])
        print(
            f"max_sigma_m={fit_params['max_sigma_m']:.2f} m: "
            f"median FWHM={s['width_median'][idx]:.1f} m "
            f"(IQR {s['width_q25'][idx]:.1f}-{s['width_q75'][idx]:.1f}), "
            f"HIGH fraction={s['high_fraction'][idx]:.3f}"
        )


def export_methods_sensitivity_stats_csv(core_stats, fit_params, output_csv_path):
    """Export core sensitivity sweep stats and current-value summaries to CSV."""
    rows = []

    for param_name, s in core_stats.items():
        # pixel_size_m uses different x-axis key
        if param_name == "pixel_size_m":
            ps_x = np.asarray(s.get("pixel_sizes", []), dtype=float)
            if ps_x.size == 0:
                continue
            for i, ps in enumerate(ps_x):
                row = {
                    "parameter": param_name,
                    "threshold": float(ps),
                    "is_current_threshold": bool(ps == 30.0),
                    "current_value": 30.0,
                    "n_transects": int(s.get("n_transects", np.nan))
                        if "n_transects" in s else np.nan,
                }
                for key in ("high_fraction", "centre_std_median", "width_median",
                             "mig_rate_median", "mig_rate_q25", "mig_rate_q75"):
                    if key in s:
                        arr = np.asarray(s[key], dtype=float)
                        row[key] = float(arr[i]) if i < len(arr) else np.nan
                rows.append(row)
            continue

        thresholds = np.asarray(s.get("thresholds", []), dtype=float)
        if thresholds.size == 0:
            continue

        cur_val = float(fit_params.get(param_name, np.nan))
        cur_idx = _nearest_index(thresholds, cur_val) if np.isfinite(cur_val) else 0

        for i, thr in enumerate(thresholds):
            row = {
                "parameter": param_name,
                "threshold": float(thr),
                "is_current_threshold": bool(i == cur_idx),
                "current_value": cur_val,
                "n_transects": int(s.get("n_transects", np.nan))
                    if "n_transects" in s else np.nan,
            }
            for key in ("high_fraction", "occluded_fraction",
                        "centre_shift_median",
                        "width_median", "width_q25", "width_q75",
                        "physical_width_median", "width_asymmetry_median"):
                if key in s:
                    row[key] = float(np.asarray(s[key], dtype=float)[i])
            # Migration rate uses coarser grid; interpolate to threshold grid
            if "mig_rate_median" in s:
                mig_x = np.asarray(s.get("mig_thresholds", thresholds), dtype=float)
                mig_y = np.asarray(s["mig_rate_median"], dtype=float)
                if len(mig_x) == len(mig_y) and len(mig_x) > 1:
                    row["mig_rate_median"] = float(np.interp(thr, mig_x, mig_y))
                    if "mig_rate_q25" in s:
                        row["mig_rate_q25"] = float(
                            np.interp(thr, mig_x, np.asarray(s["mig_rate_q25"], dtype=float)))
                    if "mig_rate_q75" in s:
                        row["mig_rate_q75"] = float(
                            np.interp(thr, mig_x, np.asarray(s["mig_rate_q75"], dtype=float)))
            rows.append(row)

    if not rows:
        return None, None

    out_df = pd.DataFrame(rows)
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv_path, index=False)
    return out_df, output_csv_path

# ── Output directory ──────────────────────────────────────────────────────────

def run_real_data_sensitivity(
    ds,
    transects,
    valley_union,
    FIT_PARAMS,
    YEARS_IN_DS,
    FIGURE_DIR,
    x_arrays=None,
    TRANSECT_ID_COL="transect_id",
    ALONG_VALLEY_COL="along_valley_m",
    SITE_NAME="Site",
    PAPER_DPI=300,
    df_fits=None,
    df_summary=None,
    max_workers=None,
    profile_cache_path=None,
    transect_sample_frac=0.25,
    transect_sample_seed=42,
    transect_sample_stratified=True,
    sensitivity_ids=None,
):
    SENS_DIR = FIGURE_DIR / "sensitivity"
    SENS_DIR.mkdir(exist_ok=True)

    # ── Colour scheme (matches notebook FLAG_COLORS) ──────────────────────────────
    FLAG_COLORS = {
        "HIGH":     "#2166ac",
        "LOW":      "#92c5de",
        "OCCLUDED": "#f4a582",
        "FAILED":   "#d9d9d9",
    }

    def fc(flag):
        return FLAG_COLORS.get(flag, "#888888")

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.titlesize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})

    max_workers = _resolve_max_workers(max_workers)
    years_arr = np.asarray(YEARS_IN_DS, dtype=int)
    year_to_idx = {int(y): i for i, y in enumerate(years_arr)}

    # Accept either a GeoDataFrame of transects or a single LineString geometry.
    if not hasattr(transects, "iterrows"):
        try:
            import geopandas as gpd
            geom_obj = transects
            transects = gpd.GeoDataFrame(
                {
                    TRANSECT_ID_COL: [0],
                    ALONG_VALLEY_COL: [0.0],
                },
                geometry=[geom_obj],
            )
            print("Wrapped single transect geometry into GeoDataFrame (transect_id=0)")
        except Exception as e:
            raise TypeError(
                "transects must be a GeoDataFrame or a LineString-like geometry"
            ) from e

    # Optional convenience path: build native-spacing x_arrays from transect
    # geometry so callers can provide ds + transects without precomputing x_arrays.
    if x_arrays is None:
        x_arrays = _build_x_arrays_from_transects(
            transects, spacing_m=30.0, transect_id_col=TRANSECT_ID_COL
        )
        print(f"Built x_arrays from transects at 30 m spacing: {len(x_arrays)} transects")

    all_sections = [f"SR{i}" for i in list(range(1, 10)) + [10]]
    if sensitivity_ids is None:
        run_sections = set(all_sections)
    else:
        run_sections = {
            str(s).strip().upper()
            for s in sensitivity_ids
            if str(s).strip()
        }
        unknown_sections = sorted(run_sections.difference(all_sections))
        if unknown_sections:
            raise ValueError(
                f"Unknown sensitivity_ids: {unknown_sections}. "
                f"Valid options are: {all_sections}"
            )

    def _should_run(sr_name):
        return sr_name in run_sections

    print(f"Sensitivity sections     : {sorted(run_sections)}")
    core_stats = {}


    # Fast path: SR8 uses only df_fits diagnostics and does not require profile
    # extraction or transect precomputation.
    if run_sections == {"SR8"}:
        print("Fast path: running SR8 only (skipping profile extraction)")
        print("\n─── SR8. Flag reason breakdown (from df_fits) ───")
        if df_fits is not None:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle(f"SR8 — Fit quality diagnostics · {SITE_NAME}", fontweight="bold")

            reasons = df_fits["flag_reason"].fillna("").value_counts()
            colors_bar = []
            for r in reasons.index:
                if r == "" or r == "HIGH":
                    colors_bar.append(FLAG_COLORS["HIGH"])
                elif "LOW" in r:
                    colors_bar.append(FLAG_COLORS["LOW"])
                elif r in ("OCCLUDED", "CANOPY"):
                    colors_bar.append(FLAG_COLORS["OCCLUDED"])
                else:
                    colors_bar.append(FLAG_COLORS["FAILED"])
            axes[0].barh(reasons.index, reasons.values, color=colors_bar, alpha=0.8)
            axes[0].set_xlabel("Count")
            axes[0].set_title("(a) flag_reason breakdown (all records)")
            for bar, val in zip(axes[0].patches, reasons.values):
                axes[0].text(val + 5, bar.get_y() + bar.get_height()/2,
                             str(val), va="center", fontsize=10)

            yr_quality = (df_fits.groupby("year")["flag"]
                          .apply(lambda s: (s == "HIGH").mean()))
            colors_yr = [FLAG_COLORS["HIGH"] if v >= 0.40 else FLAG_COLORS["OCCLUDED"]
                         for v in yr_quality.values]
            axes[1].bar(yr_quality.index, yr_quality.values, color=colors_yr, alpha=0.8)
            axes[1].axhline(0.40, color="red", lw=1.5, linestyle="--",
                            label="40% HIGH threshold")
            axes[1].set_xlabel("Year")
            axes[1].set_ylabel("Fraction HIGH")
            axes[1].set_title("(b) HIGH fraction per year")
            axes[1].legend(fontsize=10)

            high_fits = df_fits[df_fits["flag"] == "HIGH"]
            std_vals = high_fits["centre_m_std"].dropna()
            axes[2].hist(std_vals, bins=40, color="#2166ac", alpha=0.7,
                         histtype="stepfilled", lw=0)
            axes[2].axvline(std_vals.median(), color="red", lw=1.5, linestyle="--",
                            label=f"Median: {std_vals.median():.1f} m")
            axes[2].axvline(15.0, color="orange", lw=1.5, linestyle=":",
                            label="Half-pixel floor (15 m)")
            axes[2].set_xlabel("centre_m_std (m)")
            axes[2].set_ylabel("Count")
            axes[2].set_title("(c) Positional uncertainty σ  (HIGH fits)")
            axes[2].legend(fontsize=10)

            plt.tight_layout()
            fig.savefig(SENS_DIR / "SR8_fit_diagnostics.pdf",
                        dpi=PAPER_DPI, bbox_inches="tight")
            plt.show()
            print("  ✓  SR8_fit_diagnostics.pdf")
        else:
            print("  SR8 skipped: df_fits not in scope")

        saved = sorted(SENS_DIR.glob("*.pdf"))
        print(f"\nSensitivity analysis complete. {len(saved)} figures saved to: {SENS_DIR}")
        return

    transect_sample_frac = float(np.clip(transect_sample_frac, 0.0, 1.0))

    # Build and subsample transect lookup BEFORE profile extraction so we do not
    # spend time precomputing coordinates for unused transects.
    transect_lookup_all = {
        row[TRANSECT_ID_COL]: row
        for _, row in transects.iterrows()
    }
    _all_keys = list(transect_lookup_all.keys())
    _n_sample = max(1, int(round(len(_all_keys) * transect_sample_frac)))

    # Reviewer 1 comment 4.  The published run used transect_sample_frac = 0.05,
    # giving the 85 transects the reviewer judged too small a sample, drawn by
    # simple random selection over transect identifiers.  A uniform random draw
    # is not stratified along the reach, so the sample can cluster spatially and
    # leave long stretches unrepresented.  Systematic sampling along the valley
    # axis fixes the spacing between sampled transects and guarantees uniform
    # coverage, which is the defensible design for a spatially ordered
    # population.  Set transect_sample_stratified=False to reproduce the
    # published sampling.
    if transect_sample_stratified and ALONG_VALLEY_COL in transects.columns:
        _ordered = (transects.sort_values(ALONG_VALLEY_COL)[TRANSECT_ID_COL]
                    .tolist())
        _step = max(1, len(_ordered) // _n_sample)
        _sampled_keys = set(_ordered[::_step][:_n_sample])
        print(f"Transect sampling       : systematic, every {_step} transects "
              f"along the valley axis")
    else:
        _rng = np.random.default_rng(seed=transect_sample_seed)
        _sampled_keys = set(_rng.choice(_all_keys, size=_n_sample,
                                        replace=False).tolist())
        print("Transect sampling       : simple random over transect identifiers")

    transect_lookup = {k: v for k, v in transect_lookup_all.items() if k in _sampled_keys}
    sampled_tids = list(transect_lookup.keys())
    transects_sub = transects[transects[TRANSECT_ID_COL].isin(sampled_tids)].copy()
    x_arrays_sub = {tid: x_arrays[tid] for tid in sampled_tids if tid in x_arrays}

    print(
        f"Transect subsample      : {len(transects_sub)} of {len(_all_keys)} "
        f"({100*len(transects_sub)/len(_all_keys):.1f}%)"
    )

    if len(x_arrays_sub) != len(transects_sub):
        print(
            "Warning: some sampled transects are missing from x_arrays; "
            f"using {len(x_arrays_sub)} transects with profiles."
        )

    if profile_cache_path is None:
        frac_tag = int(round(100 * transect_sample_frac))
        profile_cache_path = SENS_DIR / (
            f"real_data_profiles_cache_sample{frac_tag}_seed{transect_sample_seed}.npz"
        )
    else:
        profile_cache_path = Path(profile_cache_path)

    print(f"Building/reading transect profile cache (workers={max_workers}) ...")
    _has_ndvi = "NDVI" in ds.data_vars
    ndwi_profiles, ndvi_profiles = extract_transect_profiles(
        ds,
        transects_sub,
        x_arrays_sub,
        years_arr,
        transect_id_col=TRANSECT_ID_COL,
        ndwi_var="NDWI",
        ndvi_var="NDVI" if _has_ndvi else None,
        max_workers=max_workers,
        use_shared_memory=True,
        cache_path=str(profile_cache_path),
        resample="bilinear",  # see Supp. S9/S2.3: nearest-neighbour indexing
                              # accounts for ~96% of positional error variance
    )

    print("Precomputing valley zones and transect angles ...")
    valley_zone_cache = {}
    valley_zones = {}
    angle_map = {}
    for tid, row in transect_lookup.items():
        cz, _, _ = compute_valley_zone(row.geometry, valley_union, x_arrays_sub[tid])
        valley_zone_cache[tid] = cz
        valley_zones[tid] = {"centre_zone": cz}
        angle_map[tid] = transect_angle_from_geometry(row.geometry)

    # ── Core sampling helper ──────────────────────────────────────────────────────
    # Reproduces the point-sampling logic from §9 but returns raw arrays so the
    # sensitivity tests can call fit_channel_transect() with modified parameters.

    def sample_transect(tid, year):
        """
        Return (dists_m, ndwi_vals, ndvi_vals) for one transect × year.
        ndvi_vals is None when NDVI is not available in the dataset.
        """
        dists = x_arrays_sub[tid]
        yi = year_to_idx[int(year)]
        ndwi_row = np.asarray(ndwi_profiles[tid][yi], dtype=float)
        ndvi_row = (np.asarray(ndvi_profiles[tid][yi], dtype=float)
                    if ndvi_profiles is not None else None)
        return dists, ndwi_row, ndvi_row


    def valley_zone_for(tid):
        """Centre-zone boolean array for a single transect."""
        return valley_zone_cache[tid]


    # ── Companion sweep helpers ───────────────────────────────────────────────────
    # A coarse migration-rate sweep (10 threshold values, all years) used to
    # populate core_stats[param]["mig_rate_*"] for the composite figure.

    def _run_mig_sweep(param_name, coarse_thresholds, tids):
        """Fit all tids × all years at each coarse threshold; return (meds, q25s, q75s)."""
        coarse_thresholds = np.asarray(coarse_thresholds, dtype=float)

        def _mig_job(args):
            j_m, thresh = args
            params = {**FIT_PARAMS, param_name: float(thresh)}
            recs = []
            for tid in tids:
                for yr in years_arr:
                    d, nw, nv = sample_transect(tid, yr)
                    r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                             centre_zone=valley_zone_for(tid), **params)
                    recs.append({TRANSECT_ID_COL: tid, "year": int(yr), **r})
            if not recs:
                return j_m, np.nan, np.nan, np.nan
            df_m = pd.DataFrame(recs)
            tbl  = build_migration_table(df_m)
            rates = tbl["mig_rate_m_yr"].dropna()
            med = float(rates.median()) if len(rates) > 0 else np.nan
            q25 = float(np.percentile(rates, 25)) if len(rates) > 0 else np.nan
            q75 = float(np.percentile(rates, 75)) if len(rates) > 0 else np.nan
            return j_m, med, q25, q75

        res = {}
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_mig_job, item) for item in enumerate(coarse_thresholds)]
            for fut in tqdm(as_completed(futs), total=len(futs),
                            desc=f"{param_name} mig sweep"):
                j_m, med, q25, q75 = fut.result()
                res[j_m] = (med, q25, q75)
        meds = np.array([res[j][0] for j in range(len(coarse_thresholds))])
        q25s = np.array([res[j][1] for j in range(len(coarse_thresholds))])
        q75s = np.array([res[j][2] for j in range(len(coarse_thresholds))])
        return meds, q25s, q75s, coarse_thresholds
    # ── Representative transect selection ─────────────────────────────────────────
    # Prefer one representative per dominant flag_reason class so SR1 shows
    # concrete examples of distinct failure/quality modes.

    all_ids = transects_sub.sort_values(ALONG_VALLEY_COL)[TRANSECT_ID_COL].tolist()
    df_fits_sub = None
    REPR_REASON_TARGET = {}

    if df_fits is not None:
        df_fits_sub = df_fits[df_fits[TRANSECT_ID_COL].isin(transect_lookup)].copy()

        if not df_fits_sub.empty:
            df_fits_sub["_reason"] = (
                df_fits_sub["flag_reason"].fillna("").replace("", "HIGH")
            )

            # Dominant reason and how strongly that reason dominates per transect.
            dom_reason = df_fits_sub.groupby(TRANSECT_ID_COL)["_reason"].agg(
                lambda s: s.value_counts().index[0]
            )
            dom_strength = df_fits_sub.groupby(TRANSECT_ID_COL)["_reason"].agg(
                lambda s: s.value_counts(normalize=True).iloc[0]
            )
            n_obs = df_fits_sub.groupby(TRANSECT_ID_COL).size()

            # Start from the most common reason classes in the sampled dataset.
            reason_order = (
                df_fits_sub["_reason"].value_counts().index.tolist()
            )

            REPR_TIDS = []
            for reason in reason_order:
                candidates = dom_reason[dom_reason == reason].index.tolist()
                if not candidates:
                    continue
                candidates = sorted(
                    candidates,
                    key=lambda t: (-dom_strength.get(t, 0.0), -n_obs.get(t, 0), str(t)),
                )
                chosen = candidates[0]
                if chosen not in REPR_TIDS:
                    REPR_TIDS.append(chosen)
                    REPR_REASON_TARGET[chosen] = reason

            # If the reason-based selection is unexpectedly empty, fall back safely.
            if len(REPR_TIDS) == 0:
                REPR_TIDS = all_ids[::max(1, len(all_ids)//6)][:6]
        else:
            REPR_TIDS = all_ids[::max(1, len(all_ids)//6)][:6]
    else:
        REPR_TIDS = all_ids[::max(1, len(all_ids)//6)][:6]

    # Plots that are intended to show robustness should use all sampled transects.
    PLOT_TIDS = all_ids if len(all_ids) > 0 else REPR_TIDS

    # Pick one "anchor" year per sampled transect: the year with the best R²
    try:
        def best_year(tid):
            sub = df_fits_sub[df_fits_sub[TRANSECT_ID_COL] == tid]
            sub = sub[sub["flag"] == "HIGH"]
            if sub.empty:
                return int(YEARS_IN_DS[len(YEARS_IN_DS)//2])
            return int(sub.loc[sub["r2_local"].idxmax(), "year"])
        ANCHOR_YEARS = {tid: best_year(tid) for tid in PLOT_TIDS}
    except Exception:
        mid_yr = int(YEARS_IN_DS[len(YEARS_IN_DS)//2])
        ANCHOR_YEARS = {tid: mid_yr for tid in PLOT_TIDS}

    print(f"Representative transects : {REPR_TIDS}")
    if REPR_REASON_TARGET:
        print(f"Representative reasons   : {REPR_REASON_TARGET}")
        print(f"SR1 reason classes shown: {len(REPR_REASON_TARGET)}")
    print(f"Anchor years             : {ANCHOR_YEARS}")

    if _should_run('SR1'):
    
    
    
        # =============================================================================
        # SR1.  Real profile gallery — one panel per representative transect
        # =============================================================================
        print("\n─── SR1. Real NDWI profile gallery ───")
    
        n_repr = len(REPR_TIDS)
        n_cols = min(4, max(1, n_repr))
        n_rows = int(np.ceil(n_repr / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.8 * n_rows))
        axes_flat = np.atleast_1d(axes).ravel()
        fig.suptitle(f"SR1 — Real NDWI profile gallery · {SITE_NAME}",
                     fontweight="bold", fontsize=13)
    
        for ax, tid in zip(axes_flat, REPR_TIDS):
            yr    = ANCHOR_YEARS[tid]
            dists, ndwi, ndvi = sample_transect(tid, yr)
            cz    = valley_zone_for(tid)
            res   = fit_channel_transect(dists, ndwi, ndvi_vals=ndvi,
                                         centre_zone=cz, **FIT_PARAMS)
    
            ax.plot(dists, ndwi, color="#555", lw=1.2, label="NDWI")
            ax.fill_between(dists, ndwi,
                            where=cz, alpha=0.07, color="#2166ac", label="Valley zone")
    
            col = fc(res["flag"])
            if np.isfinite(res["centre_m"]):
                ax.axvline(res["centre_m"], color=col, lw=2, linestyle="--",
                           label=f"Centre ({res['flag']})")
                if np.isfinite(res["width_m"]):
                    hw = res["width_m"] / 2
                    ax.axvspan(res["centre_m"] - hw, res["centre_m"] + hw,
                               alpha=0.13, color=col, label=f"FWHM={res['width_m']:.0f} m")
    
            r2_str  = (f"{res['r2_local']:.2f}"  if np.isfinite(res.get("r2_local", np.nan))
                      else f"{res['r2']:.2f}*"  if np.isfinite(res["r2"]) else "NaN")
            # r2_local is what actually gates HIGH/LOW (Section III-E); r2 is the
            # whole-transect statistic, retained only as a diagnostic (Supp. S13).
            # Marked with * when local R2 was unavailable and the whole-transect
            # value is shown instead, so the two are never silently conflated.
            std_str = f"{res['centre_m_std']:.0f} m" if np.isfinite(res["centre_m_std"]) else "NaN"
            reason_tag = REPR_REASON_TARGET.get(tid, "")
            reason_txt = f"target={reason_tag}  " if reason_tag else ""
            ax.set_title(f"T{tid}  ·  {yr}\n"
                     f"{reason_txt}"
                         f"flag={res['flag']}  reason={res.get('flag_reason','')}  "
                         f"R²={r2_str}  σ={std_str}", fontsize=10)
            ax.set_xlabel("Distance (m)", fontsize=10)
            ax.set_ylabel("NDWI",          fontsize=10)
            ax.legend(fontsize=8, loc="upper right")
    
        # Hide any unused panels when the grid is not perfectly filled.
        for ax in axes_flat[len(REPR_TIDS):]:
            ax.axis("off")
    
        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR1_profile_gallery.pdf",
                    dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR1_profile_gallery.pdf")
    else:
        print('Skipping SR1 (not requested)')
    if _should_run('SR2'):
    
    
    
        # =============================================================================
        # SR2.  min_amplitude sweep — real profiles
        # =============================================================================
        print("\n─── SR2. min_amplitude sweep ───")
    
        amp_base = float(FIT_PARAMS.get("min_amplitude", 0.06))
        amp_thresholds = np.linspace(
            max(0.005, amp_base * 0.25),
            min(1.0, max(amp_base * 4.0, amp_base + 0.10)),
            30,
        )
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.ravel()
        fig.suptitle(f"SR2 — min_amplitude sensitivity · {SITE_NAME}", fontweight="bold")
    
        # Left: flag heat-map across (transect × threshold) — parallelise over columns
        flag_mat = np.empty((len(PLOT_TIDS), len(amp_thresholds)), dtype=object)
    
        centre_mat_sr2      = np.full((len(PLOT_TIDS), len(amp_thresholds)), np.nan)
        width_mat_sr2       = np.full((len(PLOT_TIDS), len(amp_thresholds)), np.nan)
        phys_width_mat_sr2  = np.full((len(PLOT_TIDS), len(amp_thresholds)), np.nan)
        asym_mat_sr2        = np.full((len(PLOT_TIDS), len(amp_thresholds)), np.nan)

        def _sr2_flagcol(args):
            j, thresh = args
            params = {**FIT_PARAMS, "min_amplitude": thresh}
            col_flags, col_c, col_w, col_pw, col_asym = [], [], [], [], []
            for tid in PLOT_TIDS:
                yr = ANCHOR_YEARS[tid]
                d, nw, nv = sample_transect(tid, yr)
                r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                         centre_zone=valley_zone_for(tid), **params)
                col_flags.append(r["flag"])
                col_c.append(float(r["centre_m"]) if np.isfinite(r.get("centre_m", np.nan)) else np.nan)
                col_w.append(float(r["width_m"])  if np.isfinite(r.get("width_m",  np.nan)) else np.nan)
                col_pw.append(float(r["physical_width_m"]) if np.isfinite(r.get("physical_width_m", np.nan)) else np.nan)
                col_asym.append(float(r["width_asymmetry_m"]) if np.isfinite(r.get("width_asymmetry_m", np.nan)) else np.nan)
            return j, col_flags, col_c, col_w, col_pw, col_asym

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_sr2_flagcol, item) for item in enumerate(amp_thresholds)]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="SR2 flag grid"):
                j, col_flags, col_c, col_w, col_pw, col_asym = fut.result()
                for i, (flag, c, w, pw, asym) in enumerate(zip(col_flags, col_c, col_w, col_pw, col_asym)):
                    flag_mat[i, j]           = flag
                    centre_mat_sr2[i, j]     = c
                    width_mat_sr2[i, j]      = w
                    phys_width_mat_sr2[i, j] = pw
                    asym_mat_sr2[i, j]       = asym

        _bl_idx_sr2 = _nearest_index(amp_thresholds, amp_base)
        _bl_centres_sr2 = centre_mat_sr2[:, _bl_idx_sr2]
        centre_shift_sr2 = np.nanmedian(
            np.abs(centre_mat_sr2 - _bl_centres_sr2[:, None]), axis=0)
        width_med_sr2       = np.nanmedian(width_mat_sr2, axis=0)
        width_q25_sr2       = np.nanpercentile(width_mat_sr2, 25, axis=0)
        width_q75_sr2       = np.nanpercentile(width_mat_sr2, 75, axis=0)
        phys_width_med_sr2  = np.nanmedian(phys_width_mat_sr2, axis=0)
        asym_med_sr2        = np.nanmedian(asym_mat_sr2, axis=0)
    
        flag_num = np.vectorize({"HIGH": 3, "LOW": 2, "OCCLUDED": 1, "FAILED": 0}.get)(flag_mat)
        im = axes[0].imshow(flag_num, aspect="auto", origin="lower",
                            extent=[amp_thresholds[0], amp_thresholds[-1],
                                    0, len(PLOT_TIDS)],
                            cmap=plt.cm.RdYlGn, vmin=0, vmax=3)
        axes[0].axvline(FIT_PARAMS["min_amplitude"], color="k", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['min_amplitude']}")
        axes[0].set_xlabel("min_amplitude")
        if len(PLOT_TIDS) <= 25:
            axes[0].set_yticks(np.arange(len(PLOT_TIDS)) + 0.5)
            axes[0].set_yticklabels([f"T{t}" for t in PLOT_TIDS], fontsize=9)
        else:
            tick_idx = np.linspace(0, len(PLOT_TIDS) - 1, 10, dtype=int)
            axes[0].set_yticks(tick_idx + 0.5)
            axes[0].set_yticklabels([f"T{PLOT_TIDS[k]}" for k in tick_idx], fontsize=9)
        axes[0].set_title("Flag outcome across sampled transects (green=HIGH, red=FAILED)")
        axes[0].legend(fontsize=10)
        plt.colorbar(im, ax=axes[0], ticks=[0,1,2,3]).set_ticklabels(
            ["FAILED","OCCLUDED","LOW","HIGH"])
    
        # Right: fraction HIGH across ALL transects vs threshold
        # Flatten into per-(thresh_idx, tid) jobs for maximum parallelism
        yr_mid = int(years_arr[len(years_arr)//2])
        _all_tids_sr2 = list(transect_lookup.keys())
    
        def _sr2_single(args):
            j, tid = args
            thresh = amp_thresholds[j]
            params = {**FIT_PARAMS, "min_amplitude": float(thresh)}
            d, nw, nv = sample_transect(tid, yr_mid)
            r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                      centre_zone=valley_zone_for(tid), **params)
            return j, r["flag"] == "HIGH"
    
        _sr2_jobs = [(j, tid) for j in range(len(amp_thresholds)) for tid in _all_tids_sr2]
        _sr2_bucket = defaultdict(list)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_sr2_single, job) for job in _sr2_jobs]
            for fut in tqdm(as_completed(futures), total=len(_sr2_jobs), desc="SR2 amp sweep"):
                j, is_high = fut.result()
                _sr2_bucket[j].append(is_high)
        high_fracs = [float(np.mean(_sr2_bucket[j])) for j in range(len(amp_thresholds))]
        # Coarse migration-rate sweep (10 pts, all years) for composite figure
        _mig_pts_sr2 = np.linspace(amp_thresholds[0], amp_thresholds[-1], 10)
        _mig_med_sr2, _mig_q25_sr2, _mig_q75_sr2, _mig_x_sr2 = _run_mig_sweep(
            "min_amplitude", _mig_pts_sr2, PLOT_TIDS)

        core_stats["min_amplitude"] = {
            "thresholds":              np.asarray(amp_thresholds, dtype=float),
            "high_fraction":           np.asarray(high_fracs, dtype=float),
            "n_transects":             len(_all_tids_sr2),
            "centre_shift_median":     centre_shift_sr2,
            "width_median":            width_med_sr2,
            "width_q25":               width_q25_sr2,
            "width_q75":               width_q75_sr2,
            "physical_width_median":   phys_width_med_sr2,
            "width_asymmetry_median":  asym_med_sr2,
            "mig_thresholds":          _mig_x_sr2,
            "mig_rate_median":         _mig_med_sr2,
            "mig_rate_q25":            _mig_q25_sr2,
            "mig_rate_q75":            _mig_q75_sr2,
        }

        axes[1].plot(amp_thresholds, high_fracs, color="#333", lw=1.5)
        axes[1].axvline(FIT_PARAMS["min_amplitude"], color="red", lw=1.5,
                        linestyle="--", label=f"Current: {FIT_PARAMS['min_amplitude']}")
        axes[1].set_xlabel("min_amplitude")
        axes[1].set_ylabel(
            f"Fraction HIGH ({len(transect_lookup)} transects, {100*transect_sample_frac:.0f}% sample)"
        )
        axes[1].set_title(f"HIGH fraction vs threshold  (year={yr_mid})")
        axes[1].legend(fontsize=10)

        axes[2].plot(amp_thresholds, centre_shift_sr2, color="#d6604d", lw=1.5)
        axes[2].axvline(FIT_PARAMS["min_amplitude"], color="red", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['min_amplitude']}")
        axes[2].set_xlabel("min_amplitude")
        axes[2].set_ylabel("Median |Δcentre| (m)")
        axes[2].set_title("Centre position shift vs amplitude threshold")
        axes[2].legend(fontsize=9)

        axes[3].plot(amp_thresholds, width_med_sr2, color="#4dac26", lw=2,
                     label="Median FWHM")
        axes[3].fill_between(amp_thresholds, width_q25_sr2, width_q75_sr2,
                              color="#b8e186", alpha=0.35, label="IQR")
        axes[3].axvline(FIT_PARAMS["min_amplitude"], color="red", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['min_amplitude']}")
        axes[3].set_xlabel("min_amplitude")
        axes[3].set_ylabel("Fitted FWHM (m)")
        axes[3].set_title("Channel width vs amplitude threshold")
        axes[3].legend(fontsize=9)
    
        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR2_min_amplitude.pdf", dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR2_min_amplitude.pdf")
    else:
        print('Skipping SR2 (not requested)')
    if _should_run('SR3'):
    
    
    
        # =============================================================================
        # SR3.  min_r2 sweep — real profiles
        # =============================================================================
        print("\n─── SR3. min_r2 sweep ───")
    
        r2_base = float(FIT_PARAMS.get("min_r2", 0.45))
        r2_thresholds = np.linspace(
            max(0.01, r2_base * 0.25),
            min(0.99, max(r2_base * 1.75, r2_base + 0.20)),
            30,
        )
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.ravel()
        fig.suptitle(f"SR3 — min_r2 sensitivity · {SITE_NAME}", fontweight="bold")
    
        flag_mat = np.empty((len(PLOT_TIDS), len(r2_thresholds)), dtype=object)
        r2_obs   = np.full((len(PLOT_TIDS),), np.nan)
    
        # Baseline R² values (no threshold) — parallelise over transects
        def _sr3_baseline(args):
            i, tid = args
            yr = ANCHOR_YEARS[tid]
            d, nw, nv = sample_transect(tid, yr)
            r = fit_channel_transect(d, nw, ndvi_vals=nv,
                          centre_zone=valley_zone_for(tid),
                          **{**FIT_PARAMS, "min_r2": max(0.01, r2_base * 0.10)})
            return i, r["r2_local"] if np.isfinite(r["r2_local"]) else np.nan
    
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for i, r2_val in ex.map(_sr3_baseline, enumerate(PLOT_TIDS)):
                r2_obs[i] = r2_val
    
        # Flag grid — parallelise over columns (one per r2 threshold)
        centre_mat_sr3      = np.full((len(PLOT_TIDS), len(r2_thresholds)), np.nan)
        width_mat_sr3       = np.full((len(PLOT_TIDS), len(r2_thresholds)), np.nan)
        phys_width_mat_sr3  = np.full((len(PLOT_TIDS), len(r2_thresholds)), np.nan)
        asym_mat_sr3        = np.full((len(PLOT_TIDS), len(r2_thresholds)), np.nan)

        def _sr3_flagcol(args):
            j, thresh = args
            params = {**FIT_PARAMS, "min_r2": thresh}
            col_flags, col_c, col_w, col_pw, col_asym = [], [], [], [], []
            for tid in PLOT_TIDS:
                yr = ANCHOR_YEARS[tid]
                d, nw, nv = sample_transect(tid, yr)
                r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                         centre_zone=valley_zone_for(tid), **params)
                col_flags.append(r["flag"])
                col_c.append(float(r["centre_m"]) if np.isfinite(r.get("centre_m", np.nan)) else np.nan)
                col_w.append(float(r["width_m"])  if np.isfinite(r.get("width_m",  np.nan)) else np.nan)
                col_pw.append(float(r["physical_width_m"]) if np.isfinite(r.get("physical_width_m", np.nan)) else np.nan)
                col_asym.append(float(r["width_asymmetry_m"]) if np.isfinite(r.get("width_asymmetry_m", np.nan)) else np.nan)
            return j, col_flags, col_c, col_w, col_pw, col_asym

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs_sr3 = [ex.submit(_sr3_flagcol, item) for item in enumerate(r2_thresholds)]
            for fut in tqdm(as_completed(futs_sr3), total=len(futs_sr3), desc="SR3 flag grid"):
                j, col_flags, col_c, col_w, col_pw, col_asym = fut.result()
                for i, (flag, c, w, pw, asym) in enumerate(zip(col_flags, col_c, col_w, col_pw, col_asym)):
                    flag_mat[i, j]           = flag
                    centre_mat_sr3[i, j]     = c
                    width_mat_sr3[i, j]      = w
                    phys_width_mat_sr3[i, j] = pw
                    asym_mat_sr3[i, j]       = asym

        high_fracs_sr3 = np.mean(flag_mat == "HIGH", axis=0).astype(float)
        _bl_idx_sr3    = _nearest_index(r2_thresholds, r2_base)
        _bl_centres_sr3 = centre_mat_sr3[:, _bl_idx_sr3]
        centre_shift_sr3 = np.nanmedian(
            np.abs(centre_mat_sr3 - _bl_centres_sr3[:, None]), axis=0)
        width_med_sr3       = np.nanmedian(width_mat_sr3, axis=0)
        width_q25_sr3       = np.nanpercentile(width_mat_sr3, 25, axis=0)
        width_q75_sr3       = np.nanpercentile(width_mat_sr3, 75, axis=0)
        phys_width_med_sr3  = np.nanmedian(phys_width_mat_sr3, axis=0)
        asym_med_sr3        = np.nanmedian(asym_mat_sr3, axis=0)

        _mig_pts_sr3 = np.linspace(r2_thresholds[0], r2_thresholds[-1], 10)
        _mig_med_sr3, _mig_q25_sr3, _mig_q75_sr3, _mig_x_sr3 = _run_mig_sweep(
            "min_r2", _mig_pts_sr3, PLOT_TIDS)

        core_stats["min_r2"] = {
            "thresholds":              np.asarray(r2_thresholds, dtype=float),
            "high_fraction":           np.asarray(high_fracs_sr3, dtype=float),
            "n_transects":             len(PLOT_TIDS),
            "centre_shift_median":     centre_shift_sr3,
            "width_median":            width_med_sr3,
            "width_q25":               width_q25_sr3,
            "width_q75":               width_q75_sr3,
            "physical_width_median":   phys_width_med_sr3,
            "width_asymmetry_median":  asym_med_sr3,
            "mig_thresholds":          _mig_x_sr3,
            "mig_rate_median":         _mig_med_sr3,
            "mig_rate_q25":            _mig_q25_sr3,
            "mig_rate_q75":            _mig_q75_sr3,
        }
    
        flag_num = np.vectorize({"HIGH": 3, "LOW": 2, "OCCLUDED": 1, "FAILED": 0}.get)(flag_mat)
        im = axes[0].imshow(flag_num, aspect="auto", origin="lower",
                            extent=[r2_thresholds[0], r2_thresholds[-1],
                                0, len(PLOT_TIDS)],
                            cmap=plt.cm.RdYlGn, vmin=0, vmax=3)
        axes[0].axvline(FIT_PARAMS["min_r2"], color="k", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['min_r2']}")
        axes[0].set_xlabel("min_r2")
        if len(PLOT_TIDS) <= 25:
            axes[0].set_yticks(np.arange(len(PLOT_TIDS)) + 0.5)
            axes[0].set_yticklabels([f"T{t}  R²={r:.2f}" if np.isfinite(r) else f"T{t}"
                                      for t, r in zip(PLOT_TIDS, r2_obs)], fontsize=9)
        else:
            tick_idx = np.linspace(0, len(PLOT_TIDS) - 1, 10, dtype=int)
            axes[0].set_yticks(tick_idx + 0.5)
            axes[0].set_yticklabels([
                f"T{PLOT_TIDS[k]}  R²={r2_obs[k]:.2f}" if np.isfinite(r2_obs[k]) else f"T{PLOT_TIDS[k]}"
                for k in tick_idx
            ], fontsize=9)
        axes[0].set_title("Flag outcome across sampled transects")
        axes[0].legend(fontsize=10)
        plt.colorbar(im, ax=axes[0], ticks=[0,1,2,3]).set_ticklabels(
            ["FAILED","OCCLUDED","LOW","HIGH"])
    
        # Right: scatter of real R² distribution across all transects × all years
        if df_fits_sub is not None:
            r2_all = df_fits_sub.loc[df_fits_sub["flag"] == "HIGH", "r2"].dropna()
            axes[1].hist(r2_all, bins=30, color="#2166ac", alpha=0.7,
                         histtype="stepfilled", lw=0, label="HIGH fits")
            axes[1].axvline(FIT_PARAMS["min_r2"], color="red", lw=1.5, linestyle="--",
                            label=f"Current threshold: {FIT_PARAMS['min_r2']}")
            axes[1].axvline(r2_all.median(), color="#333", lw=1.5, linestyle=":",
                            label=f"Median R²={r2_all.median():.2f}")
            axes[1].set_xlabel("R²")
            axes[1].set_ylabel("Count")
            axes[1].set_title("R² distribution — HIGH fits (all transects × all years)")
            axes[1].legend(fontsize=10)
        else:
            axes[1].text(0.5, 0.5, "df_fits not available", ha="center", va="center",
                         transform=axes[1].transAxes)
    
        axes[2].plot(r2_thresholds, centre_shift_sr3, color="#d6604d", lw=1.5)
        axes[2].axvline(FIT_PARAMS["min_r2"], color="red", lw=1.5, linestyle="--",
                label=f"Current: {FIT_PARAMS['min_r2']}")
        axes[2].set_xlabel("min_r2")
        axes[2].set_ylabel("Median |Δcentre| (m)")
        axes[2].set_title("Centre position shift vs R² threshold")
        axes[2].legend(fontsize=9)

        axes[3].plot(r2_thresholds, width_med_sr3, color="#4dac26", lw=2,
                 label="Median FWHM")
        axes[3].fill_between(r2_thresholds, width_q25_sr3, width_q75_sr3,
                      color="#b8e186", alpha=0.35, label="IQR")
        axes[3].axvline(FIT_PARAMS["min_r2"], color="red", lw=1.5, linestyle="--",
                label=f"Current: {FIT_PARAMS['min_r2']}")
        axes[3].set_xlabel("min_r2")
        axes[3].set_ylabel("Fitted FWHM (m)")
        axes[3].set_title("Channel width vs R² threshold")
        axes[3].legend(fontsize=9)

        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR3_min_r2.pdf", dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR3_min_r2.pdf")
    else:
        print('Skipping SR3 (not requested)')
    if _should_run('SR4'):
    
    
    
        # =============================================================================
        # SR4.  search_radius_m sweep — temporal continuity on real time series
        # =============================================================================
        print("\n─── SR4. search_radius_m sweep ───")
    
        # Use 2 transects with known complex behaviour (most OCCLUDED-heavy and most HIGH)
        TEST_TIDS_R = [REPR_TIDS[0], REPR_TIDS[-1]]   # OCCLUDED-heavy, HIGH-heavy
        radii       = np.linspace(50, 1500, 20)
    
        fig, axes = plt.subplots(1, len(TEST_TIDS_R), figsize=(14, 5))
        fig.suptitle(f"SR4 — search_radius_m sensitivity · {SITE_NAME}", fontweight="bold")
    
        # Years must stay sequential (prev_c), but radii are independent — parallelise over radii
        def _sr4_radius(args):
            tid, k, r_m = args
            centres_yr = []
            prev_c = None
            for yr in YEARS_IN_DS:
                d, nw, nv = sample_transect(tid, yr)
                res = fit_channel_transect(d, nw, ndvi_vals=nv,
                                           centre_zone=valley_zone_for(tid),
                                           prev_centre_m=prev_c,
                                           search_radius_m=float(r_m),
                                           **FIT_PARAMS)
                centres_yr.append(res["centre_m"])
                prev_c = res["centre_m"] if res["flag"] in ("HIGH","LOW","OCCLUDED") else None
            return k, centres_yr
    
        for ax, tid in zip(np.atleast_1d(axes), TEST_TIDS_R):
            _sr4_jobs = [(tid, k, r_m) for k, r_m in enumerate(radii)]
            centres_by_radius_dict = {}
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                for k, centres_yr in tqdm(
                    ex.map(_sr4_radius, _sr4_jobs),
                    total=len(radii), desc=f"T{tid} radius sweep",
                ):
                    centres_by_radius_dict[k] = centres_yr
            centres_by_radius = np.array(
                [centres_by_radius_dict[k] for k in range(len(radii))], dtype=float
            )  # (n_radii, n_years)
    
            # Plot std(centre_m across years) for each radius — high std = wider window
            # allows more jumps to off-channel bodies
            along_std = np.nanstd(centres_by_radius, axis=1)
            ax.plot(radii, along_std, color="#333", lw=1.5)
            ax.axvline(FIT_PARAMS.get("search_radius_m", 600),
                       color="red", lw=1.5, linestyle="--",
                       label=f"Default: {FIT_PARAMS.get('search_radius_m', 600)} m")
            ax.set_xlabel("search_radius_m (m)")
            ax.set_ylabel("σ(centre_m across years)  (m)")
            ax.set_title(f"T{tid} — position variability vs window\n"
                         f"(low σ = stable tracking; sharp rise = competitor jumps)")
            ax.legend(fontsize=10)
    
        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR4_search_radius.pdf", dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR4_search_radius.pdf")
    else:
        print('Skipping SR4 (not requested)')
    if _should_run('SR5'):
    
    
    
        # =============================================================================
        # SR5.  canopy_frac_thresh sweep — Barotse is canopy-heavy
        # =============================================================================
        print("\n─── SR5. canopy_frac_thresh sweep ───")
    
        # This is particularly important for the Barotse / Luanginga system given
        # the 28.9% OCCLUDED rate you reported in the paper statistics.
    
        cf_base = float(FIT_PARAMS.get("canopy_frac_thresh", 0.55))
        frac_thresholds = np.linspace(
            max(0.05, cf_base * 0.25),
            min(0.99, max(cf_base * 1.5, cf_base + 0.20)),
            30,
        )
        yr_mid          = int(years_arr[len(years_arr)//2])
    
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(f"SR5 — canopy_frac_thresh sensitivity · {SITE_NAME}", fontweight="bold")
    
        flag_mat = np.empty((len(PLOT_TIDS), len(frac_thresholds)), dtype=object)
        canopy_fracs_obs = [np.nan] * len(PLOT_TIDS)
    
        # Baseline canopy_frac observations — parallelise over transects
        def _sr5_baseline(args):
            i, tid = args
            yr = ANCHOR_YEARS[tid]
            d, nw, nv = sample_transect(tid, yr)
            r = fit_channel_transect(d, nw, ndvi_vals=nv,
                          centre_zone=valley_zone_for(tid),
                          **{**FIT_PARAMS, "canopy_frac_thresh": min(0.99, cf_base + 0.30)})
            return i, r.get("canopy_frac", np.nan)
    
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for i, cf in ex.map(_sr5_baseline, enumerate(PLOT_TIDS)):
                canopy_fracs_obs[i] = cf
    
        # Flag grid — parallelise over columns (one per canopy threshold)
        centre_mat_sr5      = np.full((len(PLOT_TIDS), len(frac_thresholds)), np.nan)
        width_mat_sr5       = np.full((len(PLOT_TIDS), len(frac_thresholds)), np.nan)
        phys_width_mat_sr5  = np.full((len(PLOT_TIDS), len(frac_thresholds)), np.nan)
        asym_mat_sr5        = np.full((len(PLOT_TIDS), len(frac_thresholds)), np.nan)

        def _sr5_flagcol(args):
            j, thresh = args
            params = {**FIT_PARAMS, "canopy_frac_thresh": thresh}
            col_flags, col_c, col_w, col_pw, col_asym = [], [], [], [], []
            for tid in PLOT_TIDS:
                yr = ANCHOR_YEARS[tid]
                d, nw, nv = sample_transect(tid, yr)
                r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                         centre_zone=valley_zone_for(tid), **params)
                col_flags.append(r["flag"])
                col_c.append(float(r["centre_m"]) if np.isfinite(r.get("centre_m", np.nan)) else np.nan)
                col_w.append(float(r["width_m"])  if np.isfinite(r.get("width_m",  np.nan)) else np.nan)
                col_pw.append(float(r["physical_width_m"]) if np.isfinite(r.get("physical_width_m", np.nan)) else np.nan)
                col_asym.append(float(r["width_asymmetry_m"]) if np.isfinite(r.get("width_asymmetry_m", np.nan)) else np.nan)
            return j, col_flags, col_c, col_w, col_pw, col_asym

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs_sr5 = [ex.submit(_sr5_flagcol, item) for item in enumerate(frac_thresholds)]
            for fut in tqdm(as_completed(futs_sr5), total=len(futs_sr5), desc="SR5 flag grid"):
                j, col_flags, col_c, col_w, col_pw, col_asym = fut.result()
                for i, (flag, c, w, pw, asym) in enumerate(zip(col_flags, col_c, col_w, col_pw, col_asym)):
                    flag_mat[i, j]           = flag
                    centre_mat_sr5[i, j]     = c
                    width_mat_sr5[i, j]      = w
                    phys_width_mat_sr5[i, j] = pw
                    asym_mat_sr5[i, j]       = asym

        high_fracs_sr5 = np.mean(flag_mat == "HIGH", axis=0).astype(float)
        occ_fracs_sr5  = np.mean(flag_mat == "OCCLUDED", axis=0).astype(float)
        _bl_idx_sr5    = _nearest_index(frac_thresholds, cf_base)
        _bl_centres_sr5 = centre_mat_sr5[:, _bl_idx_sr5]
        centre_shift_sr5 = np.nanmedian(
            np.abs(centre_mat_sr5 - _bl_centres_sr5[:, None]), axis=0)
        width_med_sr5       = np.nanmedian(width_mat_sr5, axis=0)
        width_q25_sr5       = np.nanpercentile(width_mat_sr5, 25, axis=0)
        width_q75_sr5       = np.nanpercentile(width_mat_sr5, 75, axis=0)
        phys_width_med_sr5  = np.nanmedian(phys_width_mat_sr5, axis=0)
        asym_med_sr5        = np.nanmedian(asym_mat_sr5, axis=0)
        core_stats["canopy_frac_thresh"] = {
            "thresholds":              np.asarray(frac_thresholds, dtype=float),
            "high_fraction":           np.asarray(high_fracs_sr5, dtype=float),
            "occluded_fraction":       np.asarray(occ_fracs_sr5, dtype=float),
            "n_transects":             len(PLOT_TIDS),
            "centre_shift_median":     centre_shift_sr5,
            "width_median":            width_med_sr5,
            "width_q25":               width_q25_sr5,
            "width_q75":               width_q75_sr5,
            "physical_width_median":   phys_width_med_sr5,
            "width_asymmetry_median":  asym_med_sr5,
        }
    
        flag_num = np.vectorize({"HIGH": 3, "LOW": 2, "OCCLUDED": 1, "FAILED": 0}.get)(flag_mat)
        im = axes[0].imshow(flag_num, aspect="auto", origin="lower",
                            extent=[frac_thresholds[0], frac_thresholds[-1],
                                0, len(PLOT_TIDS)],
                            cmap=plt.cm.RdYlGn, vmin=0, vmax=3)
        axes[0].axvline(FIT_PARAMS["canopy_frac_thresh"], color="k", lw=1.5,
                        linestyle="--",
                        label=f"Current: {FIT_PARAMS['canopy_frac_thresh']}")
        axes[0].set_xlabel("canopy_frac_thresh")
        if len(PLOT_TIDS) <= 25:
            axes[0].set_yticks(np.arange(len(PLOT_TIDS)) + 0.5)
            axes[0].set_yticklabels([f"T{t}  cf={cf:.2f}" if np.isfinite(cf)
                                      else f"T{t}" for t, cf in
                                      zip(PLOT_TIDS, canopy_fracs_obs)], fontsize=9)
        else:
            tick_idx = np.linspace(0, len(PLOT_TIDS) - 1, 10, dtype=int)
            axes[0].set_yticks(tick_idx + 0.5)
            axes[0].set_yticklabels([
                f"T{PLOT_TIDS[k]}  cf={canopy_fracs_obs[k]:.2f}" if np.isfinite(canopy_fracs_obs[k])
                else f"T{PLOT_TIDS[k]}" for k in tick_idx
            ], fontsize=9)
        axes[0].set_title("Flag outcome  (purple band = OCCLUDED)")
        axes[0].legend(fontsize=10)
        plt.colorbar(im, ax=axes[0], ticks=[0,1,2,3]).set_ticklabels(
            ["FAILED","OCCLUDED","LOW","HIGH"])
    
        # Right: real canopy_frac distribution from df_fits
        if df_fits_sub is not None:
            cf_vals = df_fits_sub["canopy_frac"].dropna()
            cf_high = df_fits_sub.loc[df_fits_sub["flag"]=="HIGH", "canopy_frac"].dropna()
            cf_occ  = df_fits_sub.loc[df_fits_sub["flag"]=="OCCLUDED", "canopy_frac"].dropna()
            axes[1].hist(cf_vals,  bins=30, color="#888",    alpha=0.4,
                         histtype="stepfilled", label="All", lw=0)
            axes[1].hist(cf_high,  bins=30, color="#2166ac", alpha=0.7,
                         histtype="stepfilled", label="HIGH", lw=0)
            axes[1].hist(cf_occ,   bins=30, color="#f4a582", alpha=0.7,
                         histtype="stepfilled", label="OCCLUDED", lw=0)
            axes[1].axvline(FIT_PARAMS["canopy_frac_thresh"], color="red",
                            lw=1.5, linestyle="--",
                            label=f"Threshold: {FIT_PARAMS['canopy_frac_thresh']}")
            axes[1].set_xlabel("canopy_frac (Gaussian-weighted)")
            axes[1].set_ylabel("Count")
            axes[1].set_title("Real canopy_frac distribution by flag")
            axes[1].legend(fontsize=10)
        else:
            axes[1].text(0.5, 0.5, "df_fits not available", ha="center", va="center",
                         transform=axes[1].transAxes)
    
        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR5_canopy_frac_thresh.pdf",
                    dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR5_canopy_frac_thresh.pdf")

        # Supplement: centre-shift and width vs canopy threshold (separate figure)
        fig5b, axes5b = plt.subplots(1, 2, figsize=(12, 4))
        fig5b.suptitle(f"SR5b — Position & width vs canopy_frac_thresh · {SITE_NAME}",
                   fontweight="bold")
        axes5b[0].plot(frac_thresholds, centre_shift_sr5, color="#d6604d", lw=1.5)
        axes5b[0].axvline(FIT_PARAMS["canopy_frac_thresh"], color="red", lw=1.5,
                  linestyle="--",
                  label=f"Current: {FIT_PARAMS['canopy_frac_thresh']}")
        axes5b[0].set_xlabel("canopy_frac_thresh")
        axes5b[0].set_ylabel("Median |Δcentre| (m)")
        axes5b[0].set_title("Centre position shift")
        axes5b[0].legend(fontsize=9)
        axes5b[1].plot(frac_thresholds, width_med_sr5, color="#4dac26", lw=2,
                   label="Median FWHM")
        axes5b[1].fill_between(frac_thresholds, width_q25_sr5, width_q75_sr5,
                       color="#b8e186", alpha=0.35, label="IQR")
        axes5b[1].axvline(FIT_PARAMS["canopy_frac_thresh"], color="red", lw=1.5,
                  linestyle="--",
                  label=f"Current: {FIT_PARAMS['canopy_frac_thresh']}")
        axes5b[1].set_xlabel("canopy_frac_thresh")
        axes5b[1].set_ylabel("Fitted FWHM (m)")
        axes5b[1].set_title("Channel width")
        axes5b[1].legend(fontsize=9)
        plt.tight_layout()
        fig5b.savefig(SENS_DIR / "SR5b_canopy_position_width.pdf",
                  dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR5b_canopy_position_width.pdf")
    else:
        print('Skipping SR5 (not requested)')
    if _should_run('SR6'):
    
    
    
        # =============================================================================
        # SR6.  max_sigma_m sweep — channel width recovery on real data
        # =============================================================================
        print("\n─── SR6. max_sigma_m sweep ───")
    
        sigma_base = float(FIT_PARAMS.get("max_sigma_m", 120.0))
        sigma_thresholds = np.linspace(
            max(10.0, sigma_base * 0.25),
            max(sigma_base * 2.0, sigma_base + 50.0),
            25,
        )
    
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle(f"SR6 — max_sigma_m sensitivity · {SITE_NAME}", fontweight="bold")
    
        flag_mat  = np.empty((len(PLOT_TIDS), len(sigma_thresholds)), dtype=object)
        width_mat = np.full ((len(PLOT_TIDS), len(sigma_thresholds)), np.nan)
    
        # Parallelise over columns (one per sigma threshold)
        centre_mat_sr6 = np.full((len(PLOT_TIDS), len(sigma_thresholds)), np.nan)

        phys_width_mat_sr6 = np.full((len(PLOT_TIDS), len(sigma_thresholds)), np.nan)
        asym_mat_sr6       = np.full((len(PLOT_TIDS), len(sigma_thresholds)), np.nan)

        def _sr6_col(args):
            j, thresh = args
            params = {**FIT_PARAMS, "max_sigma_m": thresh}
            flags, widths, centres, phys_widths, asyms = [], [], [], [], []
            for tid in PLOT_TIDS:
                yr = ANCHOR_YEARS[tid]
                d, nw, nv = sample_transect(tid, yr)
                r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                         centre_zone=valley_zone_for(tid), **params)
                flags.append(r["flag"])
                widths.append(float(r["width_m"])  if np.isfinite(r.get("width_m",  np.nan)) else np.nan)
                centres.append(float(r["centre_m"]) if np.isfinite(r.get("centre_m", np.nan)) else np.nan)
                phys_widths.append(float(r["physical_width_m"]) if np.isfinite(r.get("physical_width_m", np.nan)) else np.nan)
                asyms.append(float(r["width_asymmetry_m"]) if np.isfinite(r.get("width_asymmetry_m", np.nan)) else np.nan)
            return j, flags, widths, centres, phys_widths, asyms

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs_sr6 = [ex.submit(_sr6_col, item) for item in enumerate(sigma_thresholds)]
            for fut in tqdm(as_completed(futs_sr6), total=len(futs_sr6), desc="SR6 flag grid"):
                j, flags, widths, centres, phys_widths, asyms = fut.result()
                for i, (flag, w, c, pw, asym) in enumerate(zip(flags, widths, centres, phys_widths, asyms)):
                    flag_mat[i, j]            = flag
                    width_mat[i, j]           = w
                    centre_mat_sr6[i, j]      = c
                    phys_width_mat_sr6[i, j]  = pw
                    asym_mat_sr6[i, j]        = asym

        high_fracs_sr6      = np.mean(flag_mat == "HIGH", axis=0).astype(float)
        widths_med_store    = np.nanmedian(width_mat, axis=0).astype(float)
        widths_q25_store    = np.nanpercentile(width_mat, 25, axis=0).astype(float)
        widths_q75_store    = np.nanpercentile(width_mat, 75, axis=0).astype(float)
        phys_width_med_sr6  = np.nanmedian(phys_width_mat_sr6, axis=0)
        asym_med_sr6        = np.nanmedian(asym_mat_sr6, axis=0)
        _bl_idx_sr6         = _nearest_index(sigma_thresholds, sigma_base)
        _bl_centres_sr6     = centre_mat_sr6[:, _bl_idx_sr6]
        centre_shift_sr6    = np.nanmedian(
            np.abs(centre_mat_sr6 - _bl_centres_sr6[:, None]), axis=0)
        core_stats["max_sigma_m"] = {
            "thresholds":              np.asarray(sigma_thresholds, dtype=float),
            "high_fraction":           np.asarray(high_fracs_sr6, dtype=float),
            "width_median":            widths_med_store,
            "width_q25":               widths_q25_store,
            "width_q75":               widths_q75_store,
            "physical_width_median":   phys_width_med_sr6,
            "width_asymmetry_median":  asym_med_sr6,
            "centre_shift_median":     centre_shift_sr6,
            "n_transects":             len(PLOT_TIDS),
        }
    
        flag_num = np.vectorize({"HIGH": 3, "LOW": 2, "OCCLUDED": 1, "FAILED": 0}.get)(flag_mat)
        im = axes[0].imshow(flag_num, aspect="auto", origin="lower",
                            extent=[sigma_thresholds[0], sigma_thresholds[-1],
                                0, len(PLOT_TIDS)],
                            cmap=plt.cm.RdYlGn, vmin=0, vmax=3)
        axes[0].axvline(FIT_PARAMS["max_sigma_m"], color="k", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['max_sigma_m']} m")
        axes[0].set_xlabel("max_sigma_m (m)")
        if len(PLOT_TIDS) <= 25:
            axes[0].set_yticks(np.arange(len(PLOT_TIDS)) + 0.5)
            axes[0].set_yticklabels([f"T{t}" for t in PLOT_TIDS], fontsize=9)
        else:
            tick_idx = np.linspace(0, len(PLOT_TIDS) - 1, 10, dtype=int)
            axes[0].set_yticks(tick_idx + 0.5)
            axes[0].set_yticklabels([f"T{PLOT_TIDS[k]}" for k in tick_idx], fontsize=9)
        axes[0].set_title("Flag outcome")
        axes[0].legend(fontsize=10)
        plt.colorbar(im, ax=axes[0], ticks=[0,1,2,3]).set_ticklabels(
            ["FAILED","OCCLUDED","LOW","HIGH"])
    
        # Right: FWHM stability as a function of max_sigma_m
        # Use summary envelope across sampled transects for readability.
        widths_med = np.nanmedian(width_mat, axis=0)
        widths_q25 = np.nanpercentile(width_mat, 25, axis=0)
        widths_q75 = np.nanpercentile(width_mat, 75, axis=0)
        axes[1].plot(sigma_thresholds, widths_med, color="#333", lw=2,
                     label="Median FWHM (sampled transects)")
        axes[1].fill_between(sigma_thresholds, widths_q25, widths_q75,
                             color="#92c5de", alpha=0.35, label="IQR")
        axes[1].axvline(FIT_PARAMS["max_sigma_m"], color="red", lw=1.5, linestyle="--",
                        label=f"Current: {FIT_PARAMS['max_sigma_m']} m")
    
        # Overlay mean_width_m from df_summary if available
        if df_summary is not None:
            mean_w = df_summary["mean_width_m"].median()
            axes[1].axhline(mean_w, color="#333", lw=1, linestyle=":",
                            label=f"Median reach width: {mean_w:.0f} m")
    
        axes[1].set_xlabel("max_sigma_m (m)")
        axes[1].set_ylabel("Fitted FWHM (m)")
        axes[1].set_title("FWHM stability vs sigma ceiling")
        axes[1].legend(fontsize=9)
    
        plt.tight_layout()
        fig.savefig(SENS_DIR / "SR6_max_sigma.pdf", dpi=PAPER_DPI, bbox_inches="tight")
        plt.show()
        print("  ✓  SR6_max_sigma.pdf")
    else:
        print('Skipping SR6 (not requested)')
    if _should_run('SR7'):
    
    
    
        # =============================================================================
        # SR7.  Transect spacing sensitivity — migration rate vs spacing
        # =============================================================================
        print("\n─── SR7. Transect spacing sensitivity ───")
        print("  Subsampling existing transects at coarser spacings ...")
    
        # The notebook has 139 transects at 100 m spacing covering 13,800 m.
        # We subsample at increasing intervals to simulate coarser transect grids.
    
        try:
# SR7 MUST use the full transect set, not transects_sub.  The
            # purpose is to measure how migration-rate estimates converge as
            # transect spacing decreases.  Using a pre-filtered 1 % subsample
            # destroys the spatial regularity needed to test spacing effects.
            all_tids = transects.sort_values(ALONG_VALLEY_COL)[TRANSECT_ID_COL].values
    
            # Available spacings given the 100 m base grid
            subsample_steps  = [1, 2, 5, 10, 20, 50]     # every N transects
            base_spacing_m   = float(transects[ALONG_VALLEY_COL].diff().median())
            spacing_labels   = [f"{int(base_spacing_m * s)} m" for s in subsample_steps]
    
            # For each spacing, re-run the full fitting loop and compute migration rates
            # (uses df_fits if available to avoid re-fitting; otherwise re-fits)
            spacing_results = {}
    
            if df_fits is not None:
                # Fast path: subset df_fits by transect_id
                for step, label in zip(subsample_steps, spacing_labels):
                    subset_tids  = all_tids[::step]
                    df_sub       = df_fits[df_fits[TRANSECT_ID_COL].isin(subset_tids)]
                    summary_sub  = build_migration_table(df_sub)
                    spacing_results[label] = {
                        "n_transects":   len(subset_tids),
                        "mig_rates":     summary_sub["mig_rate_m_yr"].dropna().values,
                        "high_frac":     (df_sub["flag"] == "HIGH").mean(),
                    }
                print("  Used df_fits (fast path)")
    
            else:
                # Slow path: profiles were extracted only for transects_sub,
                # so restrict to cached tids.  Warn if coverage is partial.
                print("  df_fits not in scope — re-fitting from profile cache (slower)")
                _cached_tids = set(ndwi_profiles.keys())
                if _cached_tids < set(all_tids):
                    print(
                        f"  Warning: profile cache covers {len(_cached_tids)} of "
                        f"{len(all_tids)} full-grid transects.  "
                        "Provide df_fits for complete spacing analysis."
                    )
                for step, label in zip(subsample_steps, spacing_labels):
                    subset_tids = all_tids[::step]
                    # Only fit tids present in the profile cache.
                    subset_tids_cached = [t for t in subset_tids if t in _cached_tids]
                    recs = []
                    for tid in subset_tids_cached:
                        cz = valley_zone_cache.get(tid)
                        if cz is None:
                            # Compute valley zone on the fly for uncached tids.
                            row = transects[transects[TRANSECT_ID_COL] == tid].iloc[0]
                            cz, _, _ = compute_valley_zone(
                                row.geometry, valley_union, x_arrays_sub.get(tid, x_arrays[tid])
                            )
                        for yr in years_arr:
                            dists, ndwi, ndvi = sample_transect(tid, yr)
                            res = fit_channel_transect(dists, ndwi, ndvi_vals=ndvi,
                                                       centre_zone=cz, **FIT_PARAMS)
                            recs.append({TRANSECT_ID_COL: tid, "year": int(yr), **res})
                    df_s = pd.DataFrame(recs)
                    summary_s = build_migration_table(df_s)
                    spacing_results[label] = {
                        # Report the full-grid count so axes reflect true spacing.
                        "n_transects": len(subset_tids),
                        "n_fitted":    len(subset_tids_cached),
                        "mig_rates":   summary_s["mig_rate_m_yr"].dropna().values,
                        "high_frac":   (df_s["flag"] == "HIGH").mean(),
                    }
    
            # ── Figure ────────────────────────────────────────────────────────────────
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle(f"SR7 — Transect spacing sensitivity · {SITE_NAME}",
                         fontweight="bold")
    
            labels    = list(spacing_results.keys())
            medians   = [np.median(np.abs(v["mig_rates"])) for v in spacing_results.values()]
            p25s      = [np.percentile(np.abs(v["mig_rates"]), 25) for v in spacing_results.values()]
            p75s      = [np.percentile(np.abs(v["mig_rates"]), 75) for v in spacing_results.values()]
            n_trans   = [v["n_transects"]  for v in spacing_results.values()]
            hf        = [v["high_frac"]    for v in spacing_results.values()]
    
            # (a) Median |migration rate| vs spacing
            x_pos = np.arange(len(labels))
            axes[0].bar(x_pos, medians, yerr=[np.array(medians)-np.array(p25s),
                                               np.array(p75s)-np.array(medians)],
                        color="#2166ac", alpha=0.7, capsize=4, error_kw={"lw": 1.5})
            axes[0].set_xticks(x_pos)
            axes[0].set_xticklabels(labels, fontsize=10, rotation=20)
            axes[0].set_xlabel("Transect spacing")
            axes[0].set_ylabel("|Migration rate| (m/yr)  median ± IQR")
            axes[0].set_title("(a) Median migration rate vs spacing")
    
            # (b) Distribution of rates — box plot
            rate_data = [np.abs(spacing_results[l]["mig_rates"]) for l in labels]
            bp = axes[1].boxplot(rate_data, labels=labels, patch_artist=True,
                                 medianprops={"color":"red","lw":1.5})
            for patch in bp["boxes"]:
                patch.set_facecolor("#92c5de")
                patch.set_alpha(0.7)
            axes[1].set_xlabel("Transect spacing")
            axes[1].set_ylabel("|Migration rate| (m/yr)")
            axes[1].set_title("(b) Rate distribution vs spacing")
            axes[1].tick_params(axis="x", labelsize=8, rotation=20)
    
            # (c) n_transects and HIGH fraction
            ax2 = axes[2].twinx()
            axes[2].plot(x_pos, n_trans, color="#2166ac", lw=2, marker="o", label="n transects")
            ax2.plot    (x_pos, hf,      color="#f4a582",  lw=2, marker="s", linestyle="--",
                         label="HIGH fraction")
            axes[2].set_xticks(x_pos)
            axes[2].set_xticklabels(labels, fontsize=10, rotation=20)
            axes[2].set_xlabel("Transect spacing")
            axes[2].set_ylabel("Number of transects", color="#2166ac")
            ax2.set_ylabel("Fraction HIGH",            color="#f4a582")
            axes[2].set_title("(c) Transect count and data quality")
            lines1, labels1 = axes[2].get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            axes[2].legend(lines1 + lines2, labels1 + labels2, fontsize=10)
    
            plt.tight_layout()
            fig.savefig(SENS_DIR / "SR7_transect_spacing.pdf",
                        dpi=PAPER_DPI, bbox_inches="tight")
            plt.show()
            print("  ✓  SR7_transect_spacing.pdf")
    
        except Exception as e:
            print(f"  SR7 skipped: {e}")
    else:
        print('Skipping SR7 (not requested)')
    if _should_run('SR8'):
    
    
    
        # =============================================================================
        # SR8.  Existing df_fits diagnostics — flag_reason breakdown
        # =============================================================================
        print("\n─── SR8. Flag reason breakdown (from df_fits) ───")
    
        if df_fits is not None:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle(f"SR8 — Fit quality diagnostics · {SITE_NAME}", fontweight="bold")
    
            # (a) flag_reason bar chart
            reasons = df_fits["flag_reason"].fillna("").value_counts()
            colors_bar = []
            for r in reasons.index:
                if r == "" or r == "HIGH":        colors_bar.append(FLAG_COLORS["HIGH"])
                elif "LOW" in r:                  colors_bar.append(FLAG_COLORS["LOW"])
                elif r in ("OCCLUDED","CANOPY"):  colors_bar.append(FLAG_COLORS["OCCLUDED"])
                else:                             colors_bar.append(FLAG_COLORS["FAILED"])
            axes[0].barh(reasons.index, reasons.values, color=colors_bar, alpha=0.8)
            axes[0].set_xlabel("Count")
            axes[0].set_title("(a) flag_reason breakdown (all records)")
            for bar, val in zip(axes[0].patches, reasons.values):
                axes[0].text(val + 5, bar.get_y() + bar.get_height()/2,
                             str(val), va="center", fontsize=10)
    
            # (b) HIGH fraction per year
            yr_quality = (df_fits.groupby("year")["flag"]
                          .apply(lambda s: (s == "HIGH").mean()))
            colors_yr  = [FLAG_COLORS["HIGH"] if v >= 0.40 else FLAG_COLORS["OCCLUDED"]
                          for v in yr_quality.values]
            axes[1].bar(yr_quality.index, yr_quality.values, color=colors_yr, alpha=0.8)
            axes[1].axhline(0.40, color="red", lw=1.5, linestyle="--",
                            label="40% HIGH threshold")
            axes[1].set_xlabel("Year")
            axes[1].set_ylabel("Fraction HIGH")
            axes[1].set_title("(b) HIGH fraction per year")
            axes[1].legend(fontsize=10)
    
            # (c) centre_m_std distribution — HIGH only
            high_fits = df_fits[df_fits["flag"] == "HIGH"]
            std_vals  = high_fits["centre_m_std"].dropna()
            axes[2].hist(std_vals, bins=40, color="#2166ac", alpha=0.7,
                         histtype="stepfilled", lw=0)
            axes[2].axvline(std_vals.median(), color="red", lw=1.5, linestyle="--",
                            label=f"Median: {std_vals.median():.1f} m")
            axes[2].axvline(15.0, color="orange", lw=1.5, linestyle=":",
                            label="Half-pixel floor (15 m)")
            axes[2].set_xlabel("centre_m_std (m)")
            axes[2].set_ylabel("Count")
            axes[2].set_title("(c) Positional uncertainty σ  (HIGH fits)")
            axes[2].legend(fontsize=10)
    
            plt.tight_layout()
            fig.savefig(SENS_DIR / "SR8_fit_diagnostics.pdf",
                        dpi=PAPER_DPI, bbox_inches="tight")
            plt.show()
            print("  ✓  SR8_fit_diagnostics.pdf")
    
        else:
            print("  SR8 skipped: df_fits not in scope")
    else:
        print('Skipping SR8 (not requested)')
    if _should_run('SR9'):
    
    
    
        # =============================================================================
        # SR9.  Migration rate sensitivity to parameter set — side-by-side histogram
        # =============================================================================
        print("\n─── SR9. Migration rate sensitivity to parameter set ───")
    
        try:
            # Three parameter sets: default, conservative (high thresholds), permissive
            base_r2 = float(FIT_PARAMS.get("min_r2", 0.45))
            base_amp = float(FIT_PARAMS.get("min_amplitude", 0.06))
            cons_r2 = min(0.99, base_r2 * 1.30)
            cons_amp = min(1.0, base_amp * 1.50)
            perm_r2 = max(0.01, base_r2 * 0.70)
            perm_amp = max(0.005, base_amp * 0.60)
    
            PARAM_SETS = {
                "Default (current)": FIT_PARAMS,
                f"Conservative\\n(min_r2={cons_r2:.2f}, min_amp={cons_amp:.3f})": {
                    **FIT_PARAMS, "min_r2": cons_r2, "min_amplitude": cons_amp},
                f"Permissive\\n(min_r2={perm_r2:.2f}, min_amp={perm_amp:.3f})": {
                    **FIT_PARAMS, "min_r2": perm_r2, "min_amplitude": perm_amp},
            }
    
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle(f"SR9 — Migration rate sensitivity to parameter set · {SITE_NAME}",
                         fontweight="bold")
    
            colors_ps = ["#2166ac", "#d6604d", "#4dac26"]
    
            for ax, (label, params), color in zip(axes, PARAM_SETS.items(), colors_ps):
                recs = []
                records = run_parallel_fits(
                    transects=transects_sub,
                    years_arr=years_arr,
                    x_arrays=x_arrays_sub,
                    ndwi_profiles=ndwi_profiles,
                    ndvi_profiles=ndvi_profiles,
                    valley_zones=valley_zones,
                    angle_map=angle_map,
                    FIT_PARAMS=params,
                    transect_id_col=TRANSECT_ID_COL,
                    along_valley_col=ALONG_VALLEY_COL,
                    max_workers=max_workers,
                    chunk_size=500,
                )
                recs.extend(records)
    
                df_ps     = pd.DataFrame(records)
                summary_ps = build_migration_table(df_ps)
                rates_ps   = summary_ps["mig_rate_m_yr"].dropna()
                sig_ps     = summary_ps[summary_ps["mig_p_value"] < 0.05]["mig_rate_m_yr"].dropna()
                hf_ps      = (df_ps["flag"] == "HIGH").mean()
    
                ax.hist(rates_ps, bins=25, color=color, alpha=0.7,
                        histtype="stepfilled", lw=0)
                ax.axvline(0,               color="k",    lw=0.8, linestyle="--")
                ax.axvline(rates_ps.median(),color=color, lw=2,   linestyle=":",
                           label=f"Median: {rates_ps.median():.1f} m/yr")
                ax.set_xlabel("Migration rate (m yr⁻¹)")
                ax.set_ylabel("Transect count")
                ax.set_title(f"{label}\n"
                             f"n_sig={len(sig_ps)} · HIGH={hf_ps:.0%}")
                ax.legend(fontsize=10)
    
            plt.tight_layout()
            fig.savefig(SENS_DIR / "SR9_param_set_migration.pdf",
                        dpi=PAPER_DPI, bbox_inches="tight")
            plt.show()
            print("  ✓  SR9_param_set_migration.pdf")
    
        except Exception as e:
            print(f"  SR9 skipped: {e}")
    else:
        print('Skipping SR9 (not requested)')
    if _should_run('SR10'):



        # =============================================================================
        # SR10.  Pixel size sensitivity — true raster coarsening + coarse transect sampling
        # =============================================================================
        print("\n─── SR10. Pixel size sensitivity ───")
        print("  Coarsening raster + rebuilding transect sampling spacing up to ~500 m ...")

        # Infer native pixel size from ds coordinates.
        dx_native = float(np.nanmedian(np.abs(np.diff(np.asarray(ds["x"].values, dtype=float)))))
        dy_native = float(np.nanmedian(np.abs(np.diff(np.asarray(ds["y"].values, dtype=float)))))
        native_px = float(np.nanmean([dx_native, dy_native]))
        if not np.isfinite(native_px) or native_px <= 0:
            native_px = 30.0

        # Requested target scales; actual scale snaps to integer coarsening factor.
        _pixel_sizes_m = [30, 60, 90, 150, 300, 500]
        _factors = [max(1, int(round(ps / native_px))) for ps in _pixel_sizes_m]
        _actual_sizes = [float(f * native_px) for f in _factors]

        # Reuse sampled transects only.
        transects_sr10 = transects_sub[transects_sub[TRANSECT_ID_COL].isin(PLOT_TIDS)].copy()

        _sr10_res = {}
        for ps_idx, fac in enumerate(tqdm(_factors, desc="SR10 pixel sizes")):
            try:
                if fac == 1:
                    ds_c = ds
                else:
                    # True spatial coarsening of NDWI/NDVI fields.
                    ds_c = ds.coarsen(x=fac, y=fac, boundary="trim").mean()

                spacing_m = float(_actual_sizes[ps_idx])
                x_arrays_c = _build_x_arrays_from_transects(
                    transects_sr10, spacing_m, TRANSECT_ID_COL
                )

                # Extract profiles from the coarsened dataset at coarse spacing.
                ndwi_c, ndvi_c = extract_transect_profiles(
                    ds_c,
                    transects_sr10,
                    x_arrays_c,
                    years_arr,
                    transect_id_col=TRANSECT_ID_COL,
                    ndwi_var="NDWI",
                    ndvi_var="NDVI" if _has_ndvi else None,
                    max_workers=max_workers,
                    use_shared_memory=True,
                    cache_path=None,
                    resample="bilinear",
                )

                recs = []
                for tid in PLOT_TIDS:
                    if tid not in x_arrays_c or tid not in ndwi_c:
                        continue
                    d = x_arrays_c[tid]
                    cz, _, _ = compute_valley_zone(
                        transect_lookup[tid].geometry, valley_union, d
                    )
                    for yi, yr in enumerate(years_arr):
                        nw = np.asarray(ndwi_c[tid][yi], dtype=float)
                        nv = (np.asarray(ndvi_c[tid][yi], dtype=float)
                              if ndvi_c is not None else None)
                        r = fit_channel_transect(d, nw, ndvi_vals=nv,
                                                 centre_zone=cz, **FIT_PARAMS)
                        recs.append({TRANSECT_ID_COL: tid, "year": int(yr), **r})

                if not recs:
                    _sr10_res[ps_idx] = {}
                    continue

                df_ps = pd.DataFrame(recs)
                tbl = build_migration_table(df_ps)
                rates = tbl["mig_rate_m_yr"].dropna()
                high_frac = float((df_ps["flag"] == "HIGH").mean())

                # Temporal centre std per transect (HIGH fits only).
                ctr_stds = []
                for tid in PLOT_TIDS:
                    sub = df_ps[(df_ps[TRANSECT_ID_COL] == tid) & (df_ps["flag"] == "HIGH")]
                    if len(sub) >= 2:
                        ctr_stds.append(float(sub["centre_m"].std()))

                widths = df_ps.loc[df_ps["flag"] == "HIGH", "width_m"].dropna()

                # Reviewer 1 comment 4.  The reported growth of positional
                # uncertainty at coarser sampling is a loss of cross-section
                # contrast, not of sampling density: coarsening averages the
                # channel together with its floodplain surroundings, so peak
                # amplitude above background is diluted.  Recording amplitude,
                # SNR and sigma_pos here makes that mechanism measurable on the
                # real reach rather than asserted.
                _amps = df_ps.loc[df_ps["flag"] == "HIGH", "amplitude"].dropna()
                _snrs = (df_ps.loc[df_ps["flag"] == "HIGH", "snr"].dropna()
                         if "snr" in df_ps.columns else pd.Series(dtype=float))
                _sigp = (df_ps.loc[df_ps["flag"] == "HIGH", "centre_m_std"].dropna()
                         if "centre_m_std" in df_ps.columns else pd.Series(dtype=float))

                _sr10_res[ps_idx] = {
                    "high_frac":         high_frac,
                    "amplitude_median":  float(_amps.median()) if len(_amps) else np.nan,
                    "snr_median":        float(_snrs.median()) if len(_snrs) else np.nan,
                    "sigma_pos_median":  float(_sigp.median()) if len(_sigp) else np.nan,
                    "centre_std_median": float(np.median(ctr_stds)) if ctr_stds else np.nan,
                    "width_median":      float(widths.median()) if len(widths) > 0 else np.nan,
                    "mig_rate_median":   float(rates.median()) if len(rates) > 0 else np.nan,
                    "mig_rate_q25":      float(np.percentile(rates, 25)) if len(rates) > 0 else np.nan,
                    "mig_rate_q75":      float(np.percentile(rates, 75)) if len(rates) > 0 else np.nan,
                    "n_transects":       int(df_ps[TRANSECT_ID_COL].nunique()),
                }
            except Exception as e:
                print(f"  SR10 warning at factor={fac}: {e}")
                _sr10_res[ps_idx] = {}

        def _ps_arr(key):
            return np.array([_sr10_res.get(i, {}).get(key, np.nan)
                             for i in range(len(_actual_sizes))], dtype=float)

        core_stats["pixel_size_m"] = {
            "pixel_sizes":       np.array(_actual_sizes, dtype=float),
            "high_fraction":     _ps_arr("high_frac"),
            "centre_std_median": _ps_arr("centre_std_median"),
            "width_median":      _ps_arr("width_median"),
            "mig_rate_median":   _ps_arr("mig_rate_median"),
            "mig_rate_q25":      _ps_arr("mig_rate_q25"),
            "mig_rate_q75":      _ps_arr("mig_rate_q75"),
            "n_transects":       int(np.nanmax(_ps_arr("n_transects"))) if len(_actual_sizes) > 0 else np.nan,
        }

        _ps_s = core_stats["pixel_size_m"]
        fig10, axes10 = plt.subplots(2, 2, figsize=(12, 8))
        fig10.suptitle(f"SR10 — Pixel size sensitivity · {SITE_NAME}", fontweight="bold")
        axes10 = axes10.ravel()

        axes10[0].plot(_actual_sizes, _ps_s["high_fraction"], marker="o",
                       color="#2166ac", lw=2)
        axes10[0].axvline(30, color="red", lw=1.5, ls="--", label="Native 30 m")
        axes10[0].set_xlabel("Pixel size (m)")
        axes10[0].set_ylabel("Fraction HIGH")
        axes10[0].set_title("(a) Fit quality (HIGH fraction)")
        axes10[0].legend()

        axes10[1].plot(_actual_sizes, _ps_s["centre_std_median"], marker="s",
                       color="#d6604d", lw=2)
        axes10[1].axvline(30, color="red", lw=1.5, ls="--", label="Native 30 m")
        axes10[1].set_xlabel("Pixel size (m)")
        axes10[1].set_ylabel("Median σ(centre_m) (m)")
        axes10[1].set_title("(b) Temporal position stability  (HIGH fits)")
        axes10[1].legend()

        axes10[2].plot(_actual_sizes, _ps_s["width_median"], marker="^",
                       color="#4dac26", lw=2)
        axes10[2].axvline(30, color="red", lw=1.5, ls="--", label="Native 30 m")
        axes10[2].set_xlabel("Pixel size (m)")
        axes10[2].set_ylabel("Median FWHM (m)")
        axes10[2].set_title("(c) Channel width recovery")
        axes10[2].legend()

        axes10[3].plot(_actual_sizes, _ps_s["mig_rate_median"], marker="D",
                       color="#762a83", lw=2)
        _mig_q25_ps = _ps_s.get("mig_rate_q25", np.full(len(_actual_sizes), np.nan))
        _mig_q75_ps = _ps_s.get("mig_rate_q75", np.full(len(_actual_sizes), np.nan))
        axes10[3].fill_between(_actual_sizes, _mig_q25_ps, _mig_q75_ps,
                               color="#c2a5cf", alpha=0.35, label="IQR")
        axes10[3].axvline(30, color="red", lw=1.5, ls="--", label="Native 30 m")
        axes10[3].set_xlabel("Pixel size (m)")
        axes10[3].set_ylabel("Migration rate (m yr⁻¹)")
        axes10[3].set_title("(d) Migration rate stability")
        axes10[3].legend()

        plt.tight_layout()
        fig10.savefig(SENS_DIR / "SR10_pixel_size.pdf", dpi=PAPER_DPI,
                      bbox_inches="tight")
        plt.show()
        print("  ✓  SR10_pixel_size.pdf")
    else:
        print('Skipping SR10 (not requested)')


    # =============================================================================
    # Summary
    # =============================================================================
    saved = sorted(SENS_DIR.glob("*.pdf"))
    print(f"""
    {'='*60}
    Sensitivity analysis complete.
    {len(saved)} figures saved to: {SENS_DIR}

      SR1  Real NDWI profile gallery (6 representative transects)
      SR2  min_amplitude sweep  (flag heat-map + reach-wide HIGH fraction)
      SR3  min_r2 sweep  (flag heat-map + real R² distribution)
      SR4  search_radius_m sweep  (position variability vs window)
      SR5  canopy_frac_thresh  (critical for Barotse: 28.9% OCCLUDED)
      SR6  max_sigma_m  (FWHM stability vs ceiling)
      SR7  Transect spacing  (migration rate convergence vs spacing)
      SR8  Fit diagnostics  (flag_reason, HIGH/yr, σ_pos distribution)
            SR9  Parameter-set comparison  (default vs conservative vs permissive)
            SR10 Pixel size sensitivity    (30 → 500 m resampling: HIGH/pos/width/mig)
        {'='*60}
    """)

    composite_path = plot_methods_sensitivity_composite(
        core_stats=core_stats,
        fit_params=FIT_PARAMS,
        site_name=SITE_NAME,
        output_path=SENS_DIR / "SR_core_methods_composite.pdf",
        paper_dpi=PAPER_DPI,
    )
    if composite_path is not None:
        print(f"  ✓  {Path(composite_path).name}")

    sens_df, csv_path = export_methods_sensitivity_stats_csv(
        core_stats=core_stats,
        fit_params=FIT_PARAMS,
        output_csv_path=SENS_DIR / "core_sensitivity_stats.csv",
    )
    if csv_path is not None:
        print(f"  ✓  {Path(csv_path).name}")

    print_methods_sensitivity_stats(core_stats, FIT_PARAMS)

if __name__ == "__main__":
    print(
        "Loaded sensitivity_real_data.py. "
        "Use run_real_data_sensitivity(...) from your notebook."
    )


