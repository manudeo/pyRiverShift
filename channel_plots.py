"""
channel_plots.py
================
Module to plot figures for river channel migration analysis.

Author: Manudeo Singh, Aberystwyth University

Readiblity enhancements by Claude (Anthropic)

Requires: channel_tracker.py outputs (fit_records_df, summary_df) 
Also see Notebook channel_migration_zambezi.ipynb

Figures
-------
  1. plot_hovmoller_position()          — space-time lateral position diagram
  2. plot_hovmoller_width()             — space-time channel width diagram
  3. plot_migration_profile()           — along-valley migration rate with CI
  4. plot_transect_fits()               — Gaussian fit gallery (diagnostic)
  5. plot_migration_trajectories()      — selected transects: position time-series
  6. plot_width_vs_migration()          — width–migration rate correlation
  7. plot_planform_sinuosity_hovmoller()— space-time planform sinuosity diagram
  8. plot_planform_sinuosity_timeseries()— selected transects: sinuosity time-series

Style: clean serif.
       No top/right spines, 300 dpi, tight layout.

Requires
--------
    numpy, pandas, matplotlib, scipy
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.ndimage import uniform_filter1d

# ── Shared style ─────────────────────────────────────────────────────────────
_STYLE = {
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "axes.labelsize":    10,
    "axes.titlesize":    10,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
}

# Flag colours (consistent across all figures)
FLAG_COLORS = {
    "HIGH":             "#2166ac",
    "LOW":              "#92c5de",
    "OCCLUDED":         "#f4a582",
    "FAILED":           "Gray", #d9d9d9",
    "BRAIDED_SUSPECT":  "#d6604d",
    "OCCLUDED_FILL":    "#fddbc7",
    "FAILED_FILL":      "#eeeeee",
}

CMAP_POSITION  = "RdBu_r"   # lateral displacement — diverging
CMAP_WIDTH     = "YlOrBr"   # channel width — sequential warm
CMAP_RATE      = "PuOr"     # migration rate — diverging


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _label_subplot(ax, label, x=-0.12, y=1.02, fontsize=10, bold=True):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight="bold" if bold else "normal", va="bottom", ha="right")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Hovmöller: lateral position
# ══════════════════════════════════════════════════════════════════════════════

def plot_hovmoller_position(fit_records_df,
                             transect_id_col="transect_id",
                             year_col="year",
                             centre_col="centre_m",
                             flag_col="flag",
                             along_valley_col=None,    # optional: metres along valley
                             transect_spacing_m=300,
                             reference="first",        # 'first' | 'mean'
                             smooth_along_valley=3,    # running-mean kernel (transects)
                             figsize=(10, 5),
                             save_path=None):
    """
    Space-time (Hovmöller) diagram: deviation of channel centre from reference.

    x-axis : along-valley distance (m)
    y-axis : year
    colour : lateral deviation (m) — red = moved right, blue = left
    """
    df = fit_records_df.copy()
    df = df[df[centre_col].notna()]

    # Build pivot: rows=years, cols=transects
    pivot = df.pivot_table(index=year_col,
                           columns=transect_id_col,
                           values=centre_col,
                           aggfunc="median")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    years      = pivot.index.values.astype(float)
    transect_ids = pivot.columns.values

    if along_valley_col and along_valley_col in df.columns:
        av_pos = (df.drop_duplicates(transect_id_col)
                    .set_index(transect_id_col)[along_valley_col]
                    .reindex(transect_ids).values)
    else:
        av_pos = np.arange(len(transect_ids)) * transect_spacing_m

    Z = pivot.values.copy()

    # Deviation from reference
    if reference == "first":
        ref_row = np.where(np.isfinite(Z), Z, np.nan)
        ref_val = np.nanmean(ref_row[:2, :], axis=0)
    else:
        ref_val = np.nanmean(Z, axis=0)

    Z_dev = Z - ref_val[np.newaxis, :]

    # Optional along-valley smoothing (suppress single-transect noise)
    if smooth_along_valley > 1:
        valid = np.isfinite(Z_dev)
        Z_dev_filled = np.where(valid, Z_dev, 0.0)
        Z_dev = uniform_filter1d(Z_dev_filled, size=smooth_along_valley, axis=1)
        Z_dev[~valid] = np.nan

    vmax = np.nanpercentile(np.abs(Z_dev), 95)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    with mpl.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        im = ax.pcolormesh(av_pos / 1000, years, Z_dev,
                           cmap=CMAP_POSITION, norm=norm,
                           shading="nearest", rasterized=True)

        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label("Lateral deviation from\nreference (m)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        ax.set_xlabel("Along-valley distance (km)")
        ax.set_ylabel("Year")
        ax.set_title("Space–time diagram: channel lateral position")
        ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
        _label_subplot(ax, "(a)")
        _despine(ax)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Hovmöller: channel width
# ══════════════════════════════════════════════════════════════════════════════

def plot_hovmoller_width(fit_records_df,
                          transect_id_col="transect_id",
                          year_col="year",
                          width_col="width_m",
                          along_valley_col=None,
                          transect_spacing_m=300,
                          smooth_along_valley=3,
                          figsize=(10, 5),
                          save_path=None):
    """
    Space-time diagram of channel width.
    Reveals braiding episodes (anomalous widening) and narrowing trends.
    """
    df = fit_records_df.copy()
    df = df[df[width_col].notna()]

    pivot = df.pivot_table(index=year_col, columns=transect_id_col,
                            values=width_col, aggfunc="median")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    years        = pivot.index.values.astype(float)
    transect_ids = pivot.columns.values

    if along_valley_col and along_valley_col in df.columns:
        av_pos = (df.drop_duplicates(transect_id_col)
                    .set_index(transect_id_col)[along_valley_col]
                    .reindex(transect_ids).values)
    else:
        av_pos = np.arange(len(transect_ids)) * transect_spacing_m

    Z = pivot.values.copy()
    if smooth_along_valley > 1:
        valid = np.isfinite(Z)
        Z_f   = np.where(valid, Z, 0.0)
        Z     = uniform_filter1d(Z_f, size=smooth_along_valley, axis=1)
        Z[~valid] = np.nan

    vmin = np.nanpercentile(Z, 2)
    vmax = np.nanpercentile(Z, 98)

    with mpl.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        im = ax.pcolormesh(av_pos / 1000, years, Z,
                           cmap=CMAP_WIDTH,
                           norm=Normalize(vmin=vmin, vmax=vmax),
                           shading="nearest", rasterized=True)

        cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
        cb.set_label("Channel width, FWHM (m)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        ax.set_xlabel("Along-valley distance (km)")
        ax.set_ylabel("Year")
        ax.set_title("Space–time diagram: channel width")
        ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
        _label_subplot(ax, "(b)")
        _despine(ax)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Along-valley migration rate profile
# ══════════════════════════════════════════════════════════════════════════════

def plot_migration_profile(summary_df,
                            transect_id_col="transect_id",
                            rate_col="mig_rate_m_yr",
                            rate_std_col="mig_rate_std",
                            p_val_col="mig_p_value",
                            width_col="mean_width_m",
                            width_trend_col="width_trend_m_yr",
                            along_valley_col=None,
                            transect_spacing_m=300,
                            significance_alpha=0.05,
                            figsize=(10, 6),
                            save_path=None):
    """
    Along-valley profile of migration rate (top) and width trend (bottom).

    Significant reaches (p < alpha) are highlighted.
    Error ribbon = ±1σ from regression.
    """
    df = summary_df.copy().sort_values(transect_id_col)

    if along_valley_col and along_valley_col in df.columns:
        x = df[along_valley_col].values / 1000.0
        xlabel = "Along-valley distance (km)"
    else:
        x = np.arange(len(df)) * transect_spacing_m / 1000.0
        xlabel = "Along-valley distance (km)"

    rate = df[rate_col].values
    err  = df[rate_std_col].values if rate_std_col in df else np.zeros_like(rate)
    pval = df[p_val_col].values if p_val_col in df else np.ones_like(rate)
    sig  = pval < significance_alpha

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=figsize,
                                  gridspec_kw={"height_ratios": [3, 2]},
                                  sharex=True)

        # ── Panel A: migration rate ──────────────────────────────────────────
        ax = axes[0]
        ax.axhline(0, color="k", lw=0.6, ls="--", zorder=1)

        # Ribbon ± 1σ
        ax.fill_between(x, rate - err, rate + err,
                        color="#92c5de", alpha=0.35, lw=0, label="±1σ")

        # All reaches
        ax.plot(x, rate, color="0.6", lw=0.8, zorder=2)

        # Significant reaches coloured by direction
        left_sig  = sig & (rate < 0)
        right_sig = sig & (rate > 0)
        ax.scatter(x[right_sig], rate[right_sig],
                   c="#d73027", s=18, zorder=4, label=f"Significant rightward (p<{significance_alpha})")
        ax.scatter(x[left_sig], rate[left_sig],
                   c="#4575b4", s=18, zorder=4, label=f"Significant leftward (p<{significance_alpha})")
        ax.scatter(x[~sig], rate[~sig],
                   c="0.75", s=10, zorder=3, label="Not significant")

        ax.set_ylabel("Migration rate (m yr⁻¹)")
        ax.set_title("Along-valley migration rate profile")
        ax.legend(loc="upper right", frameon=False, ncol=2)
        _label_subplot(ax, "(a)")
        _despine(ax)

        # ── Panel B: width trend ─────────────────────────────────────────────
        ax2 = axes[1]
        if width_trend_col in df.columns:
            wt = df[width_trend_col].values
            colors = np.where(wt > 0, "#f46d43", "#74add1")
            ax2.bar(x, wt, width=transect_spacing_m / 1000.0 * 0.7,
                    color=colors, lw=0, alpha=0.8)
            ax2.axhline(0, color="k", lw=0.6, ls="--")
            ax2.set_ylabel("Width trend (m yr⁻¹)")

            legend_elements = [
                Patch(facecolor="#f46d43", label="Widening"),
                Patch(facecolor="#74add1", label="Narrowing"),
            ]
            ax2.legend(handles=legend_elements, frameon=False, loc="lower right")
        else:
            ax2.text(0.5, 0.5, "width_trend data not available",
                     transform=ax2.transAxes, ha="center", color="0.5")

        ax2.set_xlabel(xlabel)
        _label_subplot(ax2, "(b)")
        _despine(ax2)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Gaussian fit gallery (diagnostic)
# ══════════════════════════════════════════════════════════════════════════════

def _gaussian_1d(x, amplitude, centre, sigma, baseline):
    return baseline + amplitude * np.exp(-0.5 * ((x - centre) / sigma) ** 2)


def plot_transect_fits(transect_data,
                        n_cols=3,
                        figsize=None,
                        save_path=None, plot_ndvi=False):
    """
    Diagnostic gallery of Gaussian fits across selected transects / years.

    Parameters
    ----------
    transect_data : list of dicts, each with keys:
        'x'         : array of distances (m)
        'y'         : array of AWEI values
        'fit'       : dict returned by fit_channel_transect()
        'label'     : str, subplot title (e.g. 'T42 / 2010')
        Optional:
        'ndvi'      : array of NDVI values (plotted on twin axis)
    """
    n      = len(transect_data)
    n_rows = int(np.ceil(n / n_cols))
    fw     = figsize[0] if figsize else n_cols * 3.5
    fh     = figsize[1] if figsize else n_rows * 2.8

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fw, fh),
                                  squeeze=False)

        for i, td in enumerate(transect_data):
            row, col = divmod(i, n_cols)
            ax  = axes[row][col]
            x   = np.asarray(td["x"], dtype=float)
            y   = np.asarray(td["y"], dtype=float)
            fit = td["fit"]
            flag = fit.get("flag", "FAILED")
            fc   = FLAG_COLORS.get(flag, "0.5")

            # Raw AWEI
            ax.scatter(x / 1000, y, s=8, color="0.5", zorder=2, lw=0)
            ax.plot(x / 1000, y, color="0.75", lw=0.7, zorder=1)

            # Fitted Gaussian (if converged)
            if np.isfinite(fit.get("centre_m", np.nan)):
                x_fine  = np.linspace(x.min(), x.max(), 400)
                y_fine  = _gaussian_1d(x_fine,
                                       fit["amplitude"],
                                       fit["centre_m"],
                                       fit["sigma_m"],
                                       fit["baseline"])
                ax.plot(x_fine / 1000, y_fine,
                        color=fc, lw=1.5, zorder=4)

                # Mark channel centre ± 1σ uncertainty
                cen = fit["centre_m"] / 1000
                std = fit.get("centre_m_std", 0) / 1000
                ax.axvline(cen, color=fc, lw=0.9, ls="-", zorder=3)
                ax.axvspan(cen - std, cen + std,
                           color=fc, alpha=0.18, zorder=3)

                # FWHM band -- optional: fit_channel_position() (current API)
                # returns position only, not width_m, so this only draws when
                # the caller has merged in a width (e.g. from
                # channel_width.fit_channel_width, or an explicit proxy).
                width_m = fit.get("width_m")
                if width_m is not None and np.isfinite(width_m):
                    hw = width_m / 2 / 1000
                    ax.axvspan(cen - hw, cen + hw,
                               color=fc, alpha=0.08, zorder=2)

                ax.text(0.97, 0.95,
                        f"σ={fit['sigma_m']:.0f} m\nR²={fit['r2']:.2f}",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, color=fc)

            # Optional NDVI twin axis
            if "ndvi" in td and td["ndvi"] is not None and plot_ndvi:
                ax2 = ax.twinx()
                ax2.plot(x / 1000, td["ndvi"],
                         color="#1a9641", lw=0.8, ls="--", alpha=0.7)
                ax2.set_ylabel("NDVI", color="#1a9641", fontsize=7)
                ax2.tick_params(axis="y", colors="#1a9641", labelsize=6)
                ax2.set_ylim(-0.2, 1.0)
                ax2.spines["top"].set_visible(False)

            ax.set_title(f"{td.get('label', f'T{i}')}  [{flag}]",
                         color=fc, fontsize=8)
            ax.set_xlabel("Distance (km)", fontsize=7)
            ax.set_ylabel("NDWI", fontsize=7)
            _despine(ax)

        # Hide unused subplots
        for j in range(n, n_rows * n_cols):
            r, c = divmod(j, n_cols)
            axes[r][c].set_visible(False)

        # Legend for flag colours
        legend_handles = [
            Line2D([0], [0], color=FLAG_COLORS[f], lw=2, label=f)
            for f in ["HIGH", "LOW", "OCCLUDED", "FAILED"]
        ]
        fig.legend(handles=legend_handles, ncol=4,
                   loc="lower center", #bbox_to_anchor=(0.98, 0.25),
                   frameon=False, fontsize=7)

        #fig.suptitle("Gaussian fit diagnostic gallery", y=1.01, fontsize=10)
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Migration trajectories: selected transects
# ══════════════════════════════════════════════════════════════════════════════

def plot_migration_trajectories(fit_records_df,
                                 selected_transects,
                                 transect_id_col="transect_id",
                                 year_col="year",
                                 centre_col="centre_m",
                                 centre_std_col="centre_m_std",
                                 flag_col="flag",
                                 width_col="width_m",
                                 figsize=(12, 7),
                                 save_path=None):
    """
    For each selected transect: lateral position time-series with
    ±1σ uncertainty ribbon, flag-coloured scatter, and regression line.

    Lower panel: corresponding width time-series.

    Parameters
    ----------
    selected_transects : list of transect IDs to plot (max ~6 for readability)
    """
    n   = len(selected_transects)
    palette = plt.cm.tab10(np.linspace(0, 0.9, n))

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=figsize,
                                  gridspec_kw={"height_ratios": [3, 2]},
                                  sharex=True)
        ax_pos, ax_wid = axes

        legend_handles = []

        for tid, colour in zip(selected_transects, palette):
            sub = (fit_records_df[fit_records_df[transect_id_col] == tid]
                   .sort_values(year_col))
            if sub.empty:
                continue

            yr  = sub[year_col].values.astype(float)
            cm  = sub[centre_col].values.astype(float)
            csd = (sub[centre_std_col].values.astype(float)
                   if centre_std_col in sub else np.zeros_like(cm))
            wid = (sub[width_col].values.astype(float)
                   if width_col in sub else None)
            flags = sub[flag_col].values if flag_col in sub else None

            # Uncertainty ribbon
            valid = np.isfinite(cm)
            if valid.sum() >= 2:
                ax_pos.fill_between(yr[valid],
                                    cm[valid] - csd[valid],
                                    cm[valid] + csd[valid],
                                    alpha=0.15, color=colour, lw=0)

            # Scatter coloured by flag
            if flags is not None:
                for f, fc in FLAG_COLORS.items():
                    fmask = (flags == f) & np.isfinite(cm)
                    if fmask.any():
                        ax_pos.scatter(yr[fmask], cm[fmask],
                                       color=colour, marker=_flag_marker(f),
                                       s=25, zorder=4, lw=0.5,
                                       edgecolors="white")
            else:
                ax_pos.scatter(yr[valid], cm[valid],
                               color=colour, s=20, zorder=4)

            ax_pos.plot(yr[valid], cm[valid],
                        color=colour, lw=0.8, alpha=0.7, zorder=3)

            # Regression line
            if valid.sum() >= 4:
                coef  = np.polyfit(yr[valid], cm[valid], 1)
                yr_rng = np.array([yr[valid].min(), yr[valid].max()])
                ax_pos.plot(yr_rng, np.polyval(coef, yr_rng),
                            color=colour, lw=1.6, ls="-", zorder=5)
                rate = coef[0]
                sign = "+" if rate >= 0 else "−"
                lbl  = f"T{tid}: {sign}{abs(rate):.1f} m yr⁻¹"
            else:
                lbl = f"T{tid}"

            legend_handles.append(
                Line2D([0], [0], color=colour, lw=1.5, label=lbl)
            )

            # Width panel
            if wid is not None:
                wvalid = np.isfinite(wid)
                ax_wid.plot(yr[wvalid], wid[wvalid],
                            color=colour, lw=1.0, alpha=0.85)
                ax_wid.scatter(yr[wvalid], wid[wvalid],
                               color=colour, s=15, zorder=3)

        ax_pos.set_ylabel("Channel centre position (m along transect)")
        ax_pos.set_title("Channel migration trajectories — selected transects")
        ax_pos.legend(handles=legend_handles, frameon=False,
                      loc=None, ncol=min(n, 3))

        # Flag marker legend
        marker_legend = [
            Line2D([0], [0], marker=_flag_marker(f), color="0.5",
                   linestyle="None", markersize=5, label=f)
            for f in ["HIGH", "LOW", "BRAIDED_SUSPECT", "OCCLUDED"]
        ]
        ax_pos.legend(handles=legend_handles + marker_legend,
                      frameon=False, loc="upper left",
                      ncol=2, fontsize=7)

        ax_wid.set_xlabel("Year")
        ax_wid.set_ylabel("Channel width, FWHM (m)")
        _despine(ax_pos)
        _despine(ax_wid)
        _label_subplot(ax_pos, "(a)")
        _label_subplot(ax_wid, "(b)")

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


def _flag_marker(flag):
    return {"HIGH": "o", "LOW": "s", "BRAIDED_SUSPECT": "D",
            "OCCLUDED": "^", "FAILED": "x"}.get(flag, "o")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 6 — Width vs migration rate
# ══════════════════════════════════════════════════════════════════════════════

def plot_width_vs_migration(summary_df,
                             rate_col="mig_rate_m_yr",
                             width_col="mean_width_m",
                             rate_std_col="mig_rate_std",
                             p_val_col="mig_p_value",
                             n_obs_col="mig_n_obs",
                             along_valley_col=None,
                             significance_alpha=0.05,
                             figsize=(6, 5),
                             save_path=None):
    """
    Scatter: mean channel width vs. migration rate magnitude.

    Points are coloured by along-valley position (or grey if unavailable).
    Significant and non-significant reaches are distinguished by marker edge.
    Includes OLS regression line with 95 % confidence and prediction intervals.
    """
    df   = summary_df.dropna(subset=[rate_col, width_col]).copy()
    rate = df[rate_col].values.astype(float)
    wid  = df[width_col].values.astype(float)
    rate_abs = np.abs(rate)

    pval = df[p_val_col].values if p_val_col in df else np.ones(len(df))
    sig  = pval < significance_alpha

    if along_valley_col and along_valley_col in df.columns:
        av   = df[along_valley_col].values.astype(float)
        norm = Normalize(vmin=av.min(), vmax=av.max())
        colours = plt.cm.viridis(norm(av))
    else:
        colours = np.tile([0.4, 0.4, 0.4, 0.8], (len(df), 1))

    with mpl.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=figsize)

        # Error bars on rate
        if rate_std_col in df.columns:
            std_ = df[rate_std_col].values.astype(float)
            ax.errorbar(wid, rate_abs, yerr=std_,
                        fmt="none", color="0.7", lw=0.5, zorder=1)

        # Non-significant (open markers)
        ax.scatter(wid[~sig], rate_abs[~sig],
                   c=colours[~sig], s=30,
                   edgecolors="0.6", linewidths=0.5,
                   alpha=0.6, zorder=2, label="p ≥ 0.05")

        # Significant (filled, black edge)
        ax.scatter(wid[sig], rate_abs[sig],
                   c=colours[sig], s=40,
                   edgecolors="k", linewidths=0.7,
                   zorder=3, label=f"p < {significance_alpha}")

        # OLS regression line + 95 % CI
        valid = np.isfinite(wid) & np.isfinite(rate_abs)
        if valid.sum() >= 5:
            slope, intercept, r_val, p_val_ols, se = stats.linregress(
                wid[valid], rate_abs[valid])
            x_line = np.linspace(wid[valid].min(), wid[valid].max(), 200)
            y_line = slope * x_line + intercept

            n    = valid.sum()
            dof  = n - 2
            t95  = stats.t.ppf(0.975, dof)
            x_m  = wid[valid].mean()
            Sxx  = np.sum((wid[valid] - x_m) ** 2)
            residuals = rate_abs[valid] - (slope * wid[valid] + intercept)
            s_err = np.sqrt(np.sum(residuals ** 2) / dof) if dof > 0 else np.nan

            if Sxx > 0 and np.isfinite(s_err):
                mean_se = s_err * np.sqrt(1 / n + (x_line - x_m) ** 2 / Sxx)
                pred_se = s_err * np.sqrt(1 + 1 / n + (x_line - x_m) ** 2 / Sxx)
                ci = t95 * mean_se
                pi = t95 * pred_se
            else:
                ci = np.full_like(x_line, np.nan, dtype=float)
                pi = np.full_like(x_line, np.nan, dtype=float)

            ax.plot(x_line, y_line, color="#d73027", lw=1.4, zorder=4)
            ax.fill_between(x_line, y_line - ci, y_line + ci,
                            color="#d73027", alpha=0.12, zorder=3,
                            label="95% confidence interval")
            ax.plot(x_line, y_line + pi, color="#d73027", lw=0.9,
                    ls="--", alpha=0.8, zorder=3,
                    label="95% prediction interval")
            ax.plot(x_line, y_line - pi, color="#d73027", lw=0.9,
                    ls="--", alpha=0.8, zorder=3)

            sign = "+" if slope >= 0 else "−"
            ax.text(0.97, 0.05,
                    f"slope = {sign}{abs(slope):.3f}\nR² = {r_val**2:.2f}, p = {p_val_ols:.3f}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.5, color="#d73027")

        if along_valley_col and along_valley_col in df.columns:
            sm  = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
            sm.set_array([])
            cb  = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.04)
            cb.set_label("Along-valley distance (m)", fontsize=7)
            cb.ax.tick_params(labelsize=6)

        ax.set_xlabel("Mean channel width, FWHM (m)")
        ax.set_ylabel("|Migration rate| (m yr⁻¹)")
        ax.set_title("Channel width vs. migration rate")
        ax.legend(frameon=False, loc="upper left")
        _despine(ax)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


# ══════════════════════════════════════════════════════════════════════════════
# Figure 7 — Planform sinuosity: Hovmöller
# ══════════════════════════════════════════════════════════════════════════════

def plot_planform_sinuosity_hovmoller(
    sinuosity_df,
    transect_id_col="transect_id",
    year_col="year",
    sinuosity_col="planform_sinuosity",
    along_valley_col=None,
    transect_spacing_m=100,
    smooth_along_valley=3,
    vmax=None,
    figsize=(10, 5),
    save_path=None,
):
    """
    Space-time (Hovmöller) diagram of planform sinuosity.

    x-axis : along-valley distance (km)
    y-axis : year
    colour : planform_sinuosity — white at 1.0, saturated colour toward high end

    Reveals whether sinuosity is increasing or decreasing over time, and
    whether high-sinuosity reaches correspond to active migration zones.

    Parameters
    ----------
    sinuosity_df      : output of ``compute_planform_sinuosity()``
    along_valley_col  : optional column in sinuosity_df with along-valley
                        distance (m).  If None, transects are spaced evenly
                        at ``transect_spacing_m``.
    smooth_along_valley: running-mean kernel size (transects) applied along
                        x-axis before plotting.  Reduces single-transect
                        artefacts.  Set to 1 to disable.
    vmax              : colour-scale upper limit.  Defaults to 95th percentile
                        of sinuosity values.
    """
    df = sinuosity_df.dropna(subset=[sinuosity_col]).copy()

    pivot = df.pivot_table(index=year_col,
                           columns=transect_id_col,
                           values=sinuosity_col,
                           aggfunc="median")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    years        = pivot.index.values.astype(float)
    transect_ids = pivot.columns.values

    if along_valley_col and along_valley_col in df.columns:
        av_pos = (df.drop_duplicates(transect_id_col)
                    .set_index(transect_id_col)[along_valley_col]
                    .reindex(transect_ids).values.astype(float))
    else:
        av_pos = np.arange(len(transect_ids)) * transect_spacing_m

    Z = pivot.values.copy()

    if smooth_along_valley > 1:
        valid = np.isfinite(Z)
        Z_filled = np.where(valid, Z, 1.0)  # fill with 1 (straight channel)
        Z = uniform_filter1d(Z_filled, size=smooth_along_valley, axis=1)
        Z[~valid] = np.nan

    if vmax is None:
        vmax = float(np.nanpercentile(Z, 95))
    vmax = max(vmax, 1.05)

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(
            2, 1, figsize=figsize,
            gridspec_kw={"height_ratios": [4, 1.2]},
            sharex=True,
        )
        ax_hov, ax_prof = axes

        # ── Panel (a): Hovmöller ──────────────────────────────────────────────
        norm = Normalize(vmin=1.0, vmax=vmax)
        im = ax_hov.pcolormesh(
            av_pos / 1000, years, Z,
            cmap="YlOrRd", norm=norm,
            shading="nearest", rasterized=True,
        )
        cb = fig.colorbar(im, ax=ax_hov, pad=0.02, fraction=0.03)
        cb.set_label("Planform sinuosity", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        ax_hov.set_ylabel("Year")
        ax_hov.set_title("Space–time diagram: planform sinuosity")
        ax_hov.yaxis.set_major_locator(mticker.MultipleLocator(5))
        _label_subplot(ax_hov, "(a)")
        _despine(ax_hov)

        # ── Panel (b): along-valley temporal-mean profile + IQR ──────────────
        with np.errstate(all="ignore"):
            prof_med = np.nanmedian(Z, axis=0)
            prof_q25 = np.nanpercentile(Z, 25, axis=0)
            prof_q75 = np.nanpercentile(Z, 75, axis=0)

        ax_prof.fill_between(av_pos / 1000, prof_q25, prof_q75,
                             color="#ef8a62", alpha=0.35, lw=0,
                             label="IQR (years)")
        ax_prof.plot(av_pos / 1000, prof_med,
                     color="#b2182b", lw=1.2, label="Median")
        ax_prof.axhline(1.0, color="0.5", lw=0.7, ls="--", zorder=0)

        ax_prof.set_xlabel("Along-valley distance (km)")
        ax_prof.set_ylabel("Sinuosity")
        ax_prof.legend(frameon=False, fontsize=7, loc="upper right")
        _label_subplot(ax_prof, "(b)")
        _despine(ax_prof)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


# ══════════════════════════════════════════════════════════════════════════════
# Figure 8 — Planform sinuosity: selected transect time-series
# ══════════════════════════════════════════════════════════════════════════════

def plot_planform_sinuosity_timeseries(
    sinuosity_df,
    selected_transects=None,
    transect_id_col="transect_id",
    year_col="year",
    sinuosity_col="planform_sinuosity",
    thalweg_col="thalweg_length_m",
    valley_col="valley_length_m",
    along_valley_col=None,
    figsize=(11, 7),
    save_path=None,
):
    """
    Time-series of planform sinuosity for selected transects, with a
    whole-dataset along-valley profile for context.

    Panel (a) — sinuosity time-series
        One line per selected transect.  Shaded IQR band from all transects
        gives population context.  Horizontal dashed line at sinuosity = 1.

    Panel (b) — along-valley sinuosity profile
        Temporal median ± IQR (grey ribbon) for all transects.  Selected
        transects are marked with coloured vertical lines.

    Parameters
    ----------
    sinuosity_df        : output of ``compute_planform_sinuosity()``
    selected_transects  : list of transect IDs to highlight.  If None, the
                          five transects with the highest median sinuosity
                          are selected automatically.
    along_valley_col    : column in sinuosity_df with along-valley distance
                          (m); used for panel (b) x-axis ordering.
    """
    df = sinuosity_df.dropna(subset=[sinuosity_col]).copy()

    # ── Auto-select top-5 most sinuous transects if none given ───────────────
    if selected_transects is None:
        top = (df.groupby(transect_id_col)[sinuosity_col]
                 .median()
                 .nlargest(5)
                 .index.tolist())
        selected_transects = top

    n       = len(selected_transects)
    palette = plt.cm.tab10(np.linspace(0, 0.9, n))

    # Along-valley ordering for profile panel
    if along_valley_col and along_valley_col in df.columns:
        av_lookup = (df.drop_duplicates(transect_id_col)
                       .set_index(transect_id_col)[along_valley_col])
    else:
        av_lookup = None

    # Population IQR band of sinuosity per year (all transects)
    pop = df.groupby(year_col)[sinuosity_col]
    pop_med = pop.median()
    pop_q25 = pop.quantile(0.25)
    pop_q75 = pop.quantile(0.75)
    pop_years = pop_med.index.values.astype(float)

    with mpl.rc_context(_STYLE):
        fig, axes = plt.subplots(
            2, 1, figsize=figsize,
            gridspec_kw={"height_ratios": [3, 2]},
        )
        ax_ts, ax_prof = axes

        # ── Panel (a): sinuosity time-series ─────────────────────────────────
        ax_ts.fill_between(pop_years, pop_q25, pop_q75,
                           color="0.85", lw=0, zorder=0,
                           label="All-transect IQR")
        ax_ts.plot(pop_years, pop_med,
                   color="0.55", lw=1.0, ls="--", zorder=1,
                   label="All-transect median")
        ax_ts.axhline(1.0, color="0.4", lw=0.7, ls=":", zorder=0)

        legend_handles = []
        for tid, colour in zip(selected_transects, palette):
            sub = (df[df[transect_id_col] == tid]
                   .sort_values(year_col))
            if sub.empty:
                continue
            yr  = sub[year_col].values.astype(float)
            sin = sub[sinuosity_col].values.astype(float)

            valid = np.isfinite(sin)
            ax_ts.plot(yr[valid], sin[valid],
                       color=colour, lw=1.4, zorder=3)
            ax_ts.scatter(yr[valid], sin[valid],
                          color=colour, s=22, zorder=4, lw=0)

            # Trend annotation
            if valid.sum() >= 4:
                coef  = np.polyfit(yr[valid], sin[valid], 1)
                yr_rng = np.array([yr[valid].min(), yr[valid].max()])
                ax_ts.plot(yr_rng, np.polyval(coef, yr_rng),
                           color=colour, lw=1.8, ls="-", zorder=5,
                           alpha=0.55)
                rate  = coef[0]
                sign  = "+" if rate >= 0 else "−"
                lbl   = f"T{tid}: {sign}{abs(rate):.4f} yr⁻¹"
            else:
                lbl = f"T{tid}"

            from matplotlib.lines import Line2D as _L2D
            legend_handles.append(
                _L2D([0], [0], color=colour, lw=1.5, label=lbl)
            )

        # Background-band legend entries
        from matplotlib.patches import Patch as _Patch
        legend_handles = [
            _Patch(fc="0.85", ec="none", label="All-transect IQR"),
            _L2D([0], [0], color="0.55", lw=1.0, ls="--",
                 label="All-transect median"),
        ] + legend_handles

        ax_ts.set_ylabel("Planform sinuosity")
        ax_ts.set_title("Planform sinuosity — selected transects")
        ax_ts.legend(handles=legend_handles, frameon=False,
                     loc="upper left", ncol=2, fontsize=7)
        _label_subplot(ax_ts, "(a)")
        _despine(ax_ts)

        # ── Panel (b): along-valley profile ──────────────────────────────────
        if av_lookup is not None:
            all_tids = (df.drop_duplicates(transect_id_col)
                          .set_index(transect_id_col)
                          .reindex(av_lookup.sort_values().index))
            sorted_tids = av_lookup.sort_values().index.tolist()
            x_av = av_lookup.reindex(sorted_tids).values.astype(float)

            prof_vals = np.array([
                df[df[transect_id_col] == t][sinuosity_col].median()
                for t in sorted_tids
            ])
            prof_q25  = np.array([
                df[df[transect_id_col] == t][sinuosity_col].quantile(0.25)
                for t in sorted_tids
            ])
            prof_q75  = np.array([
                df[df[transect_id_col] == t][sinuosity_col].quantile(0.75)
                for t in sorted_tids
            ])

            ax_prof.fill_between(x_av / 1000, prof_q25, prof_q75,
                                 color="0.85", lw=0, label="IQR (years)")
            ax_prof.plot(x_av / 1000, prof_vals,
                         color="0.3", lw=1.0, label="Temporal median")
            ax_prof.axhline(1.0, color="0.4", lw=0.7, ls=":", zorder=0)

            # Mark selected transects as vertical coloured lines
            for tid, colour in zip(selected_transects, palette):
                if tid in av_lookup.index:
                    xv = float(av_lookup[tid]) / 1000
                    ax_prof.axvline(xv, color=colour, lw=0.9,
                                    ls="--", alpha=0.8)

            ax_prof.set_xlabel("Along-valley distance (km)")
        else:
            ax_prof.set_xlabel("Transect (ordered)")

        ax_prof.set_ylabel("Planform sinuosity")
        ax_prof.legend(frameon=False, fontsize=7, loc="upper right")
        _label_subplot(ax_prof, "(b)")
        _despine(ax_prof)

        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, axes


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: render all figures at once
# ══════════════════════════════════════════════════════════════════════════════

def plot_all(fit_records_df, summary_df,
             selected_transects=None,
             transect_fit_examples=None,
             output_prefix="channel",
             **kwargs):
    """
    Render all six figures and save with a common prefix.

    Parameters
    ----------
    fit_records_df       : per-(transect, year) DataFrame of fit results
    summary_df           : per-transect migration summary
    selected_transects   : list of transect IDs for trajectory plot
    transect_fit_examples: list of dicts for Gaussian gallery (see plot_transect_fits)
    output_prefix        : file path prefix, e.g. "figures/river"
    """
    figs = {}

    figs["hovmoller_pos"] = plot_hovmoller_position(
        fit_records_df, save_path=f"{output_prefix}_hovmoller_position.pdf",
        **{k: v for k, v in kwargs.items() if k in
           ("transect_spacing_m", "along_valley_col", "reference")})

    figs["hovmoller_wid"] = plot_hovmoller_width(
        fit_records_df, save_path=f"{output_prefix}_hovmoller_width.pdf",
        **{k: v for k, v in kwargs.items() if k in
           ("transect_spacing_m", "along_valley_col")})

    figs["profile"] = plot_migration_profile(
        summary_df, save_path=f"{output_prefix}_migration_profile.pdf")

    if transect_fit_examples:
        figs["gallery"] = plot_transect_fits(
            transect_fit_examples,
            save_path=f"{output_prefix}_fit_gallery.pdf")

    if selected_transects:
        figs["trajectories"] = plot_migration_trajectories(
            fit_records_df, selected_transects,
            save_path=f"{output_prefix}_trajectories.pdf")

    if "mean_width_m" in summary_df.columns:
        figs["scatter"] = plot_width_vs_migration(
            summary_df, save_path=f"{output_prefix}_width_vs_migration.pdf")

    return figs


if __name__ == "__main__":
    print("✓ channel_plots.py loaded.")
    print("  Figures available:")
    print("    1. plot_hovmoller_position()          — space-time lateral position")
    print("    2. plot_hovmoller_width()             — space-time channel width")
    print("    3. plot_migration_profile()           — along-valley rate + width trend")
    print("    4. plot_transect_fits()               — Gaussian fit diagnostic gallery")
    print("    5. plot_migration_trajectories()      — selected transect time-series")
    print("    6. plot_width_vs_migration()          — width–migration correlation")
    print("    7. plot_planform_sinuosity_hovmoller()— space-time sinuosity diagram")
    print("    8. plot_planform_sinuosity_timeseries()— selected transect sinuosity")
    print("    plot_all()                            — render 1–6 at once")
