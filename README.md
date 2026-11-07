# PyRiverShift

**PyRiverShift: A Gaussian Transect Decomposition Framework for Quantifying Sub-Pixel Lateral Channel Mobility**

Manudeo Singh and Stephen Tooth
Department of Geography and Earth Sciences, Aberystwyth University, Wales, UK
[mas291@aber.ac.uk](mailto:mas291@aber.ac.uk)

---

## Overview

PyRiverShift is a Python framework for quantifying lateral mobility of **single-channel meandering rivers** from multi-temporal satellite imagery (e.g., Landsat, Sentinel-2, PlanetScope, MODIS). Rather than applying binary water masks or centreline extraction, PyRiverShift fits a 1-D Gaussian directly to water-index (NDWI/AWEI/MNDWI) profiles along cross-sectional transects, without thresholding. This gives **sub-pixel channel centre estimation** with propagated uncertainty, and, as of this version, a separately estimated **true channel width**.

**Position and width are now fitted in two different reference frames, on purpose.** Channel centre is estimated on transects perpendicular to a *fixed valley centreline*, so that every year shares the same cross-valley frame and a change in fitted centre is a pure lateral displacement with no rotation term. Width is then estimated on a second set of transects, cut for each year through each high-quality centre and perpendicular to the *local channel direction* of that year. Because width transects are already perpendicular to the channel, the reported widths are true widths: there is no `W_true = W_app · cos(φ)` correction to apply or forget.

The framework is deliberately focused on systems with a single dominant channel thread, keeping the kinematics tractable and the migration estimates physically interpretable. A two-Gaussian mixture model is supported as a secondary option to detect and characterise reaches where a second channel thread is present (e.g., transitional braiding or anabranching), but the primary outputs (centre position, migration rate, and channel width) always refer to the dominant thread.

> **Scope note:** PyRiverShift is not designed for highly braided or multi-thread systems where no single channel dominates. For such systems, `n_channels=2` fits and `braided_suspect` flags serve as diagnostic indicators rather than reliable migration estimates.

> **Resolution note:** performance is governed by how many pixels lie across the channel (`W/p`), not by channel width in metres. Below about one pixel, no usable position is returned; above about three pixels, centre error is a roughly constant 0.5–1.5% of channel width regardless of sensor. The framework is therefore better described as *resolution-bound* than as narrow-river specific: a 100 m river needs Sentinel-2 or finer, while a several-kilometre river is comfortably tracked by MODIS at 500 m, with daily revisit.

### Key capabilities

| Capability | Description |
|---|---|
| Sub-pixel centre estimation | Gaussian peak position on a fixed valley-frame transect, with propagated uncertainty (`sigma_pos_method` records whether it came from the fit covariance or the analytical fallback) |
| True channel width | Fitted on a second, channel-frame transect built from each year's own centreline: FWHM, inflection-based physical width, and independent left/right bank widths |
| Local-window quality gating | Both position and width gate on R² computed in a window around the fitted feature, not the whole transect, so off-channel ponds or floodplain clutter elsewhere on the transect no longer degrade the quality flag of a correctly-located channel |
| Secondary thread detection | BIC-guided two-Gaussian mixture flags reaches with a second channel; primary outputs still refer to the dominant thread |
| Quality flagging | `HIGH` / `LOW` / `OCCLUDED` / `FAILED` with specific `flag_reason` codes |
| Migration rate | Weighted OLS + Mann-Kendall/Theil-Sen; explicit pre-regression position cleaning via `clean_centre_series`; a single, data-derived upper weight bound (no lower bound) |
| Bilinear raster sampling | `extract_transect_profiles(..., resample="bilinear")` removes the pixel-grid quantisation of nearest-neighbour sampling, which otherwise dominates positional error for a sub-pixel method |
| Parallel execution | Multiprocessing over transects × years, for both the position stage and the new width stage, at Landsat scale |
| Profile caching | NPZ cache for repeated analysis runs |

---

## Repository structure

```
pyRiverShift/
├── channel_tracker.py       Position fitting: Gaussian sub-pixel centre, quality flags,
│                            cleaning, migration-rate regression
├── channel_width.py         Width fitting: FWHM, inflection width, per-bank widths,
│                            on channel-frame transects
├── channel_geometry.py      All transect and centreline geometry: valley centreline
│                            and its transects; year-specific channel centreline and
│                            its width transects; sensor-aware sampling spacing
├── transect_sampler.py      High-performance NDWI/NDVI profile extraction
│                            (nearest-neighbour or bilinear raster sampling)
├── parallel_fits.py         Parallel drivers for both the position and width stages
├── centre_cleaning.py       Pre-regression cleaning of each transect's position series
├── ensemble_stats.py        Serial-correlation-adjusted trend test, FDR control,
│                            decorrelation length and block bootstrap for reach statistics
├── sensitivity_real_data.py Parameter-sensitivity suite (SR1–SR10) on real imagery
├── channel_plots.py         Publication-grade figures for migration analysis
├── demo/
│   ├── pyrivershift_demo.ipynb      Step-by-step walk-through on a 15 km stretch of the
│   │                                Zambezi, or on your own river from a valley polygon
│   └── pyrivershift_workflow.ipynb  The full workflow on the 170 km Zambezi reach of the
│                                    letter, ending with a table that checks its results
│                                    against the numbers quoted in the letter
├── requirements.txt         Python dependencies
└── README.md
```

### Notebooks

Both notebooks in `demo/` use only the PyRiverShift modules above and [wetlandmapper](https://github.com/manudeo/wetlandmapper), and are stored with their outputs, so they can be read without running them.

- **`pyrivershift_demo.ipynb`** follows each step on a 15 km stretch of the upper Zambezi: valley polygon, transects, profiles, a single fit, all fits and their quality flags, thread resolution and cleaning, migration rates and width. Set `OWN_VALLEY` to a valley polygon of your own river to run the same steps there; the imagery is then fetched with wetlandmapper on Google Earth Engine.
- **`pyrivershift_workflow.ipynb`** runs the full workflow of the GRSL letter on the 170 km reach: valley file (any vector format GeoPandas reads, including KMZ) → Earth Engine extent → wetlandmapper annual NDWI → transects → fits and flags → thread resolution and cleaning → rates with serial-correlation adjustment and FDR → spatial dependence → width → the channel through time and flood years → validation against a manual PlanetScope centreline → GeoPackage export → comparison with the numbers in the letter.

To run them, place the `data/` folder of the Supplementary Material bundle (`PyRiverShift_SinghTooth_SI.zip`) at the repository root and start Jupyter from `demo/` (or from the root). The bundle also holds the scripts that reproduce every figure and number of the letter. The Earth Engine fetch runs only if the NetCDF file is missing; set `GEE_PROJECT` to your own project to use it.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/manudeo/pyRiverShift.git
cd pyRiverShift
```

### 2. Install dependencies

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
```

Or with conda:

```bash
conda install -c conda-forge numpy pandas scipy geopandas shapely matplotlib tqdm xarray wetlandmapper rioxarray
```

> **Data acquisition:** PyRiverShift expects an `xarray.Dataset` with dimensions `(year, y, x)` and a variable `NDWI` (optionally `NDVI`, for canopy occlusion detection). The companion package [**wetlandmapper**](https://github.com/manudeo/wetlandmapper) (available via `pip` and `conda-forge`) can fetch annual, seasonal, or monthly median composites directly from a valley polygon; the only spatial input required is a valley boundary file in any format readable by GeoPandas (`.shp`, `.gpkg`, `.kml`, `.geojson`, etc.). Run `wetlandmapper` first to produce the raster stack, then hand the output to PyRiverShift.

---

## Quick start

### Step 0: Acquire imagery with wetlandmapper

```python
import geopandas as gpd
from wetlandmapper import gee as wm_gee

# ── Configuration ─────────────────────────────────────────────────────────
GEE_PROJECT = 'your-gee-project-id'   # replace with your GEE project
SITE        = 'MyRiver'
SENSOR      = 'LandsatAll'            # merges Landsat 4/5/7/8/9 automatically
GEE_SCALE   = 30                      # pixel size (m); use 10 for Sentinel-2

# ── 1. Load valley polygon ─────────────────────────────────────────────────
# Accepts .shp, .gpkg, .kml, .geojson: anything geopandas.read_file() handles
VALLEY_PATH = 'data/valley.gpkg'
valley = gpd.read_file(VALLEY_PATH)

xmin, ymin, xmax, ymax = valley.to_crs('EPSG:4326').total_bounds
AOI_GEOJSON = {
    "type": "Polygon",
    "coordinates": [[[xmin, ymin], [xmax, ymin],
                     [xmax, ymax], [xmin, ymax], [xmin, ymin]]]
}

# ── 2. Fetch annual NDWI + NDVI composites ────────────────────────────────
wm_gee.authenticate()   # run once per session

ds_lazy = wm_gee.fetch_xee(
    aoi                  = AOI_GEOJSON,
    start                = '1986-01-01',
    end                  = '2025-12-31',
    sensor               = SENSOR,
    index                = ['NDWI', 'NDVI'],
    scale                = GEE_SCALE,
    max_cloud_cover      = 100.0,    # pixel-scale cloud masking applied internally
    temporal_aggregation = "annual", # one median composite per year
    use_slc_off          = False,    # exclude Landsat 7 SLC-off data
    project              = GEE_PROJECT,
    chunks               = {"time": 1, "lon": 512, "lat": 512},
)

# ── 3. Materialise and reformat ───────────────────────────────────────────
ds = (
    ds_lazy
    .rename({"lat": "y", "lon": "x"})
    .transpose("time", "y", "x")
    .compute()
)

ds.to_netcdf(f'data/{SITE}_{SENSOR}_NDWI_NDVI_AnnualMedian.nc')

ds = ds.assign_coords(year=("time", ds["time"].dt.year.values)).swap_dims({"time": "year"})
```

### Step 1: Load spatial inputs and prepare the valley-frame transects

All spatial files should be reprojected to a common UTM CRS. `compute_valley_zone` is provided by `channel_tracker`; `transect_angle_from_geometry` is defined in `channel_geometry` and re-exported by `channel_tracker` for backward compatibility.

```python
import numpy as np
import geopandas as gpd
from tqdm.auto import tqdm
from channel_geometry import transect_angle_from_geometry, sampling_spacing
from channel_tracker import compute_valley_zone

TARGET_CRS      = "EPSG:32734"          # replace with your UTM zone
TRANSECT_ID_COL = "transect_id"
PIXEL_SIZE      = 30.0                  # Landsat; 10 for Sentinel-2, 3 for PlanetScope

valley     = gpd.read_file("data/valley.gpkg").to_crs(TARGET_CRS)
centreline = gpd.read_file("data/centreline.gpkg").to_crs(TARGET_CRS)
transects  = gpd.read_file("data/transects_100m.gpkg").to_crs(TARGET_CRS)

valley_union = valley.geometry.union_all()

# ── Along-track sample distances, at the POSITION-stage spacing (pixel size) ──
POSITION_SPACING = sampling_spacing(PIXEL_SIZE, "position")

def transect_distances(geom, spacing_m=POSITION_SPACING):
    n = max(int(geom.length / spacing_m) + 1, 3)
    return np.linspace(0, geom.length, n)

x_arrays = {
    row[TRANSECT_ID_COL]: transect_distances(row.geometry)
    for _, row in transects.iterrows()
}

# ── Valley zones and transect orientation angles ──────────────────────────────
valley_zones = {}
angle_map    = {}

for _, row in tqdm(transects.iterrows(), total=len(transects),
                   desc="Valley zones & angles"):
    tid  = row[TRANSECT_ID_COL]
    cz, xmin, xmax = compute_valley_zone(
        row.geometry, valley_union, x_arrays[tid]
    )
    valley_zones[tid] = {"centre_zone": cz, "xmin": xmin, "xmax": xmax}
    angle_map[tid]    = transect_angle_from_geometry(row.geometry)
```

`sampling_spacing(pixel_size, stage)` returns the pixel size for `stage="position"` and half the pixel size for `stage="width"` (used in Step 3.5 below). Sampling the position stage more finely than the pixel size was found to leave the realised centre error unchanged while making the reported positional uncertainty optimistic, because the covariance assumes independent samples; do not oversample it.

### Step 2: Extract transect profiles

```python
from transect_sampler import extract_transect_profiles

ndwi_profiles, ndvi_profiles = extract_transect_profiles(
    ds, transects, x_arrays, years,
    transect_id_col=TRANSECT_ID_COL,
    ndwi_var="NDWI",
    ndvi_var="NDVI",              # optional; set to None to skip canopy occlusion detection
    cache_path="cache/profiles.npz",
    resample="bilinear",          # recommended; see note below
)
```

> **`resample`** defaults to `"nearest"`, which reproduces older result sets exactly. For new work, pass `resample="bilinear"`. Nearest-neighbour indexing quantises every sample to the pixel grid, and on a synthetic reach with a known channel skeleton this quantisation alone accounted for roughly 96% of the positional error variance; bilinear sampling reduced centre RMSE from about 7.8 m to 1.5 m at 30 m spacing in that test. A method whose output is a sub-pixel position should not sample its input at pixel resolution.

### Step 3: Run parallel position fits

```python
from parallel_fits import run_parallel_fits

records = run_parallel_fits(
    transects     = transects,
    years_arr     = years,
    x_arrays      = x_arrays,
    ndwi_profiles = ndwi_profiles,
    ndvi_profiles = ndvi_profiles,
    angle_map     = angle_map,
    valley_zones  = valley_zones,
    FIT_PARAMS    = FIT_PARAMS,     # calibrated threshold dict, see below
    max_workers   = 20,
)

import pandas as pd
df_fits = pd.DataFrame(records)
```

Each row in `df_fits` is one transect × year **position** observation. `df_fits` no longer carries width columns: width is a separate stage (Step 3.5).

| Column | Description |
|---|---|
| `centre_m` | Sub-pixel channel centre (m along transect) |
| `centre_m_std` | 1σ positional uncertainty (m) |
| `sigma_pos_method` | `"covariance"`, `"analytical"`, or `"pinned"`, showing how `centre_m_std` was obtained |
| `sigma_m` | Gaussian sigma (m) |
| `amplitude` | Peak NDWI above baseline |
| `baseline` | Background NDWI level |
| `r2` | Whole-transect R² (diagnostic only, see `r2_local` below) |
| `r2_local` | R² computed in a window around the fitted feature; **this is what actually gates the `HIGH` flag** |
| `signal_contrast`, `noise_std`, `snr` | Pre-fit contrast statistic, residual noise, and signal-to-noise ratio |
| `flag` | `HIGH` / `LOW` / `OCCLUDED` / `FAILED` |
| `flag_reason` | Specific rejection code (empty when HIGH) |
| `n_channels` | 1 = single-thread, 2 = two-thread (braided) |
| `braided_suspect` | `True` when BIC prefers two-Gaussian model |
| `secondary_centre_m`, `secondary_sigma_m` | Secondary thread parameters when `n_channels=2` |

> **Why `r2_local`, not `r2`?** The whole-transect R² is degraded by anything the single-channel model does not describe: an off-channel pond, an abandoned meander, seasonal floodplain wetting, none of which says anything about how well the channel itself was located. On synthetic profiles carrying a clean channel plus several competing water bodies elsewhere on the transect, whole-transect R² fell from about 0.97 to 0.34 while the local R² stayed above 0.92 and the channel fit itself was unchanged. `r2` is retained purely as a diagnostic.

### Step 3.5: Build channel-frame transects and fit width

This is new. Width is measured on transects cut through each year's `HIGH`-quality centres, perpendicular to that year's own channel direction, not on the valley-frame transects used for position.

```python
from channel_geometry import build_width_transects_by_year, sampling_spacing
from parallel_fits import run_parallel_width_fits

WIDTH_SPACING = sampling_spacing(PIXEL_SIZE, "width")   # half the pixel size

width_transects = build_width_transects_by_year(
    df_fits, transects, clip_poly=valley_union,
    half_length=None,          # derived per observation from that fit's FWHM
    tangent_half_span_m=1.0,   # local channel direction, +/- 1 m along the centreline
    smooth_window=1,           # do NOT smooth the centreline before taking tangents
    max_gap_m=500.0,           # flag (not remove) tangents spanning a long unmeasured gap
    pixel_size=PIXEL_SIZE,
)

# Extract profiles on the width transects, year by year (each width transect
# belongs to exactly one year, so extracting all years at once wastes work).
width_records = []
for yr, sub in width_transects.groupby("year"):
    xw = {r["transect_id"]: transect_distances(r.geometry, WIDTH_SPACING)
          for _, r in sub.iterrows()}
    prof_w, _ = extract_transect_profiles(
        ds=ds.sel(year=[int(yr)]), transects=sub, x_arrays=xw, years=[int(yr)],
        transect_id_col="transect_id", ndwi_var="NDWI",
        resample="bilinear", max_workers=20,
    )
    width_records += run_parallel_width_fits(
        transects=sub, years_arr=[int(yr)], x_arrays=xw, ndwi_profiles=prof_w,
        FIT_PARAMS=WIDTH_FIT_PARAMS, max_workers=20,
    )

df_width = pd.DataFrame(width_records)
```

> **On `smooth_window=1`.** It is tempting to smooth the ordered centre points before computing the local tangent, expecting this to reduce noise. Measured on a synthetic meander with realistic positional noise, smoothing made the tangent *worse*, not better: a five-point window at 100 m spacing is 500 m, comparable to a real meander wavelength, so it flattens genuine curvature rather than noise. The unsmoothed tangent at a polyline vertex is already a central difference between the two neighbouring points, so the centre point's own positional noise cancels; `smooth_window=1` is the measured, not default-by-omission, choice.

Key `df_width` columns:

| Column | Description |
|---|---|
| `width_fwhm_m` | Analytical Gaussian FWHM (`2.355 × sigma`) |
| `width_physical_m` | Inflection-point width of the smoothed profile; upper-bounds true width below the resolution limit |
| `width_asymmetry_m` | Signed offset of the physical-width midpoint from the Gaussian centre |
| `width_left_m`, `width_right_m` | Independent per-bank half-widths |
| `width_local_r2` | Local-window R² gating the width fit (same principle as `r2_local` for position) |
| `width_flag` | `HIGH` / `LOW` / `FAILED` for the width fit specifically |
| `physical_width_smooth_m` | Savitzky–Golay smoothing length actually used (metres); see note below |
| `source_transect_id`, `centre_m_on_transect`, `tangent_gap_m`, `tangent_gap_flag` | Provenance back to the position fit and the channel-frame geometry |

> **Sampling spacing for width matters.** The Savitzky–Golay smoothing window used for the inflection width is floored at `physical_width_smooth_min_pixels × pixel_size` metres, *not* at a fixed sample count; this was changed after a spacing-dependence bug where the inflection width collapsed from about −16% to −33% error below 7.5 m sampling. If the width stage is sampled at the *position*-stage spacing (a full pixel) rather than half a pixel, that floor can inflate to as much as 100% of a coarse sensor's channel width, an artefact rather than a real effect. Always use `sampling_spacing(pixel_size, "width")` for width transects.

### Step 4: Compute migration rates

```python
from channel_tracker import build_migration_table, filter_migration_table

df_summary = build_migration_table(
    df_fits,
    clean_kwargs=dict(pos_mad_k=3.0, step_mad_k=4.5),
    include_width=False,   # width no longer comes from df_fits; see Step 3.5
)

df_rob, mask = filter_migration_table(df_summary, mad_k=5.0)
```

`include_width=False` is the default and should stay that way: `df_fits` is position-only, so the legacy width columns it used to read (`width_m`, `physical_width_m`, `width_asymmetry_m`) are no longer meaningful there. Merge `df_width` (Step 3.5) onto `df_summary` by `transect_id` and `year` for the final, channel-frame width record.

The pipeline is explicit and auditable:
1. **`clean_centre_series`** (called inside `build_migration_table`): per-transect position envelope and step-rate screens; adds `position_outlier`, `step_outlier`, `centre_m_clean` columns.
2. **`compute_migration_rate`**: weighted OLS + MK/Theil-Sen on the cleaned series. Weights are `1 / centre_m_std²`, with a single **upper** bound (`sigma_clip_hi`, default `2 × the 95th-percentile observed sigma_pos`) to stop a diffuse fit acquiring a weight so small it effectively drops out of the regression. There is **no lower bound** by default (`sigma_clip_lo=None`); across weighting schemes from fully unbounded to unweighted OLS, per-transect rates were found to differ only slightly, and the covariance-derived weight is left to speak for itself.
3. **`filter_migration_table`**: ensemble-level rate cap, removing the few transects whose |rate| is implausible at the reach scale (typically where the tracked position switches between the channel and other water). Transects without a detectable trend are kept: stability is a result. An optional trend-strength screen (`min_r2`, `max_mk_p`) is off by default, because it conditions the ensemble on trend and removes stable reaches.

> **Consistency note:** if you call `clean_centre_series` explicitly (e.g. to inspect outlier flags before regression), pass the **same** `pos_mad_k` and `step_mad_k` to both calls. `build_migration_table` always runs `clean_centre_series` internally.

`df_summary`, one row per transect:

| Column | Description |
|---|---|
| `mig_rate_m_yr` | OLS migration rate (m/yr); positive = toward transect far end |
| `mig_rate_std` | Standard error of the OLS slope (m/yr) |
| `mig_r2` | Weighted OLS R² of the position–year regression |
| `mig_p_value` | Two-sided t-test p-value for the OLS slope |
| `mig_n_obs` | Number of observations used after position cleaning |
| `mig_sigma_lo_used`, `mig_sigma_hi_used` | The clipping bounds actually applied (metres) |
| `mig_n_clipped_lo`, `mig_n_clipped_hi` | How many observations hit each bound |
| `mig_n_pinned` | Observations whose position was pinned by continuity rather than independently fitted |
| `mig_span_yr` | Observed span of the cleaned series (years) |
| `mig_net_displacement_ols_m` | `mig_rate_m_yr × mig_span_yr`, **not** the same as observed net displacement; see below |
| `mig_mk_tau`, `mig_mk_p_value`, `mig_mk_slope_m_yr` | Mann-Kendall / Theil-Sen non-parametric complement |
| `mean_centre_m`, `median_centre_m` | Central tendency of the cleaned position series |

> **Net displacement.** `mig_net_displacement_ols_m` is the fitted rate multiplied by the record span; it is a model-implied quantity. The *observed* net displacement, the difference between the first and last cleaned observation, is a distinct number and should be computed separately if that is what is needed; the two are easily conflated.

`mig_mk_slope_m_yr` (Theil-Sen) and `mig_rate_m_yr` (OLS) should agree in sign and approximate magnitude on well-behaved transects after cleaning; meaningful disagreement flags residual position artefacts worth inspecting.

### Step 5: Plot results

```python
from channel_plots import (
    plot_hovmoller_position,
    plot_migration_profile,
    plot_transect_fits,
)

plot_hovmoller_position(df_fits, save_path="figs/hovmoller.pdf")
plot_migration_profile(df_summary, save_path="figs/migration.pdf")
```

---

## Core function reference

### `channel_tracker.fit_channel_position()`

Single transect × year Gaussian **position** fit: the primary engine of the position stage.

```python
from channel_tracker import fit_channel_position

result = fit_channel_position(
    dists_m,            # along-transect distances (m)
    index_vals,         # NDWI or AWEI values
    ndvi_vals=None,     # NDVI for canopy occlusion detection
    centre_zone=None,   # boolean mask of valley floor
    prev_centre_m=None, # prior year's centre, for continuity screening
    search_radius_m=600.0,   # window around prev_centre_m; a jump beyond this
                              # is pinned rather than accepted (sigma_pos_method="pinned")
    pixel_size=30.0,
    min_amplitude=0.10,
    max_sigma_m=200.0,  # sigma ceiling; also caps the local-R2 window half-width
    min_r2=0.30,        # applied to r2_local, not the whole-transect r2
    min_snr=2.0,
    flat_signal_metric="amplitude",  # or "iqr", "quantile"
    return_secondary_params=True,
)
```

> **`fit_channel_transect()` still exists**, as a backward-compatible alias for `fit_channel_position()`. It returns **position only**: no width fields. Existing code that reads `width_m` from its output will need updating to the two-stage workflow above (Steps 3 and 3.5), or to wrap the call itself; new code should call `fit_channel_position` directly.

Key `FIT_PARAMS` calibration options:

| Parameter | Default | Effect |
|---|---|---|
| `min_amplitude` | 0.10 | Minimum NDWI peak to be called water |
| `max_sigma_m` | 750 | Sigma ceiling used by the position fit; acts as a shape constraint on excessively broad components |
| `min_r2` | 0.30 | R² threshold for `HIGH`, applied to `r2_local` |
| `min_snr` | 2.0 | Minimum amplitude / noise_std for `HIGH` |
| `bic_preference` | 2.0 | Δ-BIC to prefer two-Gaussian over one |
| `search_radius_m` | 600.0 | Continuity window against the prior year's centre; independent of the ensemble `pos_mad_k`/`step_mad_k` screens in `clean_centre_series`, which look across the whole series after the fact |
| `flat_signal_metric` | `"amplitude"` | Pre-fit contrast guard. `"amplitude"` (second-highest sample minus median) is invariant to transect length; `"iqr"` collapses to floodplain roughness whenever the channel occupies under about a quarter of the transect |
| `pixel_size` | 30.0 | Sensor pixel spacing (m); use 10 for Sentinel-2, 3–5 for PlanetScope, 500 for MODIS |

### `channel_width.fit_channel_width()`

Single transect × year **width** fit, on a channel-frame transect already centred on a `HIGH`-quality position.

```python
from channel_width import fit_channel_width

result = fit_channel_width(
    dists_m, index_vals,
    centre_m=fitted_position,   # from fit_channel_position, held fixed
    pixel_size=30.0,
    min_amplitude=0.10,
    max_sigma_m=200.0,
    min_r2=0.30,                # applied to width's own local R2
    min_fwhm_samples_high=2.0,
    physical_width_smooth_min_pixels=2.5,  # smoothing floor, in pixels (see note above)
    local_r2_window_k=2.5,      # width-stage local-R2 window, as a multiple of fitted sigma
    local_r2_min_samples=7,
)
```

### `channel_geometry`: transect and centreline geometry

All transect and centreline construction, for both stages, in one module.

| Function | Purpose |
|---|---|
| `sampling_spacing(pixel_size, stage)` | Pixel size for `stage="position"`, half of it for `stage="width"` |
| `transect_distances(geom, spacing_m)` | Sample distances along one transect |
| `width_half_length(fwhm_m, k_halfwidth=3.0, ...)` | Per-observation width-transect half-length, scaled to that fit's own FWHM rather than fixed |
| `approximate_centerline(polygon)`, `generate_transects(polygon, ...)` | Valley centreline and its fixed perpendicular transects |
| `channel_axis_from_points(...)`, `local_tangent_from_axis(...)` | Year-specific channel centreline from ordered `HIGH` centres, and its local tangent |
| `transects_from_channel_centres(...)`, `build_width_transects_by_year(...)` | Width transects, cut through each year's `HIGH` centres perpendicular to that year's channel direction |
| `transect_angle_from_geometry(geom)` | Transect orientation from the UTM easting axis; feeds `dx_eff` in both stages |

### `channel_tracker.clean_centre_series()`

Pre-regression position cleaning. Called automatically by `build_migration_table`; call it directly only when you need to inspect the outlier flags before regression.

```python
from channel_tracker import clean_centre_series

df_clean = clean_centre_series(
    df_fits,
    pos_mad_k=3.0,       # position envelope: half-width in MAD units
    pos_min_obs=5,
    step_mad_k=4.5,      # step-rate screen: outlier multiplier
    step_min_steps=6,
)
# Adds: position_outlier (bool), step_outlier (bool), centre_m_clean (float)
```

| Screen | What it catches | Output column |
|---|---|---|
| Position envelope | Stuck-sensor artefacts, ox-bow lock-on, persistent biases | `position_outlier` |
| Step-rate outliers | Avulsion jumps, sudden large relocations | `step_outlier` |

### `channel_tracker.filter_migration_table()`

Ensemble-level transect filter applied after regression.

```python
from channel_tracker import filter_migration_table

df_rob, mask = filter_migration_table(df_summary, mad_k=5.0)
```

| Screen | Logic |
|---|---|
| MAD rate cap | Remove transects where absolute rate exceeds `median + mad_k × 1.4826 × MAD` |
| Trend strength (optional, off by default) | If `min_r2` and/or `max_mk_p` are given, retain only if `R² > min_r2` **OR** `MK p < max_mk_p`. This removes stable transects and conditions any significance figure on trend; not recommended for reach statistics |

---

## Coordinate sign convention

All signed migration outputs (`mig_rate_m_yr`, `mig_net_displacement_ols_m`, `width_asymmetry_m`) use the **transect geometric convention**:

> **Positive = toward the transect far end** (increasing `centre_m`, the direction the transect was digitised).

This is **not** the same as river-left or river-right. For a sinuous channel, the same UTM-positive direction is "river-right" migration at one meander bend and "river-left" at the next, depending on the local angle between the transect and the downstream flow direction. To convert to a hydraulic sign convention, multiply each transect's signed outputs by +1 or −1 derived from:

```python
from channel_geometry import transect_angle_from_geometry

# transect_bearing: bearing of transect start→end (degrees, from transect geometry)
# flow_bearing: downstream bearing of centreline at the crossing point
# sign = +1 if transect "left" side is river-left, -1 otherwise
angle_diff = (flow_bearing - transect_bearing + 360) % 360
sign = 1 if angle_diff < 180 else -1
```

The raw geometric values are always stored as-is in output files; the hydraulic conversion is a post-processing step requiring a flow-direction column derived from the centreline GeoPackage.

---

## Quality flag vocabulary

| Flag | Meaning |
|---|---|
| `HIGH` | Well-resolved fit; gated on `r2_local` (or `width_local_r2` for width), not the whole-transect statistic; suitable for migration rate estimation |
| `LOW` | Fit converged but fails one or more quality thresholds; still retained and down-weighted in the regression, not discarded |
| `OCCLUDED` | Canopy or shadow suppressing water signal. Requires an `ndvi_vals` layer to be supplied; if NDVI is not extracted for a reach, this flag is inactive throughout, and the other three classes are exhaustive for that reach |
| `FAILED` | No convergence, insufficient data, or the pre-fit `FLAT_SIGNAL` guard rejected the profile before fitting was attempted |

`flag_reason` codes for LOW/FAILED position observations:

`LOW_AMP` · `LOW_R2` · `LOW_SNR` · `LOW_UNRESOLVED` · `LOW_RESOLUTION` · `LOW_WIDE` · `OCCLUDED` · `FLAT_SIGNAL` · `CONTINUITY` · `CONVERGENCE_FAILED` · `BOUNDS_VIOLATION` · `INSUFFICIENT_DATA`

Width fits carry their own `width_flag` (`HIGH` / `LOW` / `FAILED`) on the same principle, gated by `width_local_r2`.

---

## Sensor configuration examples

| Sensor | `pixel_size` | Position spacing | Width spacing | Typical narrowest usable channel |
|---|---|---|---|---|
| Landsat 5/7/8/9 | 30 m | 30 m | 15 m | ~1–2 pixels (30–60 m) at `LOW`; ~2–3 pixels for `HIGH` |
| Sentinel-2 | 10 m | 10 m | 5 m | ~10–20 m |
| PlanetScope | 3–5 m | 3–5 m | 1.5–2.5 m | ~3–10 m |
| MODIS (500 m band) | 500 m | 500 m | 250 m | large rivers only (multi-km); needs the green + SWIR bands for MNDWI, since MODIS green is 500 m and the 250 m red/NIR bands cannot form an NDWI |

Use `channel_geometry.sampling_spacing(pixel_size, stage)` rather than hand-computing these; it is the single place spacing is defined for both stages.

---

## Citation

If you use PyRiverShift in your research, please cite:

> Singh, M. and Tooth, S. (submitted). PyRiverShift: A Gaussian Transect Decomposition Framework for Quantifying Sub-Pixel Lateral Channel Mobility. *IEEE Geoscience and Remote Sensing Letters*.

---

## License

This project is licensed under the MIT License.

---

## Disclaimer

PyRiverShift is provided **as is**, without warranty of any kind, express or implied. The authors and Aberystwyth University accept no responsibility for any errors, omissions, or inaccuracies in the outputs, nor for any loss or damage arising from the use or misuse of this software. Users are solely responsible for validating results against ground observations and for any decisions made on the basis of those results.

---

## Acknowledgements

Development supported by Aberystwyth University, Department of Geography and Earth Sciences and the Royal Society, London. Upper Zambezi test data derived from Landsat imagery via Google Earth Engine. Manudeo Singh is a Royal Society – Newton International Fellow.
