# PyRiverShift

**PyRiverShift: A Gaussian Transect Decomposition Framework for Quantifying Sub-Pixel Lateral Channel Mobility**

Manudeo Singh and Stephen Tooth  
Department of Geography and Earth Sciences, Aberystwyth University, Wales, UK  
[mas291@aber.ac.uk](mailto:mas291@aber.ac.uk)

---

## Overview

PyRiverShift is a Python framework for quantifying lateral mobility of **single-channel meandering rivers** from multi-temporal satellite imagery (e.g., Landsat, Sentinel-2). Rather than applying binary water masks or centreline extraction, PyRiverShift fits a 1-D Gaussian to water-index (NDWI/AWEI/MNDWI) profiles along pre-defined cross-sectional transects. This allows **sub-pixel channel centre estimation** and simultaneous recovery of channel width and quality flags.

The framework is deliberately focused on systems with a single dominant channel thread, keeping the kinematics tractable and the migration estimates physically interpretable. A two-Gaussian mixture model is supported as a secondary option to detect and characterise reaches where a second channel thread is present (e.g., transitional braiding or anabranching), but the primary outputs — centre position, migration rate, and channel width — always refer to the dominant thread, with an option to save Gaussian outputs of the second channel.

> **Scope note:** PyRiverShift is not designed for highly braided or multi-thread systems where no single channel dominates. For such systems, `n_channels=2` fits and `braided_suspect` flags serve as diagnostic indicators rather than reliable migration estimates.

### Key capabilities

| Capability | Description |
|---|---|
| Sub-pixel centre estimation | Gaussian peak position with analytical uncertainty |
| Channel width | FWHM and inflection-based physical width |
| Secondary thread detection | BIC-guided two-Gaussian mixture flags reaches with a second channel; primary outputs still refer to the dominant thread |
| Quality flagging | `HIGH` / `LOW` / `OCCLUDED` / `FAILED` with specific `flag_reason` codes |
| Migration rate | Weighted OLS + Mann-Kendall/Theil-Sen; explicit pre-regression position cleaning via `clean_centre_series` |
| Parallel execution | Multiprocessing over transects × years at Landsat scale |
| Profile caching | NPZ cache for repeated analysis runs |

---

## Repository structure

```
pyRiverShift/
├── channel_tracker.py      Core fitting, tracking, and migration analysis
├── transect_sampler.py     High-performance NDWI/NDVI profile extraction
├── parallel_fits.py        Parallel Gaussian fitting across transects × years
├── channel_plots.py        Publication-grade figures for migration analysis
├── requirements.txt        Python dependencies
└── README.md
```

The demo notebook (`channel_migration_zambezi.ipynb`) can be consulted to see full features.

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
conda install -c conda-forge numpy pandas scipy geopandas shapely matplotlib tqdm xarray wetlandmapper
```

> **Data acquisition:** PyRiverShift expects an `xarray.Dataset` with dimensions `(year, y, x)` and variables `NDWI` and `NDVI`. The companion package [**wetlandmapper**](https://github.com/manudeo/wetlandmapper) (available via `pip` and `conda-forge`) can fetch annual, seasonal, or monthly median composites directly from a valley polygon — the only spatial input required is a valley boundary file in any format readable by GeoPandas (`.shp`, `.gpkg`, `.kml`, `.geojson`, etc.). Run `wetlandmapper` first to produce the raster stack, then hand the output to PyRiverShift.

---

## Quick start

### Step 0 — Acquire imagery with wetlandmapper

PyRiverShift expects an `xarray.Dataset` with dimensions `(year, y, x)` and variables `NDWI` and `NDVI`. The companion package [**wetlandmapper**](https://github.com/manudeo/wetlandmapper) fetches Landsat 4–9 (or Sentinel-2) annual composites directly from Google Earth Engine via `xee`. Only a valley boundary file is required as spatial input.

```python
import geopandas as gpd
from wetlandmapper import gee as wm_gee

# ── Configuration ─────────────────────────────────────────────────────────
GEE_PROJECT = 'your-gee-project-id'   # replace with your GEE project
SITE        = 'MyRiver'
SENSOR      = 'LandsatAll'            # merges Landsat 4/5/7/8/9 automatically
GEE_SCALE   = 30                      # pixel size (m); use 10 for Sentinel-2

# ── 1. Load valley polygon ─────────────────────────────────────────────────
# Accepts .shp, .gpkg, .kml, .geojson — anything geopandas.read_file() handles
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
# xee returns (time, lon, lat); rename and transpose to (time, y, x)
ds = (
    ds_lazy
    .rename({"lat": "y", "lon": "x"})
    .transpose("time", "y", "x")
    .compute()
)

# ── 4. Optional: save to disk for offline reuse ───────────────────────────
ds.to_netcdf(f'data/{SITE}_{SENSOR}_NDWI_NDVI_AnnualMedian.nc')

# ds is now an xarray.Dataset with dims (time, y, x) ready for PyRiverShift.
# Rename the time dimension to "year" if your transect_sampler call uses year:
ds = ds.assign_coords(year=("time", ds["time"].dt.year.values)).swap_dims({"time": "year"})
```

### Step 1 — Load spatial inputs and prepare transect arrays

PyRiverShift needs three spatial files. See demo notebook to know how to automatically generate valley centerline and transects. All spatial files should be reprojected to a common UTM CRS:

```python
import numpy as np
import geopandas as gpd
from tqdm.auto import tqdm
from channel_tracker import compute_valley_zone, transect_angle_from_geometry

TARGET_CRS      = "EPSG:32734"          # replace with your UTM zone
TRANSECT_ID_COL = "transect_id"

valley     = gpd.read_file("data/valley.gpkg").to_crs(TARGET_CRS)
centreline = gpd.read_file("data/centreline.gpkg").to_crs(TARGET_CRS)
transects  = gpd.read_file("data/transects_100m.gpkg").to_crs(TARGET_CRS)

valley_union = valley.geometry.union_all()

# ── Along-track sample distance arrays (30 m spacing along each transect) ────
def transect_distances(geom, spacing_m=30.0):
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

### Step 2 — Extract transect profiles

```python
from transect_sampler import extract_transect_profiles

ndwi_profiles, ndvi_profiles = extract_transect_profiles(
    ds, transects, x_arrays, years,
    transect_id_col=TRANSECT_ID_COL,
    ndwi_var="NDWI",
    ndvi_var="NDVI",       # optional; set to None to skip canopy occlusion detection
    cache_path="cache/profiles.npz",   # reload instantly on re-run
)
```

### Step 3 — Run parallel Gaussian fits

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
    FIT_PARAMS    = FIT_PARAMS,     # calibrated threshold dict. See below.
    max_workers   = 20,
)

import pandas as pd
df_fits = pd.DataFrame(records)
```

Each row in `df_fits` is one transect × year observation with columns:

| Column | Description |
|---|---|
| `centre_m` | Sub-pixel channel centre (m along transect) |
| `sigma_m` | Gaussian sigma (m) |
| `width_m` | FWHM channel width (m) |
| `amplitude` | Peak NDWI above baseline |
| `baseline` | Background NDWI level |
| `flag` | `HIGH` / `LOW` / `OCCLUDED` / `FAILED` |
| `flag_reason` | Specific rejection code (empty when HIGH) |
| `n_channels` | 1 = single-thread, 2 = two-thread (braided) |
| `braided_suspect` | `True` when BIC prefers two-Gaussian model |
| `secondary_centre_m` | Secondary thread centre when `n_channels=2` |
| `secondary_sigma_m` | Secondary thread sigma when `n_channels=2` |
| `secondary_width_m` | Secondary FWHM when `n_channels=2` |

### Step 4 — Compute migration rates

```python
from channel_tracker import build_migration_table, filter_migration_table

# Step 4a: pre-clean positions and regress
# clean_kwargs are forwarded to clean_centre_series(); defaults are shown
df_summary = build_migration_table(
    df_fits,
    clean_kwargs=dict(pos_mad_k=3.0, step_mad_k=4.5),
)
# One row per transect: mig_rate_m_yr, mig_rate_std, mig_r2, mig_p_value,
#   mig_mk_tau, mig_mk_p_value, mig_mk_slope_m_yr, mig_net_displacement_ols_m, ...

# Step 4b: ensemble-level filter (MAD rate cap + trend quality)
df_rob, mask = filter_migration_table(
    df_summary,
    mad_k=5.0,      # rate cap: median(|rate|) + 5 × 1.4826 × MAD
    min_r2=0.10,    # screen 2: OLS R² threshold
    max_mk_p=0.10,  # screen 2: Mann-Kendall p threshold (OR logic with R²)
)
```

The three-step pipeline is explicit and auditable:
1. **`clean_centre_series`** (called inside `build_migration_table`) — per-transect position envelope and step-rate screens; adds `position_outlier`, `step_outlier`, `centre_m_clean` columns.
2. **`compute_migration_rate`** — pure weighted OLS + MK/Theil-Sen on the cleaned series; no internal filtering.
3. **`filter_migration_table`** — ensemble-level transect removal (outlier rate cap + minimum trend quality).

> **Consistency note:** If you call `clean_centre_series` explicitly before `build_migration_table` (e.g. to inspect outlier flags or reuse the cleaned table for a Hovmöller plot), pass the **same** `pos_mad_k` and `step_mad_k` values to both calls. `build_migration_table` always runs `clean_centre_series` internally; mismatched thresholds will produce a different `centre_m_clean` series inside the regression than the one you inspected externally.

`df_summary` contains one row per transect. Key output columns:

| Column | Description |
|---|---|
| `mig_rate_m_yr` | OLS migration rate (m/yr); positive = toward transect far end |
| `mig_rate_std` | Standard error of the OLS slope (m/yr) |
| `mig_r2` | Weighted OLS R² of the position–year regression |
| `mig_p_value` | Two-sided t-test p-value for the OLS slope |
| `mig_n_obs` | Number of observations used after position cleaning |
| `mig_net_displacement_ols_m` | `mig_rate_m_yr × (last_year − first_year)` in metres |
| `mig_mk_tau` | Kendall's τ from Mann-Kendall trend test |
| `mig_mk_p_value` | Mann-Kendall two-sided p-value; use alongside `mig_p_value` |
| `mig_mk_slope_m_yr` | Theil-Sen slope (m/yr) — non-parametric companion to the OLS rate |
| `mean_width_m` | Mean Gaussian FWHM channel width across all years (m) |
| `width_trend_m_yr` | OLS trend in Gaussian FWHM width (m/yr) |
| `width_r2` | R² of the width-trend regression |
| `mean_physical_width_m` | Mean inflection-based physical width across all years (m) |
| `physical_width_trend_m_yr` | OLS trend in physical width (m/yr) |
| `physical_width_r2` | R² of the physical-width trend |
| `mean_width_asymmetry_m` | Mean signed offset of the physical-width midpoint from Gaussian centre (m) |
| `width_asymmetry_trend_m_yr` | OLS trend in width asymmetry (m/yr) |
| `width_asymmetry_r2` | R² of the asymmetry trend |
| `mean_centre_m` | Mean channel centre position across the cleaned time series (m along transect) |
| `median_centre_m` | Median channel centre position across the cleaned time series (m along transect) |

`mig_mk_slope_m_yr` (Theil-Sen, non-parametric) and `mig_rate_m_yr` (OLS) should agree in sign and approximate magnitude on well-behaved transects after cleaning; meaningful disagreement between the two flags residual position artefacts worth inspecting.

### Step 5 — Plot results

```python
from channel_plots import (
    plot_hovmoller_position,
    plot_migration_profile,
    plot_transect_fits,
)

plot_hovmoller_position(df_fits, transects, out_path="figs/hovmoller.pdf")
plot_migration_profile(df_summary, transects, out_path="figs/migration.pdf")
```

---

## Core function reference

### `channel_tracker.fit_channel_transect()`

Single transect × year Gaussian fit. The primary engine of PyRiverShift.

```python
from channel_tracker import fit_channel_transect

result = fit_channel_transect(
    dists_m,            # along-transect distances (m)
    index_vals,         # NDWI or AWEI values
    ndvi_vals=None,     # NDVI for canopy occlusion detection
    centre_zone=None,   # boolean mask of valley floor
    pixel_size=30.0,    # nominal pixel spacing (m)
    min_amplitude=0.10,
    max_sigma_m=200.0,  # # σ ceiling: max channel half-width. FWHM = 2.355 × max_sigma_m, so 200 m σ ≈ 471 m max channel width 
    min_r2=0.30,
    return_secondary_params=True,  # include two-channel Gaussian params
)
```

Key `FIT_PARAMS` calibration options:

| Parameter | Default | Effect |
|---|---|---|
| `min_amplitude` | 0.10 | Minimum NDWI peak to be called water |
| `max_sigma_m` | 200 | Hard upper width ceiling (m) |
| `min_r2` | 0.30 | R² threshold for HIGH quality |
| `bic_preference` | 2.0 | Δ-BIC to prefer two-Gaussian over one |
| `typical_channel_sigma` | None | Contextual width prior; triggers `LOW_WIDE` above 1.5× |
| `pixel_size` | 30.0 | Sensor pixel spacing (m); use 10 for Sentinel-2, ~3–5 for PlanetScope |

### `channel_tracker.clean_centre_series()`

Pre-regression position cleaning. Called automatically by `build_migration_table`; call it directly only when you need to inspect the outlier flags before regression.

```python
from channel_tracker import clean_centre_series

df_clean = clean_centre_series(
    df_fits,
    pos_mad_k=3.0,       # position envelope: half-width in MAD units
    pos_min_obs=5,       # min observations to compute envelope
    step_mad_k=4.5,      # step-rate screen: outlier multiplier
    step_min_steps=6,    # min steps to compute step-rate statistics
)
# Adds: position_outlier (bool), step_outlier (bool), centre_m_clean (float)
```

Two non-overlapping screens per transect:

| Screen | What it catches | Output column |
|---|---|---|
| Position envelope | Stuck-sensor artefacts, ox-bow lock-on, persistent biases | `position_outlier` |
| Step-rate outliers | Avulsion jumps, sudden large relocations | `step_outlier` |

### `channel_tracker.filter_migration_table()`

Ensemble-level transect filter applied after regression.

```python
from channel_tracker import filter_migration_table

df_rob, mask = filter_migration_table(
    df_summary,
    mad_k=5.0,      # screen 1: rate cap multiplier
    min_r2=0.10,    # screen 2: minimum OLS R²
    max_mk_p=0.10,  # screen 2: maximum Mann-Kendall p-value
)
```

| Screen | Logic |
|---|---|
| MAD rate cap | Remove transects where `|rate| > median + mad_k × 1.4826 × MAD` |
| Trend quality | Retain if `R² > min_r2` **OR** `MK p < max_mk_p` |

---

## Coordinate sign convention

All signed migration outputs (`mig_rate_m_yr`, `mig_net_displacement_ols_m`, `mean_width_asymmetry_m`) use the **transect geometric convention**:

> **Positive = toward the transect far end** (increasing `centre_m` — the direction the transect was digitised).

This is **not** the same as river-left or river-right. For a sinuous channel, the same UTM-positive direction is "river-right" migration at one meander bend and "river-left" at the next, depending on the local angle between the transect and the downstream flow direction. To convert to a hydraulic sign convention, multiply each transect's signed outputs by +1 or −1 derived from:

```python
import numpy as np
from channel_tracker import transect_angle_from_geometry

# transect_bearing: bearing of transect start→end (degrees, from transect geometry)
# flow_bearing: downstream bearing of centreline at the crossing point
# sign = +1 if transect "left" side is river-left, −1 otherwise
angle_diff = (flow_bearing - transect_bearing + 360) % 360
sign = 1 if angle_diff < 180 else -1
```

The raw geometric values are always stored as-is in output files; the hydraulic conversion is a post-processing step requiring a flow-direction column derived from the centreline GeoPackage.

---

## Quality flag vocabulary

| Flag | Meaning |
|---|---|
| `HIGH` | Well-resolved fit; suitable for migration rate estimation |
| `LOW` | Fit converged but fails one or more quality thresholds |
| `OCCLUDED` | Canopy or shadow suppressing water signal (**work in progress** — currently only effective for very narrow rivers where canopy covers the full channel width; use with caution on wider systems) |
| `FAILED` | No convergence or insufficient data |

`flag_reason` codes for LOW/FAILED observations:

`LOW_AMP` · `LOW_R2` · `LOW_SNR` · `LOW_UNRESOLVED` · `LOW_RESOLUTION` · `LOW_WIDE` · `LOW_SIGMA` · `OCCLUDED` · `FLAT_SIGNAL` · `CONTINUITY` · `CONVERGENCE_FAILED` · `BOUNDS_VIOLATION` · `INSUFFICIENT_DATA`

---

## Sensor configuration examples

| Sensor | `pixel_size` | `min_fwhm_samples_high` | `min_channel_width_m` |
|---|---|---|---|
| Landsat 5/7/8/9 | 30 | 2.0 | 60 |
| Sentinel-2 | 10 | 2.0 | 20 |
| PlanetScope | 3–5 | 3.0 | 10 |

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

Development supported by Aberystwyth University, Department of Geography and Earth Sciences and the Royal Society, London. Upper Zambezi test data derived from Landsat imagery via Google Earth Engine. Manudeo Singh is a Royal Society - Newton International Fellow.
