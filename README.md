# PyRiverShift

**PyRiverShift: A Gaussian Transect Decomposition Framework for Quantifying Sub-Pixel Lateral Channel Mobility**

Manudeo Singh and Stephen Tooth, Department of Geography and Earth Sciences, Aberystwyth University, Wales, UK ([mas291@aber.ac.uk](mailto:mas291@aber.ac.uk))

PyRiverShift measures how far, how fast and how reliably a river channel moves sideways, from a time series of satellite wetness index images. It fits a Gaussian to the wetness index (NDWI) along fixed transects across the valley and returns a sub-pixel channel position for every transect and year, each with its own uncertainty, without a water threshold. From these channel positions it computes migration rates with tests that allow for serial correlation, multiple testing and spatial dependence. It also measures the width of the wet signal.

The method and its validation are described in Singh and Tooth, *IEEE Geoscience and Remote Sensing Letters*, 2026, [doi:10.1109/LGRS.2026.3764138](https://doi.org/10.1109/LGRS.2026.3764138) (see [Citation](#citation)).

---

## Contents

- [Why PyRiverShift](#why-pyrivershift)
- [How it works](#how-it-works)
- [Repository](#repository)
- [Installation](#installation)
- [Notebooks and data](#notebooks-and-data)
- [Workflow in code](#workflow-in-code)
- [Outputs](#outputs)
- [Parameters](#parameters)
- [Quality flags](#quality-flags)
- [Sign convention](#sign-convention)
- [Limitations](#limitations)
- [Citation](#citation), [License](#license), [Acknowledgements](#acknowledgements)

---

## Why PyRiverShift

Satellite measurement of lateral channel mobility has two limits.

- **Channel width in pixels.** A water mask needs several pixels across the channel to be delineated and skeletonised, and a mask centre is quantised to the pixel grid. The limit depends on channel width *in pixels*, not in metres: a 200 m channel spans 20 Sentinel-2 pixels but less than half a MODIS pixel.
- **The water threshold.** A wetness index grades from floodplain to open water, so the threshold that separates water from land depends on depth, turbidity, vegetation, season and sensor. A channel position taken from a mask inherits that choice.

Many rivers migrate slowly. At 1–3 m yr⁻¹, a 30 m Landsat pixel represents 10–30 years of movement, and dryland rivers can stay laterally stable for long periods. Measuring slow migration, or showing that a reach has not moved, needs sub-pixel channel positions with a stated uncertainty.

On 170 km of the upper Zambezi River (Landsat, 1986–2025), the letter found:

| Test | Result |
|---|---|
| Uncertainty of each channel position, σ_pos | median 6.3 m, about 1/5 of a Landsat pixel |
| Agreement between independent Landsat missions | 2.2–7.8 m (NMAD), consistent with σ_pos |
| Landsat against Sentinel-2 | 10.4 m (NMAD) |
| Against manual PlanetScope centrelines | 22.1 m for an August composite, close to the 24.8 m between two manual tracings of the same scenes |
| Against a mask and skeleton baseline on the same NDWI | masks located the channel more often at 3.5–7 pixels across the channel, with similar accuracy; below about 2.5 pixels the masks failed or locked onto floodplain water, while PyRiverShift still located 54–63% of transects to within 60 m |
| Migration | median \|rate\| 2.8 m yr⁻¹; 54% of transects migrated significantly after correction for serial correlation and multiple testing |

---

## How it works

1. **Transects.** Transects are cast at fixed spacing perpendicular to a valley centreline drawn from a valley floor polygon, the only manual input. The valley centreline is a fixed frame, so a change in the fitted channel centre *C* along a transect is a cross-valley displacement.
2. **Profiles.** NDWI is sampled along each transect at pixel spacing by bilinear interpolation on the raster's native grid. Nearest-neighbour sampling, or reprojecting the raster first, quantises the profile and with it the fitted centre.
3. **Fit.** A Gaussian *f*(*d*) = *B* + *A* exp[−(*d* − *C*)² / 2σ²] is fitted by nonlinear least squares. Where two prominent peaks exist, a two-component model is also fitted and chosen when ΔBIC ≥ 2. The uncertainty σ_pos is the square root of the covariance diagonal for *C*. The centre of a peaked function is estimated from every sample, not only from those at the water edge, so the channel can be located even where it is narrower than a pixel.
4. **Quality gate.** A fit is HIGH when its *R*² within ±10σ of the centre (*R*²_loc), its amplitude, its signal-to-noise ratio and its width σ all pass their limits. *R*²_loc includes the adjacent floodplain but not the rest of the valley, so ponds or flooded ground elsewhere on the transect do not lower the flag of a well-located channel. A fit that fails any condition is LOW, with a reason code.
5. **Thread resolution.** A HIGH fit is a well-fitted peak, not necessarily the channel. Where the two-component model is selected, `resolve_dominant_thread` chooses the component in three steps:
   - **Close components** (within 3σ_max of each other): by mass *A*σ.
   - **Distant components:** by σ and amplitude.
   - **Ambiguous pairs:** the component nearer the median position of unambiguous fits on neighbouring transects in the same year and on the same transect in adjacent years.
6. **Cleaning.** `clean_centre_series` masks a channel position in either case:
   - it lies more than 3 MAD from its transect's median position;
   - the step from the previous position is faster than the transect's median step rate by more than 4.5 robust s.d.
   
   HIGH and LOW positions that survive cleaning enter the regression.
7. **Rates.** The rate is the weighted least-squares slope of *C*(*t*), with weights 1/σ_pos² and no bounds. A position reassigned by thread resolution is given 3 times the transect's median σ_pos.
   - **Significance:** the *t*-test uses an effective sample size *n*(1 − φ)/(1 + φ), with φ the bias-corrected lag-1 residual autocorrelation. *p*-values across transects are adjusted for the false discovery rate (Benjamini–Hochberg).
   - **Theil–Sen slopes** are reported as a nonparametric check.
   - **Reach statistics** use a moving-block bootstrap with blocks as long as the decorrelation length of the rates along the valley.
   - **Rate cap:** transects whose |rate| exceeds median + 5 robust s.d. are flagged. Their rate reflects a switch between water bodies or a cutoff, not migration.
   - **Transects without a significant trend** are kept and reported as showing no detectable migration.
8. **Width.** A valley transect crosses a bend obliquely, which inflates the apparent width. Width is therefore measured on new transects cut each year through each retained HIGH centre, perpendicular to that year's channel centreline, and sampled at half the pixel size. Two widths are reported:
   - the **FWHM** (2.355σ);
   - the **inflection width**, the distance between the points either side of the centre where NDWI falls most steeply.
   
   Both are widths of the wet signal in a composite image, not widths from bank to bank. Water grades into shallow margins, wet sand and vegetated banks, and a composite mixes water levels within the year. Use the widths to compare the same reach through time.

---

## Repository

| File | Contents |
|---|---|
| `channel_geometry.py` | Valley centreline from a polygon (`approximate_centerline`, `generate_transects`), transect sample distances and azimuths, sampling spacing per sensor, and the year-specific channel-frame transects for width (`build_width_transects_by_year`) |
| `transect_sampler.py` | Parallel extraction of NDWI (and NDVI) profiles along transects (`extract_transect_profiles`), with bilinear or nearest-neighbour sampling on the native raster grid |
| `channel_tracker.py` | The position fit (`fit_channel_position`), valley zones, the rate regression (`compute_migration_rate`, `build_migration_table`) and the rate cap (`filter_migration_table`) |
| `centre_cleaning.py` | Thread resolution (`resolve_dominant_thread`), cleaning (`clean_centre_series`) and both in order (`clean_position_series`) |
| `channel_width.py` | The width fit on channel-frame transects (`fit_channel_width`) |
| `parallel_fits.py` | Parallel drivers for the position and width fits (`run_parallel_fits`, `run_parallel_width_fits`) |
| `ensemble_stats.py` | Reach statistics: false discovery rate (`bh_fdr`), along-valley autocorrelation and decorrelation length, moving-block bootstrap |
| `channel_plots.py` | Diagnostic and summary figures (space–time diagrams, migration profiles, fit galleries) |
| `sensitivity_real_data.py` | Sensitivity of the results to each detection parameter on real imagery |
| `scene_builder.py` | Synthetic channels and wetness index profiles for testing |
| `demo/` | The two notebooks described below |

---

## Installation

```bash
git clone https://github.com/manudeo/pyRiverShift.git
cd pyRiverShift
pip install -r requirements.txt
```

Python 3.10 or later is required. The modules are plain Python files: run code from the repository root, or add it to `sys.path`. With conda:

```bash
conda install -c conda-forge numpy scipy pandas xarray netcdf4 geopandas shapely rasterio scikit-image matplotlib tqdm wetlandmapper
```

The Supplementary Material bundle of the letter contains an `environment.yml` with the exact versions used for the letter (Python 3.12).

**Satellite data.** PyRiverShift reads an `xarray.Dataset` with dimensions `(year, y, x)` and a variable `NDWI`; `NDVI` is optional and enables the canopy occlusion flag. The companion package [wetlandmapper](https://github.com/manudeo/wetlandmapper) (pip and conda-forge) builds annual, seasonal or monthly median composites on Google Earth Engine for the area of a valley polygon. It needs an Earth Engine account and cloud project.

---

## Notebooks and data

Both notebooks in `demo/` use only the PyRiverShift modules and wetlandmapper. They are stored with their outputs, so they can be read on GitHub without running them.

| Notebook | What it shows |
|---|---|
| `pyrivershift_demo.ipynb` | Each step on a 15 km stretch of the upper Zambezi: valley polygon, transects, profiles, a single fit, all fits and their flags, thread resolution and cleaning, rates and width. Set `OWN_VALLEY` to a valley polygon of your own river to run the same steps there; the imagery is then fetched with wetlandmapper. |
| `pyrivershift_workflow.ipynb` | The full analysis of the letter on the 170 km reach, in this order: valley file → Earth Engine extent → annual NDWI with wetlandmapper → transects → fits and flags → thread resolution and cleaning → rates, serial correlation, FDR and rate cap → spatial dependence → width → the channel through time and flood years → validation against a manual PlanetScope centreline → GeoPackage export. A final table checks its results against the numbers quoted in the letter. |

To run the notebooks:

1. Place the `data/` folder of the Supplementary Material bundle (`PyRiverShift_SinghTooth_SI.zip`) at the repository root.
2. Start Jupyter from `demo/` or from the root.

The bundle also contains the scripts that reproduce every figure and number of the letter. The Earth Engine download in the workflow notebook runs only if the NetCDF file is missing; set `GEE_PROJECT` to your own project to use it.

The valley polygon can be in any vector format GeoPandas reads: GeoPackage, shapefile, GeoJSON, or KML/KMZ drawn in Google Earth.

---

## Workflow in code

The steps of the workflow notebook in brief, with the parameters of the letter. Variables in capitals are set by the user.

```python
import numpy as np, pandas as pd, geopandas as gpd, xarray as xr
from channel_geometry import generate_transects, transect_distances, transect_angle_from_geometry
from transect_sampler import extract_transect_profiles
from channel_tracker import compute_valley_zone, build_migration_table, filter_migration_table
from parallel_fits import run_parallel_fits
from centre_cleaning import clean_position_series
from ensemble_stats import bh_fdr

UTM, PIXEL = "EPSG:32734", 30.0            # analysis CRS (metres) and pixel size

# 1. Valley floor polygon -> valley centreline and transects every 100 m
valley = gpd.read_file("data/valley.kmz").to_crs(UTM)          # any vector format
valley_union = valley.geometry.union_all()
transects, centreline = generate_transects(valley_union, spacing=100, half_length=50000,
                                           clip_poly=valley_union, crs=UTM, orient="east")

# 2. Annual median NDWI (e.g. from wetlandmapper; see the workflow notebook, Section 4)
ds = xr.open_dataset("data/MyRiver_NDWI_AnnualMedian.nc")       # dims (year, y, x), variable NDWI
years = ds.year.values

# 3. Sample positions, valley zones and azimuths; NDWI profiles by bilinear sampling
x_arrays, zones, angles = {}, {}, {}
for _, r in transects.iterrows():
    x = transect_distances(r.geometry, PIXEL)
    cz, x0, x1 = compute_valley_zone(r.geometry, valley_union, x)
    x_arrays[r.transect_id], angles[r.transect_id] = x, transect_angle_from_geometry(r.geometry)
    zones[r.transect_id] = {"centre_zone": cz, "xmin": x0, "xmax": x1}
profiles, _ = extract_transect_profiles(ds, transects, x_arrays, years, ndwi_var="NDWI",
                                        resample="bilinear", raster_crs="EPSG:4326")

# 4. Gaussian fits and quality flags for every transect and year
FIT_PARAMS = dict(index_type="NDWI", min_amplitude=0.05, max_sigma_m=200.0, min_r2=0.40,
                  min_snr=2.0, bic_preference=2.0, pixel_size=PIXEL)
fits = pd.DataFrame(run_parallel_fits(transects=transects, years_arr=years, x_arrays=x_arrays,
                                      ndwi_profiles=profiles, angle_map=angles, valley_zones=zones,
                                      FIT_PARAMS=FIT_PARAMS))

# 5. Thread resolution and cleaning
#    (resolve_dominant_thread compares neighbouring transects in map coordinates, so first add
#    centre_x/centre_y and secondary_x/secondary_y to `fits`; see the workflow notebook, Section 10)
clean = clean_position_series(fits, clean_kwargs=dict(pos_mad_k=3.0, step_mad_k=4.5))

# 6. Rates: weighted OLS, serial-correlation-adjusted test, FDR, rate cap
reg = clean.assign(sigma_pos_reg=np.where(clean.resolved_flip.astype(bool), np.nan, clean.centre_m_std))
mig = build_migration_table(reg, centre_col="centre_m_clean", centre_std_col="sigma_pos_reg", clean=False)
ok = mig.mig_p_value_ar1.notna()
mig.loc[ok, "q_ar1"], mig.loc[ok, "significant"] = bh_fdr(mig.loc[ok, "mig_p_value_ar1"].values)
_, below_cap = filter_migration_table(mig, mad_k=5.0)          # rate cap: median + 5 robust s.d.
```

For width, the workflow notebook (Section 13) builds the channel-frame transects with `build_width_transects_by_year`, samples them at `sampling_spacing(PIXEL, "width")` (half a pixel) and fits them with `run_parallel_width_fits`.

---

## Outputs

**Fits** (`run_parallel_fits`, one row per transect and year; selected columns):

| Column | Meaning |
|---|---|
| `centre_m`, `centre_m_std` | Channel centre *C* along the transect (m from its start) and its uncertainty σ_pos (m) |
| `sigma_m`, `amplitude`, `baseline` | Gaussian width σ, amplitude *A* and background *B* |
| `r2_local`, `r2` | *R*² within ±10σ of the centre (used for the flag) and over the whole transect (diagnostic only) |
| `snr`, `noise_std` | Signal-to-noise ratio and residual noise |
| `flag`, `flag_reason` | Quality flag and the reason for a LOW or FAILED fit |
| `n_channels`, `braided_suspect` | 2 and True where the two-component model was selected |
| `secondary_centre_m`, `secondary_sigma_m`, `secondary_amplitude` | The second component, reported for every two-component fit |
| `sigma_pos_method` | How σ_pos was obtained (covariance, analytical fallback or pinned) |

**After thread resolution and cleaning** (`clean_position_series`): `resolved_flip` (the second component was taken), `resolution_path`, `position_outlier`, `step_outlier` and `centre_m_clean` (the channel position used in the regression; empty where masked).

**Migration table** (`build_migration_table`, one row per transect):

| Column | Meaning |
|---|---|
| `mig_rate_m_yr`, `mig_rate_std` | Weighted OLS rate (m yr⁻¹) and its standard error |
| `mig_lag1_phi`, `mig_n_eff` | Lag-1 residual autocorrelation and effective sample size |
| `mig_rate_std_ar1`, `mig_p_value_ar1` | Standard error and *p*-value adjusted for serial correlation (use these for significance) |
| `mig_p_value`, `mig_r2` | Unadjusted *p*-value and *R*² |
| `mig_mk_slope_m_yr`, `mig_mk_tau`, `mig_mk_p_value` | Theil–Sen slope and Mann–Kendall test |
| `mig_n_obs`, `mig_span_yr` | Channel positions used and the years they span |
| `mig_n_pinned` | Positions without a σ_pos of their own (given 3 times the transect's median σ_pos) |
| `mig_net_displacement_ols_m` | Rate × span. This is the fitted displacement, not the observed difference between the first and last channel positions |

**Width** (`run_parallel_width_fits`): `width_fwhm_m`, `width_physical_m` (inflection width), `width_left_m`, `width_right_m`, `width_fit_flag`, and the source transect, year and centre of each width transect.

The workflow notebook also writes a GeoPackage with three layers:
- the transects with their rates;
- every channel position as a point, with a column `used` that marks the positions entering the regression;
- every width fit as a line between its inflection points.

---

## Parameters

| Parameter | Function | Default | Letter | Notes |
|---|---|---|---|---|
| `min_r2` | `fit_channel_position` | 0.30 | 0.40 | Applied to *R*²_loc |
| `min_amplitude` | `fit_channel_position` | 0.10 | 0.05 | Minimum fitted NDWI amplitude for HIGH |
| `min_snr` | `fit_channel_position` | 2.0 | 2.0 | Amplitude / residual noise |
| `max_sigma_m` | `fit_channel_position` | 750 | 200 | Rejects peaks much broader than the channel, such as flooded floodplain; set it from the channel width |
| `bic_preference` | `fit_channel_position` | 2.0 | 2.0 | ΔBIC needed to select the two-component model |
| `pixel_size` | `fit_channel_position`, `fit_channel_width` | 30 | 30 | 10 for Sentinel-2, 3 for PlanetScope, 500 for MODIS |
| `pos_mad_k`, `step_mad_k` | `clean_centre_series` | 3.0, 4.5 | 3.0, 4.5 | Position envelope (MAD) and step-rate screen (robust s.d.) |
| `mad_k` | `filter_migration_table` | 5.0 | 5.0 | Rate cap, in robust s.d. of \|rate\| |
| `sigma_clip_lo`, `sigma_clip_hi` | `compute_migration_rate` | None | None | Optional bounds on σ_pos in the weights; unbounded by default |
| `resample` | `extract_transect_profiles` | `"nearest"` | `"bilinear"` | Use bilinear sampling for new work |

The letter's supplement (S8) reports how the flags, σ_pos and rates change with each detection parameter; `sensitivity_real_data.py` runs the same test on other data.

**Sampling spacing.** Use `sampling_spacing(pixel_size, "position")` (one pixel) for the position fit and `sampling_spacing(pixel_size, "width")` (half a pixel) for the width fit.
- Sampling the position fit more finely does not improve the centre, and it makes σ_pos optimistic, because the covariance assumes independent samples.
- Sampling the width fit at a full pixel coarsens the smoothing behind the inflection width.

---

## Quality flags

| Flag | Meaning |
|---|---|
| `HIGH` | All four conditions hold: *R*²_loc, amplitude, signal-to-noise ratio and σ |
| `LOW` | The fit converged but at least one condition failed; `flag_reason` names the first: `LOW_AMP`, `LOW_SNR`, `LOW_R2`, `LOW_SIGMA` or `LOW_FIT`. LOW channel positions that survive cleaning enter the regression with their own σ_pos |
| `OCCLUDED` | Canopy or shadow suppresses the water signal; needs NDVI profiles, otherwise never assigned |
| `FAILED` | No usable fit: `INSUFFICIENT_DATA` (too few samples), `FLAT_SIGNAL` (contrast below 0.5 × `min_amplitude` before fitting), `CONVERGENCE_FAILED` or `BOUNDS_VIOLATION` |

The flags respond to flooding. In the Zambezi's flood years (2007, 2009 and 2010), only 38–60% of fits were HIGH, against a median of 97% in other years. With the floodplain beside the channel also wet, the channel peak stands out less, so more fits are LOW and σ_pos is larger. Those years therefore carry less weight in the rates.

---

## Sign convention

Signed outputs (`centre_m`, `mig_rate_m_yr`, displacements) increase towards the far end of each transect, in the direction the transect was drawn. On the Zambezi the transects run west to east, so a positive rate is eastward (river-left). Use `generate_transects(..., orient="east")` or `orient="north"` to fix the direction of every transect.

The sign is geometric, not hydraulic. Where a meander bends back on itself, the local flow can run across or against the valley, so the same transect direction can be river-left at one bend and river-right at the next. To convert to a hydraulic convention, compare each transect's bearing with the downstream bearing of the channel where it crosses:

```python
angle_diff = (flow_bearing - transect_bearing + 360) % 360
sign = 1 if angle_diff < 180 else -1          # +1 where the transect's far end is river-left
```

---

## Limitations

- **Single dominant thread.** PyRiverShift tracks the position of one dominant thread. The two-component fit separates the dominant thread from other water, including secondary channels, but does not measure braiding; for braided reaches use indices such as the braid-channel ratio.
- **Geometric midline, not the deepest point.** The fitted centre approximates the geometric midline of the wet signal.
- **Nearby water.** Water within about 150 m of the channel can displace the centre while the fit still passes as HIGH. Thread resolution, cleaning and the rate cap guard against such displacement.
- **Width of the wet signal.** Widths are widths of the wet signal, not bank-to-bank widths.
- **Annual composites.** Annual medians maximise coverage but include some flood season scenes, which broaden the wet signal. On the Zambezi, a composite of August scenes agreed better with the manual centreline (22.1 m against 28.7 m NMAD) and gave channel positions at more transects.
- **AR(1) memory.** The significance test assumes AR(1) serial correlation.
- **Resolution.** Performance depends on channel width in pixels. On the Zambezi, channel positions remained usable down to about 1.4 pixels across the channel. Choose the sensor so that the channel spans at least this many pixels: Sentinel-2 or PlanetScope for narrow rivers, MODIS only for rivers several kilometres wide.

---

## Citation

If you use PyRiverShift, please cite:

> M. Singh and S. Tooth, "PyRiverShift: A Gaussian Transect Decomposition Framework for Quantifying Sub-Pixel Lateral Channel Mobility," *IEEE Geoscience and Remote Sensing Letters*, 2026, doi: 10.1109/LGRS.2026.3764138.

and, for the satellite composites, [wetlandmapper](https://doi.org/10.5281/zenodo.18967176).

## License

MIT License; see `LICENSE`.

## Disclaimer

PyRiverShift is provided as is, without warranty of any kind. The authors and Aberystwyth University accept no responsibility for errors in its outputs or for any loss arising from their use. Users are responsible for validating results against their own observations.

## Acknowledgements

Manudeo Singh is a Newton International Fellow funded by the Royal Society, London. Development was supported by the Department of Geography and Earth Sciences, Aberystwyth University. The Zambezi data were derived from Landsat imagery through Google Earth Engine.
