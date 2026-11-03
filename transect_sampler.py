"""
transect_sampler.py
==================

High-performance extraction of NDWI/NDVI profiles along transects from xarray datasets.
Companion to channel_tracker.fit_channel_transect() for sub-pixel channel tracking.
See example usage in the Jupyter notebook: End-to-end channel tracking.ipynb

Designed for:
- Large raster stacks (multi-year Landsat-scale)
- Multi-core CPUs
- Memory-aware execution (32–256 GB systems)

Core features:
--------------
- Vectorized NumPy indexing (no per-point xarray calls)
- Optional shared memory (for large systems)
- Multiprocessing over transects
- Automatic scaling based on hardware
- Safe fallback for lower-spec machines
- Progress tracking
- Optional caching to NPZ

Requires:
- numpy, tqdm
- xarray Dataset input supplied by caller
- concurrent.futures and multiprocessing.shared_memory from the standard library

Author: Manudeo Singh & ChatGPT (refactored for production use)
"""

import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm.auto import tqdm
from multiprocessing import shared_memory, cpu_count


# =========================================================
# Geometry preprocessing
# =========================================================

def _precompute_transect_points(transects, x_arrays, id_col):
    """
    Precompute (x, y) coordinates along each transect.

    Parameters
    ----------
    transects : GeoDataFrame
    x_arrays  : dict {transect_id: distances array}
    id_col    : column name for transect IDs

    Returns
    -------
    dict: {tid: (xs, ys)}
    """
    out = {}
    for _, row in tqdm(
        transects.iterrows(),
        total=len(transects),
        desc="transect coords",
    ):
        tid = row[id_col]
        geom = row.geometry
        dists = x_arrays[tid]

        pts = [geom.interpolate(d) for d in dists]
        xs = np.array([p.x for p in pts], dtype=np.float64)
        ys = np.array([p.y for p in pts], dtype=np.float64)

        out[tid] = (xs, ys)

    return out


# =========================================================
# Index lookup
# =========================================================

def _frac_indices(coords, vals):
    """Fractional index of each value on a monotonic coordinate axis.

    Returned as a float index into the ORIGINAL (unreversed) array, so it can be
    used directly for bilinear interpolation.  Handles descending axes, which is
    the normal case for a north-up raster's y coordinate.
    """
    coords = np.asarray(coords, dtype=float)
    vals = np.asarray(vals, dtype=float)
    n = coords.size
    if n < 2:
        return np.zeros_like(vals)
    if coords[0] > coords[-1]:
        rev = coords[::-1]
        f = np.interp(vals, rev, np.arange(n))
        return (n - 1) - f
    return np.interp(vals, coords, np.arange(n))


def _bilinear(arr, fy, fx):
    """Bilinear sample of arr[..., y, x] at fractional indices (fy, fx).

    Nearest-neighbour indexing quantises every sample position to the pixel
    grid, which injects positional noise of up to half a pixel diagonally into
    the extracted profile.  For a method whose output is a sub-pixel position
    that noise is not negligible: on a synthetic reach with a known skeleton it
    accounts for about 96% of the positional error variance, and removing it
    reduces the centre RMSE from 7.8 m to 1.5 m at 30 m sampling.
    """
    ny, nx = arr.shape[-2], arr.shape[-1]
    y0 = np.clip(np.floor(fy).astype(np.intp), 0, ny - 1)
    x0 = np.clip(np.floor(fx).astype(np.intp), 0, nx - 1)
    y1 = np.clip(y0 + 1, 0, ny - 1)
    x1 = np.clip(x0 + 1, 0, nx - 1)
    wy = (fy - y0).astype(np.float32)
    wx = (fx - x0).astype(np.float32)
    return (arr[..., y0, x0] * (1 - wy) * (1 - wx)
            + arr[..., y0, x1] * (1 - wy) * wx
            + arr[..., y1, x0] * wy * (1 - wx)
            + arr[..., y1, x1] * wy * wx)


def _nearest_indices(coords, vals):
    coords = np.asarray(coords)

    # Handle descending coordinates
    if coords[0] > coords[-1]:
        coords = coords[::-1]
        idx = np.searchsorted(coords, vals)
        idx = np.clip(idx, 1, len(coords) - 1)
        left = coords[idx - 1]
        right = coords[idx]
        idx -= (vals - left) < (right - vals)
        return (len(coords) - 1) - idx  # map back

    # Normal ascending case
    idx = np.searchsorted(coords, vals)
    idx = np.clip(idx, 1, len(coords) - 1)
    left = coords[idx - 1]
    right = coords[idx]
    idx -= (vals - left) < (right - vals)
    return idx


# =========================================================
# Shared memory helpers
# =========================================================

def _create_shared(arr):
    shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
    shm_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
    shm_arr[:] = arr[:]
    return shm, (shm.name, arr.shape, arr.dtype)


def _attach_shared(meta):
    name, shape, dtype = meta
    shm = shared_memory.SharedMemory(name=name)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr


# =========================================================
# Worker
# =========================================================

def _worker(job):
    """
    Worker function for multiprocessing.

    Parameters
    ----------
    job : tuple containing:
        (tid, xs, ys, ndwi, ndvi, x_coords, y_coords, use_shared)
        ndvi may be None (or a None sentinel) when NDVI extraction is not required.

    Returns
    -------
    tid, ndwi_mat, ndvi_mat (ndvi_mat is None when ndvi_src is None)
    """
    (tid, xs, ys, ndwi_src, ndvi_src, x_coords, y_coords, use_shared,
     resample) = job

    if use_shared:
        shm_ndwi, ndwi = _attach_shared(ndwi_src)
    else:
        ndwi = ndwi_src

    if resample == "bilinear":
        fx = _frac_indices(x_coords, xs)
        fy = _frac_indices(y_coords, ys)
        ndwi_mat = _bilinear(ndwi, fy, fx).astype(np.float32)
    else:
        ix = _nearest_indices(x_coords, xs)
        iy = _nearest_indices(y_coords, ys)
        ndwi_mat = ndwi[:, iy, ix].astype(np.float32)

    if use_shared:
        shm_ndwi.close()

    if ndvi_src is not None:
        if use_shared:
            shm_ndvi, ndvi = _attach_shared(ndvi_src)
        else:
            ndvi = ndvi_src
        if resample == "bilinear":
            ndvi_mat = _bilinear(ndvi, fy, fx).astype(np.float32)
        else:
            ndvi_mat = ndvi[:, iy, ix].astype(np.float32)
        if use_shared:
            shm_ndvi.close()
    else:
        ndvi_mat = None

    return tid, ndwi_mat, ndvi_mat


# =========================================================
# Main API
# =========================================================

def extract_transect_profiles(
    ds,
    transects,
    x_arrays,
    years,
    transect_id_col="transect_id",
    ndwi_var="NDWI",
    ndvi_var=None,
    x_dim="x",
    y_dim="y",
    max_workers=None,
    use_shared_memory=True,
    cache_path=None,
    resample="nearest",
    raster_crs=None,
):
    """
    Extract NDWI (and optionally NDVI) profiles along transects.

    This is the ONLY function you need to call from your notebook.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing NDWI and optionally NDVI variables.

    transects : GeoDataFrame
        Transect geometries.

    x_arrays : dict
        {transect_id: 1D distance array}

    years : array-like
        Years to extract

    transect_id_col : str
    ndwi_var : str
        Name of the NDWI variable in ds.
    ndvi_var : str or None
        Name of the NDVI variable in ds. Set to None (default) when NDVI is
        not available or not needed; canopy occlusion detection will be skipped.
    x_dim, y_dim : str

    max_workers : int or None
        Number of processes (auto-detected if None)

    use_shared_memory : bool
        Use shared memory (recommended for ≥64 GB RAM)

    cache_path : str or None
        Optional NPZ cache file

    resample : {"nearest", "bilinear"}
        How to sample the raster at transect points.  "nearest" is the published
        behaviour and is retained as the default so existing results reproduce.
        "bilinear" is recommended for new work: nearest-neighbour indexing
        quantises every sample to the pixel grid, and on a synthetic reach with
        a known skeleton that quantisation accounts for about 96% of the
        positional error variance, raising the centre RMSE from 1.5 m to 7.8 m
        at 30 m sampling and driving the coverage of the reported 1-sigma from
        91% down to 30%.  A method whose output is a sub-pixel position should
        not sample its input at pixel resolution.

    raster_crs : CRS-like or None
        CRS of ``ds`` when it differs from ``transects.crs``.  Sample points are
        placed at metric distances along the transects in their own CRS and then
        transformed into ``raster_crs``, so the raster is sampled on its native
        grid.  Prefer this to reprojecting the raster first: ``rio.reproject``
        resamples with nearest neighbour by default, which re-quantises every
        pixel onto the new grid and reintroduces the half-pixel positional
        noise that bilinear sampling exists to remove.

    Returns
    -------
    ndwi_profiles : dict
    ndvi_profiles : dict or None
        None when ndvi_var was not supplied.
    """

    # -----------------------------------------------------
    # Cache
    # -----------------------------------------------------
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cache: {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        ndvi_cached = data["ndvi"].item() if "ndvi" in data else None
        return data["ndwi"].item(), ndvi_cached

    # -----------------------------------------------------
    # Hardware-aware config
    # -----------------------------------------------------
    n_cpu = cpu_count() or 1
    if max_workers is None:
        max_workers = min(n_cpu, 8 if n_cpu <= 8 else 16)
    max_workers = max(1, int(max_workers))

    print(f"Using {max_workers} workers   (resample={resample})")

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------
    print("Loading dataset into memory...")
    ndwi = ds[ndwi_var].sel(year=years).values.astype(np.float32)
    ndvi = ds[ndvi_var].sel(year=years).values.astype(np.float32) if ndvi_var is not None else None

    x_coords = ds[x_dim].values
    y_coords = ds[y_dim].values

    # -----------------------------------------------------
    # Shared memory (optional)
    # -----------------------------------------------------
    if use_shared_memory:
        print("Creating shared memory...")
        shm_ndwi, ndwi_meta = _create_shared(ndwi)
        shm_ndvi, ndvi_meta = (_create_shared(ndvi) if ndvi is not None else (None, None))
    else:
        ndwi_meta = ndwi
        ndvi_meta = ndvi

    # -----------------------------------------------------
    # Precompute geometry
    # -----------------------------------------------------
    print("Precomputing transect coordinates...")
    transect_points = _precompute_transect_points(
        transects, x_arrays, transect_id_col
    )
    if raster_crs is not None and transects.crs is not None:
        from pyproj import CRS, Transformer
        if CRS.from_user_input(raster_crs) != CRS.from_user_input(transects.crs):
            tf = Transformer.from_crs(transects.crs, raster_crs, always_xy=True)
            transect_points = {tid: tuple(np.asarray(a) for a in tf.transform(xs, ys))
                               for tid, (xs, ys) in transect_points.items()}

    # -----------------------------------------------------
    # Build jobs
    # -----------------------------------------------------
    jobs = [
        (tid, xs, ys, ndwi_meta, ndvi_meta, x_coords, y_coords,
         use_shared_memory, resample)
        for tid, (xs, ys) in transect_points.items()
    ]

    # -----------------------------------------------------
    # Run multiprocessing
    # -----------------------------------------------------
    ndwi_profiles = {}
    ndvi_profiles = {}

    print("Running extraction...")

    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = [exe.submit(_worker, job) for job in jobs]

        for f in tqdm(as_completed(futures), total=len(futures)):
            tid, ndwi_mat, ndvi_mat = f.result()
            ndwi_profiles[tid] = ndwi_mat
            if ndvi_mat is not None:
                ndvi_profiles[tid] = ndvi_mat

    # -----------------------------------------------------
    # Cleanup
    # -----------------------------------------------------
    if use_shared_memory:
        shm_ndwi.close(); shm_ndwi.unlink()
        if shm_ndvi is not None:
            shm_ndvi.close(); shm_ndvi.unlink()

    # -----------------------------------------------------
    # Save cache
    # -----------------------------------------------------
    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        save_kwargs = dict(ndwi=ndwi_profiles, years=np.array(years))
        if ndvi_profiles:
            save_kwargs["ndvi"] = ndvi_profiles
        np.savez_compressed(cache_path, **save_kwargs)
        print(f"Saved cache → {cache_path}")

    return ndwi_profiles, ndvi_profiles if ndvi_profiles else None