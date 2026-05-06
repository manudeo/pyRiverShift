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

    Returns
    -------
    tid, ndwi_mat, ndvi_mat
    """
    tid, xs, ys, ndwi_src, ndvi_src, x_coords, y_coords, use_shared = job

    if use_shared:
        shm_ndwi, ndwi = _attach_shared(ndwi_src)
        shm_ndvi, ndvi = _attach_shared(ndvi_src)
    else:
        ndwi = ndwi_src
        ndvi = ndvi_src

    ix = _nearest_indices(x_coords, xs)
    iy = _nearest_indices(y_coords, ys)

    # Fully vectorized (fastest)
    ndwi_mat = ndwi[:, iy, ix]
    ndvi_mat = ndvi[:, iy, ix]

    if use_shared:
        shm_ndwi.close()
        shm_ndvi.close()

    return tid, ndwi_mat.astype(np.float32), ndvi_mat.astype(np.float32)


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
    ndvi_var="NDVI",
    x_dim="x",
    y_dim="y",
    max_workers=None,
    use_shared_memory=True,
    cache_path=None,
):
    """
    Extract NDWI and NDVI profiles along transects.

    This is the ONLY function you need to call from your notebook.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing NDWI and NDVI variables.

    transects : GeoDataFrame
        Transect geometries.

    x_arrays : dict
        {transect_id: 1D distance array}

    years : array-like
        Years to extract

    transect_id_col : str
    ndwi_var, ndvi_var : str
    x_dim, y_dim : str

    max_workers : int or None
        Number of processes (auto-detected if None)

    use_shared_memory : bool
        Use shared memory (recommended for ≥64 GB RAM)

    cache_path : str or None
        Optional NPZ cache file

    Returns
    -------
    ndwi_profiles : dict
    ndvi_profiles : dict
    """

    # -----------------------------------------------------
    # Cache
    # -----------------------------------------------------
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cache: {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return data["ndwi"].item(), data["ndvi"].item()

    # -----------------------------------------------------
    # Hardware-aware config
    # -----------------------------------------------------
    n_cpu = cpu_count() or 1
    if max_workers is None:
        max_workers = min(n_cpu, 8 if n_cpu <= 8 else 16)
    max_workers = max(1, int(max_workers))

    print(f"Using {max_workers} workers")

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------
    print("Loading dataset into memory...")
    ndwi = ds[ndwi_var].sel(year=years).values.astype(np.float32)
    ndvi = ds[ndvi_var].sel(year=years).values.astype(np.float32)

    x_coords = ds[x_dim].values
    y_coords = ds[y_dim].values

    # -----------------------------------------------------
    # Shared memory (optional)
    # -----------------------------------------------------
    if use_shared_memory:
        print("Creating shared memory...")
        shm_ndwi, ndwi_meta = _create_shared(ndwi)
        shm_ndvi, ndvi_meta = _create_shared(ndvi)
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

    # -----------------------------------------------------
    # Build jobs
    # -----------------------------------------------------
    jobs = [
        (tid, xs, ys, ndwi_meta, ndvi_meta, x_coords, y_coords, use_shared_memory)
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
            ndvi_profiles[tid] = ndvi_mat

    # -----------------------------------------------------
    # Cleanup
    # -----------------------------------------------------
    if use_shared_memory:
        shm_ndwi.close(); shm_ndwi.unlink()
        shm_ndvi.close(); shm_ndvi.unlink()

    # -----------------------------------------------------
    # Save cache
    # -----------------------------------------------------
    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(
            cache_path,
            ndwi=ndwi_profiles,
            ndvi=ndvi_profiles,
            years=np.array(years),
        )
        print(f"Saved cache → {cache_path}")

    return ndwi_profiles, ndvi_profiles