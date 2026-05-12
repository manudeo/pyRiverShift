"""
parallel_fits.py
==================

High-performance parallel Gaussian fitting implementation. 
Requires channel_tracker.fit_channel_transect() for the core fitting logic.

Designed for:
- Large raster stacks (multi-year Landsat-scale)
- Multi-core CPUs
- Memory-aware execution (32–256 GB systems)

Requires:
- channel_tracker.py on the Python path (for fit_channel_transect)
- pandas, numpy, tqdm

Core features:
--------------
- Multiprocessing over transects
- Automatic scaling based on hardware
- Safe fallback for lower-spec machines
- Progress tracking

Author: Manudeo Singh & ChatGPT (refactored for production use)
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm.auto import tqdm
import pandas as pd
import numpy as np
import os

from channel_tracker import fit_channel_transect


def _resolve_max_workers(max_workers):
    """Choose a safe worker count for the current machine."""
    if max_workers is not None:
        return max(1, int(max_workers))

    n_cpu = os.cpu_count() or 1
    if n_cpu <= 2:
        return 1
    if n_cpu <= 16:
        return max(1, n_cpu - 1)
    return min(n_cpu, 20)


def _fit_worker(job):
    """
    Worker wrapper for a single transect-year fit.

    Parameters
    ----------
    job : tuple
        (tid, av_m, year, x, ndwi, ndvi, centre_zone, fit_params, angle_deg, 
         transect_id_col, along_valley_col)

    Returns
    -------
    dict (single record)
    """
    tid, av_m, yr, x, ndwi, ndvi, cz, fit_params, angle_deg, transect_id_col, along_valley_col = job

    fit = fit_channel_transect(
        x,
        ndwi,
        ndvi_vals=ndvi,
        centre_zone=cz,
        transect_angle_deg=angle_deg,
        **fit_params,
    )

    return {
        transect_id_col: tid,
        along_valley_col: av_m,
        "year": int(yr),
        **fit,
    }


def run_parallel_fits(
    transects,
    years_arr,
    x_arrays,
    ndwi_profiles,
    ndvi_profiles=None,
    valley_zones=None,
    angle_map=None,
    FIT_PARAMS=None,
    transect_id_col="transect_id",
    along_valley_col="along_valley_m",
    max_workers=None,
    chunk_size=500,
):
    """
    Parallel Gaussian fitting with accurate progress tracking.
    
    Parameters
    ----------
    transects : GeoDataFrame
        Transect geometries and metadata.
    years_arr : array-like
        Time coordinates (numeric years).
    x_arrays : dict
        {tid: 1D x-coordinate array along transect}
    ndwi_profiles : dict
        {tid: 2D array [year, distance] of NDWI values}
    ndvi_profiles : dict or None
        {tid: 2D array [year, distance] of NDVI values}.
        Pass None (default) when NDVI is unavailable; canopy occlusion
        detection will be skipped for all observations.
    valley_zones : dict
        {tid: {"centre_zone": (idx0, idx1), "xmin": m, "xmax": m}}
    angle_map : dict
        {tid: transect_angle_deg} – precomputed transect orientations
    FIT_PARAMS : dict
        Keyword arguments for fit_channel_transect().
    transect_id_col : str
        Column name for transect ID.
    along_valley_col : str
        Column name for along-valley distance.
    max_workers : int or None
        Number of parallel workers; if None, auto-scaled.
        Suggested starting points:
        - 4 to 8 workers for laptops / <= 8 logical CPUs
        - 8 to 16 workers for typical workstations
        - cap near 20 workers for very high-core machines to avoid overhead
    chunk_size : int
        Number of submitted jobs processed together before collecting results.
        Suggested starting points:
        - 200 to 500 for smaller datasets / lower RAM
        - 500 to 1000 for large runs on machines with ample RAM
        Smaller values update progress more often and reduce queued memory;
        larger values can improve throughput but may increase memory use.
    """

    max_workers = _resolve_max_workers(max_workers)

    print(f"Using {max_workers} workers")

    # --------------------------------------------------
    # Build job list
    # --------------------------------------------------
    jobs = []
    for _, t_row in transects.iterrows():
        tid  = t_row[transect_id_col]
        av_m = t_row.get(along_valley_col, np.nan)
        cz   = valley_zones[tid]["centre_zone"]
        angle_deg = angle_map[tid]

        x = x_arrays[tid]
        ndwi_mat = ndwi_profiles[tid]
        ndvi_mat = ndvi_profiles[tid] if ndvi_profiles is not None else None

        for yi, yr in enumerate(years_arr):
            jobs.append((
                tid,
                av_m,
                yr,
                x,
                ndwi_mat[yi],
                ndvi_mat[yi] if ndvi_mat is not None else None,
                cz,
                FIT_PARAMS,
                angle_deg,
                transect_id_col,
                along_valley_col,
            ))

    total_jobs = len(jobs)
    records = []

    # --------------------------------------------------
    # Parallel execution with live tqdm
    # --------------------------------------------------
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = []
        pbar = tqdm(total=total_jobs, desc="Gaussian fitting", smoothing=0)

        for job in jobs:
            futures.append(exe.submit(_fit_worker, job))

            # --- When chunk is full, process results immediately
            if len(futures) >= chunk_size:
                for f in as_completed(futures):
                    records.append(f.result())
                    pbar.update(1)
                futures = []

        # --- Remaining futures
        for f in as_completed(futures):
            records.append(f.result())
            pbar.update(1)

        pbar.close()

    return records