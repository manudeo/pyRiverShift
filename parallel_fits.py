"""
parallel_fits_clean.py
==================

High-performance parallel Gaussian position/width fitting implementation. 
Requires channel_tracker.fit_channel_position() for the core fitting logic.

Designed for:
- Large raster stacks (multi-year Landsat-scale)
- Multi-core CPUs
- Memory-aware execution (32–256 GB systems)

Requires:
- channel_tracker.py on the Python path (for fit_channel_position)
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

from channel_tracker import fit_channel_position
from channel_geometry import transect_angle_from_geometry
from channel_width import fit_channel_width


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

    fit = fit_channel_position(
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
        {tid: {"centre_zone": bool mask over x_arrays[tid], "xmin": m, "xmax": m}},
        as returned by channel_tracker.compute_valley_zone.
    angle_map : dict
        {tid: transect_angle_deg} – precomputed transect orientations
    FIT_PARAMS : dict
        Keyword arguments for fit_channel_position().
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

# =====================================================================
# Width-stage parallel fitting
# =====================================================================

def _fit_width_worker(job):
    """Worker for one year-specific width transect."""
    (
        tid,
        source_tid,
        av_m,
        yr,
        geometry,
        x,
        ndwi,
        ndvi,
        centre_m,
        fit_params,
    ) = job

    angle_deg = transect_angle_from_geometry(geometry)

    fit = fit_channel_width(
        x,
        ndwi,
        centre_m=centre_m,
        transect_angle_deg=angle_deg,
        ndvi_vals=ndvi,
        **fit_params,
    )

    return {
        "transect_id": tid,
        "source_transect_id": source_tid,
        "along_valley_m": av_m,
        "year": int(yr),
        "centre_m_on_transect": float(centre_m),
        **fit,
        "geometry": geometry,
    }


def run_parallel_width_fits(
    transects,
    years_arr,
    x_arrays,
    ndwi_profiles,
    ndvi_profiles=None,
    FIT_PARAMS=None,
    transect_id_col="transect_id",
    source_transect_id_col="source_transect_id",
    along_valley_col="along_valley_m",
    centre_col="centre_m_on_transect",
    max_workers=None,
    chunk_size=500,
):
    """Parallel Gaussian width fitting on year-specific transects.

    This complements ``run_parallel_fits``. It deliberately keeps the raster
    sampling stage separate: ``transect_sampler.extract_transect_profiles``
    supplies the profiles, then this function performs only the width fits.

    ``transects`` contains one geometry per YEAR × HIGH centre, so
    ``transect_id`` must be unique across years. The existing sampler's
    dictionary-based output requires this uniqueness.
    """
    if FIT_PARAMS is None:
        FIT_PARAMS = {}

    max_workers = _resolve_max_workers(max_workers)
    years_arr = np.asarray(years_arr)

    jobs = []
    skipped_no_geom = 0

    for _, row in transects.iterrows():
        tid = row[transect_id_col]
        source_tid = row.get(source_transect_id_col, tid)
        av_m = row.get(along_valley_col, np.nan)
        yr = row["year"]
        centre_m = row[centre_col]
        geometry = row.geometry

        if tid not in x_arrays or tid not in ndwi_profiles:
            # Almost always a key mismatch: width transect ids are
            # f"{year}__{source_id}" while the valley x_arrays are keyed by the
            # bare source id.  Silently skipping every job produced an empty
            # result with no error, so it is counted and reported instead.
            skipped_no_geom += 1
            continue

        x = x_arrays[tid]
        ndwi_mat = ndwi_profiles[tid]

        # Each width transect belongs to exactly one year.  Two layouts are
        # accepted.
        #
        # Preferred: the profiles were extracted year by year, so ndwi_mat has a
        # single row and yi is 0.  Extracting per year is the only sensible
        # option at scale: with 36 years and roughly 28,000 width transects, an
        # all-years extraction does 36 times the work and holds 36 times the
        # memory, then discards 35 rows out of every 36.
        #
        # Tolerated: an all-years matrix, in which case the row is located by
        # matching the year.  years_arr is converted once outside this loop.
        ndwi_mat = np.asarray(ndwi_mat)
        if ndwi_mat.ndim == 1:
            ndwi = ndwi_mat
        elif ndwi_mat.shape[0] == 1:
            ndwi = ndwi_mat[0]
        else:
            matches = np.flatnonzero(years_arr == yr)
            if matches.size == 0:
                continue
            ndwi = ndwi_mat[int(matches[0])]

        ndvi = None
        if ndvi_profiles is not None and tid in ndvi_profiles:
            ndvi_mat = np.asarray(ndvi_profiles[tid])
            if ndvi_mat.ndim == 1:
                ndvi = ndvi_mat
            elif ndvi_mat.shape[0] == 1:
                ndvi = ndvi_mat[0]
            else:
                nmatches = np.flatnonzero(years_arr == yr)
                if nmatches.size:
                    ndvi = ndvi_mat[int(nmatches[0])]

        jobs.append((
            tid,
            source_tid,
            av_m,
            yr,
            geometry,
            x,
            ndwi,
            ndvi,
            centre_m,
            FIT_PARAMS,
        ))

    if skipped_no_geom:
        print(f"WARNING: {skipped_no_geom} of {len(transects)} width transects had no "
              f"matching entry in x_arrays or ndwi_profiles and were skipped.")
        print("         Check that both are keyed by the WIDTH transect id "
              "(year__source), not the valley transect id.")
    if not jobs:
        raise ValueError("no width-fitting jobs were built; see the warning above")

    records = []

    print(f"Using {max_workers} workers")

    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = []
        pbar = tqdm(total=len(jobs), desc="Width fitting", smoothing=0)

        for job in jobs:
            futures.append(exe.submit(_fit_width_worker, job))

            if len(futures) >= chunk_size:
                for f in as_completed(futures):
                    records.append(f.result())
                    pbar.update(1)
                futures = []

        for f in as_completed(futures):
            records.append(f.result())
            pbar.update(1)

        pbar.close()

    return records
