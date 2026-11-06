"""
channel_geometry.py
===================

All transect and centreline geometry for PyRiverShift, in one place.

Previously these functions were split across the analysis notebook
(``approximate_centerline``, ``generate_transects``, ``transect_distances``),
``channel_tracker`` (``transect_angle_from_geometry``) and ``channel_width``
(``transects_from_axis``, the channel-centreline builders). Two of them existed
in more than one file, which risks the copies diverging silently.

Two stages of geometry are supported and they are deliberately different.

Valley stage
    A valley polygon is skeletonised into a fixed valley centreline, and
    perpendicular transects are cut from it at fixed along-valley spacing. This
    frame is identical for every epoch, so a change in fitted channel centre is
    a pure cross-valley displacement with no rotation term.

Channel stage
    For each year, the HIGH-quality channel centres are ordered along the valley
    and connected into a year-specific channel centreline. A new transect is cut
    through each HIGH centre, perpendicular to the local channel direction. Width
    measured on this frame is taken across the channel, not obliquely, so it needs
    no cos(phi) correction. It is still the width of the wet signal in the index:
    where water grades into wet margins or vegetation the edges are gradual, so it
    is not a bank-to-bank width.

Author: Manudeo Singh
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString, Polygon, mapping

__all__ = [
    "transect_angle_from_geometry",
    "sampling_spacing",
    "transect_distances",
    "width_half_length",
    "approximate_centerline",
    "generate_transects",
    "transects_from_axis",
    "channel_centres_to_points",
    "channel_axis_from_points",
    "local_tangent_from_axis",
    "transects_from_channel_centres",
    "build_width_transects_by_year",
]


# =====================================================================
# Orientation and sampling
# =====================================================================

def transect_angle_from_geometry(transect_geom):
    """Transect orientation in degrees from the UTM easting axis, in [0, 180).

    Moved here from channel_tracker. This is the theta that enters dx_eff in
    the resolution-aware thresholds of the fitting stage.
    """
    if transect_geom is None or transect_geom.is_empty:
        return np.nan
    coords = list(transect_geom.coords)
    if len(coords) < 2:
        return np.nan
    (x0, y0), (x1, y1) = coords[0], coords[-1]
    ang = np.degrees(np.arctan2(y1 - y0, x1 - x0))
    return float(ang % 180.0)


def sampling_spacing(pixel_size, stage="position", transect_angle_deg=None,
                     psf_support_m=None):
    """Along-transect sample spacing, in metres.

    Do not oversample. The raster holds no information below the pixel scale,
    and sampling finer than it has two measured consequences.

    Position stage, measured on a synthetic reach with a known centre, 120
    realisations per cell, Landsat geometry:

        spacing   30 m    15 m    5 m     3 m
        RMSE      2.18    2.06    2.08    2.28      unchanged
        sigma_pos 2.90    2.01    1.14    0.90      falls as 1/sqrt(n)
        ratio     0.75    1.03    1.82    2.54      1.0 is honest

    The realised error does not improve at any spacing, because there is nothing
    to improve it with, but the covariance-derived sigma_pos assumes independent
    samples and so shrinks with the oversampling factor. At 5 m the reported
    positional uncertainty is roughly twice as good as the truth, and that number
    is both the headline accuracy and the regression weight. The position stage
    therefore samples at the pixel size.

    Width stage: the inflection width is stable at 30, 21, 15, 10 and 7.5 m and
    collapses from -16% to -33% at 5 m and below, because the smoothing window
    is floored at five samples and five samples is a shorter and shorter physical
    distance as the spacing falls. Half the pixel size doubles the number of
    points across the channel while staying well clear of that floor.

    The transect angle is deliberately not used here. It enters dx_eff inside the
    fit, where it sets the resolution thresholds, but sampling an oblique
    transect at p/(|cos|+|sin|) rather than p was measured to leave the error
    unchanged and to make sigma_pos less honest, not more.
    """
    p = float(pixel_size)
    if str(stage).lower().startswith("pos"):
        dx = p
    elif str(stage).lower().startswith("wid"):
        dx = p / 2.0
    else:
        raise ValueError("stage must be 'position' or 'width'")
    if psf_support_m is not None and np.isfinite(psf_support_m) and psf_support_m > dx:
        dx = float(psf_support_m)
    return float(dx)


def transect_distances(geom, spacing_m):
    """Sample distances along one transect, from its first coordinate."""
    if geom is None or geom.is_empty:
        return np.asarray([], dtype=float)
    n = max(int(geom.length / float(spacing_m)) + 1, 3)
    return np.linspace(0.0, geom.length, n)


def width_half_length(fwhm_m, k_halfwidth=3.0, pixel_size=30.0,
                      min_m=None, max_m=None):
    """Half-length of a width transect, scaled to the channel not the valley.

    A fixed half-length is set by the valley, which is the wrong reference: it
    is too short where the channel is wide and, where the floodplain is broad
    and valley clipping does not bite, too long, so the profile fills with
    floodplain that the fit then has to ignore.

    ``k_halfwidth`` multiplies the channel half-width, so k = 3 gives +-390 m on
    a 260 m channel: three channel half-widths of context on each side, enough
    for the baseline and the inflections and little more.
    """
    lo = float(5.0 * pixel_size) if min_m is None else float(min_m)
    hi = float(20.0 * pixel_size) if max_m is None else float(max_m)
    if not np.isfinite(fwhm_m) or fwhm_m <= 0:
        return lo
    return float(np.clip(float(k_halfwidth) * float(fwhm_m) / 2.0, lo, hi))


# =====================================================================
# Valley stage
# =====================================================================

_OFFS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _skeleton_longest_path(rows, cols):
    """Pixels of the longest path (graph diameter) through an 8-connected skeleton, in order."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    n = len(rows)
    idx = -np.ones((rows.max() + 3, cols.max() + 3), dtype=np.int64)
    r, c = rows + 1, cols + 1
    idx[r, c] = np.arange(n)
    src, dst, w = [], [], []
    for dr, dc in _OFFS8:
        nb = idx[r + dr, c + dc]
        ok = nb >= 0
        src.append(np.nonzero(ok)[0]); dst.append(nb[ok]); w.append(np.full(ok.sum(), np.hypot(dr, dc)))
    g = coo_matrix((np.concatenate(w), (np.concatenate(src), np.concatenate(dst))), shape=(n, n)).tocsr()
    _, lab = connected_components(g, directed=False)
    start = int(np.nonzero(lab == np.argmax(np.bincount(lab)))[0][0])      # largest component
    d0 = dijkstra(g, indices=start, directed=False)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(g, indices=a, directed=False, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    while path[-1] != a and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = np.asarray(path[::-1])
    return rows[path], cols[path]


def approximate_centerline(polygon, resolution=100.0, window=5, order="path"):
    """Skeletonise a valley polygon in projected metres into a smooth centreline.

    order : "path" (default) follows the longest path through the skeleton, so it
        works for a valley of any orientation or curvature; the moving average of
        ``window`` points is padded at the ends, so the line keeps its full length.
        "raster" is the original behaviour, which takes skeleton pixels in raster
        (row) order and trims ``window`` - 1 points; it is correct only for a valley
        running roughly north-south, and is kept to reproduce transects made with it
        (the Zambezi transects of the letter).
    """
    from rasterio import features
    from skimage.morphology import skeletonize

    minx, miny, maxx, maxy = polygon.bounds
    width = int((maxx - minx) / resolution) + 1
    height = int((maxy - miny) / resolution) + 1
    transform = (resolution, 0, minx, 0, -resolution, maxy)
    mask = features.rasterize([(mapping(polygon), 1)], out_shape=(height, width),
                              transform=transform, fill=0, dtype="uint8").astype(bool)
    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel)
    if len(ys) < 2:
        raise ValueError("Skeleton too sparse; reduce resolution or check the polygon")
    if order == "raster":
        line = LineString([(x * resolution + minx, maxy - y * resolution) for x, y in zip(xs, ys)])
        xa, ya = np.array(line.xy)
        xs_ = np.convolve(xa, np.ones(window) / window, mode="valid")
        ys_ = np.convolve(ya, np.ones(window) / window, mode="valid")
        return LineString(zip(xs_, ys_))
    if order != "path":
        raise ValueError("order must be 'path' or 'raster'")
    pr, pc = _skeleton_longest_path(ys, xs)
    xa, ya = pc * resolution + minx, maxy - pr * resolution
    window = int(max(1, min(window, len(xa))))
    if window > 1:
        k = np.ones(window) / window; pad = window // 2
        xa = np.convolve(np.pad(xa, (pad, window - 1 - pad), mode="edge"), k, mode="valid")
        ya = np.convolve(np.pad(ya, (pad, window - 1 - pad), mode="edge"), k, mode="valid")
    return LineString(zip(xa, ya))


def _clip_longest(line, clip_poly):
    """Clip a line to a polygon and keep the longest LineString component."""
    if clip_poly is None:
        return line
    clipped = line.intersection(clip_poly)
    if clipped.is_empty:
        return None
    if isinstance(clipped, MultiLineString):
        clipped = max(clipped.geoms, key=lambda g: g.length)
    return clipped if clipped.geom_type == "LineString" else None


def transects_from_axis(axis, spacing, half_length, clip_poly=None, eps=10.0,
                        crs=None, id_col="transect_id", dist_col="along_valley_m"):
    """Perpendicular transects at fixed spacing along a supplied axis.

    ``eps`` is the half-span used for the local tangent, in metres along the
    axis. On a densely vertexed axis it is a genuine local derivative; on a
    coarse polyline it returns the bisector of the two adjacent segments. See
    ``local_tangent_from_axis``.
    """
    rows = []
    for i, d in enumerate(np.arange(0.0, axis.length, float(spacing))):
        pt = axis.interpolate(d)
        tan = local_tangent_from_axis(axis, d, half_span_m=eps, allow_one_sided=True)
        if tan is None:
            continue
        dx, dy = tan
        px, py = -dy, dx
        raw = LineString([(pt.x - px * half_length, pt.y - py * half_length),
                          (pt.x + px * half_length, pt.y + py * half_length)])
        clipped = _clip_longest(raw, clip_poly)
        if clipped is None:
            continue
        rows.append({id_col: i, dist_col: float(d), "geometry": clipped})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def generate_transects(polygon, spacing, half_length, clip_poly=None,
                       resolution=100.0, window=5, eps=10.0, crs=None,
                       smooth=True, tolerance=100.0, order="path", orient=None):
    """Valley centreline plus its perpendicular transects, in one call.

    orient : None keeps the direction the transects get from the axis (to its
        left); "east" reverses all of them if they run westward on average, and
        "north" if they run southward on average. Orientation sets the sign of
        migration (positive = towards the transect's end), so it is applied to
        the whole set at once and stays consistent along the valley.
    """
    if clip_poly is None:
        clip_poly = polygon
    axis = approximate_centerline(polygon, resolution=resolution, window=window, order=order)
    if smooth:
        axis = axis.simplify(tolerance=tolerance)
    axis = axis.intersection(clip_poly)
    if isinstance(axis, MultiLineString):
        axis = max(axis.geoms, key=lambda g: g.length)
    tr = transects_from_axis(axis, spacing, half_length, clip_poly, eps=eps, crs=crs)
    if orient is not None and len(tr):
        if orient not in ("east", "north"):
            raise ValueError("orient must be None, 'east' or 'north'")
        d = np.array([(g.coords[-1][0] - g.coords[0][0], g.coords[-1][1] - g.coords[0][1]) for g in tr.geometry])
        if d[:, 0 if orient == "east" else 1].mean() < 0:
            tr["geometry"] = [LineString(list(g.coords)[::-1]) for g in tr.geometry]
    return tr, gpd.GeoSeries([axis], crs=crs)


# =====================================================================
# Channel stage
# =====================================================================

def channel_centres_to_points(position_df, valley_transects_gdf,
                              transect_id_col="transect_id", centre_col="centre_m",
                              along_valley_col="along_valley_m", flag_col="flag",
                              require_high=True):
    """Project fitted channel centres onto their valley transects, as points."""
    geom_lookup = dict(zip(valley_transects_gdf[transect_id_col],
                           valley_transects_gdf.geometry))
    rows = []
    for _, row in position_df.iterrows():
        if require_high and str(row.get(flag_col, "")) != "HIGH":
            continue
        c, tid = row.get(centre_col, np.nan), row.get(transect_id_col)
        if tid not in geom_lookup or not np.isfinite(c):
            continue
        geom = geom_lookup[tid]
        if geom is None or geom.is_empty or geom.geom_type != "LineString":
            continue
        out = row.to_dict()
        out["geometry"] = geom.interpolate(float(np.clip(c, 0.0, geom.length)))
        rows.append(out)
    if not rows:
        return gpd.GeoDataFrame([], geometry=[], crs=valley_transects_gdf.crs)
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=valley_transects_gdf.crs)


def channel_axis_from_points(points_gdf, along_valley_col="along_valley_m",
                             smooth_window=1, min_points=3):
    """Year-specific channel centreline through ordered centre points.

    Points are ordered along the FIXED valley centreline, which keeps the
    longitudinal ordering correct however sinuous the channel is.

    ``smooth_window`` applies a moving average to the point sequence before the
    axis is built, and defaults to 1, meaning no smoothing. That default is
    deliberate and was measured, on a 1500 m wavelength meander of 200 m
    amplitude sampled every 100 m with 6 m of positional noise:

        smooth_window   1       3       5       9
        tangent error   1.15    5.90    8.63    17.25   degrees
        width inflation 0.02    0.53    1.15    4.71    percent

    Smoothing makes the tangent worse, not better, because a five-point window
    is 500 m, a third of the meander wavelength, so it flattens real curvature
    rather than noise. The unsmoothed estimate is already good for a reason
    worth stating: the tangent at a vertex is the bisector of the two adjacent
    chords, which is a central difference using the points either side, so the
    positional noise of the centre point itself cancels exactly. Only raise
    smooth_window if the along-valley spacing is far finer than the meander
    wavelength.

    Returns (axis, ordered_points, gaps) where ``gaps`` is the along-valley
    distance from each point to its nearer neighbour, so tangents that span a
    long unmeasured stretch can be identified rather than silently trusted.
    """
    pts = (points_gdf.sort_values(along_valley_col)
                     .drop_duplicates(subset=[along_valley_col])
                     .reset_index(drop=True))
    if len(pts) < int(min_points):
        return None, pts, np.asarray([])

    xy = np.array([[p.x, p.y] for p in pts.geometry], dtype=float)
    w = int(smooth_window)
    if w > 1 and len(xy) >= w:
        k = np.ones(w) / w
        pad = w // 2
        xp = np.pad(xy[:, 0], pad, mode="edge")
        yp = np.pad(xy[:, 1], pad, mode="edge")
        xy = np.column_stack([np.convolve(xp, k, mode="valid")[:len(xy)],
                              np.convolve(yp, k, mode="valid")[:len(xy)]])

    av = pts[along_valley_col].to_numpy(dtype=float)
    fwd = np.r_[np.diff(av), np.inf]
    bwd = np.r_[np.inf, np.diff(av)]
    gaps = np.minimum(fwd, bwd)

    axis = LineString(xy)
    if axis.length <= 0:
        return None, pts, gaps
    return axis, pts, gaps


def local_tangent_from_axis(axis, along_axis_m, half_span_m=1.0,
                            allow_one_sided=False):
    """Unit tangent of an axis at a given distance along it.

    The tangent is taken between the axis points at d - h and d + h. Note what
    this does and does not achieve. It does not need the neighbouring HIGH
    detections to exist, because it reads the continuous axis rather than the
    point sequence. But when d lands exactly on a vertex of an unsmoothed
    polyline, as it does for every HIGH centre, any h shorter than a segment
    returns the same answer: the bisector of the two adjacent chords. Reducing h
    from 5 m to 1 m therefore changes nothing unless the axis has been smoothed
    or densified first, which is what ``channel_axis_from_points`` does.
    """
    d, h = float(along_axis_m), float(half_span_m)
    if not np.isfinite(d) or h <= 0 or axis is None:
        return None
    d1, d2 = d - h, d + h
    if d1 < 0.0 or d2 > axis.length:
        if not allow_one_sided:
            return None
        d1, d2 = max(0.0, d1), min(axis.length, d2)
        if d2 - d1 <= 0:
            return None
    p1, p2 = axis.interpolate(d1), axis.interpolate(d2)
    dx, dy = float(p2.x - p1.x), float(p2.y - p1.y)
    norm = np.hypot(dx, dy)
    return None if norm <= 0 else (dx / norm, dy / norm)


def transects_from_channel_centres(points_gdf, year, half_length=None,
                                   clip_poly=None, tangent_half_span_m=1.0,
                                   smooth_window=1, max_gap_m=None,
                                   k_halfwidth=3.0, pixel_size=30.0,
                                   fwhm_col="width_m", crs=None, year_col="year",
                                   transect_id_col="transect_id",
                                   along_valley_col="along_valley_m"):
    """Width transects through each HIGH channel centre for one year.

    One transect per HIGH centre, so the mapping back to the position record is
    one to one and no join by proximity is needed.

    ``half_length`` fixed for every transect is the wrong reference, because it
    is set by the valley rather than the channel. Left as None, the half-length
    is derived per observation from that observation's fitted FWHM through
    ``width_half_length``, so it adapts to the channel and does not fill with
    floodplain where the valley is broad or the clipping polygon does not bite.

    ``max_gap_m`` flags, rather than silently trusts, a tangent that spans a
    long unmeasured stretch. Where the nearer HIGH neighbour is further away
    than this, the transect is still produced but ``tangent_gap_m`` records the
    distance so those observations can be excluded downstream.
    """
    pts = points_gdf[points_gdf[year_col] == year]
    if "flag" in pts.columns:
        pts = pts[pts["flag"] == "HIGH"]
    crs = crs or points_gdf.crs
    if pts.empty:
        return gpd.GeoDataFrame([], geometry=[], crs=crs)

    axis, pts, gaps = channel_axis_from_points(
        pts, along_valley_col=along_valley_col, smooth_window=smooth_window)
    if axis is None:
        return gpd.GeoDataFrame([], geometry=[], crs=crs)

    rows = []
    for i, (_, row) in enumerate(pts.iterrows()):
        p = row.geometry
        d_axis = float(axis.project(p))
        tan = local_tangent_from_axis(axis, d_axis, half_span_m=tangent_half_span_m)
        if tan is None:
            continue
        dx, dy = tan
        px, py = -dy, dx

        hl = (width_half_length(row.get(fwhm_col, np.nan),
                                k_halfwidth=k_halfwidth, pixel_size=pixel_size)
              if half_length is None else float(half_length))

        raw = LineString([(p.x - px * hl, p.y - py * hl),
                          (p.x + px * hl, p.y + py * hl)])
        clipped = _clip_longest(raw, clip_poly)
        if clipped is None:
            continue

        # Clipping can remove the segment containing the centre, in which case
        # project() silently returns the nearest point on what is left. Check it.
        if clipped.distance(p) > max(1.0, 0.05 * pixel_size):
            continue

        src = row[transect_id_col]
        rows.append({
            transect_id_col: f"{year}__{src}",
            "source_transect_id": src,
            along_valley_col: float(row[along_valley_col]),
            "along_channel_m": d_axis,
            year_col: year,
            "centre_m_on_transect": float(clipped.project(p)),
            "half_length_m": float(hl),
            "tangent_half_span_m": float(tangent_half_span_m),
            "tangent_gap_m": float(gaps[i]) if i < len(gaps) else np.nan,
            "tangent_gap_flag": bool(max_gap_m is not None and i < len(gaps)
                                     and gaps[i] > float(max_gap_m)),
            "geometry": clipped,
        })
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)


def build_width_transects_by_year(position_df, valley_transects_gdf,
                                  clip_poly=None, half_length=None, **kwargs):
    """All year-specific width transects, from the HIGH position detections."""
    points = channel_centres_to_points(position_df, valley_transects_gdf,
                                       require_high=True)
    if points.empty:
        return gpd.GeoDataFrame([], geometry=[], crs=valley_transects_gdf.crs)
    out = [transects_from_channel_centres(points, year=y, half_length=half_length,
                                          clip_poly=clip_poly,
                                          crs=valley_transects_gdf.crs, **kwargs)
           for y in sorted(pd.unique(points["year"]))]
    out = [o for o in out if not o.empty]
    if not out:
        return gpd.GeoDataFrame([], geometry=[], crs=valley_transects_gdf.crs)
    return gpd.GeoDataFrame(pd.concat(out, ignore_index=True),
                            geometry="geometry", crs=valley_transects_gdf.crs)
