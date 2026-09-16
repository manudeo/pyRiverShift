import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import LineString
from scipy.signal import fftconvolve

SENSORS = {
    "PlanetScope": dict(pixel_m=3.0,   psf_factor=1.5, revisit_d=1),
    "Sentinel-2":  dict(pixel_m=10.0,  psf_factor=1.3, revisit_d=5),
    "Landsat":     dict(pixel_m=30.0,  psf_factor=1.2, revisit_d=16),
    "MODIS 500 m": dict(pixel_m=500.0, psf_factor=1.6, revisit_d=1),
}

SAT_K = 2.2          # index saturation with depth

def cross_section(d, W, amplitude, baseline, sat_k=SAT_K):
    h = np.clip(1.0 - (2.0 * np.asarray(d, float) / W) ** 2, 0.0, 1.0)
    return baseline + amplitude * np.tanh(sat_k * h) / np.tanh(sat_k)


def width_truths(W, amplitude, baseline, sat_k=SAT_K, n=20001):
    """The three width definitions, computed from the cross-section itself.

    full        : the constructed water extent, where depth reaches zero
    half_max    : full width at half the peak index above background, the
                  quantity FWHM estimates
    inflection  : distance between the two inflection points of I(d), the
                  quantity physical_width_m estimates
    """
    d = np.linspace(-W, W, n)
    y = cross_section(d, W, amplitude, baseline, sat_k) - baseline
    half = y.max() / 2.0
    above = np.flatnonzero(y >= half)
    w_half = float(d[above[-1]] - d[above[0]]) if above.size else np.nan
    # Inflection = the two points of steepest slope, one on each flank.  Taking
    # sign changes of the second derivative instead picks up numerical flips in
    # the flat tails and returns nonsense at wide channels.
    g = np.gradient(y, d)
    left, right = d < 0, d > 0
    w_infl = float(d[right][np.argmin(g[right])] - d[left][np.argmax(g[left])])
    return dict(full=float(W), half_max=w_half, inflection=w_infl)


def observed_width_truths(W, pixel_m, psf_factor, amplitude, baseline,
                          fine_m=None, sat_k=SAT_K):
    """What a perfect, noise-free measurement at this sensor would return.

    The scene truths above are properties of the river.  This is what the river
    looks like after the optical PSF and detector integration, which is what
    FWHM and the inflection width actually estimate.  Comparing the estimator
    against the scene truth alone would charge it for the sensor's blurring;
    comparing against both separates the two.
    """
    ps = psf_factor * pixel_m / 2.355
    # The window must hold the PSF kernel as well as the channel, or the
    # convolution silently returns an array of the wrong length at coarse pixels.
    fine_m = max(0.25, min(W, pixel_m) / 40.0) if fine_m is None else fine_m
    span = max(3.0 * W, 6.0 * ps + 3.0 * pixel_m)
    d = np.arange(-span, span + fine_m, fine_m)
    y = cross_section(d, W, amplitude, baseline, sat_k)
    kx = np.arange(-4 * ps, 4 * ps + fine_m, fine_m)
    kp = np.exp(-0.5 * (kx / ps) ** 2); kp /= kp.sum()
    y = np.convolve(y, kp, mode="same")
    nb = max(int(round(pixel_m / fine_m)), 1)
    y = np.convolve(y, np.ones(nb) / nb, mode="same")
    tail = np.abs(d) > max(2.0 * W, span * 0.6)
    y = y - (np.median(y[tail]) if tail.any() else np.median(y))
    half = y.max() / 2.0
    a = np.flatnonzero(y >= half)
    w_half = float(d[a[-1]] - d[a[0]]) if a.size else np.nan
    g = np.gradient(y, d)
    left, right = d < 0, d > 0
    w_infl = float(d[right][np.argmin(g[right])] - d[left][np.argmax(g[left])])
    return dict(fwhm_expected=w_half, inflection_expected=w_infl)


def valley_centreline(length_m, curvature_amp=0.0, curvature_lambda=8000.0,
                      x0=0.0, ds=25.0):
    """Fixed valley centreline, its arc-length parameter and its unit normals."""
    s = np.arange(0.0, length_m + ds, ds)
    vx = x0 + curvature_amp * np.sin(2 * np.pi * s / curvature_lambda)
    vy = s.copy()
    tx, ty = np.gradient(vx, s), np.gradient(vy, s)
    tn = np.hypot(tx, ty)
    nx, ny = -ty / tn, tx / tn          # left-hand unit normal
    return dict(s=s, vx=vx, vy=vy, nx=nx, ny=ny)


def sway(s, t_yr, harmonics=((180.0, 4000.0, 0.40), (90.0, 1700.0, 2.10)),
         rate_harmonics=((4.5, 4000.0, 0.95), (2.5, 1700.0, 3.40))):
    """Signed offset of the channel from the valley centreline, in metres.

    The static term sets the planform; the growing term makes the offset change
    linearly with time at a rate that varies along the valley, so different
    transects have different true migration rates, of both signs, with near-zero
    rates where the growing term crosses zero.  This mirrors the alternating-bend
    pattern of Figure 3b rather than translating the whole channel rigidly.
    """
    base = sum(a * np.sin(2 * np.pi * s / L + p) for a, L, p in harmonics)
    rate = sum(a * np.sin(2 * np.pi * s / L + p) for a, L, p in rate_harmonics)
    return base + rate * float(t_yr), rate


def build_2d_scene(vc, t_yr, *, width_m, pixel_m, psf_factor,
                   amplitude, baseline, background_sd, noise_sd,
                   half_width_m, fine_m, rng, sway_kwargs=None):
    """One epoch of the synthetic reach, from skeleton to sampled raster."""
    sway_kwargs = sway_kwargs or {}
    off, _ = sway(vc["s"], t_yr, **sway_kwargs)
    px = vc["vx"] + vc["nx"] * off
    py = vc["vy"] + vc["ny"] * off

    x_min, x_max = vc["vx"].min() - half_width_m, vc["vx"].max() + half_width_m
    y_min, y_max = vc["vy"].min(), vc["vy"].max()
    nx = int((x_max - x_min) / fine_m); ny = int((y_max - y_min) / fine_m)
    xf = x_min + (np.arange(nx) + 0.5) * fine_m
    yf = y_min + (np.arange(ny) + 0.5) * fine_m

    skel = np.zeros((ny, nx), dtype=bool)
    ii = np.clip(((px - x_min) / fine_m).astype(int), 0, nx - 1)
    jj = np.clip(((py - y_min) / fine_m).astype(int), 0, ny - 1)
    skel[jj, ii] = True
    d = distance_transform_edt(~skel, sampling=fine_m)

    img = cross_section(d, width_m, amplitude, baseline)

    if background_sd > 0:                      # correlated floodplain texture
        bg = gaussian_filter(rng.normal(0, 1, (ny, nx)), 300.0 / fine_m)
        img = img + background_sd * bg / (bg.std() + 1e-12)

    img = gaussian_filter(img, (psf_factor * pixel_m / 2.355) / fine_m)   # optical PSF
    k = max(int(round(pixel_m / fine_m)), 1)                              # detector
    ny2, nx2 = img.shape[0] // k, img.shape[1] // k
    obs = img[:ny2 * k, :nx2 * k].reshape(ny2, k, nx2, k).mean(axis=(1, 3))
    obs = obs + rng.normal(0, noise_sd, obs.shape)

    xs = x_min + (np.arange(nx2) + 0.5) * pixel_m
    ys = y_min + (np.arange(ny2) + 0.5) * pixel_m
    return obs, xs, ys, LineString(np.column_stack([px, py]))



def wetness_profile(x_m, centre_m, width_m, sensor, *, kind="graded",
                    amplitude=0.90, baseline=-0.45, shape_p=2.0, asym=0.0,
                    background_sd=0.06, background_corr_m=None,
                    noise_sd=0.02, rng=None,
                    extra=None, veg_margin=None, bg_slope=0.0):
    """
    Forward model of a wetness-index transect, from scene to sample.

    kind = "graded"  : continuous wetness cross-section, the physical case.
                       Index grades with depth and saturation, so the scene
                       signal is peaked before any PSF is applied.  shape_p
                       controls peakedness: 1 cusped, 2 Gaussian, 8 flat-topped,
                       20 effectively a top-hat.
    kind = "tophat"  : binary water, the cross-section of a thresholded mask.
                       Included so the alternative the reviewers propose is
                       tested rather than assumed.

    veg_margin = (width_m, index_level): a band of wet vegetation or saturated
    soil flanking the channel, at an index level between water and dry
    floodplain.  This is what defeats a fixed threshold; see B3.

    bg_slope: linear background gradient in index units per km, for the
    sloping-floodplain scenario in C2.

    Chain: cross-section, floodplain background, optical PSF, square-detector
    integration, sampling at the transect grid, radiometric noise.
    """
    rng = rng or np.random.default_rng()
    pix   = SENSORS[sensor]["pixel_m"]
    psf_f = SENSORS[sensor]["psf_factor"]
    x_m = np.asarray(x_m, float)
    fine = max(pix / 20.0, 0.25)
    pad  = 6.0 * psf_f * pix + 3.0 * pix
    xf   = np.arange(x_m[0] - pad, x_m[-1] + pad + fine, fine)

    def _core(c, w, amp, p):
        a_l = max((w / 2.0) * (1.0 + asym), 1e-9)
        a_r = max((w / 2.0) * (1.0 - asym), 1e-9)
        d = xf - c
        a = np.where(d < 0, a_l, a_r)
        if kind == "tophat":
            return amp * (np.abs(d) <= w / 2.0).astype(float)
        return amp * np.exp(-np.power(np.abs(d) / a, p))

    sig = baseline + _core(centre_m, width_m, amplitude, shape_p)

    if veg_margin is not None:
        vw, vlevel = veg_margin
        band = (np.abs(xf - centre_m) > width_m / 2.0) & \
               (np.abs(xf - centre_m) <= width_m / 2.0 + vw)
        sig = np.where(band, np.maximum(sig, baseline + vlevel), sig)

    if extra is not None:
        off, w2, a2 = extra
        sig = sig + _core(centre_m + off, w2, a2, shape_p)

    if bg_slope != 0.0:                      # index units per km
        sig = sig + bg_slope * (xf - xf.mean()) / 1000.0

    if background_sd > 0:
        g = rng.normal(0.0, 1.0, xf.size)
        L = (max(width_m * 2.0, 10.0 * pix) if background_corr_m is None
             else float(background_corr_m))
        kx = np.arange(-3 * L, 3 * L + fine, fine)
        kb = np.exp(-0.5 * (kx / L) ** 2); kb /= np.sqrt((kb ** 2).sum())
        sig = sig + background_sd * fftconvolve(g, kb, mode="same")

    ps = psf_f * pix / 2.355
    kx = np.arange(-4 * ps, 4 * ps + fine, fine)
    kp = np.exp(-0.5 * (kx / ps) ** 2); kp /= kp.sum()
    sig = fftconvolve(sig, kp, mode="same")

    nb = max(int(round(pix / fine)), 1)
    sig = fftconvolve(sig, np.ones(nb) / nb, mode="same")

    prof = np.interp(x_m, xf, sig)
    return prof + rng.normal(0.0, noise_sd, prof.size) if noise_sd > 0 else prof


