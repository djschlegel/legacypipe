"""The sky of an LSSTCam exposure, fitted over the whole focal plane together with the light of bright stars.

    python -m legacypipe.forward.fp_sky --psf-run RUN [--run RUN] [--nproc N] VISIT ...      ->  $FORWARD_CALIB_DIR/lsstcam/<run>/sky/<night>/sky-<visit>.fits

Units: electrons per pixel after gain, linearity and flat field (the images as Rubin delivers them, without their flux scale).  Rubin subtracted a polynomial of order 6 from
every CCD; it is stored with the image and is added back first, so that the light of halos that went into it returns.  What is then fitted, in bins of 128 x 128 pixels:

    sky = LEVEL x [ PATTERN(set of flats) x polynomial of order 8 over the focal plane + 4 templates ] + light scattered by clouds + smooth rest

  halos of stars   taken out with the PSF file of the exposure (wing, static halo, gray part), for Gaia stars G < 15 up to 2.2 deg from the field center, with the
                   bright stars that Gaia does not have.  The brightness of the stars of G < 9 and of the variable stars of G < 12 is fitted together with the sky
                   (fp_starflux.py), also of those that lie off the CCDs; for the others it is that of Gaia
  PATTERN, TEMPLATE  from static/sky-v2/sky-templates-<band>.fits.  They belong to the flats that the images were divided by: the set is found by the name of the flat in the header of the
                   image, and an unknown flat is an error
  clouds           light of all those stars times c (1 + (r / x0)^2)^-1.24, x0 and c fitted (0 where the fit does not get better).  It is so wide that it cannot be told from
                   sky near one star.  It replaces the cloud light of the PSF file (CLDAMP): with a sky file, that is not to be subtracted
  smooth rest      what the templates leave, averaged with a Gaussian of 8 mm (2.7 arcmin) sigma over the focal plane (4 mm where the sky has finer streaks), CCD borders ignored, outliers and the surroundings of stars left out

The file has everything a reader needs:
  DELTA   [nJy per pixel] what to add to the pixels of the visit image as delivered, to have our sky subtracted in place of Rubin's, and the halos of all stars beyond 90 to 150 arcsec from
          the star, without their spikes (far_weight); nodes every 1/64 of the CCD, first and last pixel included
  SKY     [electron per pixel] our sky with the light of clouds, at the centers of the bins; CLOUD: the part made by clouds
  REST    [electron per pixel] the smooth rest, part of SKY
  RESID   [electron per pixel] medians of the bins less halos and SKY; NaN where nothing was measured
  CCDS    CCDNAME; X0, Y0 [mm] focal-plane position of bin (0, 0); NJYPERE flux scale (median); RESMED, RESRMS [electron]; FGOOD share of bins used
  COEF    the fitted numbers
  STARS   brightness of the stars that were fitted, over that from Gaia (RATIO); Tractor multiplies the halos near these stars with it
Only numpy, scipy, astropy and fitsio."""
import os, sys, io, json, argparse, numpy as np
from contextlib import contextmanager
from legacypipe.forward import fppaths, fp_starflux
BIN, NB, FINE, NODES = 128, 31, 8, 65
GMAX, RMAX_STARS = 15., 2.25              # stars whose halos are taken out; [deg] distance from the field center
PW = 1.24                                 # slope of the light scattered by clouds
X0S = np.array([70., 100, 140, 190, 250, 320, 410, 520, 660, 850, 1100])      # [arcsec] scales tried
FAR = (90., 150.)                         # [arcsec] beyond these radii the light of halos is in the sky file (it is smooth there, and stars far outside a brick are included)
X0MAX = 800.                              # [arcsec] a wider halo cannot be told from sky, and the smooth rest describes it
SMOOTH, FINER, PRIOR = 8., 4., 6.                    # [mm] sigma of the smooth rest, and that for skies with finer structure (thin streaks of cloud); bins that pull it to zero
HALOMAX = 0.04                            # bins where the halos are more than this share of the sky are not used in the fit
def templates_file(band): return fppaths.static('lsstcam', 'sky-v2', 'sky-templates-%s.fits' % band)      # those of "sky" have nothing in the partly vignetted corners: they are for files made before 2026-12-30

# ---- the image as delivered, and back to the full sky
class Part(io.RawIOBase):
    """A member of a stored zip (or a whole file) as a file of its own, read where needed only."""
    def __init__(self, fn, off, size): self.f = open(fn, 'rb'); self.o, self.n, self.p = off, size, 0
    def readable(self): return True
    def seekable(self): return True
    def seek(self, k, w=0): self.p = (0, self.p, self.n)[w] + k; return self.p
    def tell(self): return self.p
    def readinto(self, b): self.f.seek(self.o + self.p); q = self.f.read(min(len(b), max(self.n - self.p, 0))); b[:len(q)] = q; self.p += len(q); return len(q)
    def close(self): self.f.close(); super().close()
def field(o, y, x):
    """A bounded field of the JSON tree of a visit image on the grid of pixel coordinates y, x (0-indexed)."""
    t = o.get('field_type')
    if t == 'CHEBYSHEV':
        b = o['bounds']; u = lambda v, q: 2. * (v + .5 - b[q]['start']) / (b[q]['stop'] - b[q]['start']) - 1.; return np.polynomial.chebyshev.chebgrid2d(u(y, 'y'), u(x, 'x'), np.array(o['coefficients']['data'], float))
    if 'operands' in o: P = [field(q, y, x) for q in o['operands']]; return np.sum(P, 0) if t == 'SUM' else np.prod(P, 0)
    raise ValueError('field type %s' % t)
MEASURED = ('PARTLY_VIGNETTED',)          # mask planes whose pixels are measured nevertheless: the outermost corners, more than 320 mm (1.78 deg) from the axis; the bricks use them too
LIGHT = MEASURED + ('DETECTED', 'NOT_DEBLENDED', 'SPIKE')          # planes that do not matter for the light around a bright star: all of it is detected as one source
def flagged(m, h, keep=MEASURED):
    """Pixels flagged in any mask plane but those of keep; m: mask as stored (one integer per pixel, or bytes on a last axis), h: its header."""
    num = [int(k[4:]) for k in h if k.startswith('MSKN') and str(h[k]).strip() in keep]
    if m.ndim == 3: m = m.copy(); [np.bitwise_and(m[..., p // 8], np.array(255 ^ (1 << p % 8), m.dtype), out=m[..., p // 8]) for p in num if p // 8 < m.shape[-1]]; return m.any(-1)
    k = 0
    for p in num: k |= 1 << p
    return (m & np.array(~k, np.int64)) != 0
class Delivered(object):
    """IMAGE [nJy], MASK (True: flagged for any reason but partly vignetted, detected sources included), scale(y, x) [nJy per electron], poly(y, x) [electron]: the sky that Rubin subtracted; flat: name of its flat."""
    def __init__(self, entry, pixels=True):
        from astropy.io import fits
        F = fits.open(io.BufferedReader(Part(*entry), 1 << 20), lazy_load_hdus=True); h0 = F[0].header
        if pixels: self.img = np.ascontiguousarray(np.asarray(F['IMAGE'].data, np.float32)); m = np.asarray(F['MASK'].data); self.bad, self.badlight = flagged(m, F['MASK'].header), flagged(m, F['MASK'].header, LIGHT)
        h1 = F['IMAGE'].header; self.cal = {k.replace('LSST CALIB RUN ', ''): str(h[k]) for h in (h0, h1) for k in h if 'CALIB RUN' in k}; self.flat = self.cal.get('FLAT', '')
        J = json.loads(bytes(F['JSON'].data['JSON'][0]).decode()); self.shape = tuple(J['image']['data']['value']['shape']); self.scale = lambda y, x: field(J['photometric_scaling'], y, x); self.poly = lambda y, x: np.sum([field(q, y, x) for q in J['backgrounds']['fields']['subtracted']['operands']], 0); F.close()
def medians(I, bad, b, need=.5):
    """Medians of the good pixels in b x b bins; NaN with less than `need` of them."""
    h, w = I.shape[0] // b, I.shape[1] // b; A = np.where(bad | ~np.isfinite(I), np.inf, I)[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, b * b); A.sort(-1); n = np.isfinite(A).sum(-1); g = lambda k: np.take_along_axis(A, np.clip(k, 0, b * b - 1)[..., None], -1)[..., 0]; return np.where(n >= max(need * b * b, 1), .5 * (g((n - 1) // 2) + g(n // 2)), np.nan)

# ---- stars
def _tan(ra, de, r0, d0):
    a = np.deg2rad(np.asarray(ra) - r0); d = np.deg2rad(de); e = np.deg2rad(d0); q = np.sin(e) * np.sin(d) + np.cos(e) * np.cos(d) * np.cos(a); s = np.rad2deg(3600.); return s * np.cos(d) * np.sin(a) / q, s * (np.cos(e) * np.sin(d) - np.sin(e) * np.cos(d) * np.cos(a)) / q
def stars(cal, mjd):
    """RA, Dec at the epoch, G, BP-RP, flux [nJy] within 3.5 arcsec, position [arcsec] from the boresight, source_id, rms [mag] in the filter (variable stars; else 0): Gaia, with the
    bright stars that it lacks from legacypipe.gaiabright; for a Gaia release without such a file from Tycho-2, where Gaia has no star."""
    import healpy as hp; from legacypipe.forward import fp_distort; from legacypipe.halos import tycho_gaia; from legacypipe.gaiabright import bright_star_file, scatter
    r0, d0 = cal.outbore; keep = fp_distort.gaia_astrom_ok; fp_distort.gaia_astrom_ok = lambda a, *k: np.ones(len(a), bool)      # light, not astrometry: every star counts
    try: g = [fp_distort.gaia_read_pix(int(p), ['SOURCE_ID', 'RA', 'DEC', 'PMRA', 'PMDEC', 'PARALLAX', 'REF_EPOCH', 'PHOT_G_MEAN_MAG', 'BP_RP'], GMAX) for p in hp.query_disc(32, hp.ang2vec(r0, d0, lonlat=True), np.deg2rad(RMAX_STARS), inclusive=True, nest=True)]
    finally: fp_distort.gaia_astrom_ok = keep
    c = lambda k: np.concatenate([np.array(t[k], float) for t in g]); z = lambda k: np.nan_to_num(c(k)); ra, de = fp_distort.gaia_epoch(c('RA'), c('DEC'), z('PMRA'), z('PMDEC'), z('PARALLAX'), c('REF_EPOCH'), mjd); G, col = c('PHOT_G_MEAN_MAG'), c('BP_RP'); sid = np.concatenate([np.array(t['SOURCE_ID'], np.int64) for t in g]); d = os.environ.get('TYCHO2_KD_DIR', ''); n = 0
    if d and os.path.exists(d + '/tycho2.kd.fits') and bright_star_file(fp_distort.gaia_release()[2:]) is None:
        import fitsio
        T = fitsio.FITS(d + '/tycho2.kd.fits')[1]; T = T[T.where('MAG_VT > 0 && MAG_VT < 9 && DEC > %f && DEC < %f' % (d0 - RMAX_STARS, d0 + RMAX_STARS))]; T = T[np.hypot(((T['RA'] - r0 + 180) % 360 - 180) * np.cos(np.deg2rad(d0)), T['DEC'] - d0) < RMAX_STARS]
        b = G < 10.; near = np.array([np.any(np.hypot((ra[b] - t['RA']) * np.cos(np.deg2rad(t['DEC'])), de[b] - t['DEC']) * 3600 < 8.) for t in T], bool); T = T[~near]; n = len(T)
        if n: g_, c_ = tycho_gaia(T['MAG_VT'].astype(float), T['MAG_BT'].astype(float)); ra, de, G, col = np.append(ra, T['RA']), np.append(de, T['DEC']), np.append(G, g_), np.append(col, c_); sid = np.append(sid, np.zeros(n, np.int64))
    k = G < GMAX; ra, de, G, col, sid = ra[k], de[k], G[k], col[k], sid[k]; sc = scatter(sid, fp_distort.gaia_release()[2:]); f = 3631. * cal.outstat.gaia_flux(G, col); f[~np.isfinite(f)] = 0.; x, y = _tan(ra, de, r0, d0); return dict(ra=ra, dec=de, G=G, col=col, flux=f, x=x, y=y, id=sid, sg=sc[:, 0], scatter=fp_starflux.scatter_in(cal.band, *sc.T), ntycho=n)
def reach(G): return np.where(G < 5, 2700., np.where(G < 6.5, 1500., np.where(G < 8, 900., np.where(G < 11, 400., 150.))))
def far_weight(r):
    """Share of the light of a halo at r [arcsec] that the sky file takes out; the rest, and the spikes at every distance, are left to the reader (halos.forward_halo_model)."""
    t = np.clip((np.asarray(r, float) - FAR[0]) / (FAR[1] - FAR[0]), 0., 1.); return t * t * (3. - 2. * t)
@contextmanager
def halos_alone(cal, spikes=True):
    """Within it cal.wings() is without the light of clouds that is in the PSF file (that of the sky file takes its place), and if wanted without the spikes."""
    o = cal.outstat; ex = o.exp; o.exp, o.spikeless = None if ex is None else (ex[0], ex[1], 0.) + tuple(ex[3:]), not spikes
    try: yield
    finally: o.exp, o.spikeless = ex, False
def halo_map(cal, n, S, shape, gy, gx, rin=5., far=False, each=None):
    """Light of the halos on one CCD [nJy per pixel] at pixels gy, gx (increasing), without the light of clouds, and the distance to the stars in units of a radius that grows with brightness.
    far: only the part that far_weight gives to the sky file, without spikes.  each: indices of stars that are not added up but returned one by one, {index: (rows, columns, light)}."""
    one = {}; alone = set() if each is None else set(int(i) for i in each)
    h, w = shape; H = np.zeros((len(gy), len(gx))); near = np.full(H.shape, 1e9, np.float32); rin = FAR[0] if far else rin
    with halos_alone(cal, spikes=not far):
        _, _, r0, d0, _ = cal.pixel_geometry(n, w / 2., h / 2.); cx, cy = _tan(r0, d0, *cal.outbore); lim = reach(S['G'])
        for i in np.flatnonzero(np.hypot(S['x'] - cx, S['y'] - cy) < lim + 600.):
            x, y = cal.radec2pix(n, S['ra'][i], S['dec'][i]); l = lim[i] / cal.pix
            if not np.isfinite(x + y): continue
            j, k = slice(*np.searchsorted(gx, [x - l, x + l])), slice(*np.searchsorted(gy, [y - l, y + l])); dx, dy = np.meshgrid(gx[j] - x, gy[k] - y); r = np.hypot(dx, dy) * cal.pix
            if S['G'][i] < 13.5 and r.size: near[k, j] = np.minimum(near[k, j], r / (12. * 10 ** (.08 * (12. - min(S['G'][i], 12.)))))
            q = (r < lim[i]) & (r > rin)
            if not q.any(): continue
            if int(i) in alone: A = np.zeros(r.shape, np.float32); one[int(i)] = (k, j, A)
            else: A = H[k, j]
            v = cal.wings(n, min(max(x, 0.), w - 1.), min(max(y, 0.), h - 1.), dx[q], dy[q], bprp=S['col'][i], own=-.5 <= x < w - .5 and -.5 <= y < h - .5, rho=np.hypot(S['x'][i], S['y'][i]) / 3600.); A[q] += S['flux'][i] * np.where(np.isfinite(v), v, 0.) * np.clip((lim[i] - r[q]) / (.2 * lim[i]), 0., 1.) * (far_weight(r[q]) if far else 1.)
    return (H, near) if each is None else (H, near, one)
class CloudLight(object):
    """Light of the stars spread by (1 + (r / x0)^2)^-PW [flux unit of the stars per arcsec^2 at strength 1], by Fourier transforms on a grid of 12 arcsec."""
    def __init__(self, x, y, f, cell=12., half=11000.):
        self.c, self.h = cell, half; n = self.n = int(2 * half / cell); A = np.zeros((n, n)); u, v = (np.asarray(x) + half) / cell - .5, (np.asarray(y) + half) / cell - .5; i, j = np.floor(u).astype(int), np.floor(v).astype(int); ok = (i >= 0) & (j >= 0) & (i < n - 1) & (j < n - 1); i, j, a, b, f = i[ok], j[ok], (u - i)[ok], (v - j)[ok], np.asarray(f)[ok]
        for di, dj, q in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)), (0, 1, (1 - a) * b), (1, 1, a * b)): np.add.at(A, (j + dj, i + di), f * q)
        self.F = np.fft.rfft2(A, (2 * n, 2 * n)); t = np.minimum(np.arange(2 * n), 2 * n - np.arange(2 * n)) * cell; self.r2 = t[:, None] ** 2 + t[None] ** 2
    def __call__(self, x0, X, Y):
        from scipy.ndimage import map_coordinates
        K = np.where(self.r2 < 9000. ** 2, (1. + self.r2 / x0 ** 2) ** -PW, 0.); M = np.fft.irfft2(self.F * np.fft.rfft2(K), (2 * self.n, 2 * self.n))[:self.n, :self.n]; return map_coordinates(M, [(np.asarray(Y) + self.h) / self.c - .5, (np.asarray(X) + self.h) / self.c - .5], order=3)

# ---- one exposure
def _ccd(n):
    from legacypipe.forward import pixel_masks
    cal, im, S, v, tg = _G; D = Delivered(im[n]); h, w = D.shape; own = pixel_masks.zero_weight(v, n)
    if own is not None: D.bad |= own; D.badlight |= own                             # tracks of satellites, bars of stray light
    gy, gx = [(np.arange(k // FINE) + .5) * FINE - .5 for k in (h, w)]; H, near, one = halo_map(cal, n, S, (h, w), gy, gx, each=tg); sc = D.scale(gy, gx); R = (medians(D.img, D.bad, FINE) - H) / sc; R[near < .6] = np.nan; m = NB * BIN // FINE; k = BIN // FINE; poly = D.poly(gy, gx)
    def blocks(A, fill): B = np.full((m, m), fill, float); q = A[:m, :m]; B[:q.shape[0], :q.shape[1]] = q; return B.reshape(NB, k, NB, k).transpose(0, 2, 1, 3).reshape(NB, NB, -1)
    T = blocks(R + poly, np.nan); fr = np.isfinite(T).mean(-1); C = np.nanmedian(T, -1); C[fr < .1] = np.nan; b = (np.arange(NB) + .5) * BIN - .5
    geo = np.array([[cal.pixel_geometry(n, x, y)[2:4] for x in b[::5]] for y in b[::5]]); X, Y = _tan(geo[..., 0], geo[..., 1], *cal.outbore); from scipy.interpolate import RectBivariateSpline as RS; up = lambda A: RS(b[::5], b[::5], A, kx=3, ky=3)(b, b)
    ny, nx = np.linspace(0, h - 1, NODES), np.linspace(0, w - 1, NODES); far, _, onefar = halo_map(cal, n, S, (h, w), ny, nx, far=True, each=tg)
    # stars whose brightness is fitted: their light in the bins; and for those on the CCD or beside it, the image around them
    st = []; L = None; full = {}
    for i, (k_, j_, A) in one.items(): F = np.zeros(H.shape, np.float32); F[k_, j_] = A; full[i] = F / sc
    for i, F in full.items():
        x, y = cal.radec2pix(n, S['ra'][i], S['dec'][i]); d = float(np.hypot(max(-x, x - w + 1, 0.), max(-y, y - h + 1, 0.)) * cal.pix); hb = np.median(blocks(F, 0.), -1).ravel(); q = np.flatnonzero(hb > 0); W = far_weight(np.hypot(*np.meshgrid(b - x, b - y)) * cal.pix).ravel()[q]; cut = None
        if d < (fp_starflux.BESIDE if cal.band != 'y' else 1e-3):
            if L is None: L = (medians(D.img, D.badlight, FINE) - H) / sc + poly
            l = fp_starflux.RNEAR / cal.pix; j_, k_ = slice(*np.searchsorted(gx, [x - l, x + l])), slice(*np.searchsorted(gy, [y - l, y + l])); dx, dy = np.meshgrid(gx[j_] - x, gy[k_] - y); r = np.hypot(dx, dy) * cal.pix; g = (r > 6.) & (r < fp_starflux.RNEAR)
            if g.any():
                with halos_alone(cal, spikes=False): M = np.zeros(r.shape); M[g] = S['flux'][i] * cal.wings(n, min(max(x, 0.), w - 1.), min(max(y, 0.), h - 1.), dx[g], dy[g], bprp=S['col'][i], own=d == 0, rho=np.hypot(S['x'][i], S['y'][i]) / 3600.) / sc[k_, j_][g]
                t = np.where(F[k_, j_] - M > .12 * M, np.nan, L[k_, j_]); cut = dict(T=t.astype(np.float32), M=M.astype(np.float32), r=r.astype(np.float32), az=np.arctan2(dy, dx).astype(np.float32), gy=gy[k_], gx=gx[j_], others={o: full[o][k_, j_].astype(np.float32) for o in full if o != i and full[o][k_, j_].max() > 1e-4 * np.nanmedian(C)})
        fa = onefar.get(i); st.append(dict(i=i, d=d, q=q, h=hb[q].astype(np.float32), W=W.astype(np.float32), far=fa, cut=cut))
    return dict(n=n, C=C, fr=fr, near=np.median(blocks(near, 1e9), -1), H=np.median(blocks(H / sc, 0.), -1), X=up(X), Y=up(Y), sc=float(np.median(sc)), scn=D.scale(ny, nx), polyn=D.poly(ny, nx), far=far, shape=(h, w), flat=D.flat, cal=D.cal, stars=st)
def _safe(n):
    try: return _ccd(n)
    except Exception as e: return dict(n=n, error=repr(e)[:200])
def robust(M, y, it=8, cut=4.):
    w = np.isfinite(y); nrm = np.sqrt((M ** 2).mean(1)); M = M / nrm[:, None]
    for _ in range(it): A = M[:, w]; H = A @ A.T; p = np.linalg.solve(H + 1e-10 * np.trace(H) / len(H) * np.eye(len(H)), A @ y[w]); e = y - p @ M; s = 1.4826 * np.nanmedian(np.abs(e[w])); w = np.abs(e) < cut * s
    return p / nrm, e, s
CORR = 4.                                 # errors of the brightness of stars from the bins are this much larger than for independent bins: what is left of the sky is patchy
SEEN = 20.                                # a star off the CCDs is fitted if its light in the brightest bin is this often the scatter of the bins
FARERR = .08                              # relative error of the light far from a star for a given brightness of the star: shape of the halo beyond the rings
class StarFit(object):
    """Brightness of stars together with the sky: y = p B + sum_i (a_i n_i + f_i h_i), in bins, in units of the level of the sky.  n_i, h_i: light of star i near it and far from it (far_weight);
    a_i: its brightness, from the rings around it; f_i: the same as the light far from it has it.  For a star without rings all light belongs to h_i, and a_i = f_i.  p0, e0: prior of the
    brightness and its error; fixed: stars that are not fitted."""
    def __init__(self, N, near, far, p0, e0, fixed, cap=8.):
        from scipy.sparse import csr_matrix
        self.K = K = len(p0); mk = lambda P: csr_matrix((np.concatenate([q[2] for q in P]), (np.concatenate([q[0] for q in P]), np.concatenate([q[1] for q in P]))), (K, N)) if P else csr_matrix((K, N)); self.N, self.X = mk(near), mk(far); self.p0, self.e0, self.fixed, self.cap = [np.asarray(x) for x in (p0, e0, fixed, cap)]; self.rings = np.full((K, 2), np.nan); self.a, self.f = self.p0.copy(), self.p0.copy(); self.ea, self.ef = self.e0.copy(), self.e0.copy()
    def light(self): return self.X.T @ self.f + self.N.T @ self.a
    def use_rings(self):
        """Brightness near the stars: prior and rings together."""
        ok = np.isfinite(self.rings[:, 0]) & fp_starflux.plausible(*np.nan_to_num(self.rings, nan=1.).T, self.p0, self.e0, self.cap); self.a, self.ea = fp_starflux.combine(self.rings[:, 0], np.where(ok, self.rings[:, 1], np.inf), self.p0, self.e0)
    def fit(self, B, y, it=8, cut=4.):
        """Sky coefficients p, residuals, their scatter; sets f.  Bins with much light of stars have a larger error (shape of the halo)."""
        self.use_rings(); ok = np.isfinite(y); nrm = np.sqrt((B ** 2).mean(1)); B = B / nrm[:, None]; nb = len(B); t0 = self.N.T @ self.a; y_ = np.where(ok, y, 0.) - t0; w = ok.astype(float); s = 1e-3; m = self.a; e2 = np.where(self.fixed, 1e-8, self.ea ** 2 + (FARERR * m) ** 2); odd = np.zeros(self.K, bool)
        for i in range(it):
            if i == it // 2: odd = ~fp_starflux.plausible(f, 0., m, np.sqrt(e2), self.cap) & ~self.fixed; e2 = np.where(odd, 1e-8, e2)          # light that is not that of the star
            A = (B * w) @ B.T; A += 1e-10 * np.trace(A) / nb * np.eye(nb); Xw = self.X.multiply(w[None]).tocsr(); AX = (Xw @ B.T).T; XX = (Xw @ self.X.T).toarray(); P = (s * CORR) ** 2 / e2; N = np.block([[A, AX], [AX.T, XX + np.diag(P)]]); q = np.linalg.solve(N, np.concatenate([B @ (w * y_), Xw @ y_ + P * m])); p, f = q[:nb], q[nb:]; t = self.X.T @ f; r = y_ - p @ B - t; t = np.abs(t) + np.abs(t0)
            s = 1.4826 * np.median(np.abs(r[ok & (t < 1e-3)])); v = 1. + (fp_starflux.SHAPE * t / s) ** 2; w = (ok & (np.abs(r) < cut * s * np.sqrt(v))) / v
        self.f = np.maximum(f, .005); self.ef = np.where(self.fixed | odd, self.ea, np.sqrt(np.maximum(np.diag(np.linalg.inv(N))[nb:], 0.)) * s * CORR); k = ~np.isfinite(self.rings[:, 0]); self.a = np.where(k, self.f, self.a); self.ea = np.where(k, self.ef, self.ea); return p / nrm, np.where(ok, r, np.nan), s
def polynomial(X, Y, d): return np.array([X ** i * Y ** j for i in range(d + 1) for j in range(d + 1 - i)]).reshape(-1, X.size)
class Templates(object):
    def __init__(self, fn, flat=None, names=None):
        from astropy.io import fits
        with fits.open(fn) as F:
            self.h = F[0].header; self.name = [str(x).strip() for x in F['CCDS'].data['CCDNAME']]; T = F['SETS'].data; s = [i for i, r in enumerate(T) if flat is None or flat in str(r['FLAT'])]
            if len(s) != 1: raise RuntimeError('%s has no pattern for the flat %s: make templates for it' % (fn, flat))
            self.set = int(T['SET'][s[0]]); P = F['PATTERN'].data[s[0]].astype(float); T_ = F['TEMPLATE'].data.astype(float); x0, y0 = F['CCDS'].data['X0'], F['CCDS'].data['Y0']
        d = np.arange(NB) * BIN * .01; self.x0, self.y0 = x0, y0; self.Xmm = (x0[:, None, None] + d[None, None, :]) * np.ones((1, NB, 1)); self.Ymm = (y0[:, None, None] + d[None, :, None]) * np.ones((1, 1, NB)); self.P, self.T = _fill(P), np.array([_fill(t) for t in T_]); self.order = int(self.h['ORDER'])
    def basis(self): n = self.P.size; u = float(self.h['XYUNIT']); return np.concatenate([polynomial(self.Xmm / u, self.Ymm / u, self.order) * self.P.ravel(), self.T.reshape(len(self.T), n)])
def _fill(A):
    """Bins without a value get that of the nearest bin of the same CCD."""
    from scipy.ndimage import distance_transform_edt
    A = A.copy()
    for a in A:
        b = ~np.isfinite(a)
        if b.any() and not b.all(): i = distance_transform_edt(b, return_distances=False, return_indices=True); a[:] = a[tuple(i)]
    return np.nan_to_num(A, nan=1.)
def smooth(E, X, Y, sig=SMOOTH, prior=PRIOR, cell=1.28):
    """Gaussian average of the finite values of E at focal-plane positions X, Y [mm], drawn to zero where there are few; outliers left out."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    s = 1.4826 * np.nanmedian(np.abs(E)); k = np.abs(E) < 4. * s; i, j = [np.rint((q + 340.) / cell).astype(int) for q in (X, Y)]; n = int(680 / cell); W, V = np.zeros((n, n)), np.zeros((n, n)); np.add.at(W, (j[k], i[k]), 1.); np.add.at(V, (j[k], i[k]), E[k]); a = 2. * np.pi * (sig / cell) ** 2; W, V = [gaussian_filter(q, sig / cell) * a for q in (W, V)]; return map_coordinates(V / (W + prior), [(Y + 340.) / cell, (X + 340.) / cell], order=1)
BRIGHT = 2e5                              # [arcsec^2] stars whose light within 1 arcsec^2 of sky is this often that of the sky and that are off the CCDs: stray light; ten times brighter: on a CCD too
def stray_zone(S, flux, off, X, Y, level):
    """Bins near very bright stars, mostly outside of the field: weight 0 to 1.  Such a star throws light on the CCDs that is not round and has structure of some arcmin: up to 3% of the sky at
    0.2 deg and 0.4% at 0.5 deg from a star of i = 3.3, many times its halo.  level: sky [nJy per arcsec^2]; off: stars farther than BESIDE from a CCD."""
    Z = np.zeros(X.shape)
    for i in np.flatnonzero(flux / level > BRIGHT * np.where(off, 1., 10.)):
        R = min((150. * flux[i] / level) ** .4167, 4500.) * (1. if off[i] else .4); r = np.hypot(X - S['x'][i], Y - S['y'][i]); Z = np.fmax(Z, np.clip((R - r) / (.3 * R), 0., 1.))
    return Z
def smooth_fine(E, X, Y, Z, s, sig=1.5, cell=1.28):
    """Like smooth(), 1.5 mm (30 arcsec) wide, in the bins of weight Z and only where it is significant; outliers are judged against the median of the bins around, not against zero."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    k = np.isfinite(E) & (Z > 0); n = int(680 / cell); i, j = [np.rint((q[k] + 340.) / cell).astype(int) for q in (X, Y)]; W, V = np.zeros((n, n)), np.zeros((n, n)); np.add.at(W, (j, i), 1.); np.add.at(V, (j, i), E[k]); A = np.where(W > 0, V / np.maximum(W, 1), np.nan)
    Q = np.stack([np.roll(A, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)]); m = np.nanmedian(Q, 0) if k.any() else A; d = np.abs(A - m); g = np.isfinite(A) & (d < 4. * s + .5 * np.abs(m)); W, V = [gaussian_filter(np.where(g, q, 0.), sig / cell) for q in (np.ones((n, n)), np.nan_to_num(A))]; F = V / np.maximum(W, 1e-9) * (W > .15)
    F = map_coordinates(F, [(Y + 340.) / cell, (X + 340.) / cell], order=1); return F * Z * np.clip(np.abs(F) / (2. * s) - .5, 0., 1.)
def smoothing(E, X, Y):
    """Width of the smooth rest: the finer one only where it predicts blocks of 4 x 4 bins that were left out clearly better (by a fifth in scatter)."""
    b = np.repeat(np.repeat(np.random.default_rng(1).random((len(E), 8, 8)) < .2, 4, 1), 4, 2)[:, :NB, :NB]; T = np.where(b, np.nan, E); a, c = [np.nanmedian(np.abs((E - smooth(T, X, Y, s))[b])) for s in (SMOOTH, FINER)]; return FINER if c < .8 * a else SMOOTH
def fit(visit, psf_run, nproc=8, templates=None, rest=True, only=None, outer=None, measure=True, curves=None):
    """All numbers of one exposure (dict); see main() for the file.  outer: directory of static files (outer-<band>.fits, halo-exposures.fits) to use for the halos in place of what the PSF file has:
    for a first sky, and the light of clouds, before the PSF is fitted with them.  measure: brightness of the bright and the variable stars from the image (fp_starflux.py); False: from Gaia for all.
    curves: file of the brightness of variable stars as a function of time (default: that of legacypipe, fp_starflux.VariableStars); it decides where the star is not on a CCD."""
    global _G
    from multiprocessing import get_context; from legacypipe.forward import fprender; from scipy.interpolate import RectBivariateSpline as RS
    pf = fppaths.find_product(fppaths.run_dir('lsstcam', psf_run), 'psf', visit); af = fppaths.find_product(fppaths.run_dir('lsstcam', psf_run), 'astrom', visit)
    if pf is None or af is None: raise RuntimeError('no PSF or astrometry file of visit %d in run %s' % (visit, psf_run))
    cal = fprender.Calib(pf, af)
    if outer:
        from legacypipe.forward import fp_outer
        o = fp_outer.Outer(os.path.join(outer, 'outer-%s.fits' % cal.band)); o.spk, o.kern = cal.outstat.spk, cal.outstat.kern; o.exp = fp_outer.exposure_terms(fp_outer.exposure_table(o), visit, cal.band); cal.outstat = o
    im = fppaths.rubin_images(visit); mjd = _mjd(im); S = stars(cal, mjd); tg = np.flatnonzero(fp_starflux.chosen(S['G'], S['sg']) & (S['flux'] > 0)) if measure else np.zeros(0, int); _G = (cal, im, S, visit, tg); names = [n for n in sorted(im) if n in cal.ic and (only is None or n in only)]
    with get_context('fork').Pool(nproc) as p: R = p.map(_safe, names, chunksize=1)
    err = [r for r in R if 'error' in r]; R = {r['n']: r for r in R if 'error' not in r}; flats = set(r['flat'] for r in R.values())
    if len(flats) != 1: raise RuntimeError('visit %d: %d different flats' % (visit, len(flats)))
    T = Templates(templates.replace('{band}', cal.band) if templates else templates_file(cal.band), flats.pop()); new = [n for n in R if n not in T.name]; nan = np.full((NB, NB), np.nan); get = lambda k, d=nan: np.array([R[n][k] if n in R else d for n in T.name]); C, near, H, fr = get('C'), get('near'), get('H'), get('fr'); X, Y = get('X'), get('Y'); sc = get('sc', np.nan); lev = np.nanmedian(C); row = {n: i for i, n in enumerate(T.name)}
    # stars whose brightness is fitted: those with light on a CCD
    near_of = {}; seen_ = {}
    for n, r in R.items():
        for q in r['stars'] if n in row else []: seen_.setdefault(q['i'], []).append((n, q))
    tg = np.array(sorted(seen_), int); num = {i: k for k, i in enumerate(tg)}; first = [min(seen_[i], key=lambda q: q[1]['d']) for i in tg]; dist = np.array([q['d'] for _, q in first]); near_, far_ = [], []
    for i in tg:
        own = any(q['cut'] is not None for _, q in seen_[i])          # with rings around it
        for n, q in seen_[i]:
            if not len(q['q']): continue
            x = (np.full(len(q['q']), num[i]), row[n] * NB * NB + q['q']); far_.append(x + (q['h'] * (q['W'] if own else 1.) / lev,))
            if own: near_.append(x + (q['h'] * (1. - q['W']) / lev,))
    p0 = 10. ** (-.4 * fp_starflux.red('lsstcam', cal.band, S['col'][tg])); e0 = p0 * fp_starflux.prior_error(S['scatter'][tg], S['col'][tg]); LC = fp_starflux.VariableStars('lsstcam', curves)
    for k, i in enumerate(tg):                    # published light curves
        v = LC.value(S['id'][i], cal.band, mjd) if S['scatter'][i] > 0 else None
        if v is not None: p0[k], e0[k] = v
    ed = fp_starflux.edge(np.hypot(S['x'][tg], S['y'][tg]) / 3600.); p0, e0 = p0 * ed, np.hypot(e0 * ed, .3 * (ed - 1.) * p0)          # stars near the edge of the field and outside of it
    SF = StarFit(C.size, near_, far_, p0, e0, dist > fp_starflux.BESIDE, fp_starflux.most(S['col'][tg]))
    use = np.isfinite(C) & (fr >= .3) & (near >= 1.) & (H < HALOMAX * lev); use &= SF.light().reshape(C.shape) < .3; y = np.where(use, C / lev, np.nan).ravel(); B = T.basis(); bc = (np.arange(NB) + .5) * BIN - .5
    def ratio(o, i):          # brightness of star o for its light at star i
        W = far_weight(np.hypot(S['x'][o] - S['x'][i], S['y'][o] - S['y'][i])); return SF.f[num[o]] * W + SF.a[num[o]] * (1. - W)
    def rings(sky, wide, cld=None):
        """Brightness from the rings around the stars that are on a CCD or beside it, with this model of the sky.  cld: (strength, scale) of the light scattered by clouds, in sky: that of the star itself goes with its brightness."""
        for k, i in enumerate(tg):
            rows = []
            for n, q in seen_[i]:
                c = q['cut']
                if c is None: continue
                d = c['T'] - _at(RS(bc, bc, sky[row[n]], kx=3, ky=3), c['gy'], c['gx'], bc); d = d - sum(ratio(o, i) * m for o, m in c['others'].items() if o in num); m = c['M']; g = (c['r'] > fp_starflux.rin(S['G'][i])) & (m > 0)
                if cld is not None: u = cld[0] * S['flux'][i] * cal.pix ** 2 / R[n]['sc'] * (1. + (c['r'] / cld[1]) ** 2) ** -PW; d = d + SF.a[k] / fac * u; m = m + u
                rows.append(fp_starflux.sectors(c['r'][g], c['az'][g], d[g], m[g]))
            t = np.concatenate(rows) if rows else np.zeros((0, 4))
            if len(t) >= 24: x = fp_starflux.solve(t[:, 1], t[:, 2], t[:, 3], lev, offset=2e-2 if wide else 1.5e-3); SF.rings[k] = x[0], fp_starflux.ring_error(*x, dist[k] > 0)
    fac = 1.; con = (S['scatter'][tg] == 0) & (dist == 0); h_ = np.nan_to_num(H.ravel() / lev)
    def strength():
        """Strength of the halos in this exposure over the model: the median of the constant stars that lie on a CCD.  It holds for all stars, also those that are not fitted (their light in the bins: h_)."""
        k = con & np.isfinite(SF.rings[:, 0]) & (SF.rings[:, 1] < .1); v = float(np.median(SF.rings[k, 0] / ed[k])) if k.sum() >= 5 else 1.; v = min(max(v, .2), 2.); SF.p0, SF.e0 = p0 * v, e0 * v; return v
    top = SF.X.multiply(use.ravel()[None]).max(1).toarray().ravel() if SF.K else np.zeros(0)          # largest light of a star in a bin
    for it in range(3 if SF.K else 1):                # sky and stars, rings with that sky, and again
        p, e, s0 = SF.fit(B, y - (fac - 1.) * h_)
        if it == 0: SF.fixed = (dist > fp_starflux.BESIDE) & ((dist > fp_starflux.FAR) | (top < SEEN * s0))          # stars off the CCDs: fitted only if their light stands out
        if SF.K and it < 2: rings(lev * (p @ B).reshape(C.shape), it == 0); fac = strength()
    starlight = SF.light() + (fac - 1.) * h_; yl = y - starlight; flux = S['flux'].copy(); flux[tg] = flux[tg] * SF.a / fac; off_ = np.zeros(len(flux), bool); off_[tg] = dist > fp_starflux.BESIDE; off_[np.hypot(S['x'], S['y']) > 1.9 * 3600.] = True
    ok = np.abs(e) < 8. * s0 * np.sqrt(1. + (fp_starflux.SHAPE * starlight / s0) ** 2); cl = CloudLight(S['x'], S['y'], flux * cal.pix ** 2); seen = np.isfinite(X) & np.isfinite(sc)[:, None, None]
    def cloud(x0): q = np.zeros(C.shape); q[seen] = cl(x0, X[seen], Y[seen]) / np.broadcast_to(sc[:, None, None], C.shape)[seen] / lev; return q
    def score(x0): q = cloud(x0); c, d, _ = robust(np.concatenate([B, q.ravel()[None]]), np.where(ok, yl, np.nan)); return np.nanmean(np.minimum(np.abs(d[ok]) / s0, 4.) ** 2), c, d, q
    pc, e, _ = robust(B, np.where(ok, yl, np.nan)); base = np.nanmean(np.minimum(np.abs(e[ok]) / s0, 4.) ** 2); Q = [score(x) for x in X0S]; c2 = np.array([q[0] for q in Q]); j = int(np.argmin(c2)); x0 = X0S[j]
    if 0 < j < len(X0S) - 1: l = np.log(X0S[j - 1:j + 2]); a = np.polyfit(l - l[1], c2[j - 1:j + 2], 2); x0 = float(np.exp(l[1] + np.clip(-a[1] / 2. / a[0], l[0] - l[1], l[2] - l[1]))) if a[0] > 0 else x0
    best = score(x0); amp = float(best[1][-1]); area = np.pi * x0 ** 2 / (PW - 1.) * (1. - (1. + (300. / x0) ** 2) ** (1. - PW)); cld = dict(amp=0., x0=0., light=0., chi2=float(best[0] / base), scales=c2 / base); cmap = np.zeros(C.shape)
    if amp > 0 and best[0] < .97 * base and amp * area > .003 and x0 < X0MAX:
        cld.update(amp=amp, x0=float(x0), light=amp * area); cmap = amp * best[3]; pc = best[1][:-1]
        if SF.K:                             # the stars once more, with the light of the clouds taken out
            rings(lev * ((pc @ B).reshape(C.shape) + cmap), False, (amp, x0)); fac = strength(); pc, e, s0 = SF.fit(B, y - cmap.ravel() - (fac - 1.) * h_); starlight = SF.light() + (fac - 1.) * h_
    M = (pc @ B).reshape(C.shape); starlight = starlight.reshape(C.shape); E = np.where(use, (C / lev - M - cmap - starlight), np.nan); sig = smoothing(E, T.Xmm, T.Ymm); G = smooth(E, T.Xmm, T.Ymm, sig) if rest else 0. * M; Z = stray_zone(S, flux, off_, X, Y, lev * np.nanmedian(sc) / cal.pix ** 2) if rest else 0. * M
    if (Z > 0).any(): G = G + smooth_fine(E - G, T.Xmm, T.Ymm, np.nan_to_num(Z), s0)
    sky = M + G + cmap; E = E - G if rest else E
    for n, r in R.items():                   # the light far from the stars with their brightness as measured
        r['far'] = r['far'] * fac
        for q in r['stars']:
            if q['far'] is not None: k_, j_, A = q['far']; r['far'][k_, j_] += A * (SF.f[num[q['i']]] if q['i'] in num else 1.)
    st = fp_starflux.table(S, tg, SF.a, SF.ea, SF.f, SF.ef, SF.p0, SF.e0, SF.rings, dist, [n for n, _ in first])
    return dict(visit=visit, band=cal.band, names=T.name, R=R, T=T, level=lev, coef=pc, cloud=cld, sigma=sig if rest else 0., sky=lev * sky, cmap=lev * cmap, rest=lev * G, resid=lev * np.where(np.isfinite(C) & (near >= .6), C / lev - sky - starlight, np.nan), used=use, halo=H + lev * starlight, near=near, sc=sc, errors=err, unknown=new, nstar=len(S['G']), ntycho=S['ntycho'], bins=E, shapes=get('shape', (0, 0)), psf=pf, S=S, X=X, Y=Y, stars=st, mjd=mjd, factor=fac)
def _mjd(im):
    from astropy.io import fits
    F = fits.open(io.BufferedReader(Part(*im[sorted(im)[0]]), 1 << 20), lazy_load_hdus=True); h = F[1].header; h0 = F[0].header
    for q in (h, h0):
        for k in ('MJD-AVG', 'MJD-MID', 'MJD'):
            if k in q: return float(q[k])
        for k in ('DATE-AVG', 'DATE-OBS'):
            if k in q: from astropy.time import Time; return float(Time(str(q[k])).mjd)
    raise RuntimeError('no date in the image header')
def write(A, fn):
    from astropy.io import fits; from astropy.table import Table; from scipy.interpolate import RectBivariateSpline as RS
    b = (np.arange(NB) + .5) * BIN - .5; DL = np.zeros((len(A['names']), NODES, NODES), np.float32)
    for i, n in enumerate(A['names']):
        if n in A['R']: r = A['R'][n]; h, w = r['shape']; DL[i] = r['scn'] * (r['polyn'] - _at(RS(b, b, A['sky'][i], kx=3, ky=3), np.linspace(0, h - 1, NODES), np.linspace(0, w - 1, NODES), b)) - r['far']
    P = fits.PrimaryHDU(); h = P.header; c = A['cloud']
    for k, v, t in (('INSTRUME', 'LSSTCam', ''), ('EXPNUM', A['visit'], 'visit'), ('BAND', A['band'], ''), ('MJD', A['mjd'], 'middle of the exposure'), ('LEVEL', float(A['level']), '[electron/pixel] median sky'), ('SCATTER', float(148.26 * np.nanmedian(np.abs(A['bins']))), '[percent of the sky] left over, bins of 128 pixels'), ('CLDAMP', c['light'], 'light scattered by cloud within 300 arcsec / light of the star; 0: no halo of clouds found'), ('CLDX0', c['x0'], '[arcsec] its profile is (1 + (r / CLDX0)^2)^-CLDN'), ('CLDN', PW, 'its power'), ('CLDPEAK', c['amp'], '[1/arcsec2] its value at r = 0'), ('CLDCHI2', c['chi2'], 'chi2 with / without light of clouds'), ('FLATSET', A['T'].set, 'pattern used: row of SETS of the templates file'), ('NSTAR', A['nstar'], 'stars whose halos were taken out (G < 15)'), ('NTYCHO', A['ntycho'], 'of these from Tycho-2'), ('NFITTED', len(A['stars']['G']), 'stars whose brightness was measured (HDU STARS)'), ('HALOFAC', A['factor'], 'strength of the halos over the PSF file, from the constant stars; in RATIO of STARS, and to be used for all other stars'), ('SMOOTH', A['sigma'], '[mm] sigma of the smooth rest'), ('FARR0', FAR[0], '[arcsec] DELTA takes out halos from here on (0) ...'), ('FARR1', FAR[1], '[arcsec] ... to here (all), without spikes'), ('NERROR', len(A['errors']), 'CCDs that could not be read'), ('PSFFILE', fppaths.relpath(A['psf']), 'its halos were taken out')): h[k] = (v, t)
    H = [P]
    for nm, D, u, t in (('DELTA', DL, 'nJy', 'add to the pixels as delivered: Rubin sky out, our sky and the far light of halos subtracted; 65 x 65 nodes evenly spaced from the first to the last pixel'), ('SKY', A['sky'], 'electron', 'our sky, light of clouds included, at pixel 63.5 + 128 i'), ('CLOUD', A['cmap'], 'electron', 'the part of SKY that clouds scatter'), ('REST', A['rest'], 'electron', 'the part of SKY that the templates do not describe, smoothed'), ('RESID', A['resid'], 'electron', 'bins less halos and SKY')): q = fits.ImageHDU(np.asarray(D, np.float32), name=nm); q.header['BUNIT'] = (u, 'per pixel'); q.header['COMMENT'] = 'axes: x, y, CCD (table CCDS).  ' + t; H.append(q)
    med = np.nanmedian(A['resid'].reshape(len(DL), -1), 1); rms = 1.4826 * np.nanmedian(np.abs(A['resid'].reshape(len(DL), -1) - med[:, None]), 1)
    t = Table(dict(CCDNAME=A['names'], X0=np.asarray(A['T'].x0, float), Y0=np.asarray(A['T'].y0, float), NJYPERE=A['sc'], RESMED=med.astype(np.float32), RESRMS=rms.astype(np.float32), FGOOD=A['used'].mean((1, 2)).astype(np.float32), WIDTH=np.array(A['shapes'])[:, 1].astype(np.int32), HEIGHT=np.array(A['shapes'])[:, 0].astype(np.int32)), units=dict(X0='mm', Y0='mm', NJYPERE='nJy/electron', RESMED='electron', RESRMS='electron')); q = fits.table_to_hdu(t); q.name = 'CCDS'; H.append(q)
    H.append(fp_starflux.hdu(A['stars']))
    d = A['T'].order; nm = ['X%dY%d' % (i, j) for i in range(d + 1) for j in range(d + 1 - i)]; nm += ['TEMPLATE%d' % (k + 1) for k in range(len(A['coef']) - len(nm))]; q = fits.table_to_hdu(Table(dict(NAME=nm, VALUE=A['coef']))); q.name = 'COEF'; q.header['COMMENT'] = 'in units of LEVEL; X, Y are focal-plane mm / 330'; H.append(q); fits.HDUList(H).writeto(fn, overwrite=True)
def _at(S, y, x, b):
    """Spline S with nodes b evaluated at y, x; outside the nodes it goes on linearly."""
    yc, xc = np.clip(y, b[0], b[-1]), np.clip(x, b[0], b[-1]); return S(yc, xc) + S(yc, xc, dx=1) * (y - yc)[:, None] + S(yc, xc, dy=1) * (x - xc)[None]
class Sky(object):
    """The sky file of an exposure, for readers."""
    def __init__(self, fn):
        from astropy.io import fits
        with fits.open(fn) as F: self.h = dict(F[0].header); self.delta = F['DELTA'].data.astype(float); t = F['CCDS'].data; self.ic = {str(n).strip(): i for i, n in enumerate(t['CCDNAME'])}; self.size = [(int(a), int(b)) for a, b in zip(t['HEIGHT'], t['WIDTH'])]; self.stars = fp_starflux.Stars(np.array(F['STARS'].data), float(self.h.get('HALOFAC', 1.))) if 'STARS' in F else None
    @staticmethod
    def complete(fn):
        import fitsio
        with fitsio.FITS(fn) as F: return 'DELTA' in [h.get_extname() for h in F]
    def far_weight(self, r): return far_weight(r)
    def has(self, ccd): i = self.ic.get(ccd.strip()); return i is not None and self.size[i][0] > 0
    def delta_image(self, ccd, x0=0, x1=None, y0=0, y1=None):
        """[nJy per pixel] to add to pixels x0..x1-1, y0..y1-1 of the visit image as delivered."""
        from scipy.interpolate import RectBivariateSpline as RS
        i = self.ic[ccd.strip()]; h, w = self.size[i]; x1, y1 = w if x1 is None else x1, h if y1 is None else y1; return RS(np.linspace(0, h - 1, NODES), np.linspace(0, w - 1, NODES), self.delta[i], kx=3, ky=3)(np.arange(y0, y1), np.arange(x0, x1)).astype(np.float32)
def sky_file(run, visit): return fppaths.find_product(fppaths.run_dir('lsstcam', run), 'sky', visit)
def main():
    from legacypipe.forward import provenance
    p = argparse.ArgumentParser(description='sky of LSSTCam exposures'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--psf-run', required=True, help='run directory of the PSF and astrometry files'); p.add_argument('--run', help='run directory of the output (default: that of the PSF files)'); p.add_argument('--templates', help='templates file, {band} for the filter; default static/sky-v2'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--outer', help='directory of static files for the halos, in place of those in the PSF file (a first sky, before the PSF fit)'); p.add_argument('--no-rest', action='store_true', help='templates only, without the smooth rest'); p.add_argument('--gaia-flux', action='store_true', help='brightness of all stars from Gaia, none measured'); p.add_argument('--light-curves', help='file of the brightness of variable stars as a function of time (default: legacypipe/data/variable-stars.fits.gz)'); a = p.parse_args(); provenance.begin(a); import time
    for v in a.visits:
        provenance.item(); t0 = time.time()
        try:
            A = fit(v, a.psf_run, a.nproc, a.templates, not a.no_rest, outer=a.outer, measure=not a.gaia_flux, curves=a.light_curves); fn = fppaths.product('lsstcam', a.run or a.psf_run, 'sky', v, fppaths.night_of('lsstcam', v), mkdir=True); t = fn + '.part'; write(A, t); provenance.stamp(t, fn); os.chmod(t, 0o640); os.replace(t, fn); c = A['cloud']; print('%d %s sky %.0f e; left over %.3f%% of the sky; clouds: %s; smoothed over %g mm; CCDs without data %d; %s; %.0f s' % (v, A['band'], A['level'], 148.26 * np.nanmedian(np.abs(A['bins'])), 'light within 300" %.4f, scale %.0f"' % (c['light'], c['x0']) if c['light'] else 'none', A['sigma'], len(A['errors']), 'stars measured %d, variable %d' % (len(A['stars']['G']), (A['stars']['SCATTER'] > 0).sum()), time.time() - t0), flush=True)
        except Exception as e: import traceback; print('%d failed: %s' % (v, traceback.format_exc()[-600:]), flush=True)
if __name__ == '__main__': main()
