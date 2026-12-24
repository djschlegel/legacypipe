"""The sky WCS of every CCD of one exposure from our own astrometric model alone: the static model of the camera and filter
(fp_static.StaticModel) and the solution of the exposure (fp_distort_export.py).  Nothing of a pipeline's WCS is used.

From pixel to sky, for a pixel (x, y) counted from 0 at the center of the first pixel:
  f = static model (x, y)                                          focal plane [arcsec]
  d = shift of the CCD in the exposure's INTERVAL and NIGHTMJD      [arcsec] (DECam: HDUs CCDINTERVAL, CCDNIGHT of the static file; zero without them)
  g = f + d + sum_k (HX, HY)[k] (fx/RFIELD)^I[k] (fy/RFIELD)^J[k]   HDU EXPOLY: the polynomial of the exposure
  t = A g + B                                                      tangent plane [arcsec] about (AZ0, ALT0); second axis to the zenith
  t -> apparent azimuth and altitude (gnomonic) -> altitude without refraction (LAMBDA, PRESSURE, TEMPER) -> ICRS at the epoch
The fine residual map of the static file (HDU MAP) is left out here, and the edge profiles (EDGECOL, EDGEROW; DECam) are left out of the
polynomials of ccd_wcs(): both go to the stars through the detector maps, shifts in pixels added to the position the WCS gives
(DECam: static/detmaps, fp_detmap_decam.py; LSSTCam: static/sensormaps, fp_sensormap.py).

The exposure solution is read from an astrometry file of either kind:
  ASTROMV = 2   written by fp_distort_export.py: keys in the primary header, HDU EXPOLY
  ASTROMV = 3   written by the PSF fitter (fp_psf6.py): the same keys and table in HDUs EXPSOL and EXPOLY of its own file
CcdWcs holds the result for one CCD as polynomials pixel <-> tangent plane of the CCD center, with the methods of the
astrometry.net WCS objects (1-indexed pixels) that the fitter calls."""
import os, hashlib, numpy as np
from legacypipe.forward import fppaths
from legacypipe.forward.fp_static import StaticModel
from legacypipe.forward.fp_distort import n1_air, tangent_inv

SITE = {'lsstcam': (-70.749417, -30.244639, 2663.), 'decam': (-70.806525, -30.169661, 2207.)}      # East longitude, latitude [deg], height [m]: as the star lists of the static fits
SCALE = {'lsstcam': 'tai', 'decam': 'utc'}                                                         # time system of the key MJD
DEG = 9                      # degree of the per-CCD polynomials
_static = {}

def gnom(ra, dec, r0, d0):
    r, d, r0, d0 = [np.deg2rad(np.asarray(v, float)) for v in (ra, dec, r0, d0)]; c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    with np.errstate(all='ignore'): return np.rad2deg(np.cos(d) * np.sin(r - r0) / c), np.rad2deg((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / c), c
def gnom_inv(xi, eta, r0, d0):
    X, Y, r0, d0 = [np.deg2rad(np.asarray(v, float)) for v in (xi, eta, r0, d0)]; den = np.cos(d0) - Y * np.sin(d0)
    return np.rad2deg(r0 + np.arctan2(X, den)) % 360., np.rad2deg(np.arctan2(np.sin(d0) + Y * np.cos(d0), np.hypot(X, den)))
def _basis(u, v, deg):
    pu = [np.ones_like(u)]; pv = [np.ones_like(v)]
    for k in range(deg): pu.append(pu[-1] * u); pv.append(pv[-1] * v)
    return np.stack([pu[i] * pv[j] for i in range(deg + 1) for j in range(deg + 1 - i)], -1)

class ExposureSolution(object):
    def __init__(self, fn, usemap=False):
        from astropy.io import fits
        self.useedge = True; self.fn = fn; F = fits.open(fn); v = F[0].header.get('ASTROMV', 0)
        if v == 2: h = F[0].header
        elif v == 3 and 'EXPSOL' in F: h = F['EXPSOL'].header
        else: raise RuntimeError('%s holds no solution on our static model (ASTROMV = %s): write one with legacypipe.forward.fp_distort_export' % (fn, v))
        self.h = h.copy(); self.usemap = usemap; self.camera = str(h['CAMERA']).strip(); self.band = str(h['BAND']).strip()
        P = F['EXPOLY'].data if 'EXPOLY' in F else None
        self.poly = [] if P is None else [(int(i), int(j), float(a), float(b)) for i, j, a, b in zip(P['I'], P['J'], P['HX'], P['HY'])]
        self.static_fn = fppaths.resolve(str(h['STATIC']).strip(), near=fn)
        if self.static_fn not in _static: _static[self.static_fn] = (StaticModel(self.static_fn), hashlib.md5(open(self.static_fn, 'rb').read()).hexdigest())
        self.static, md5 = _static[self.static_fn]
        if str(h.get('STATMD5', '')).strip() not in ('', md5): raise RuntimeError('%s was solved on another version of %s (md5 differs): export it again' % (fn, self.static_fn))
        self.A = np.array([[h['A11'], h['A12']], [h['A21'], h['A22']]], float); self.b = np.array([h['B1'], h['B2']], float)
        self.names = [n for n, u in zip(self.static.names, self.static.used) if u]

    def altaz(self, ccd, x, y):
        """apparent azimuth and refracted altitude [rad]"""
        f = self.static.focal(ccd, x, y, usemap=self.usemap, useedge=self.useedge); a, b = f[..., 0] / float(self.h['RFIELD']), f[..., 1] / float(self.h['RFIELD'])
        g = f + self.static.moved(ccd, x, y, int(self.h.get('INTERVAL', -1)), int(self.h.get('NIGHTMJD', -1)))      # as in the fit: EXPOLY takes the static position
        for i, j, hx, hy in self.poly: p = a ** i * b ** j; g[..., 0] += hx * p; g[..., 1] += hy * p
        t = g @ self.A.T + self.b; return tangent_inv(t[..., 0], t[..., 1], float(self.h['AZ0']), float(self.h['ALT0']))

    def to_icrs(self, az, alt):
        """ICRS [deg] at the epoch of the exposure, from the apparent azimuth and refracted altitude [rad]"""
        from astropy.coordinates import SkyCoord, AltAz, EarthLocation
        from astropy.time import Time
        from astropy.utils import iers
        import astropy.units as u
        iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = 'ignore'; h = self.h; s = SITE[self.camera]
        n1 = n1_air(h['LAMBDA'], h['PRESSURE'], h['TEMPER']); be = 0.001254 * (h['TEMPER'] + 273.15) / 273.15; tz = np.cos(alt) / np.sin(alt); true = alt - (n1 * (1. - be) * tz - n1 * (be - 0.5 * n1) * tz ** 3)
        loc = EarthLocation(lon=s[0] * u.deg, lat=s[1] * u.deg, height=s[2] * u.m)
        c = SkyCoord(AltAz(az=az * u.rad, alt=true * u.rad, obstime=Time(float(h['MJD']), format='mjd', scale=SCALE[self.camera]), location=loc, pressure=0 * u.hPa)).icrs
        return c.ra.deg, c.dec.deg

    def center_offset(self):
        """[mas] East, North: the focal-plane origin (t = B) in ICRS as computed here, minus (RA_CEN, DEC_CEN) of the file.  It is
        zero unless the Earth-orientation tables of the two astropy versions differ; ccd_wcs() removes it."""
        r, d = self.to_icrs(*tangent_inv(self.b[:1], self.b[1:], float(self.h['AZ0']), float(self.h['ALT0']))); d0 = float(self.h['DEC_CEN'])
        return float(((r[0] - float(self.h['RA_CEN']) + 180.) % 360. - 180.) * np.cos(np.deg2rad(d0)) * 3.6e6), float((d[0] - d0) * 3.6e6)

    def ccd_wcs(self, sizes):
        """{name: CcdWcs} for {name: (W, H)}; CCDs without a static solution are left out"""
        names = [n for n in sizes if n in self.names]; ng = 28; c = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ng) + 0.5) / ng); off = self.center_offset()
        if np.hypot(*off) > 20.: raise RuntimeError('%s: the focal-plane origin does not return to RA_CEN, DEC_CEN (%.1f, %.1f mas): check time and Earth orientation' % (self.fn, *off))
        az, alt, XY = [], [], []; self.useedge = False                      # the steep edge profiles (DECam) are not for a polynomial: they are in the detector maps (fp_detmap_decam.py), with MAP
        for n in names:
            W, H = sizes[n]; X, Y = [v.ravel() for v in np.meshgrid(-40. + c * (W + 79.), -40. + c * (H + 79.))]; a_, b_ = self.altaz(n, X, Y); az.append(a_); alt.append(b_); XY.append((X, Y))
        self.useedge = True
        if not names: return {}
        ra, dec = self.to_icrs(np.concatenate(az), np.concatenate(alt)); m = ng * ng
        dec = dec - off[1] / 3.6e6; ra = ra - off[0] / 3.6e6 / np.cos(np.deg2rad(dec))
        return dict((n, CcdWcs(XY[k][0], XY[k][1], ra[k * m:(k + 1) * m], dec[k * m:(k + 1) * m], *sizes[n])) for k, n in enumerate(names))

class CcdWcs(object):
    """Pixel <-> sky of one CCD: polynomials of degree DEG between the pixel and the tangent plane [deg] of the CCD center."""
    def __init__(self, x, y, ra, dec, W, H):
        self.W, self.H = int(W), int(H); self.xc, self.yc = 0.5 * (W - 1), 0.5 * (H - 1); self.s = 0.5 * max(W, H); k = np.argmin(np.hypot(x - self.xc, y - self.yc)); self.r0, self.d0 = float(ra[k]), float(dec[k])
        u, v = (x - self.xc) / self.s, (y - self.yc) / self.s; xi, eta, _ = gnom(ra, dec, self.r0, self.d0)
        self.f = np.linalg.lstsq(_basis(u, v, DEG), np.stack([xi, eta], 1), rcond=None)[0]
        L = np.linalg.lstsq(np.stack([xi, eta, np.ones_like(xi)], 1), np.stack([u, v], 1), rcond=None)[0]; self.L = L        # linear part: tangent plane -> (u, v)
        U = np.stack([xi, eta, np.ones_like(xi)], 1) @ L; self.g = np.linalg.lstsq(_basis(U[:, 0], U[:, 1], DEG), np.stack([u, v], 1), rcond=None)[0]
        r = _basis(u, v, DEG) @ self.f; q = _basis(U[:, 0], U[:, 1], DEG) @ self.g
        self.resid = float(np.abs(r - np.stack([xi, eta], 1)).max() * 3.6e6); self.residpix = float(np.abs(q - np.stack([u, v], 1)).max() * self.s)      # [mas], [pixel]: largest residual of the polynomials
    def pixelxy2radec(self, x, y):
        sc = np.ndim(x) == 0 and np.ndim(y) == 0; x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float)); t = _basis((x - 1. - self.xc) / self.s, (y - 1. - self.yc) / self.s, DEG) @ self.f
        r, d = gnom_inv(t[..., 0], t[..., 1], self.r0, self.d0); return (float(r[0]), float(d[0])) if sc else (r, d)
    def radec2pixelxy(self, ra, dec):
        """(ok, x, y), 1-indexed; ok = False and NaN farther than 40 pixels outside the CCD, where the polynomials do not hold"""
        sc = np.ndim(ra) == 0 and np.ndim(dec) == 0; xi, eta, c = gnom(np.atleast_1d(ra), np.atleast_1d(dec), self.r0, self.d0); U = np.stack([xi, eta, np.ones_like(xi)], -1) @ self.L
        near = (c > 0.9) & (np.abs(U[..., 0]) * self.s < 0.5 * self.W + 60.) & (np.abs(U[..., 1]) * self.s < 0.5 * self.H + 60.); x = np.full(np.shape(xi), np.nan); y = x.copy()
        if np.any(near): q = _basis(U[near][:, 0], U[near][:, 1], DEG) @ self.g; x[near] = q[:, 0] * self.s + self.xc + 1.; y[near] = q[:, 1] * self.s + self.yc + 1.
        with np.errstate(invalid='ignore'): ok = near & (x > -40.) & (x < self.W + 41.) & (y > -40.) & (y < self.H + 41.)
        x = np.where(ok, x, np.nan); y = np.where(ok, y, np.nan); return (bool(ok[0]), float(x[0]), float(y[0])) if sc else (ok, x, y)
    def get_width(self): return self.W
    def get_height(self): return self.H
    def radec_box(self, pad=0.02):
        r, d = self.pixelxy2radec(np.array([1., self.W, 1., self.W]), np.array([1., 1., self.H, self.H])); c = np.cos(np.deg2rad(d.mean())); r = self.r0 + (r - self.r0 + 180.) % 360. - 180.
        return r.min() - pad / c, r.max() + pad / c, d.min() - pad, d.max() + pad

def find_solution(camera, visit, run=None):
    """The file with our solution of an exposure: the run's own astrometry file, else that of the default run"""
    cam = fppaths.CAMDIR[camera]; tried = []
    for r in dict.fromkeys([x for x in (run, fppaths.DEFAULT_RUN[cam]) if x]):
        p = fppaths.find_product(fppaths.run_dir(cam, r), 'astrom', visit)
        if p is None: tried.append('%s: no file' % r); continue
        from astropy.io import fits
        v = fits.getheader(p).get('ASTROMV', 0)
        if v in (2, 3): return p
        tried.append('%s: ASTROMV %s' % (r, v))
    raise RuntimeError('no solution on our static model for %s %s (%s): write one with legacypipe.forward.fp_distort_export --only %s' % (camera, visit, '; '.join(tried), visit))

def sip_from_poly(pix2sky, W, H, order=DEG, inverse=None):
    """FITS header (dict) of a TAN-SIP WCS fitted to pix2sky(x, y) -> (ra, dec) [0-indexed pixels, vectors]: forward polynomials
    of degree `order`, inverse ones of degree `inverse` (default order + 1, at most 9, the limit of the Sip object).  Returns (header, largest residual forward [pixel], inverse [pixel])."""
    ng = 24; c = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ng) + 0.5) / ng); X, Y = [v.ravel() for v in np.meshgrid(c * (W - 1), c * (H - 1))]; xc, yc = 0.5 * (W - 1), 0.5 * (H - 1); s = 0.5 * max(W, H)
    r0, d0 = [float(v[0]) for v in pix2sky(np.array([xc]), np.array([yc]))]; ra, dec = pix2sky(X, Y); xi, eta, _ = gnom(ra, dec, r0, d0); I = np.stack([xi, eta], 1); u, v = (X - xc) / s, (Y - yc) / s
    T = lambda n, lo: [(i, j) for i in range(n + 1) for j in range(n + 1 - i) if i + j >= lo]; B = lambda a, b, t: np.stack([a ** i * b ** j for i, j in t], 1)
    t = T(order, 1); C = np.linalg.lstsq(B(u, v, t), I, rcond=None)[0]; CD = np.array([C[t.index((1, 0))], C[t.index((0, 1))]]).T / s; Ci = np.linalg.inv(CD); K = C @ Ci.T          # K: A, B [pixel] in scaled u, v
    U = (I @ Ci.T) / s; inverse = min(order + 1, 9) if inverse is None else inverse; tp = T(inverse, 0); Kp = np.linalg.lstsq(B(U[:, 0], U[:, 1], tp), np.stack([u, v], 1) * s - U * s, rcond=None)[0]
    rf = np.abs(B(u, v, t) @ K - I @ Ci.T).max(); ri = np.abs(U * s + B(U[:, 0], U[:, 1], tp) @ Kp - np.stack([u, v], 1) * s).max()
    h = dict(CTYPE1='RA---TAN-SIP', CTYPE2='DEC--TAN-SIP', CUNIT1='deg', CUNIT2='deg', RADESYS='ICRS', EQUINOX=2000., CRVAL1=r0, CRVAL2=d0, CRPIX1=xc + 1., CRPIX2=yc + 1., CD1_1=CD[0, 0], CD1_2=CD[0, 1], CD2_1=CD[1, 0], CD2_2=CD[1, 1],
             A_ORDER=order, B_ORDER=order, AP_ORDER=inverse, BP_ORDER=inverse)
    for (i, j), k in zip(t, K):
        if i + j >= 2: h['A_%d_%d' % (i, j)] = k[0] / s ** (i + j); h['B_%d_%d' % (i, j)] = k[1] / s ** (i + j)
    for (i, j), k in zip(tp, Kp): h['AP_%d_%d' % (i, j)] = k[0] / s ** (i + j); h['BP_%d_%d' % (i, j)] = k[1] / s ** (i + j)
    return h, float(rf), float(ri)

def calib_pix2sky(cal, ccd, x, y):
    """(ra, dec) [deg] of 0-indexed pixels (vectors) by the polynomial sky -> pixel of an astrometry file read by fprender.Calib"""
    w = cal.wcs[cal.ic[ccd]]; x = np.asarray(x, float); y = np.asarray(y, float); xi = np.full(x.shape, float(w['XI0'])); eta = np.full(x.shape, float(w['ETA0'])); e = 1e-4
    for _ in range(6):
        p = cal.xieta2pix0(ccd, xi, eta); a = [(q - r) / (2 * e) for q, r in zip(cal.xieta2pix0(ccd, xi + e, eta), cal.xieta2pix0(ccd, xi - e, eta))]; b = [(q - r) / (2 * e) for q, r in zip(cal.xieta2pix0(ccd, xi, eta + e), cal.xieta2pix0(ccd, xi, eta - e))]
        dx, dy = x - p[0], y - p[1]; det = a[0] * b[1] - b[0] * a[1]; xi = xi + (b[1] * dx - b[0] * dy) / det; eta = eta + (-a[1] * dx + a[0] * dy) / det
    return gnom_inv(xi, eta, cal.rb, cal.db)

def solution_hdus(fn):
    """The exposure solution of an astrometry file as HDUs EXPSOL and EXPOLY, in memory, to be carried into the file the PSF fitter writes"""
    from astropy.io import fits
    F = fits.open(fn); h = (F[0] if F[0].header.get('ASTROMV', 0) == 2 else F['EXPSOL']).header.copy(strip=True); h.pop('EXTNAME', None); out = [fits.ImageHDU(header=h, name='EXPSOL')]
    out[0].header['COMMENT'] = 'Solution of this exposure on the static model STATIC, the starting point of the fit: pixel to focal plane by the static model, polynomial EXPOLY, matrix A and offset B, tangent plane about (AZ0, ALT0), refraction, ICRS (legacypipe/forward/fp_wcs.py).'
    if 'EXPOLY' in F: out.append(fits.BinTableHDU(data=F['EXPOLY'].data.copy(), header=F['EXPOLY'].header.copy(), name='EXPOLY'))
    return out
def append_solution(fn, hdus):
    from astropy.io import fits
    with fits.open(fn, mode='append') as F:
        for h in hdus: F.append(h)
