"""Brightness of the bright stars of one exposure, measured on the light of their halos.

The halo that is subtracted around a star is the PSF of the exposure times the flux of the star.  For a constant star the flux from Gaia is right to a few
percent.  A variable star can be brighter or fainter by magnitudes in the night of the exposure, and its core is saturated; its light at 10 arcsec and beyond is
not.  So the brightness is measured in each exposure, for all stars of G < GALL and for the variable stars of G < GVAR:

    image = sky + sum over the stars of RATIO x FLUX x halo

  FLUX    flux of the star from the mean magnitudes of Gaia (mean over the years of Gaia DR4, legacypipe.gaiabright)
  RATIO   its brightness in this exposure over that, times the strength of the halos in this exposure over those of its PSF file (header key HALOFAC, from the constant stars; 1.02 to
          1.04 in the median visit of each filter, 0.86 to 1.13 in the extreme ones).  RATIO is what the halo is to be multiplied with; for all stars that are not in the table that is HALOFAC

  on a CCD, or up to BESIDE arcsec from one (the gaps)    from the rings around the star: medians of the light in sectors of narrow rings, from rin(G) to RNEAR, with a constant added (in y only
                                                          for stars on a CCD)
  up to FAR arcsec from a CCD                             from the light that reaches the CCDs, fitted together with the sky of the exposure (fp_sky.py), if it is well above the unevenness of the sky
  farther                                                 not measured.  Stars outside of the field of LSSTCam throw stray light that is not round and up to 20 times the halo; the smooth rest
                                                          of the sky follows it (fp_sky.stray_zone), and the brightness of the star does not matter

Where the star itself is not measured well, a prior decides: its brightness at the time of the exposure from published light curves (VariableStars: legacypipe/data/variable-stars.fits.gz),
or for a star that is not in that file the mean brightness, 1, with the scatter of the star over the years as the error.  Nothing is taken from other exposures.

The result is the HDU STARS of the sky file:
  SOURCE_ID; RA, DEC [deg] at the epoch of the exposure; G, BP_RP; FLUX [nanomaggy]; RATIO, ERROR; RINGS, RINGERR: from the rings alone (NaN without); FAR, FARERR: the ratio for the
  light more than about 2 arcmin from the star; PRIOR, PRIORERR; DIST [arcsec] from the nearest pixel of a CCD, 0 on a CCD; CCD the nearest CCD; RHO [deg] from the boresight; SCATTER [mag] rms in the filter over the years, 0 for a constant star

Only numpy is needed for the functions; fitsio and astropy for the files."""
import os, sys, numpy as np
GALL, GVAR, VARIABLE = 9., 12., .05                 # stars that are measured: all to GALL, those with an rms of G above VARIABLE [mag] to GVAR
CONST = .04                                         # relative error of the flux of a constant star: Gaia, color relation, halo of the exposure
BESIDE, FAR, RNEAR = 60., 300., 110.                # [arcsec] see above; RNEAR: outer radius of the rings.  In y there is more light than that of the halo beside a CCD edge near a star in the gap (1.1 times at 5, 1.9 times at 15 arcsec): no rings there
RINGS = 8. * 1.15 ** np.arange(20)                  # [arcsec] their edges
NSEC = 24                                           # sectors of a ring
SHAPE = .05                                         # relative error of the halo model in one ring or bin: its shape, apart from the brightness of the star
def rin(G):
    """Radius [arcsec] from which on the light around a star is used: saturation and bleeding reach farther for bright stars."""
    return np.interp(G, [2., 5., 7., 9.], [40., 20., 12., 9.])
def chosen(G, scatter):
    """Stars whose brightness is measured."""
    with np.errstate(invalid='ignore'): return (G < GALL) | ((G < GVAR) & (scatter > VARIABLE))
EDGE = (1.74, 1.775, 1.825, 1.875, 1.925), (1., 1.13, 1.26, 1.38, 1.55)
def edge(rho):
    """LSSTCam: light of the halo of a star near the edge of the field or outside of it, over the model; rho: distance from the field center [deg].  Measured with constant stars, on the CCDs
    (600 stars of rho > 1.75 in 310 visits) and off them, all filters alike; beyond 1.95 deg there are hardly any bright enough, and the last value is used."""
    return np.interp(rho, *EDGE)
WEIGHT = dict(u=(0., 1., 0.), g=(0., 1., 0.), r=(.5, .5, 0.), i=(0., 0., .85), z=(0., 0., .8), y=(0., 0., .8), G=(1., 0., 0.), BP=(0., 1., 0.), RP=(0., 0., 1.), V=(0., 1., 0.), Ic=(0., 0., .9))          # change of a red giant in a filter from those in G, BP and RP [mag]
def scatter_in(band, sg, sb, sr):
    """rms [mag] in a filter from those in G, BP and RP (NaN: constant -> 0)."""
    w = WEIGHT.get(band, (1., 0., 0.)); s = [np.nan_to_num(np.where(np.isfinite(q), q, sg)) for q in (sg, sb, sr)]; return w[0] * s[0] + w[1] * s[1] + w[2] * s[2]
REDCOL = (1.5, 2., 2.5, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25)          # BP-RP
RED = dict(lsstcam=dict(g=(0, 0, 0, -0.05, 0.2, 0.2, 0.78, 1.55, 1.5), r=(0, 0, 0, -0.08, 0, 0.3, 0.7, 0.8, 0.8), i=(0, 0, 0, 0.1, 0.04, 0.12, 0.1, 0.25, 0.3), z=(0, 0, 0, 0, -0.06, -0.13, -0.36, -0.38, -0.5), y=(0, 0, 0, -0.02, -0.22, -0.45, -0.81, -1.1, -1.65)),
           decam=dict(g=(0, -0.06, -0.13, 0.08, -0.06, -0.2, -0.2, 0.48, 0.85), r=(0, -0.06, -0.18, -0.23, -0.17, -0.28, -0.17, 0.13, 0.36), i=(0, 0.03, 0.05, 0.04, 0, 0.02, 0.09, 0.14, 0.11), z=(0, -0.04, -0.07, -0.08, -0.15, -0.2, -0.22, -0.48, -0.69)))
def red(camera, band, col):
    """Magnitude of a red giant less the one predicted from G and BP-RP (FLUX), whose color relations end near BP-RP = 3: from variable stars seen on CCDs (DECam: 1,500 in all exposures of DR11; LSSTCam: 100 to 200); from star to star it differs by 0.2 mag."""
    t = RED[camera].get(band); return np.zeros(np.shape(col)) if t is None else np.interp(np.nan_to_num(np.asarray(col, float), nan=0.), REDCOL, t)
def ring_error(a, e, beside, floor=.02):
    """Error of the brightness from rings.  That of solve() is too small: constant stars scatter by 2.5 times as much on a CCD and 3.5 times beside one (COSMOS, 174 visits; DECam the same with floor = 0.05)."""
    return np.hypot((3.5 if beside else 2.5) * e, floor * abs(a))
def prior_error(scatter, col):
    """Error of FLUX as the brightness in one exposure, relative: for a variable star the scatter of a flux whose magnitudes have the rms `scatter`."""
    v = np.exp((.921 * np.minimum(scatter, 1.8)) ** 2) - 1.; c = np.where(np.isfinite(col), np.where(col > 2.5, .2, 0.), .2)          # star to star, see red()
    return np.sqrt(CONST ** 2 + v + c ** 2)
def most(col):
    """How many times brighter than its mean flux a variable star can be: the mean flux of a red giant is near its maximum already, and other stars have no such maxima."""
    return np.where(np.nan_to_num(np.asarray(col, float), nan=0.) > 1.5, 8., 2.5)
def plausible(x, e, p0, e0, cap=8.):
    """Measured brightness x with the error e that the star with the prior p0, e0 can have: at most 3 sigma brighter in magnitudes, and cap (most()) times.  Others come from ghosts, neighbors or masks (2% of the rings)."""
    return (x > p0 - 4. * np.hypot(e, e0)) & (x < p0 * np.minimum(np.exp(3. * np.sqrt(np.log1p((e0 / p0) ** 2))), cap) + 4. * e)
def combine(x, e, p0, e0):
    """Brightness of stars that were measured as x with the error e (inf: not measured) and have the prior p0, e0: mean and rms of a lognormal prior times a Gaussian measurement.  A brightness is never negative,
    and that of a strongly variable star is far from Gaussian: with a Gaussian prior a weak measurement that comes out below zero would leave the star without any light."""
    x, e, p0, e0 = np.broadcast_arrays(*[np.atleast_1d(np.asarray(q, float)) for q in (x, e, p0, e0)]); k = np.isfinite(x) & np.isfinite(e); a, ea = p0.copy(), e0.copy()
    if k.any():
        x, e, p0, e0 = [q[k][:, None] for q in (x, e, p0, e0)]; s = np.sqrt(np.log1p((e0 / p0) ** 2)); u = np.linspace(-6., 6., 1201)[None]; v = p0 * np.exp(s * u - .5 * s ** 2); c = u ** 2 + ((x - v) / e) ** 2
        w = np.exp(-.5 * (c - c.min(1, keepdims=True))); w /= w.sum(1, keepdims=True); m = (w * v).sum(1); a[k], ea[k] = m, np.sqrt((w * (v - m[:, None]) ** 2).sum(1))
    return a, ea
def sectors(r, az, d, m, edges=RINGS):
    """Medians of the light d in sectors of rings: rows (radius, light, its error, mean of the model m).  d: NaN where nothing was measured."""
    nr = len(edges) - 1; k = np.searchsorted(edges, r, 'right') - 1; g = (k >= 0) & (k < nr); c = k[g] * NSEC + np.minimum((np.mod(az[g], 2. * np.pi) / (2. * np.pi) * NSEC).astype(int), NSEC - 1); d, m, r = d[g], m[g], r[g]
    full = np.bincount(c, minlength=nr * NSEC); o = np.isfinite(d); c, d, m, r = c[o], d[o], m[o], r[o]
    if not len(c): return np.zeros((0, 4))
    q = np.lexsort((d, c)); c, d, m, r = c[q], d[q], m[q], r[q]; n = np.bincount(c, minlength=nr * NSEC); first = np.concatenate([[0], np.cumsum(n)[:-1]]); use = np.flatnonzero((n >= 4) & (n > .35 * full)); mm, rm = [np.bincount(c, weights=x, minlength=nr * NSEC)[use] / n[use] for x in (m, r)]
    a, n = first[use], n[use]; med = .5 * (d[a + (n - 1) // 2] + d[a + n // 2]); return np.stack([rm, med, 1.2533 * .5 * (d[a + (.84 * (n - 1)).astype(int)] - d[a + (.16 * (n - 1)).astype(int)]) / np.sqrt(n), mm], 1)
def solve(d, e, m, level, sky=4e-4, offset=1.5e-3, cut=4., it=10):
    """Ratio a and its error from sectors of rings: d = a m + b.  e: errors of d; level: sky; sky: its unevenness from ring to ring, offset: error of the sky model at the star (prior of b), both over level.
    The error of the shape belongs to a ring, not to a sector: in a sector it counts sqrt(NSEC) times."""
    A = np.stack([m, np.ones(len(m))], 1); P = np.diag([1e-30, 1. / (offset * level) ** 2]); k = .3 * NSEC; a = np.median(d[m > np.median(m)] / m[m > np.median(m)]) if len(d) > 3 else 1.; ok = np.ones(len(d), bool)
    for _ in range(it):
        v = e ** 2 + k * ((SHAPE * max(abs(a), .02) * m) ** 2 + (sky * level) ** 2); w = ok / v; C = np.linalg.inv((A * w[:, None]).T @ A + P); x = C @ ((A * w[:, None]).T @ d); z = (d - A @ x) / np.sqrt(v); s = max(1.4826 * np.median(np.abs(z[ok])), .2); ok = np.abs(z) < cut * s; a = x[0]
        if ok.sum() < 12: return np.nan, np.nan
    return float(a), float(np.sqrt(C[0, 0]) * max(1., s))

# ---- brightness from published light curves
class VariableStars(object):
    """legacypipe/data/variable-stars.fits.gz: variable stars as a function of time, a mean and a few sine terms in BP and RP (make_variable_stars.py; the header of the file has the formula).
    value(): brightness of a star in a filter at a time.  It does not depend on any other exposure.

    Accuracy against our own measurements in DECam and LSSTCam exposures: README of studies/bright_stars/variables.  Beyond the dates MJD1 to MJD2 of a row, the first NMAIN terms (the period and its
    harmonics) fade in TAU days and the others in TAUS, because the phase of a Mira wanders; strictly periodic stars stay as they are."""
    TAU, TAUS = 1800., 200.
    LEVEL = .2, .05                                     # error [mag] of the mean brightness in a filter of red giants and of other stars, where we have no measurement of our own (HDU LEVELS): color relation and red()
    def __init__(self, camera, fn=None):
        import fitsio
        fn = fn or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'variable-stars.fits.gz')
        with fitsio.FITS(fn) as f: self.use(f['STARS'].read(), f['BANDS'].read(), camera, f['LEVELS'].read())
    def use(self, t, bands, camera, levels=()):
        o = np.argsort(t['SOURCE_ID'], kind='stable'); self.t, self.camera = t[o], camera; c = lambda x: x.decode().strip() if isinstance(x, bytes) else str(x).strip(); self.mix = {(c(r['KIND']), c(r['BAND'])): (float(r['C_BP']), float(r['C_RP'])) for r in bands if c(r['CAMERA']) == camera}; self.strict = np.isin([c(x) for x in self.t['TYPE']], ('CEP', 'RR', 'ECL')); self.level = {(int(r['SOURCE_ID']), c(r['BAND'])): (float(r['DM']), float(r['DM_ERR'])) for r in levels if c(r['CAMERA']) == camera}; return self
    def change(self, i, mjd):
        """Magnitudes in BP and RP of row i at a time, relative to the mean flux, and their errors."""
        r = self.t[i]; n = int(r['NTERM']); out = max(float(r['MJD1']) - mjd, mjd - float(r['MJD2']), 0.); g = np.ones(n)
        if out > 0. and not self.strict[i]: g[:] = np.exp(-out / self.TAUS); g[:int(r['NMAIN'])] = np.exp(-out / self.TAU)
        a = 2. * np.pi * r['F'][:n] * (mjd - r['T0']); x = []
        for b in ('BP', 'RP'): A, B = r['A_' + b][:n], r['B_' + b][:n]; x.append((float(r['M_' + b] + np.sum(g * (A * np.cos(a) + B * np.sin(a)))), float(np.sqrt(r['ERR_' + b] ** 2 + .5 * np.sum((1. - g ** 2) * (A ** 2 + B ** 2))))))
        return x
    def magnitude(self, sid, band, mjd):
        """(magnitude, error) relative to the one predicted from the mean magnitudes, without the level of the star in this filter; None for a star that is not in the file."""
        i, j = np.searchsorted(self.t['SOURCE_ID'], [sid, sid + 1])
        if i == j: return None
        q = self.t[i:j]; i += int(np.argmin(np.maximum(np.maximum(q['MJD1'] - mjd, mjd - q['MJD2']), 0.))); col = float(self.t['BP_RP'][i]); k = 'red' if np.nan_to_num(col, nan=1.) > 1.5 else 'blue'
        if (k, band) not in self.mix: return None
        (x, ex), (y, ey) = self.change(i, mjd); u, v = self.mix[k, band]; return u * x + v * y + float(red(self.camera, band, col)), float(np.hypot(u * ex, v * ey)), k
    def value(self, sid, band, mjd):
        """(ratio, error): the flux over the one predicted from the mean magnitudes, or None for a star that is not in the file."""
        x = self.magnitude(sid, band, mjd)
        if x is None: return None
        dm, edm = self.level.get((sid, band), (0., self.LEVEL[0 if x[2] == 'red' else 1])); e = min(.921 * np.hypot(x[1], edm), 1.3); r = float(np.exp(-.921 * (x[0] + dm) + .5 * e ** 2)); return r, float(r * np.sqrt(np.exp(e ** 2) - 1.))
class Stars(object):
    """The table STARS of a sky file, for readers.  factor: header key HALOFAC, for the stars that are not in the table."""
    def __init__(self, t, factor=1.): self.t, self.factor = t, factor; self.ratio_of = {int(i): float(a) for i, a in zip(t['SOURCE_ID'], t['RATIO']) if i > 0}
    def ratio(self, ids): return np.array([self.ratio_of.get(int(i), self.factor) for i in np.atleast_1d(ids)])
def read(fn):
    """Stars of a sky file, or None without the table."""
    import fitsio
    with fitsio.FITS(fn) as F: return Stars(F['STARS'].read(), float(F[0].read_header().get('HALOFAC', 1.))) if 'STARS' in [h.get_extname() for h in F] else None
def table(S, num, a, ea, f, ef, p0, e0, rings, dist, ccd, unit=3631.):
    """Table STARS: S: stars of fp_sky.stars(), num: indices of those that were fitted; the other arguments in their order.  unit: a nanomaggy in the unit of the fluxes of S."""
    from astropy.table import Table
    f4 = lambda x: np.asarray(x, np.float32)
    return Table(dict(SOURCE_ID=S['id'][num], RA=S['ra'][num], DEC=S['dec'][num], G=f4(S['G'][num]), BP_RP=f4(S['col'][num]), FLUX=f4(S['flux'][num] / unit), RATIO=f4(a), ERROR=f4(ea), RINGS=f4(rings[:, 0]), RINGERR=f4(rings[:, 1]), FAR=f4(f), FARERR=f4(ef), PRIOR=f4(p0), PRIORERR=f4(e0), DIST=f4(dist), RHO=f4(np.hypot(S['x'][num], S['y'][num]) / 3600.), CCD=np.array(ccd, 'U8') if len(ccd) else np.zeros(0, 'U8'), SCATTER=f4(S['scatter'][num])),
        units=dict(RA='deg', DEC='deg', G='mag', BP_RP='mag', FLUX='nanomaggy', DIST='arcsec', RHO='deg', SCATTER='mag'))
def hdu(t):
    """The HDU STARS for a sky file."""
    from astropy.io import fits
    import warnings
    with warnings.catch_warnings(): warnings.simplefilter('ignore'); q = fits.table_to_hdu(t)          # astropy does not know the unit nanomaggy
    q.name = 'STARS'; q.columns['FLUX'].unit = 'nanomaggy'; q.header['COMMENT'] = 'brightness of stars in this exposure: RATIO x FLUX, FLUX from the mean magnitudes of Gaia; see fp_starflux.py'; return q
