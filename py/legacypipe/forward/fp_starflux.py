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

Where the star itself is not measured well, a prior decides.  It is the brightness in the exposures of ours that are nearest in time and have the star on a CCD (a file of light curves,
LightCurves; written by the command below from the sky files of a run; published light curves can be added to it in the same form), or without such a file the mean brightness, 1, with the scatter of
the star over the years as the error.  Of the stars off the CCDs whose halo matters in the LSSTCam visits of DP2, 97% are on a CCD in another visit within 10 days.

Accuracy (2026-12-31).  Constant stars on a CCD repeat from visit to visit to 0.02 (g), 0.03 (r, i, z) and 0.05 mag (u, y) in LSSTCam, and to 0.05 to 0.09 mag in DECam; beside a CCD to 0.1 and 0.2 mag.
The brightness of a variable star that is taken from other exposures is right to 0.11 mag in LSSTCam (0.17 for Miras with an exposure within 4 days; tested on stars that are on a CCD) and to
0.2 mag in DECam (stars off the CCDs, against the light curves of Gaia DR4).

The result is the HDU STARS of the sky file:
  SOURCE_ID; RA, DEC [deg] at the epoch of the exposure; G, BP_RP; FLUX [nanomaggy]; RATIO, ERROR; RINGS, RINGERR: from the rings alone (NaN without); FAR, FARERR: the ratio for the
  light more than about 2 arcmin from the star; PRIOR, PRIORERR; DIST [arcsec] from the nearest pixel of a CCD, 0 on a CCD; CCD the nearest CCD; RHO [deg] from the boresight; SCATTER [mag] rms in the filter over the years, 0 for a constant star

usage: python -m legacypipe.forward.fp_starflux CAMERA RUN [--out FILE] [--add FILE ...]          light curves of the variable stars from all sky files of a run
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
WEIGHT = dict(u=(0., 1., 0.), g=(0., 1., 0.), r=(.5, .5, 0.), i=(0., 0., .85), z=(0., 0., .8), y=(0., 0., .8), G=(1., 0., 0.), BP=(0., 1., 0.), RP=(0., 0., 1.), V=(0., 1., 0.), Ic=(0., 0., .9))          # change of a red giant in a filter from those in G, BP and RP [mag]
def scatter_in(band, sg, sb, sr):
    """rms [mag] in a filter from those in G, BP and RP (NaN: constant -> 0)."""
    w = WEIGHT.get(band, (1., 0., 0.)); s = [np.nan_to_num(np.where(np.isfinite(q), q, sg)) for q in (sg, sb, sr)]; return w[0] * s[0] + w[1] * s[1] + w[2] * s[2]
REDCOL = (2.5, 2.75, 3.25, 3.75, 4.25, 4.75, 5.25)          # BP-RP
RED = dict(lsstcam=dict(g=(0., -.05, .2, .2, .78, 1.55, 1.5), r=(0., -.08, 0., .3, .7, .8, .8), i=(0., .1, .04, .12, .1, .25, .3), z=(0., 0., -.06, -.13, -.36, -.38, -.5), y=(0., -.02, -.22, -.45, -.81, -1.1, -1.65)),
           decam=dict(g=(0., -.05, -.05, -.3, -.25, .45, .4), r=(0., -.12, -.12, -.27, -.2, .15, .1), i=(0., .15, .04, .02, .05, .15, .05), z=(0., -.09, -.1, -.28, -.33, -.54, -.64)))
def red(camera, band, col):
    """Magnitude of a red giant less the one predicted from G and BP-RP (FLUX), whose color relations end near BP-RP = 3: medians of 100 to 200 variable stars seen on CCDs; from star to star it differs by 0.2 mag."""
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

# ---- brightness in other exposures
CHANGE = dict(G=(.17, .77), BP=(1., 0.), RP=(0., 1.), V=(1.07, .08), Ic=(.15, .85), u=(1.1, 0.), g=(1.05, .05), r=(.72, .25), i=(.14, .87), z=(-.15, 1.15), y=(-.4, 1.4))          # change of a red giant in a filter as a x that in BP + b x that in RP [mag]
WAVE = dict(u=.37, g=.5, V=.55, BP=.58, r=.63, G=.72, i=.76, RP=.79, Ic=.8, z=.9, y=.98)          # [micron]
class LightCurves(object):
    """A file of light curves (HDU LIGHTCURVES, one row per measurement): SOURCE_ID, MJD, BAND (a filter of the camera, or G, BP, RP, V, Ic), RATIO, ERROR, BP_RP, SG, SBP, SRP (rms in G, BP, RP), ORIGIN.
    value(): what it says about a star in an exposure.

    -2.5 log10(RATIO) in the filter b at the time t is taken as  a_b B(t) + b_b R(t) + o_b(t) + L_b + mean_b.  B, R: change of the star in BP and RP, Gaussian processes with the rms of the star in BP and RP,
    0.98 correlated with each other, and the correlation exp(-(dt / TAU)^1.85) in time, TAU = 50 days for red giants (so the epochs of Gaia DR4 have it: in RP they change by 0.15 mag rms in 7 days, by 0.46 in
    25) and 0.3 day for other variable stars; a_b, b_b: CHANGE, from DECam exposures with Gaia epochs near in time; o_b: what the filter has for itself, OWN of the rms in the filter, similar in filters of near
    wavelengths; L_b: what the star has beyond the color relation and red() in this filter, constant in time, LEVEL mag.  mean_b: red(), and 0.46 x variance because RATIO = 1 is the mean flux, not the mean magnitude."""
    TAU, OWN, LEVEL, FLOOR = 50., .25, ((2.5, 3.5, 5.), (.06, .2, .3)), .08          # FLOOR [mag]: least error of a measurement
    def __init__(self, fn, camera):
        import fitsio
        t = fitsio.read(fn, ext='LIGHTCURVES'); self.use(t, camera)
    def use(self, t, camera): self.camera = camera; self.change = dict(CHANGE, z=(-.35, 1.4)) if camera == 'decam' else CHANGE; self.t = t[np.argsort(t['SOURCE_ID'], kind='stable')]; self.band = np.char.strip(self.t['BAND'].astype(str)); return self
    def value(self, sid, band, mjd, without=1e-4):
        """(ratio, error) of the star in the filter at this time, from the measurements at other times (farther than `without` days), or None if the file does not have the star."""
        i, j = np.searchsorted(self.t['SOURCE_ID'], [sid, sid + 1]); q = self.t[i:j]; b = self.band[i:j]; ok = np.isfinite(q['RATIO']) & (q['RATIO'] > 0) & np.isfinite(q['SRP']) & (np.abs(q['MJD'] - mjd) > without)
        if not ok.any(): return None
        q, b = q[ok], b[ok]; n = np.argsort(np.abs(q['MJD'] - mjd) + 30. * (b != band))[:120]; q = q[n]; b = np.append(b[n], band); t = np.append(q['MJD'], mjd); N = len(q); col = float(q['BP_RP'][0]); red_ = np.nan_to_num(col, nan=1.) > 1.5
        sg, sb, sr = [max(float(np.where(np.isfinite(q[k][0]), q[k][0], q['SG'][0])), .02) for k in ('SG', 'SBP', 'SRP')]; A = np.array([self.change[x] for x in b]); C = A @ np.array([[sb ** 2, .98 * sb * sr], [.98 * sb * sr, sr ** 2]]) @ A.T; s2 = np.array([max(float(scatter_in(x, sg, sb, sr)), .02) for x in b]) ** 2; o = np.sqrt(np.maximum(self.OWN ** 2 * s2, s2 - np.diag(C)))
        l = np.log([WAVE[x] for x in b]); far = lambda x: x[:, None] - x[None]; L = np.array([dict(u=1.6, g=1.6, r=1.2, i=.7, z=.7, y=.7).get(x, .3) for x in b]) * np.interp(col if red_ else 0., *self.LEVEL)
        K = (C + np.outer(o, o) * np.exp(-.5 * (far(l) / .15) ** 2)) * np.exp(-(np.abs(far(t)) / (self.TAU if red_ else .3)) ** 1.85) + np.outer(L, L) * (b[:, None] == b[None]); mean = .46 * (np.diag(C) + o ** 2) + np.array([float(red(self.camera, x, col)) for x in b])
        m = -2.5 * np.log10(q['RATIO'].astype(float)) - mean[:N]; c, v0, K = K[:N, N], K[N, N], K[:N, :N] + np.diag((1.0857 * q['ERROR'] / q['RATIO']) ** 2 + self.FLOOR ** 2)
        for _ in range(min(6, N // 3)):          # measurements that disagree with the others by more than 4 sigma get a larger error
            I = np.linalg.inv(K); r = (I @ m) / np.diag(I); z = np.abs(r) * np.sqrt(np.diag(I)); i = int(np.argmax(z))
            if z[i] < 4.: break
            K[i, i] += r[i] ** 2
        w = np.linalg.solve(K, c); mu = float(w @ m) + mean[N]; v = max(float(v0 - w @ c), 1e-4); r = np.exp(-.921 * mu + .424 * v); return float(r), float(r * np.sqrt(np.exp(min(.848 * v, 3.)) - 1.))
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
def main():
    import argparse, glob, fitsio; from astropy.io import fits; from astropy.table import Table, vstack; from legacypipe.forward import fppaths, provenance; from legacypipe.gaiabright import scatter
    p = argparse.ArgumentParser(description='light curves of the variable stars from the sky files of a run'); p.add_argument('camera'); p.add_argument('run'); p.add_argument('--out', help='default: star-light-curves.fits in the run directory'); p.add_argument('--add', nargs='*', default=[], help='more files of the same form'); a = p.parse_args(); provenance.begin(a)
    d = fppaths.run_dir(a.camera, a.run); out = []
    for fn in sorted(glob.glob(os.path.join(d, 'sky', '*', 'sky-*.fits'))):
        F = fitsio.FITS(fn)
        if 'STARS' not in [h.get_extname() for h in F]: continue
        h = F[0].read_header(); t = F['STARS'].read(); fac = float(h.get('HALOFAC', 1.))
        if float(h.get('CLDAMP', 0.)) > .1: continue          # thick clouds: their light around a star is not known well enough
        k = (t['SCATTER'] > 0) & (t['SOURCE_ID'] > 0) & np.isfinite(t['RINGS']) & (t['RINGERR'] < .3 * np.maximum(t['RINGS'], .02)) & plausible(t['RINGS'] / fac, t['RINGERR'] / fac, 1., prior_error(t['SCATTER'], t['BP_RP']), 1.5 * most(t['BP_RP'])) & (t['RHO'] < (1.7 if a.camera != 'decam' else 9.)); t = t[k]          # LSSTCam: farther out the star itself is vignetted
        if len(t): out.append(Table(dict(SOURCE_ID=t['SOURCE_ID'], MJD=np.full(len(t), float(h['MJD'])), BAND=np.full(len(t), str(h['BAND']).strip(), 'U4'), RATIO=t['RINGS'] / fac, ERROR=t['RINGERR'] / fac, BP_RP=t['BP_RP'], ORIGIN=np.full(len(t), 'visit %s' % h['EXPNUM'], 'U24'))))
    if not out: print('no variable star on a CCD in the sky files of', d); return
    T = vstack(out); s = scatter(np.array(T['SOURCE_ID']), os.environ.get('GAIA_CAT_VER', '4')); T['SG'], T['SBP'], T['SRP'] = s.T; T = vstack([T] + [Table.read(x, hdu='LIGHTCURVES') for x in a.add]); T['MJD'].unit = 'd'; o = a.out or os.path.join(d, 'star-light-curves.fits'); q = fits.table_to_hdu(T); q.name = 'LIGHTCURVES'; q.header['COMMENT'] = 'brightness of variable stars over their mean in Gaia DR4 (RATIO), from the light around them in each exposure; SG, SBP, SRP: rms in G, BP, RP [mag]'
    fits.HDUList([fits.PrimaryHDU(), q]).writeto(o + '.part', overwrite=True); provenance.stamp(o + '.part', o); os.chmod(o + '.part', 0o640); os.replace(o + '.part', o); print(o, len(T), 'measurements of', len(np.unique(T['SOURCE_ID'])), 'stars')
if __name__ == '__main__': main()
