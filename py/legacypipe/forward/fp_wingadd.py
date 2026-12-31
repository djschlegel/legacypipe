"""Wing of one exposure as its bright stars show it: a smooth radial profile added to the PSF file (LSSTCam).

The PSF fit describes the light between 2.5 and about 15 arcsec by one power law, r^(-11/3), whose strength changes with the exposure, on top of light that is the same for
all exposures.  Real wings differ from that by 2 to 17 percent, by another curve in every exposure.  The bright stars of one exposure measure the light to about 1 percent in
rings, so the difference is taken from them:

  for 240 stars of G 10 to 13 (stamps of fp_outer_stamps.py; spikes and neighbors left out; sky from the ring of 50 to 60 arcsec, in the stars and in the model alike):
  median over the stars of (light of the star - light of the PSF file) in rings (mean of 24 sectors, outliers left out), divided by the light of the model, then a smooth curve q(ln r) through 13 nodes.

It goes to zero between 15 and 24 arcsec, where the light of the raw frames is used.  HDU WING_ADD of the PSF file:
  R [arcsec]  radius
  D [1/arcsec2]  light to be added at R, per flux within 3.5 arcsec radius (linear between rows; the first value inside, 0 beyond the last)
  ERR [1/arcsec2]  its error, from the two halves of the stars
  header WADDNORM  factor on the whole PSF, D included, that keeps the light within 3.5 arcsec radius (field center) equal to 1
It comes in with the light beyond the core (where the small-scale map goes out).  Everything else in the file stays as it was.

usage: python -m legacypipe.forward.fp_wingadd RUN STAMPDIR VISIT ... [--nproc N] [--test]      --test: prints how well the curve from one half of the stars describes the other half, writes nothing"""
import os, sys, argparse, shutil, numpy as np
NODES = np.array([2.3, 2.7, 3.2, 3.8, 4.6, 5.6, 6.8, 8.4, 10.2, 12.5, 15.5, 19., 24.])
RB = np.array([2.6, 2.85, 3.15, 3.5, 3.9, 4.4, 5., 5.7, 6.5, 7.4, 8.5, 9.8, 11.4, 13.4, 16., 19.5, 24.]); RC = np.sqrt(RB[1:] * RB[:-1])
PIX = 0.2; HALF = 125; _G = {}
def _axes(n, d): x = (np.arange(n) - n // 2) * d; return np.meshgrid(x, x)
def _lines(x, y): return np.min([np.abs(-x * np.sin(np.deg2rad(t)) + y * np.cos(np.deg2rad(t))) for t in (45, 135)], 0)
def _where(x, y):
    """Index ring x sector of every pixel (24 sectors of 15 deg around the star; -1: spike, or not in a ring)."""
    r = np.hypot(x, y); i = np.digitize(r, RB) - 1; s = np.minimum(((np.degrees(np.arctan2(y, x)) % 360.) / 15.).astype(int), 23); return np.where((i >= 0) & (i < len(RC)) & (_lines(x, y) > 1.5), i * 24 + s, -1), r
def _rings(im, w):
    """Mean of im (times r^3, over the r^3 of the ring) by ring and sector."""
    k, r = w; q = (k >= 0) & np.isfinite(im); n = np.bincount(k[q], minlength=24 * len(RC)); m = np.bincount(k[q], weights=im[q] * r[q] ** 3, minlength=24 * len(RC)); return np.where(n > 1, m / np.maximum(n, 1), np.nan).reshape(len(RC), 24) / RC[:, None] ** 3
def _one(j):
    """Light in rings of star j and of the PSF file there, per flux within 3.5 arcsec."""
    D, f, sky, wi, cal = _G['v']; c = str(D['ccd'][j]).strip()
    try: m = cal.render(c, float(D['ra'][j]), float(D['dec'][j]), 1., np.nan, np.nan, np.nan, float(D['bp_rp'][j]), half=HALF)
    except KeyError: return None                                # CCD not in the astrometry file
    yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]; dx = (xx - (m['x'] - m['ix'])) * PIX; dy = (yy - (m['y'] - m['iy'])) * PIX; r = np.hypot(dx, dy); q = np.deg2rad(D['q'][j]); x_, y_ = m['qE'] * np.cos(q) - m['qN'] * np.sin(q), m['qE'] * np.sin(q) + m['qN'] * np.cos(q)          # frame of the telescope (until 2026-12-30 the model was mirrored in y_t here)
    a = np.deg2rad(np.arange(5, 360, 10.)); s0 = np.median(cal.wings(c, float(m['x']), float(m['y']), 55. / PIX * np.cos(a), 55. / PIX * np.sin(a), bprp=float(D['bp_rp'][j]))); f35 = m['image'][r < 3.5].sum()
    mod = _rings(m['image'] - s0, _where(x_, y_)) / f35
    obs = np.where(RC[:, None] < 11., _rings((D['fine'][j] - sky[j]) / f[j], _G['fine']), _rings((D['coarse'][wi[j]] - sky[j]) / f[j], _G['coarse']))
    # sectors far from the others hold a neighbor or a bleed trail
    d = obs - mod; c = np.nanmedian(d, 1)[:, None]; k = np.isfinite(d) & (np.abs(d - c) < 5. * 1.4826 * np.nanmedian(np.abs(d - c), 1)[:, None]); n = np.where(k.sum(1) > 4, k.sum(1), np.nan); return np.r_[np.where(k, mod, 0.).sum(1) / n, np.where(k, obs, 0.).sum(1) / n]
def measure(visit, psf_fn, ast_fn, stampdir, rundir, nproc=8, nstar=240):
    """Arrays (star, ring) of the model light and of the star light."""
    from legacypipe.forward.fprender import Calib
    from legacypipe.forward.fp_outer import gaia_poly
    from multiprocessing import get_context
    D = dict(np.load('%s/stamps-%d.npz' % (stampdir, visit))); g = D['g']; w = D['wide']; X, Y = _axes(D['fine'].shape[1], .25); A, B = _axes(D['coarse'].shape[1], .5); ra = np.hypot(A, B)
    _G['fine'] = _where(X, Y); _G['coarse'] = _where(A, B); k = (ra > 50) & (ra < 60); sky = np.full(len(g), np.nan); sky[w] = [np.nanmedian(c[k]) for c in D['coarse']]
    _G['v'] = D, gaia_poly(D), sky, np.cumsum(w) - 1, Calib(psf_fn, ast_fn, calib_dir=rundir); _G['v'][4].wterms = None
    J = np.flatnonzero((g > 10.) & (g < 13.) & w & np.isfinite(sky) & np.isfinite(D['bp_rp']) & (D['bp_rp'] > .4) & (D['bp_rp'] < 1.8)); J = J[np.linspace(0, len(J) - 1, min(nstar, len(J))).astype(int)]
    with get_context('fork').Pool(nproc) as P: M = np.array([x for x in P.imap(_one, J, chunksize=4) if x is not None])
    return M[:, :len(RC)], M[:, len(RC):]
def curve(mod, obs):
    """q at NODES: what is missing, over the light of the model."""
    d = obs / mod - 1.; q = np.nanmedian(d, 0); few = np.isfinite(d).sum(0) < 20; e = np.hypot(1.85 * np.nanmedian(np.abs(d - q), 0) / np.sqrt(np.maximum(np.isfinite(d).sum(0), 1)), .004); e = np.where(RC > 11., np.hypot(e, .01), e); q = np.where(few, 0., q); e = np.where(few, 9., e)          # rings that the spikes cover
    H = np.array([np.interp(np.log(RC), np.log(NODES), v) for v in np.eye(len(NODES))]).T; n = len(NODES); S = np.zeros((n - 2, n))
    for i in range(n - 2): S[i, i:i + 3] = 1., -2., 1.
    pr = np.where(NODES > 23., .001, np.where(NODES > 18., .02, np.where(NODES > 15., .05, 9.))); return np.linalg.lstsq(np.r_[H / e[:, None], S / .03, np.diag(1. / pr)], np.r_[q / e, np.zeros(2 * n - 2)], rcond=None)[0]
def profile(cal, q, mod):
    """R, D [1/arcsec2] from q; the light of the model: median over the stars, times r^3 between the rings."""
    R = np.arange(2., 24.01, .1); l = np.nanmedian(mod, 0); g = np.isfinite(l); l = np.exp(np.interp(np.log(RC), np.log(RC[g]), np.log(l[g] * RC[g] ** 4))) / RC ** 4; L = np.exp(np.interp(np.log(R), np.log(RC), np.log(l * RC ** 3))) / R ** 3; k = R < RC[0]
    if k.any(): L[k] = l[0] * (R[k] / RC[0]) ** (np.log(l[1] / l[0]) / np.log(RC[1] / RC[0]))
    return R, np.interp(np.log(R), np.log(NODES), q) * L / PIX ** 2
def norm(cal, R, D):
    r = np.arange(.005, 3.5, .01); t = np.clip((r - (cal.rcore - cal.taperw)) / cal.taperw, 0., 1.); return 1. / (1. + float(np.sum(2 * np.pi * r * .01 * .5 * (1. - np.cos(np.pi * t)) * np.interp(r, R, D))))
def write(psf_fn, R, D, E, k, nstar):
    from astropy.io import fits
    from astropy.table import Table
    tmp = psf_fn + '.tmp'
    with fits.open(psf_fn) as F:
        N = [h for h in F if h.name not in ('WING_ADD', 'CORE_ADD', 'WINGTERMS')]          # the last two were made on the wing as it was: fp_coreadd and fp_wingterms have to follow again
        h = fits.table_to_hdu(Table(dict(R=R, D=D, ERR=E), units=dict(R='arcsec', D='1/arcsec2', ERR='1/arcsec2'))); h.name = 'WING_ADD'
        h.header['WADDNORM'] = (k, 'factor on the whole PSF, D included'); h.header['WADDSTAR'] = (nstar, 'bright stars used'); h.header['CONTENTS'] = 'light added to the wing of this exposure, from its bright stars'
        import subprocess, time; g = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip(); h.header['DATE'] = (time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), 'UTC, when this HDU was made'); h.header['CODEVER'] = (g, 'commit of legacypipe')
        i = [x.name for x in N].index('PROVENANCE') if 'PROVENANCE' in [x.name for x in N] else len(N); N.insert(i, h); fits.HDUList(N).writeto(tmp, overwrite=True)
    shutil.copymode(psf_fn, tmp); os.replace(tmp, psf_fn)
def main():
    from legacypipe.forward import fppaths
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('stamps'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--test', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir('lsstcam', a.run)
    for v in a.visits:
        pf = fppaths.find_product(rd, 'psf', v); os.environ['LEGACYPIPE_NO_WING_ADD'] = os.environ['LEGACYPIPE_NO_CORE_ADD'] = '1'; mod, obs = measure(v, pf, fppaths.find_product(rd, 'astrom', v), a.stamps, rd, a.nproc); cal = _G['v'][4]; h = np.arange(len(mod)) % 2 == 0
        q = curve(mod, obs); q1, q2 = curve(mod[h], obs[h]), curve(mod[~h], obs[~h]); T = lambda x: 1. + np.interp(np.log(RC), np.log(NODES), x); md = lambda x: 100 * np.nanmedian(x, 0)
        now, half = md(obs / mod - 1.), md(np.r_[obs[~h] / mod[~h] / T(q1), obs[h] / mod[h] / T(q2)] - 1.); print(v, cal.band, len(mod), 'stars; light missing in the model [percent] at', ' '.join('%.1f:%+.1f' % x for x in zip(RC, now)), '| after the curve from the other half', ' '.join('%+.1f' % x for x in half), flush=True)
        if a.test: continue
        R, D = profile(cal, q, mod); E = np.abs(profile(cal, q1, mod)[1] - profile(cal, q2, mod)[1]) / 2.; write(pf, R, D, E, norm(cal, R, D), len(mod))
if __name__ == '__main__': main()
