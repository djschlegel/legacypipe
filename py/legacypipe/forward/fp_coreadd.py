"""Radial curve at 1.2 to 5 arcsec of one exposure, where the small-scale map of the PSF gives way to the wing (LSSTCam).

The small-scale map ends at RCORE (2.5 arcsec) and goes out over TAPERW inside it; farther out the PSF is a few smooth functions, and near the seam their sum is off by up to 10 percent of
the light there (y: 20), by another curve in every exposure.  Diffraction spikes are in the model there, and what is left is nearly the same at every angle.  WING_ADD (fp_wingadd.py)
cannot correct it: its stars are saturated, and the masks of their spikes cover the rings inside 3.5 arcsec.  The curve comes from Gaia stars of G 14 to 18.6 that the PSF fit used (not
from the stars held out).  Cutouts of 6.4 arcsec radius; per star flux and sky are free.  What is left has two parts, each linear between nodes and common to all stars:
  D(r) x flux of the star: light missing in the PSF; this goes into the file.  Beyond 3.5 arcsec it is held near zero (3 and 2 percent), since WING_ADD describes the bright stars there.
  S(r): the same light whatever the flux.  The stars have no neighbor within about 4 arcsec, so the faint sources in the outer part of the cutout raise the sky.  Not a part of the PSF.

HDU CORE_ADD of the PSF file:  R [arcsec], D [1/arcsec2] light to be added at R per flux within 3.5 arcsec radius (linear between rows, 0 outside), ERR its error;
header CADDNORM: factor on the whole PSF (on top of WADDNORM of WING_ADD), D included, that keeps the light within 3.5 arcsec radius equal to 1.

usage: python -m legacypipe.forward.fp_coreadd RUN VISIT ... [--nproc N] [--nstar N] [--test]        (after fp_wingadd; --test writes nothing, and compares with the stars held out)"""
import os, sys, argparse, shutil, time, numpy as np
NODES = np.array([1.2, 1.5, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.3, 3.7, 4.3, 5.0]); SNODES = np.array([1.2, 1.8, 2.4, 3.0, 3.7, 4.3, 5.0, 6.0]); PRIOR = {3.7: .03, 4.3: .02}; HALF, RFIT = 32, 6.4; _G = {}
def basis(r, nodes): return np.array([np.interp(r, nodes, e) for e in np.eye(len(nodes))[1:-1]])
def _ccd(job):
    """Normal equations of the curve for the stars of one CCD (flux and sky of each star eliminated)."""
    from legacypipe.forward import fp_lsst
    c, t = job; cal = _G['cal']; out = []
    try: L = fp_lsst.load_image(c)
    except Exception as e: return []
    H = HALF; yy, xx = np.mgrid[-H:H + 1, -H:H + 1]; nm = c.ccdname
    for s in t:
        n = lambda k: s[k] if s[k] != 0 else np.nan; f = float(s['flux_sky'])
        try: m = cal.render(nm, s['ra'], s['dec'], f, n('gr'), n('rz'), n('gz'), s['bprp'], half=H)
        except Exception: continue
        ix, iy = m['ix'], m['iy']
        if ix - H < 0 or iy - H < 0 or ix + H >= L['W'] or iy + H >= L['H']: continue
        sl = (slice(iy - H, iy + H + 1), slice(ix - H, ix + H + 1)); d, w = L['img'][sl].astype(float), L['iv'][sl].astype(float); r = np.hypot(xx - (m['x'] - ix), yy - (m['y'] - iy)) * cal.pix; u = m['image']; g = (w > 0) & (r < RFIT)
        if (w[r < 1.] <= 0).any() or g.sum() < .8 * (r < RFIT).sum(): continue
        # variance: smooth model of the noise (level, and what grows with the light), not the noisy variance of each pixel
        v = 1. / w[g]; e = np.median(v[r[g] > 2.4]); b = max(np.sum((v - e) * u[g]) / np.sum(u[g] ** 2), 0.); q = 1. / (e + b * u[g] + (.02 * u[g]) ** 2); N = np.stack([u[g], np.ones(g.sum())], 1); B = np.r_[basis(r[g], NODES) * f, basis(r[g], SNODES) * _G['f0']].T * cal.pix ** 2
        for k in range(3):                                     # neighbors: pixels far off the model leave
            Ni = np.linalg.inv((N * q[:, None]).T @ N); p = Ni @ (N.T @ (q * d[g])); z = d[g] - N @ p; x = np.abs(z) * np.sqrt(q) > 5.
            if k == 2 or not x.any(): break
            q = np.where(x, 0., q)
        if (q == 0).mean() > .06: continue
        BN = (B * q[:, None]).T @ N; out.append(((B * q[:, None]).T @ B - BN @ Ni @ BN.T, (B * q[:, None]).T @ z, float(np.sum(q * z * z) / max((q > 0).sum() - 2, 1)), float(s['gmag_gaia'])))
    return out
def measure(cal, stars, visit, run, nproc=8, nstar=1800, half=0):
    """Normal equations per star.  stars: table STARS; half 0: stars of the fit, 1: held out."""
    from legacypipe.forward import fp_lsst; from multiprocessing import get_context
    T = stars[(stars['half'] == half) & (stars['nmask'] == 0) & (stars['bad'] == 0) & (stars['clipped'] == 0) & (stars['gmag_gaia'] > 14.) & (stars['gmag_gaia'] < 18.6) & (stars['flux_sky'] > 0)]
    T = T[np.argsort(np.where(T['gmag_gaia'] < 16.5, 0, 1 + T['sid'] % 9973))[:nstar]]; _G['f0'] = float(np.median(T['flux_sky']))          # all bright ones, a random part of the others
    nm = np.char.strip(T['ccd'].astype(str)); _G['cal'] = cal; J = [(c, T[nm == c.ccdname]) for c in fp_lsst.visit_ccds(int(visit), run=run) if (nm == c.ccdname).any()]
    with get_context('fork').Pool(nproc) as P: R = [x for y in P.imap_unordered(_ccd, J, chunksize=1) for x in y]
    x2 = np.array([x[2] for x in R]); k = x2 < 3. * np.median(x2); return np.array([x[0] for x, a in zip(R, k) if a]), np.array([x[1] for x, a in zip(R, k) if a])
def curve(A, y, l):
    """D at the inner nodes and its error (from the stars in 20 groups), S, and the width w; l: light of the PSF at the nodes.  D has a prior of zero +- w times the light, with the w that
    makes the data of this exposure most probable, so that a curve within the noise (u band) is not applied."""
    n = A.shape[1]; K = len(NODES) - 2; g = np.arange(len(A)) % 20; best = None; T, Y = A.sum(0), y.sum(0)
    def prior(w): return np.diag(np.r_[[min(w, PRIOR.get(r, 9.)) * x for r, x in zip(NODES[1:-1], l)], np.full(n - K, np.inf)] ** -2.)
    X = np.array([np.linalg.solve(A[g != i].sum(0) + prior(.3), y[g != i].sum(0)) for i in range(20)]); c = np.sqrt(np.mean(19. / 20. * np.sum((X - X.mean(0)) ** 2, 0)[:K] / np.diag(np.linalg.inv(T + prior(.3)))[:K])); T, Y = T / max(c, 1.) ** 2, Y / max(c, 1.) ** 2          # errors as the groups show them
    for w in .005 * 2. ** np.arange(0, 8.1, .5):
        P = prior(w); e = .5 * Y @ np.linalg.solve(T + P, Y) - .5 * np.linalg.slogdet(T + P)[1] + .5 * np.sum(np.log(np.diag(P)[:K]))
        if best is None or e > best[0]: best = e, w
    P = prior(best[1]); D = np.linalg.solve(T + P, Y); return D[:K], np.sqrt(np.diag(np.linalg.inv(T + P)))[:K], D[K:], best[1]
def light(cal):
    """Light of the PSF [1/arcsec2] at the inner nodes, field center."""
    c = min(cal.ic, key=lambda n: np.hypot(float(cal.wcs[cal.ic[n]]['XI0']), float(cal.wcs[cal.ic[n]]['ETA0']))); u = cal.psf_image(c, 2000., 2000., half=30); y, x = np.mgrid[-30:31, -30:31]; r = np.hypot(x, y) * cal.pix; return np.array([np.mean(u[np.abs(r - q) < .12]) for q in NODES[1:-1]]) / cal.pix ** 2
def norm(D):
    r = np.arange(.005, 3.5, .01); return 1. / (1. + float(np.sum(2 * np.pi * r * .01 * np.interp(r, NODES, np.r_[0., D, 0.]))))
def write(psf_fn, D, E, nstar, w):
    from astropy.io import fits; from astropy.table import Table; from legacypipe.forward.fp_turb import commit
    tmp = psf_fn + '.tmp'
    with fits.open(psf_fn) as F:
        N = [h for h in F if h.name not in ('CORE_ADD', 'WINGTERMS')]; h = fits.table_to_hdu(Table(dict(R=NODES, D=np.r_[0., D, 0.], ERR=np.r_[0., E, 0.]), units=dict(R='arcsec', D='1/arcsec2', ERR='1/arcsec2'))); h.name = 'CORE_ADD'
        h.header['CADDNORM'] = (norm(D), 'factor on the whole PSF, D included'); h.header['CADDSTAR'] = (nstar, 'stars used'); h.header['CADDW'] = (w, 'width of the prior, fraction of the light'); h.header['CONTENTS'] = 'light added where the small-scale map ends, from stars of this exposure'; h.header['DATE'] = (time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), 'UTC, when this HDU was made'); h.header['CODEVER'] = (commit(), 'commit of legacypipe')
        n = [x.name for x in N]; i = n.index('PROVENANCE') if 'PROVENANCE' in n else len(N); N.insert(i, h); fits.HDUList(N).writeto(tmp, overwrite=True)
    shutil.copymode(psf_fn, tmp); os.replace(tmp, psf_fn)
def main():
    import fitsio; from legacypipe.forward import fppaths; from legacypipe.forward.fprender import Calib
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--nstar', type=int, default=1800); p.add_argument('--test', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir('lsstcam', a.run)
    for v in a.visits:
        t0 = time.time(); os.environ['LEGACYPIPE_NO_CORE_ADD'] = '1'; pf = fppaths.find_product(rd, 'psf', v); cal = Calib(pf, fppaths.find_product(rd, 'astrom', v), calib_dir=rd); os.environ.pop('LEGACYPIPE_NO_CORE_ADD'); cal.wterms = None; T = fitsio.read(fppaths.find_product(rd, 'stars', v), ext='STARS')
        l = light(cal); A, y = measure(cal, T, v, a.run, a.nproc, a.nstar); D, E, S, w = curve(A, y, l); s = '%d %s %d stars, width %.1f%%; light added [percent of the light there] at' % (v, cal.band, len(A), 100 * w) + ''.join(' %.1f:%+.1f+-%.1f' % x for x in zip(NODES[1:-1], 100 * D / l, 100 * E / l)) + ', norm %.5f' % norm(D)
        if a.test: B, z = measure(cal, T, v, a.run, a.nproc, a.nstar, half=1); D2, E2, _, _ = curve(B, z, l); K = len(D); s += ' | held-out stars (%d)' % len(B) + ''.join(' %+.1f+-%.1f' % x for x in zip(100 * D2 / l, 100 * E2 / l)); x = np.r_[D, np.zeros(B.shape[1] - K)]; s += ' | chi2 gained on them %.0f' % (2 * x @ z.sum(0) - x @ B.sum(0) @ x)
        else: write(pf, D, E, len(A), w)
        print(s + '; %.0f s' % (time.time() - t0), flush=True)
if __name__ == '__main__': main()
