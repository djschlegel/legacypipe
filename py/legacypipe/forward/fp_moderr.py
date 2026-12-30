"""Error of the PSF model per pixel (header FERR of the PSF file) measured from finished calibration files, for files changed after the fit (LSSTCam).

The same measure as psf_error() of fp_psf6.py: Gaia stars that the PSF fit did not use (G < 19, no masked neighbor), at the positions that the astrometry file gives, with their Gaia BP/RP
spectra as SEDs (as in the fit and in Tractor), flux fitted, sky from the image; the error f (fraction of the light of the star in a pixel) makes the sum over the pixels of light x (residual^2 / (formal variance + (f light)^2) / (1 - leverage) - 1) zero.

usage: python -m legacypipe.forward.fp_moderr RUN VISIT ... [--nproc N] [--write]
--write: header FERR, FERR04, FERR08, FERR15, FERRN of the PSF file; the value of the fit stays in FERRFIT."""
import os, sys, argparse, shutil, time, numpy as np
H = 15; _G = {}
def _ccd(job):
    from legacypipe.forward import fp_lsst
    c, t = job; cal = _G['cal']; out = []
    try: L = fp_lsst.load_image(c)
    except Exception: return []
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]; k_ = np.hypot(xx, yy) <= 15.
    for s in t:
        n = lambda k: s[k] if s[k] != 0 else np.nan; f = float(s['flux_sky'])
        try: m = cal.render(c.ccdname, s['ra'], s['dec'], f, n('gr'), n('rz'), n('gz'), s['bprp'], half=H, xp=_G['xp'].get(s['sid']) if _G['xp'] else None)
        except Exception: continue
        ix, iy = m['ix'], m['iy']
        if ix - H < 0 or iy - H < 0 or ix + H >= L['W'] or iy + H >= L['H']: continue
        sl = (slice(iy - H, iy + H + 1), slice(ix - H, ix + H + 1)); d, w = L['img'][sl].astype(float)[k_], L['iv'][sl].astype(float)[k_]; u = m['image'][k_]; ok = w > 0; r = np.hypot(xx - (m['x'] - ix), yy - (m['y'] - iy))[k_]
        if (~ok[r < 5.]).any(): continue
        v = np.where(ok, 1. / np.where(ok, w, 1.), np.inf); q = np.where(ok, 1. / (v + (.02 * u) ** 2), 0.); p = np.sum(q * u * d) / np.sum(q * u * u); u = p * u; a, b, e = np.sum(q * u * u), np.sum(q * u), np.sum(q); dt = max(a * e - b * b, 1e-300)
        out.append((u, v, np.where(ok, d - u, 0.), np.clip(q * (e * u * u - 2 * b * u + a) / dt, 0., .8), r, float(s['gmag_gaia'])))
    return out
def measure(cal, stars, visit, run, nproc=8, nstar=1500):
    from legacypipe.forward import fp_lsst; from legacypipe.forward.gaia_xpsed import XpTable; from multiprocessing import get_context
    T = stars[(stars['half'] == 1) & (stars['nmask'] == 0) & (stars['bad'] == 0) & (stars['gmag_gaia'] < 19.) & (stars['flux_sky'] > 0)]; T = T[np.argsort(T['sid'] % 9973)[:nstar]]; nm = np.char.strip(T['ccd'].astype(str)); _G['cal'] = cal; _G['xp'] = None if cal.xpbins is None or not cal.xpbins.use else XpTable(T['ra'], T['dec']); J = [(c, T[nm == c.ccdname]) for c in fp_lsst.visit_ccds(int(visit), run=run) if (nm == c.ccdname).any()]
    with get_context('fork').Pool(nproc) as P: R = [x for y in P.imap_unordered(_ccd, J, chunksize=1) for x in y]
    M, V, E, L, R_, G = map(np.array, zip(*R)); c2 = np.mean(np.where(np.isfinite(V), E ** 2 / (V + (.02 * M) ** 2), 0.), 1); b = np.floor(G * 2); good = np.ones(len(G), bool)
    for x in np.unique(b): good[b == x] = c2[b == x] < 3. * np.median(c2[b == x])
    return M, V, E, L, R_, good
def error(D, lo=0., hi=1e9):
    from scipy.optimize import brentq
    M, V, E, L, R, good = D; q = np.isfinite(V) & good[:, None] & (M > 0) & (R >= lo) & (R < hi); m, v, e, l = M[q], V[q], E[q] ** 2, 1. - L[q]
    if q.sum() < 300: return np.nan
    fun = lambda f: np.sum(m * (e / (v + (f * m) ** 2) / l - 1.)); return 0. if fun(0.) <= 0 else float(brentq(fun, 0., 3., xtol=1e-5))
def main():
    import fitsio; from astropy.io import fits; from legacypipe.forward import fppaths; from legacypipe.forward.fprender import Calib
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--astrom'); p.add_argument('--write', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir('lsstcam', a.run)
    for v in a.visits:
        t0 = time.time(); pf = fppaths.find_product(rd, 'psf', v); af = os.path.join(a.astrom, 'astrom-%d.fits' % v) if a.astrom else fppaths.find_product(rd, 'astrom', v); cal = Calib(pf, af, calib_dir=rd); D = measure(cal, fitsio.read(fppaths.find_product(rd, 'stars', v), ext='STARS'), v, a.run, a.nproc)
        h = fitsio.read_header(pf); w = float(h.get('QFWHM', cal.prm[0])) / cal.pix; f = [error(D), error(D, 0., .4 * w), error(D, .4 * w, .8 * w), error(D, .8 * w, 1.5 * w)]; old = float(h.get('FERRFIT', h['FERR']))
        print('%d %s %d stars: error per pixel [percent] of the fit %.2f, of the files %.2f (within 0.4 FWHM %.2f, 0.4-0.8 %.2f, 0.8-1.5 %.2f); %.0f s' % (v, cal.band, D[5].sum(), 100 * old, *[100 * x for x in f], time.time() - t0), flush=True)
        if a.write:
            tmp = pf + '.tmp'
            with fits.open(pf) as F:
                g = F[0].header; g['FERRFIT'] = (old, 'FERR of the fit, before later changes of the files')
                for k, x in zip(('FERR', 'FERR04', 'FERR08', 'FERR15'), f): g[k] = x
                g['FERRN'] = int(D[5].sum()); g['FERRCODE'] = ('fp_moderr.py', 'FERR measured with the finished files'); F.writeto(tmp, overwrite=True)
            shutil.copymode(pf, tmp); os.replace(tmp, pf)
if __name__ == '__main__': main()
