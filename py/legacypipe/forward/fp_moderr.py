"""Error of the PSF model per pixel measured from finished calibration files, for the whole exposure (header FERR of the PSF file) and for every CCD (HDU CCDERR), and the CCDs that fail.  LSSTCam and DECam.

FERR is the same measure as psf_error() of fp_psf6.py: Gaia stars that the PSF fit did not use (G < 19, no masked neighbor), at the positions that the astrometry file gives, with their Gaia BP/RP
spectra as SEDs (as in the fit and in Tractor), flux fitted (DECam: and a local sky; LSSTCam: sky from the image); the error f (fraction of the light of the star in a pixel) makes the sum over the pixels of
light x (residual^2 / (formal variance + (f light)^2) / (1 - leverage) - 1) zero.  Stars with a chi2 above 3 times the median of their half magnitude are left out.

One number for the exposure hides a CCD that fails, because all of its stars are then left out as outliers (2026-12-30: DECam CCDs that had moved by 0.13 to 0.2 arcsec, with errors of 25 to 40%; corner CCDs of
LSSTCam).  So each CCD is measured by itself, with outliers judged among its own stars, all Gaia stars (used by the PSF fit or not), the residuals of the used ones scaled to the level of stars not used by the fit:
HDU CCDERR: CCDNAME, NSTAR, FERR and its uncertainty EFERR, DX, DY [mas] median offset of the stars from the model along the rows and columns and their error EDXY, CHI2 the median chi2 per pixel (with 2 percent), and
FAIL: more than FAILMIN, 3 times the error of the exposure and 4 times its uncertainty above it, or an offset above OFFMAX mas.  Such a CCD is named in a line that starts with FAILED; Tractor does not use it (fpcalib.ccd_failed), and a CCD
whose error is significantly larger than that of the exposure gets its own error as noise term (fpcalib.model_error).

usage: python -m legacypipe.forward.fp_moderr RUN VISIT ... [--camera lsstcam|decam] [--nproc N] [--write]          (decam: inside the legacypipe container)
--write: header FERR, FERR04, FERR08, FERR15, FERRN and HDU CCDERR of the PSF file; the value of the fit stays in FERRFIT."""
import os, sys, argparse, shutil, time, numpy as np
H = 15; _G = {}; FAILMIN, OFFMAX = .08, 60.
def loaders(camera, visit, run):
    """{ccd name: function that returns (image, inverse variance, x0, y0)}"""
    if camera == 'lsstcam':
        from legacypipe.forward import fp_lsst
        def f(c): L = fp_lsst.load_image(c); return L['img'], L['iv'], 0, 0
        return {c.ccdname: (lambda c=c: f(c)) for c in fp_lsst.visit_ccds(int(visit), run=run)}
    from legacypipe.survey import LegacySurveyData
    S = _G.setdefault('survey', LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])); cc = S.find_ccds(expnum=int(visit)); cc.cut(cc.ccd_cuts == 0)
    def g(i): t = S.get_image_object(cc[i]).get_tractor_image(pixPsf=True, hybridPsf=False, normalizePsf=False, trim_edges=False, old_calibs_ok=True); return t.getImage(), t.getInvvar(), t.x0, t.y0
    return {str(cc.ccdname[i]).strip(): (lambda i=i: g(i)) for i in range(len(cc))}
def _ccd(job):
    from scipy.ndimage import shift, spline_filter
    name, t = job; cal = _G['cal']; out = []; dsky = _G['camera'] == 'decam'
    try: img, iv, x0, y0 = _G['load'][name]()
    except Exception as ex: print('CCD %s not read: %s' % (name, repr(ex)[:100]), flush=True); return []
    h_, w_ = img.shape; yy, xx = np.mgrid[-H:H + 1, -H:H + 1]; k_ = np.hypot(xx, yy) <= 15.
    for s in t:
        n = lambda k: s[k] if s[k] != 0 else np.nan
        try: m = cal.render(name, s['ra'], s['dec'], float(s['flux_sky']), n('gr'), n('rz'), n('gz'), s['bprp'], half=H, xp=_G['xp'].get(s['sid']) if _G['xp'] else None)
        except Exception: continue
        ix, iy = m['ix'] - x0, m['iy'] - y0
        if ix - H < 0 or iy - H < 0 or ix + H >= w_ or iy + H >= h_: continue
        sl = (slice(iy - H, iy + H + 1), slice(ix - H, ix + H + 1)); d, w = img[sl].astype(float)[k_], iv[sl].astype(float)[k_]; u = m['image'][k_]; ok = w > 0; r = np.hypot(xx - (m['x'] - m['ix']), yy - (m['y'] - m['iy']))[k_]
        if (~ok[r < 5.]).any(): continue
        v = np.where(ok, 1. / np.where(ok, w, 1.), np.inf); q = np.where(ok, 1. / (v + (.02 * u) ** 2), 0.); a, b, e = np.sum(q * u * u), np.sum(q * u), np.sum(q); dt = max(a * e - b * b, 1e-300)
        if dsky: p, sk = (e * np.sum(q * u * d) - b * np.sum(q * d)) / dt, (a * np.sum(q * d) - b * np.sum(q * u * d)) / dt
        else: p, sk = np.sum(q * u * d) / a, 0.
        if not p > 0: continue
        res = np.where(ok, d - sk - p * u, 0.); lev = np.clip(q * (e * u * u - 2 * b * u + a) / dt, 0., .8)
        # offset of the star from the model: linear fit with the derivatives of the image
        c = spline_filter(m['image'].astype(float), order=3, mode='nearest'); D = [((shift(c, z, order=3, prefilter=False, mode='nearest') - shift(c, -np.array(z), order=3, prefilter=False, mode='nearest')) / .2)[k_] * p for z in ((0., .1), (.1, 0.))]          # change of the image per pixel of motion of the star
        B = np.array([p * u, D[0], D[1]] + ([np.ones(len(u))] if dsky else [])).T
        try: Ni = np.linalg.inv((B * q[:, None]).T @ B); x_ = Ni @ ((B * q[:, None]).T @ (d - sk)); off = (x_[1] / x_[0], x_[2] / x_[0], np.sqrt(Ni[1, 1]), np.sqrt(Ni[2, 2]))
        except np.linalg.LinAlgError: off = (np.nan,) * 4
        out.append((p * u, v, res, lev, r, float(s['gmag_gaia']), int(s['half']), name, off, float(np.mean(np.where(ok, res ** 2 / (v + (.02 * p * u) ** 2), 0.)))))
    return out
def measure(cal, stars, visit, run, nproc=8, nstar=1500, camera='lsstcam', nccd=60):
    """Arrays of all measured stars: held out ones of the whole exposure (nstar at most) and, for the numbers per CCD, up to nccd stars per CCD."""
    from legacypipe.forward.gaia_xpsed import XpTable; from multiprocessing import get_context
    T = stars[(stars['half'] <= 1) & (stars['nmask'] == 0) & (stars['bad'] == 0) & (stars['gmag_gaia'] > 0) & (stars['gmag_gaia'] < 19.) & (stars['flux_sky'] > 0)]; T = T[np.argsort(T['sid'] % 9973)]; held = T['half'] == 1; keep = np.zeros(len(T), bool); keep[np.flatnonzero(held)[:nstar]] = True; nm = np.char.strip(T['ccd'].astype(str))
    for c in np.unique(nm): q = np.flatnonzero((nm == c) & ~held); keep[q[:max(nccd - int(((nm == c) & keep).sum()), 0)]] = True
    T, nm = T[keep], nm[keep]; _G.update(cal=cal, xp=None if cal.xpbins is None or not cal.xpbins.use else XpTable(T['ra'], T['dec']), camera=camera, load=loaders(camera, visit, run)); J = [(c, T[nm == c]) for c in _G['load'] if (nm == c).any()]
    with get_context('fork').Pool(nproc) as P: R = [x for y in P.imap_unordered(_ccd, J, chunksize=1) for x in y]
    M, V, E, L, R_, G, HF, C, O, X2 = [np.array(z) for z in zip(*R)]; b = np.floor(G * 2); rat = np.ones(len(G))
    for x in np.unique(b): rat[b == x] = X2[b == x] / np.median(X2[b == x])
    return dict(M=M, V=V, E=E, L=L, R=R_, G=G, held=HF == 1, ccd=C, off=O, chi2=X2, ratio=rat, good=rat < 3.)
def error(D, lo=0., hi=1e9, sel=None):
    from scipy.optimize import brentq
    s = (D['good'] & D['held']) if sel is None else sel; q = np.isfinite(D['V']) & s[:, None] & (D['M'] > 0) & (D['R'] >= lo) & (D['R'] < hi)
    if q.sum() < 300: return np.nan
    m, v, e, l = D['M'][q], D['V'][q], D['E'][q] ** 2, 1. - D['L'][q]; fun = lambda f: np.sum(m * (e / (v + (f * m) ** 2) / l - 1.)); return 0. if fun(0.) <= 0 else float(brentq(fun, 0., 3., xtol=1e-5))
def _level(D, f, sel):
    """Mean of residual^2 over the variance expected with the error f, weighted by the light, for the stars sel."""
    q = np.isfinite(D['V']) & sel[:, None] & (D['M'] > 0)
    if q.sum() < 300: return 1.
    m = D['M'][q]; return float(np.sum(m * D['E'][q] ** 2 / (D['V'][q] + (f * m) ** 2) / (1. - D['L'][q])) / np.sum(m))
def ccd_errors(D, pix, seed=1):
    """Table of the CCDs (HDU CCDERR)."""
    f = error(D); rg = np.random.default_rng(seed); T = []; t = _level(D, f, D['good'] & ~D['held']) if np.isfinite(f) else 1.
    # the residuals of stars that the fit has used are too small; scaled such that these stars, all CCDs together, give the error f of the stars left out.  (Until 2027-01-01 the errors of the CCDs were multiplied by
    # the ratio of the two errors, which has no meaning in shallow exposures, where the error of the stars of the fit is near zero: 5 in u and through clouds, and good CCDs failed.)
    D = dict(D, E=np.where(D['held'][:, None], D['E'], D['E'] / np.sqrt(np.clip(t, .2, 1.05))))
    for c in np.unique(D['ccd']):
        q = np.flatnonzero(D['ccd'] == c); g = q[D['ratio'][q] < 3. * np.median(D['ratio'][q])]; o = D['off'][g]; o = o[np.isfinite(o).all(1)] * pix * 1e3; e = lambda j: error(D, sel=np.isin(np.arange(len(D['ccd'])), j))
        if len(g) < 5 or len(o) < 5: T.append((c, len(q), np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, False)); continue
        fc = e(g); fb = np.std([_boot(D, rg.choice(g, len(g))) for _ in range(12)]); dx, dy = np.median(o[:, 0]), np.median(o[:, 1]); s = 1.4826 * np.median(np.abs(o[:, :2] - [dx, dy])) * 1.25 / np.sqrt(len(o))
        T.append((c, len(q), fc, fb, dx, dy, s, np.median(D['chi2'][q]), bool((fc > FAILMIN and fc > 3. * f and fc - f > 4. * fb) or (np.hypot(dx, dy) > OFFMAX and np.hypot(dx, dy) > 5. * s))))
    return np.array(T, dtype=[('CCDNAME', 'U8'), ('NSTAR', 'i4'), ('FERR', 'f4'), ('EFERR', 'f4'), ('DX', 'f4'), ('DY', 'f4'), ('EDXY', 'f4'), ('CHI2', 'f4'), ('FAIL', '?')]), f
def _boot(D, j):
    from scipy.optimize import brentq
    q = np.isfinite(D['V'][j]) & (D['M'][j] > 0); m, v, e, l = D['M'][j][q], D['V'][j][q], D['E'][j][q] ** 2, 1. - D['L'][j][q]; fun = lambda f: np.sum(m * (e / (v + (f * m) ** 2) / l - 1.)); return 0. if fun(0.) <= 0 else float(brentq(fun, 0., 3., xtol=1e-4))
def report(T, f, visit, band):
    """Lines for the log: every CCD that fails, and one line for the exposure."""
    L = ['FAILED %s %s %s: error of the PSF model %.1f%% (exposure %.2f%%), stars %.0f, %.0f mas from the model along rows and columns, %d stars' % (visit, band, t['CCDNAME'], 100 * t['FERR'], 100 * f, t['DX'], t['DY'], t['NSTAR']) for t in T[T['FAIL']]]; g = T[np.isfinite(T['FERR'])]
    return L + ['%s %s CCDs: %d measured, %d failed; error median %.2f%%, largest %.2f%% (%s); largest offset %.0f mas (%s)' % (visit, band, len(g), T['FAIL'].sum(), 100 * np.median(g['FERR']), 100 * g['FERR'].max(), g['CCDNAME'][g['FERR'].argmax()], np.hypot(g['DX'], g['DY']).max(), g['CCDNAME'][np.hypot(g['DX'], g['DY']).argmax()])]
def main():
    import fitsio; from astropy.io import fits; from legacypipe.forward import fppaths; from legacypipe.forward.fprender import Calib
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--camera', default='lsstcam', choices=['lsstcam', 'decam']); p.add_argument('--nproc', type=int, default=8); p.add_argument('--astrom'); p.add_argument('--write', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir(a.camera, a.run)
    for v in a.visits:
        t0 = time.time(); pf = fppaths.find_product(rd, 'psf', v); af = os.path.join(a.astrom, 'astrom-%d.fits' % v) if a.astrom else fppaths.find_product(rd, 'astrom', v); cal = Calib(pf, af, calib_dir=rd); D = measure(cal, fitsio.read(fppaths.find_product(rd, 'stars', v), ext='STARS'), v, a.run, a.nproc, camera=a.camera)
        h = fitsio.read_header(pf); w = float(h.get('QFWHM', cal.prm[0])) / cal.pix; f = [error(D), error(D, 0., .4 * w), error(D, .4 * w, .8 * w), error(D, .8 * w, 1.5 * w)]; old = float(h.get('FERRFIT', h.get('FERR', np.nan))); T, _ = ccd_errors(D, cal.pix); n = int((D['good'] & D['held']).sum())
        print('%d %s %d stars: error per pixel [percent] of the fit %.2f, of the files %.2f (within 0.4 FWHM %.2f, 0.4-0.8 %.2f, 0.8-1.5 %.2f); %.0f s' % (v, cal.band, n, 100 * old, *[100 * x for x in f], time.time() - t0), flush=True); print('\n'.join(report(T, f[0], v, cal.band)), flush=True)
        if a.write:
            tmp = pf + '.tmp'
            with fits.open(pf) as F:
                g = F[0].header
                if np.isfinite(old): g['FERRFIT'] = (old, 'FERR of the fit, before later changes of the files')
                for k, x, c in zip(('FERR', 'FERR04', 'FERR08', 'FERR15'), f, ('error of the PSF model per pixel / light in the pixel', 'the same within 0.4 FWHM', '0.4 to 0.8 FWHM', '0.8 to 1.5 FWHM')): g[k] = (x if np.isfinite(x) else -1., c)
                g['FERRN'] = (n, 'stars for FERR'); g['FERRCODE'] = ('fp_moderr.py', 'FERR measured with the finished files'); g['NCCDFAIL'] = (int(T['FAIL'].sum()), 'CCDs that fail (HDU CCDERR)')
                if 'CCDERR' in F: del F['CCDERR']
                h_ = fits.BinTableHDU(np.array([tuple(x) for x in T], dtype=[(n_, 'S8' if n_ == 'CCDNAME' else T.dtype[n_]) for n_ in T.dtype.names]), name='CCDERR'); h_.header['COMMENT'] = 'error of the PSF model of each CCD (fp_moderr.py): FERR per pixel over the light in the pixel; DX, DY, EDXY [mas]'; F.append(h_); F.writeto(tmp, overwrite=True)
            shutil.copymode(pf, tmp); os.replace(tmp, pf)
if __name__ == '__main__': main()
