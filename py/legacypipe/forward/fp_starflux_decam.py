"""Brightness of the bright and the variable stars in DECam exposures, measured on the light around them in the Community Pipeline images.

The same as fp_sky.py does for LSSTCam, without a sky of our own: DECam images keep the sky that legacypipe subtracts (splinesky).  Here the sky of every CCD is a polynomial of order 2, fitted together with
the brightness of the stars in medians of 32 x 32 pixels.  The light around a star on a CCD, or up to 25 arcsec beside it, is then measured in rings from 8 to 60 arcsec (fp_starflux.py).

Profile of the halos [1/arcsec^2] over the flux of the star: static/halo-v1/halo-decam.ecsv, mean of 2,371 exposures of DR11 (constant stars of G < 7.5), on the CCD of the star and on the other CCDs: in z half of
the light at 15 to 50 arcsec is spread inside the sensor and stays on the CCD of the star.

Output: sky/<night>/sky-<expnum>.fits of the run, with the HDU STARS alone (see fp_starflux.py).  legacypipe multiplies the halos with its column RATIO (halos.star_ratio), in the fit of the splinesky and in Tractor;
RATIO is relative to the flux that legacypipe predicts from Gaia (gaiacat.gaia_to_decam).

usage: python -m legacypipe.forward.fp_starflux_decam RUN EXPNUM ... [--light-curves FILE] [--ccds FILE] [--nproc N] [--outdir DIR]
   --light-curves: brightness in other exposures, for stars off the CCDs; --ccds: survey-ccds file with the exposures (default: that of DR11)"""
import os, sys, time, argparse, numpy as np
from legacypipe.forward import fppaths, fp_starflux
PIX, WIDE, FINE = .262, 32, 4
GMAX = 11.                                       # fainter stars are left out: their halos are less than 0.1% of the sky beyond 30 arcsec
RNEAR, BESIDE = 60., 25.                         # [arcsec] outer radius of the rings; stars farther than BESIDE from a CCD are measured in the bins alone, which is better there
STRENGTH = dict(g=.97, r=.94, i=.91, z=.99)         # mean of HALOFAC over 1,225 exposures; from one to another it changes by 0.09 (z: 0.04)
CCDS = '/dvs_ro/cfs/cdirs/cosmo/data/legacysurvey/dr11/survey-ccds-decam-dr11.kd.fits'
def reach(G): return np.interp(G, [3., 4.5, 6., 7.5, 9., 11.], [1300., 1000., 700., 450., 250., 130.])
def inner(G): return np.interp(G, [2., 4., 6., 7.5, 8.7], [60., 30., 18., 14., 12.])
class Profile(object):
    """Light around a star over its flux [1/arcsec^2] at r [arcsec], on its own CCD and on the others; zero beyond the last radius of the table."""
    def __init__(self, band, fn=None):
        from astropy.table import Table
        t = Table.read(fn or fppaths.static('decam', 'halo-v1', 'halo-decam.ecsv')); self.l = np.log(np.array(t['R'], float)); self.own, self.oth = [np.log(np.array(t['%s_%s' % (k, band)], float)) for k in ('OWN', 'OTHER')]; self.rmax = float(t['R'][-1])
    def __call__(self, r, own): r = np.asarray(r, float); return np.where(r > self.rmax, 0., np.exp(np.interp(np.log(np.maximum(r, 1.)), self.l, self.own if own else self.oth)))
_profiles = {}
def halo_profile(band):
    """For halos.decam_halo_model: the Profile of a filter (strength: mean HALOFAC), or None for a filter without one or if no run of our calibrations is in use."""
    from legacypipe.forward.fpcalib import run_dirs
    if band not in STRENGTH or not run_dirs(): return None
    if band not in _profiles:
        fn = fppaths.static('decam', 'halo-v1', 'halo-decam.ecsv'); _profiles[band] = p = Profile(band, fn) if os.path.exists(fn) else None
        if p is not None: p.strength = STRENGTH[band]
    return _profiles[band]
def medians(I, bad, b, need):
    """Medians of the good pixels in b x b bins, NaN with fewer than the share `need` of them."""
    h, w = I.shape[0] // b, I.shape[1] // b; A = np.where(bad, np.inf, I)[:h * b, :w * b].reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, b * b); A.sort(-1); n = np.isfinite(A).sum(-1); g = lambda k: np.take_along_axis(A, np.clip(k, 0, b * b - 1)[..., None], -1)[..., 0]; return np.where(n >= need * b * b, .5 * (g((n - 1) // 2) + g(n // 2)), np.nan)
def tangent(ra, de, r0, d0):
    a, d, e = np.deg2rad(np.asarray(ra) - r0), np.deg2rad(de), np.deg2rad(d0); q = np.sin(e) * np.sin(d) + np.cos(e) * np.cos(d) * np.cos(a); s = np.rad2deg(3600.); return s * np.cos(d) * np.sin(a) / q, s * (np.cos(e) * np.sin(d) - np.sin(e) * np.cos(d) * np.cos(a)) / q
def stars(r0, d0, band, mjd, rmax=1.6):
    """Gaia stars of G < GMAX around the boresight, at the epoch, with the flux [nanomaggy] that legacypipe predicts."""
    import healpy as hp; from legacypipe.forward import fp_distort; from legacypipe.gaiabright import scatter; from legacypipe.gaiacat import gaia_to_decam
    keep = fp_distort.gaia_astrom_ok; fp_distort.gaia_astrom_ok = lambda a, *k: np.ones(len(a), bool)
    try: g = np.concatenate([fp_distort.gaia_read_pix(int(p), ['SOURCE_ID', 'RA', 'DEC', 'PMRA', 'PMDEC', 'PARALLAX', 'REF_EPOCH', 'PHOT_G_MEAN_MAG', 'PHOT_BP_MEAN_MAG', 'PHOT_RP_MEAN_MAG'], GMAX) for p in hp.query_disc(32, hp.ang2vec(r0, d0, lonlat=True), np.deg2rad(rmax), inclusive=True, nest=True)])
    finally: fp_distort.gaia_astrom_ok = keep
    f = lambda k: np.array(g[k], float); z = lambda k: np.nan_to_num(f(k)); ra, de = fp_distort.gaia_epoch(f('RA'), f('DEC'), z('PMRA'), z('PMDEC'), z('PARALLAX'), f('REF_EPOCH'), mjd); x, y = tangent(ra, de, r0, d0); k = np.hypot(x, y) < rmax * 3600.
    class T(object): pass
    t = T(); t.phot_g_mean_mag, t.phot_bp_mean_mag, t.phot_rp_mean_mag = [np.nan_to_num(f('PHOT_%s_MEAN_MAG' % b)) for b in ('G', 'BP', 'RP')]; flux = 10. ** (-.4 * (np.array(gaia_to_decam(t, [band])[0], float) - 22.5)); sid = np.array(g['SOURCE_ID'], np.int64); s = scatter(sid, fppaths.gaia_release()[2:]); bp, rp = f('PHOT_BP_MEAN_MAG'), f('PHOT_RP_MEAN_MAG'); col = np.where((bp != 0) & (rp != 0), bp - rp, np.nan)
    S = dict(ra=ra, dec=de, G=f('PHOT_G_MEAN_MAG'), col=col, flux=flux, x=x, y=y, id=sid, sg=s[:, 0], scatter=fp_starflux.scatter_in(band, *s.T)); return {q: v[k] for q, v in S.items()}
def header_wcs(H):
    from astropy.wcs import WCS; from astropy.io.fits import Header
    h = Header()
    for r in H.records():
        n = r.get('name') or ''
        if n.startswith(('CTYPE', 'CRVAL', 'CRPIX', 'CD1_', 'CD2_', 'PV1_', 'PV2_', 'CUNIT', 'EQUINOX', 'RADESYS')): h[n] = r['value']
    h['NAXIS'] = 2; return WCS(h)
def read_ccd(a):
    """One CCD: wide bins [nanomaggy/arcsec^2] with their tangent-plane positions, and around every star on it or beside it the fine bins."""
    import fitsio, warnings
    warnings.filterwarnings('ignore'); c, S, r0, d0 = a; fn = os.path.join(fppaths.cp_dir(), str(c['image_filename']).strip()); k = int(c['image_hdu']); F = fitsio.FITS(fn)[k]; w = header_wcs(F.read_header()); I = F.read().astype(np.float32); M = fitsio.FITS(fn.replace('_ooi_', '_ood_'))[k].read(); ny, nx = I.shape
    bad = ~((M == 0) | (M == 7)) | (I == 0) | ~np.isfinite(I); I /= 10. ** (.4 * (float(c['ccdzpt']) + 2.5 * np.log10(float(c['exptime'])) - 22.5)) * PIX ** 2; W = medians(I, bad, WIDE, .4); gx, gy = [(np.arange(n // WIDE) + .5) * WIDE - .5 for n in (nx, ny)]
    # positions: polynomial of order 2 through 3 x 3 points
    u = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1); X, Y = [q.ravel() for q in np.meshgrid([0., nx / 2., nx - 1.], [0., ny / 2., ny - 1.])]; ra, de = w.all_pix2world(X, Y, 0); co = np.linalg.lstsq(u(X / nx, Y / ny), np.stack(tangent(ra, de, r0, d0), 1), rcond=None)[0]; GX, GY = np.meshgrid(gx, gy); P = u(GX / nx, GY / ny) @ co
    d = np.hypot(S['x'] - P[..., 0].mean(), S['y'] - P[..., 1].mean()); J = np.flatnonzero(d < reach(S['G']) + 700.); px, py = w.all_world2pix(S['ra'][J], S['dec'][J], 0, quiet=True); out = []; f = None
    for j, x, y in zip(J, px, py):
        if not np.isfinite(x + y): continue
        dist = float(np.hypot(max(-x - .5, x - nx + .5, 0.), max(-y - .5, y - ny + .5, 0.)) * PIX)
        if dist > reach(S['G'][j]): continue
        cut = None
        if dist < BESIDE and S['fit'][j]:
            if f is None: f = medians(I, bad, FINE, .6); fx, fy = [(np.arange(n // FINE) + .5) * FINE - .5 for n in (nx, ny)]
            l = RNEAR / PIX; a, b = slice(*np.searchsorted(fx, [x - l, x + l])), slice(*np.searchsorted(fy, [y - l, y + l])); dx, dy = np.meshgrid(fx[a] - x, fy[b] - y); cut = dict(T=f[b, a], r=np.hypot(dx, dy) * PIX, az=np.arctan2(dy, dx), X=(u((dx + x) / nx, (dy + y) / ny) @ co), u=dx + x, v=dy + y)
        out.append((int(j), float(x), float(y), dist, cut))
    return dict(name=str(c['ccdname']).strip(), W=W, X=P[..., 0], Y=P[..., 1], stars=out, shape=(ny, nx))
def strength(band, a, e):
    """Strength of the halos of an exposure: that of its constant stars a with the errors e, and the mean of all exposures; outliers left out."""
    w, v = [STRENGTH.get(band, 1.)], [.09]; x = float(np.median(a)) if len(a) > 2 else w[0]; k = np.abs(a - x) < 4. * np.hypot(e, .06); a, v = np.append(w, a[k]), np.append(v, np.hypot(e[k], .06)); return float(np.sum(a / v ** 2) / np.sum(v ** -2.))
def needed(c, S, r0, d0, ncon=12):
    """CCDs (rows of c) that the light of variable stars reaches, and those with the ncon brightest constant stars of G > 5, for the strength of the halos."""
    x, y = tangent(c['ra'], c['dec'], r0, d0); d = np.hypot(S['x'][:, None] - x, S['y'][:, None] - y); v = S['fit'] & (S['scatter'] > 0); k = (d[v] < np.minimum(reach(S['G'][v]), fp_starflux.FAR)[:, None] + 660.).any(0); on = (np.abs(S['x'][:, None] - x) < 570.) & (np.abs(S['y'][:, None] - y) < 280.); q = np.flatnonzero(S['fit'] & (S['scatter'] == 0) & (S['G'] > 5.) & on.any(1)); k[on[q[np.argsort(S['G'][q])[:ncon]]].any(0)] = True; return k
def measure(c, curves=None, pool=None, halo=None):
    """Table STARS of the exposure with these rows of the survey-ccds table, and some numbers about it."""
    band = str(c['filter'][0]).strip(); mjd = float(c['mjd_obs'][0]) + .5 * float(c['exptime'][0]) / 86400.; r0, d0 = float(np.median(c['ra'])), float(np.median(c['dec'])); S = stars(r0, d0, band, mjd); S['fit'] = fp_starflux.chosen(S['G'], S['sg']); c = c[needed(c, S, r0, d0)]; P = Profile(band, halo)
    if not len(c): raise RuntimeError('no star to measure')
    R = list((pool.map if pool else map)(read_ccd, [(q, S, r0, d0) for q in c])); lev = float(np.nanmedian([np.nanmedian(r['W']) for r in R])); tg = np.array(sorted(set(j for r in R for j, _, _, _, _ in r['stars'] if S['fit'][j])), int); K = len(tg); num = {j: k for k, j in enumerate(tg)}; dist = np.full(K, 1e9); ccd = np.array([''] * K, 'U8')
    u = lambda r: np.stack([np.ones(r['W'].size)] + [q.ravel() for q in (lambda x, y: (x, y, x * x, x * y, y * y))(*np.meshgrid(np.linspace(-1, 1, r['W'].shape[1]), np.linspace(-1, 1, r['W'].shape[0])))]); light = lambda X, Y, j, own: S['flux'][j] * P(np.hypot(X - S['x'][j], Y - S['y'][j]), own)
    for r in R:
        H = np.zeros(r['W'].shape); near = np.zeros(H.shape, bool); r['m'] = []
        for j, x, y, d, cut in r['stars']:
            m = light(r['X'], r['Y'], j, d == 0); near |= np.hypot(r['X'] - S['x'][j], r['Y'] - S['y'][j]) < inner(S['G'][j])
            if S['fit'][j]: r['m'].append((num[j], m.ravel())); k = num[j]; ccd[k] = r['name'] if d < dist[k] else ccd[k]; dist[k] = min(dist[k], d)
            else: H += m
        r['y'] = (r['W'] - H).ravel(); r['ok'] = np.isfinite(r['y']) & ~near.ravel(); r['B'] = u(r); r['s'] = 2e-3 * lev
    con = (S['scatter'][tg] == 0) & (dist == 0) & (S['G'][tg] > 5.); p0 = 10. ** (-.4 * fp_starflux.red('decam', band, S['col'][tg])); e0 = p0 * fp_starflux.prior_error(S['scatter'][tg], S['col'][tg]); LC = fp_starflux.LightCurves(curves, 'decam') if curves else None
    for k, j in enumerate(tg):
        v = LC.value(S['id'][j], band, mjd) if LC is not None and S['scatter'][j] > 0 else None
        if v is not None: p0[k], e0[k] = v
    # brightness of the stars and the sky of every CCD together; the sky is eliminated CCD by CCD
    f = np.ones(K); fac = 1.
    for it in range(8):
        N, b = np.diag(1. / (3. * np.ones(K)) ** 2), fac * np.ones(K) / 9.
        for r in R:
            ks = np.array([k for k, _ in r['m']], int); M = np.array([m for _, m in r['m']]) if len(ks) else np.zeros((0, r['y'].size)); t = f[ks] @ M; v = r['s'] ** 2 + (.06 * t) ** 2 + (5e-4 * lev) ** 2; w = np.where(r['ok'] & ((np.abs(r['res']) < 4. * np.sqrt(v)) if it else True), 1. / v, 0.); r['w'] = w
            if (w > 0).sum() < 200: r['w'] = w * 0; continue
            y = np.where(w > 0, r['y'], 0.); BB = (r['B'] * w) @ r['B'].T; By = r['B'] @ (w * y)
            if len(ks): BM = (r['B'] * w) @ M.T; C = np.linalg.solve(BB, BM); N[np.ix_(ks, ks)] += (M * w) @ M.T - BM.T @ C; b[ks] += M @ (w * y) - C.T @ By
        f = np.linalg.solve(N, b)
        for r in R:
            ks = [k for k, _ in r['m']]; t = sum(f[k] * m for k, m in r['m']) if ks else 0. * r['y']; w = r['w']; r['c'] = np.linalg.solve((r['B'] * w) @ r['B'].T, r['B'] @ (w * np.where(w > 0, r['y'] - t, 0.))) if w.any() else np.r_[np.nanmedian(r['W']), np.zeros(5)]; r['res'] = np.nan_to_num(r['y'] - t - r['c'] @ r['B']); q = r['ok'] & (np.abs(t) < 2e-3 * lev); r['s'] = 1.4826 * np.median(np.abs(r['res'][q])) if q.sum() > 100 else r['s']
        if it > 1: fac = strength(band, f[con], np.full(con.sum(), .15))
    top = np.zeros(K)          # largest light of the star in a bin that is used, over the sky: what is left uneven in the sky is about 1% of it
    for r in R:
        for k, m in r['m']: top[k] = max(top[k], float((m * r['ok']).max()) / lev)
    # rings
    rings = np.full((K, 2), np.nan)
    for it in range(2):
        for k, j in enumerate(tg):
            rows = []
            for r in R:
                for i, x, y, d, cut in r['stars']:
                    if i != j or cut is None: continue
                    ny, nx = r['shape']; n = lambda q, m: 2. * (q - .5 * (WIDE - 1)) / (m // WIDE * WIDE - WIDE) - 1.; a, b_ = n(cut['u'], nx), n(cut['v'], ny); sky = np.tensordot(r['c'], np.stack([np.ones_like(a), a, b_, a * a, a * b_, b_ * b_]), 1); D = cut['T'] - sky
                    for o, _, _, do, _ in r['stars']:
                        if o != j and np.hypot(S['x'][o] - S['x'][j], S['y'][o] - S['y'][j]) < reach(S['G'][o]) + RNEAR: D = D - light(cut['X'][..., 0], cut['X'][..., 1], o, do == 0) * (f[num[o]] if o in num else fac)
                    g = cut['r'] > max(8., .8 * inner(S['G'][j])); m = S['flux'][j] * P(cut['r'], d == 0); rows.append(fp_starflux.sectors(cut['r'][g], cut['az'][g], D[g], m[g], edges=8. * 1.15 ** np.arange(16)))
            t = np.concatenate(rows) if rows else np.zeros((0, 4))
            if len(t) >= 20: x = fp_starflux.solve(t[:, 1], t[:, 2], t[:, 3], lev, sky=1e-3, offset=6e-3); rings[k] = x[0], fp_starflux.ring_error(*x, dist[k] > 0, floor=.05)
        ok = np.isfinite(rings[:, 0]); f = np.where(ok, np.maximum(rings[:, 0], .005), f)
    fac = strength(band, *rings[con & np.isfinite(rings[:, 0]) & (rings[:, 1] < .3)].T); p0, e0 = p0 * fac, e0 * fac
    ef = np.hypot(.01 / np.maximum(top, 1e-4), .15 * np.abs(f)); d, e = np.where(ok, rings[:, 0], f), np.where(ok, rings[:, 1], ef); far = ~ok & ((dist > fp_starflux.FAR) | (top < .005)) | ~fp_starflux.plausible(d, e, p0, e0, fp_starflux.most(S['col'][tg])); w1 = np.where(far, 0., 1. / e ** 2); w0 = 1. / e0 ** 2; a = np.maximum((w0 * p0 + w1 * d) / (w0 + w1), .005); ea = (w0 + w1) ** -.5
    return fp_starflux.table(S, tg, a, ea, a, ea, p0, e0, rings, dist, ccd, unit=1.), dict(band=band, mjd=mjd, factor=fac, level=lev, nstar=K, left=float(np.median([r['s'] for r in R]) / lev), light=top)
def main():
    import fitsio; from multiprocessing import get_context; from astropy.io import fits; from legacypipe.forward import provenance
    p = argparse.ArgumentParser(description='brightness of bright and variable stars in DECam exposures'); p.add_argument('run'); p.add_argument('expnums', type=int, nargs='+'); p.add_argument('--light-curves'); p.add_argument('--ccds', default=CCDS); p.add_argument('--nproc', type=int, default=8); p.add_argument('--outdir', help='write DIR/sky-<expnum>.fits instead of the file of the run'); p.add_argument('--halo', help='file with the profiles of the halos'); a = p.parse_args(); provenance.begin(a)
    T = fitsio.FITS(a.ccds)[1]; n = {c.lower(): c for c in T.get_colnames()}; e = T.read(columns=[n['expnum']])[n['expnum']]; rows = np.flatnonzero(np.isin(e, a.expnums)); C = T.read(rows=rows, columns=[n[c] for c in ('expnum', 'ccdname', 'filter', 'mjd_obs', 'exptime', 'ra', 'dec', 'image_filename', 'image_hdu', 'ccdzpt', 'ccd_cuts')]); C.dtype.names = [c.lower() for c in C.dtype.names]; C = C[C['ccd_cuts'] == 0]
    with get_context('fork').Pool(a.nproc) as pool:
        for v in a.expnums:
            t0 = time.time(); c = C[C['expnum'] == v]; provenance.item()
            if not len(c): print(v, 'no usable CCD in', a.ccds); continue
            try:
                t, h = measure(c, a.light_curves, pool, a.halo); fn = os.path.join(a.outdir, 'sky-%d.fits' % v) if a.outdir else fppaths.product('decam', a.run, 'sky', v, fppaths.night_of('decam', v, h['mjd']), mkdir=True); P = fits.PrimaryHDU(); q = fp_starflux.hdu(t)
                for k, x, s in (('INSTRUME', 'DECam', ''), ('EXPNUM', v, ''), ('BAND', h['band'], ''), ('MJD', h['mjd'], 'middle of the exposure'), ('LEVEL', h['level'], '[nanomaggy/arcsec2] median sky'), ('NFITTED', h['nstar'], 'stars whose brightness was measured (HDU STARS)'), ('HALOFAC', h['factor'], 'strength of the halos, from the constant stars; in RATIO, and to be used for all other stars'), ('LEFT', 100. * h['left'], '[percent of the sky] uneven sky, bins of 32 pixels')): P.header[k] = (x, s)
                fits.HDUList([P, q]).writeto(fn + '.part', overwrite=True); provenance.stamp(fn + '.part', fn); os.chmod(fn + '.part', 0o640); os.replace(fn + '.part', fn); print('%d %s stars measured %d, variable %d; strength of the halos %.3f; uneven sky %.2f%%; %.0f s' % (v, h['band'], h['nstar'], (t['SCATTER'] > 0).sum(), h['factor'], 100 * h['left'], time.time() - t0), flush=True)
            except Exception: import traceback; print('%d failed: %s' % (v, traceback.format_exc()[-600:]), flush=True)
if __name__ == '__main__': main()
