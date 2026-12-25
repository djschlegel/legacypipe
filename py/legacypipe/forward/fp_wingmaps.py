"""Light beyond the core of a DECam exposure (the default since 2026-12-22): three seeing-free maps per band, shared by all exposures and convolved with
the exposure's own core (fprender.Calib.pca_outer), c_1 (core * U_1) + c_2 (core * U_2) + c_3 (core * U_3).  They hold the wings and the diffraction
spikes.  This step fits the three coefficients of one exposure, and one background level, to the pixels between the taper of the small-scale map
and 8.1 arcsec of isolated Gaia stars of G 10.5-16.5 (DR11 neighbors masked), and writes them into the PSF file as HDU WINGPCA (columns C0, CXI, CETA;
header BASISFN, KHALF, PEDESTAL) with WINGPCA = T in the primary header.  The HDUs WING and WINGQ (wing table and quadrupole, the default before) stay
in files that have them and are then not used.  The model columns come from the renderer itself, so fit and rendering agree.
Held-out test, printed and written to OUT.ecsv: fitted on the stars of one half, chi^2 per pixel on the other, both ways.
Maps: $FORWARD_CALIB_DIR/decam/static/wingmaps/wingmaps-<band>.fits, HDU U, made from 144 exposures per band by studies/wing_stack2.py and wing_basis.py.
Run after fp_psf6 inside the legacypipe container.   usage: python -m legacypipe.forward.fp_wingmaps PREFIX EXPNUM [OUT.ecsv] [NPROC]
   PREFIX: PREFIX-psf.fits (changed in place) and PREFIX-astrom.fits; or run:RUN for the files of a calibration run (OUT.ecsv is then needed)"""
import os, sys, time, shutil, numpy as np, fitsio
from legacypipe.forward import fprender, fppaths, provenance
provenance.begin()
pre, expnum = sys.argv[1], int(sys.argv[2]); outpsf, astromfn = [fppaths.find_product(fppaths.run_dir('decam', pre[4:]), k, expnum) if pre.startswith('run:') else pre + '-%s.fits' % k for k in ('psf', 'astrom')]; outfn = sys.argv[3] if len(sys.argv) > 3 else pre + '-wingmaps.ecsv'
KB = 3; nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 32
basisrel = os.path.join('decam', 'static', 'wingmaps', 'wingmaps-%s.fits' % str(fitsio.read_header(outpsf)['BAND']).strip()); basisfn = os.path.join(fppaths.root('FORWARD_CALIB_DIR'), basisrel)
if not os.path.exists(basisfn): print('no wing maps for this band (%s): PSF file unchanged' % basisfn); sys.exit(0)
MASK = 'dr11'; TDIR = os.path.join(os.environ.get('FORWARD_REFCAT_DIR', '/dvs_ro/cfs/cdirs/cosmo/data/legacysurvey/dr11/south/tractor'))
BR = fitsio.read('/dvs_ro/cfs/cdirs/cosmo/data/legacysurvey/dr11/south/survey-bricks-dr11-south.fits.gz', columns=['brickname', 'ra1', 'ra2', 'dec1', 'dec2'])
CB = fprender.Calib(outpsf, astromfn); CB.wing = None; CB.wingq = None; CB.outer = None
CD = fprender.Calib(outpsf, astromfn)
CP = fprender.Calib(outpsf, astromfn); CP.wing = None; CP.wingq = None; CP.outer = None
_U = fitsio.read(basisfn, ext='U').astype(float); _uh = fitsio.read_header(basisfn, ext='U')
# core kernel half-size [basis nodes]: 9 nodes (2.36") at the default map radius of 2.5", grown in proportion when the map
# radius grows with poor seeing (fixed 9 truncated the core of 784309-g, map radius 3.37")
KHALF = max(9, int(round(9 * CB.rcore / 2.5)))
CP.pca = (np.zeros((KB, 3)), _U[:KB], float(_uh['CDELT1']), int(round(float(_uh['CRPIX1']))) - 1, KHALF)
R = 32; STEP = 0.262; NG = 63; C0 = 31.; NN = NG * NG; SYS = 0.05; RMIN = CB.rcore - CB.taperw; RMAX = 8.1
def dr11_sources(wcs, W, H, band):
    """DR11 Tractor sources (brick_primary) over the CCD: x, y (0-indexed pixels), mag in the band, shape_r [arcsec]."""
    cr, cd_ = wcs.pixelxy2radec(np.array([1, W, 1, W, W / 2.]), np.array([1, 1, H, H, H / 2.]))
    d0, d1 = cd_.min() - 0.01, cd_.max() + 0.01; ra = np.asarray(cr) % 360
    if ra.max() - ra.min() > 180: ra = np.where(ra > 180, ra - 360, ra)
    pad = 0.01 / max(np.cos(np.radians(max(abs(d0), abs(d1)))), 0.05); r0, r1 = ra.min() - pad, ra.max() + pad
    bra1 = np.where(r0 < 0, np.where(BR['ra1'] > 180, BR['ra1'] - 360, BR['ra1']), BR['ra1']); bra2 = np.where(r0 < 0, np.where(BR['ra2'] > 180, BR['ra2'] - 360, BR['ra2']), BR['ra2'])
    k = (bra2 >= r0) & (bra1 <= r1) & (BR['dec2'] >= d0) & (BR['dec1'] <= d1)
    out = []
    for b in BR['brickname'][k]:
        b = str(b).strip(); fn = os.path.join(TDIR, b[:3], 'tractor-%s.fits' % b)
        if not os.path.exists(fn): continue
        t = fitsio.read(fn, columns=['ra', 'dec', 'flux_' + band, 'shape_r', 'brick_primary'])
        out.append(t[t['brick_primary']])
    if not out: return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
    t = np.concatenate(out); _, x, y = wcs.radec2pixelxy(t['ra'], t['dec']); x = x - 1.; y = y - 1.
    k = (x > -60) & (x < W + 60) & (y > -60) & (y < H + 60); t = t[k]; x = x[k]; y = y[k]
    mag = 22.5 - 2.5 * np.log10(np.maximum(t['flux_' + band], 1e-3))
    return x, y, mag, np.nan_to_num(t['shape_r'])

def half_of(sid): return ((np.asarray(sid).astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(63)).astype(int)

def one_ccd(ccd):
    from legacypipe.survey import radec_at_mjd
    from legacypipe.gaiacat import GaiaCatalog, gaia_to_decam
    from scipy.spatial import cKDTree
    name = str(ccd.ccdname).strip(); band = str(ccd.filter).strip(); out = []
    if name not in CB.ic: return out
    im = SURVEY.get_image_object(ccd)
    tim = im.get_tractor_image(pixPsf=True, hybridPsf=False, normalizePsf=False, trim_edges=False)
    img = tim.getImage(); iv = tim.getInvvar(); H, W = img.shape; x0, y0 = tim.x0, tim.y0
    mjd = tim.time.toMjd() + 0.5 * float(ccd.exptime) / 86400.
    gaia = GaiaCatalog().get_catalog_in_wcs(tim.subwcs)
    ep = gaia.ref_epoch.astype(float); ep[ep == 0] = np.median(ep[ep > 0]) if np.any(ep > 0) else 2016.0
    ra_e, dec_e = radec_at_mjd(gaia.ra, gaia.dec, ep, np.nan_to_num(gaia.pmra), np.nan_to_num(gaia.pmdec), np.nan_to_num(gaia.parallax), mjd)
    g = gaia.phot_g_mean_mag.astype(float); bprp = (gaia.phot_bp_mean_mag - gaia.phot_rp_mean_mag).astype(float)
    okc = np.isfinite(bprp) & (gaia.phot_bp_mean_mag != 0) & (gaia.phot_rp_mean_mag != 0); mg = gaia_to_decam(gaia, [band])[0]
    haspm = np.isfinite(gaia.pmra) & np.isfinite(gaia.pmdec) & np.isfinite(gaia.parallax) & ((gaia.pmra != 0) | (gaia.pmdec != 0))
    _, gx, gy = tim.subwcs.radec2pixelxy(ra_e, dec_e); gx = gx - 1.; gy = gy - 1.
    fl = 10 ** (-0.4 * np.where(np.isfinite(g) & (g > 0), g, 30.)); tree = cKDTree(np.vstack([gx, gy]).T)
    sel = np.flatnonzero(np.isfinite(g) & (g >= 10.5) & (g < 16.5) & haspm & okc & (gaia.astrometric_excess_noise < 1)
                         & (gx > R + 2) & (gx < W - R - 3) & (gy > R + 2) & (gy < H - R - 3))
    py, px = np.mgrid[-R:R + 1, -R:R + 1]
    ttree = None
    if MASK == 'dr11':
        tx, ty, tmag, tsr = dr11_sources(tim.subwcs, W, H, band)
        if len(tx): ttree = cKDTree(np.vstack([tx, ty]).T); trad = np.maximum(np.minimum(1.5 + 0.75 * np.maximum(0., 22. - tmag), 8.), 2. * tsr)
    for j in sel:
        nb = [k for k in tree.query_ball_point([gx[j], gy[j]], 10. / 0.262) if k != j]
        if any(fl[k] > 0.01 * fl[j] for k in nb): continue
        rb = CB.render(name, float(ra_e[j]), float(dec_e[j]), 1.0, bprp=float(bprp[j]), half=R, bf=False)
        rd = CD.render(name, float(ra_e[j]), float(dec_e[j]), 1.0, bprp=float(bprp[j]), half=R, bf=False)
        r0 = CP.render(name, float(ra_e[j]), float(dec_e[j]), 1.0, bprp=float(bprp[j]), half=R, bf=False, pca_coefs=np.zeros((KB, 3)))['unit']
        cols = []
        for kb in range(KB):
            e_ = np.zeros((KB, 3)); e_[kb, 0] = 1.
            cols.append(CP.render(name, float(ra_e[j]), float(dec_e[j]), 1.0, bprp=float(bprp[j]), half=R, bf=False, pca_coefs=e_)['unit'] - r0)
        ix, iy = rb['ix'] - x0, rb['iy'] - y0
        if ix - R < 0 or iy - R < 0 or ix + R >= W or iy + R >= H: continue
        d = img[iy - R:iy + R + 1, ix - R:ix + R + 1].astype(float); w = iv[iy - R:iy + R + 1, ix - R:ix + R + 1].astype(float)
        for k in nb:                                                   # other Gaia stars: 2 arcsec around them out
            w[np.hypot(px - (gx[k] - ix), py - (gy[k] - iy)) * 0.262 < 2.] = 0.
        if MASK == 'dr11' and ttree is not None:                       # DR11 neighbors (wing_stack2.py rule)
            for kk in ttree.query_ball_point([gx[j], gy[j]], R * 1.42 + 8. / 0.262):
                if np.hypot(tx[kk] - gx[j], ty[kk] - gy[j]) * 0.262 < 1.0: continue
                w[np.hypot(px - (tx[kk] - ix), py - (ty[kk] - iy)) * 0.262 < trad[kk]] = 0.
        qE, qN = rb['qE'], rb['qN']; rr = np.hypot(qE, qN); ok = w > 0
        c = ok & (rr < 2.0); den = np.sum(w[c] * rb['unit'][c] ** 2); fcore = np.sum(w[c] * rb['unit'][c] * d[c]) / den if den > 0 else 0.
        k = ok & (rr >= RMIN) & (rr < RMAX)
        mk = np.array([c_[k] for c_ in cols])
        sat = int(((~ok) & (rr < 1.5)).sum())
        out.append(dict(sid=int(gaia.source_id[j]), g=float(g[j]), mpred=float(mg[j]), xi=rb['xi'], eta=rb['eta'], sat=sat, fcore=float(fcore),
                        d=d[k].astype(np.float32), w=w[k].astype(np.float32), ub=rb['unit'][k].astype(np.float32), ud=rd['unit'][k].astype(np.float32), u0=r0[k].astype(np.float32), mk=mk.astype(np.float32),
                        r=rr[k].astype(np.float32), qE=qE[k].astype(np.float32), qN=qN[k].astype(np.float32)))
    return out

if __name__ == '__main__':
    from legacypipe.survey import LegacySurveyData
    from multiprocessing import get_context
    from astropy.table import Table
    t0 = time.time(); SURVEY = LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])
    ccds = SURVEY.find_ccds(expnum=expnum); ccds.cut(ccds.ccd_cuts == 0); band = str(ccds.filter[0]).strip()
    if os.environ.get('PCA_TEST'): ccds.cut(np.arange(len(ccds)) < 3)
    with get_context('fork').Pool(nproc) as P_:
        res = P_.map(one_ccd, [ccds[j] for j in range(len(ccds))], chunksize=1)
    S = [s for r in res for s in r]; print('%i %s: %i stars (%.0f s), core kernel half-size %i nodes' % (expnum, band, len(S), time.time() - t0, KHALF), flush=True)
    G = np.array([s['g'] for s in S]); fpred = 10 ** (-0.4 * (np.array([s['mpred'] for s in S]) - 22.5))
    sat = np.array([s['sat'] for s in S]); fc = np.array([s['fcore'] for s in S]); hf = half_of([s['sid'] for s in S])
    k0 = (sat == 0) & (G >= 14.5) & (G < 16.5) & (fc > 0); kscale = np.median(fc[k0] / fpred[k0]); F = kscale * fpred
    cat = lambda key: np.concatenate([s[key] for s in S]).astype(float)
    star = np.concatenate([np.full(len(s['d']), i) for i, s in enumerate(S)])
    d, w, ud, u0, rr = cat('d'), cat('w'), cat('ud'), cat('u0'), cat('r'); Fp = F[star]; Gp = G[star]; hp = hf[star]
    MK = np.concatenate([s['mk'] for s in S], axis=1).astype(float)              # (KB, npix)
    XIp = np.array([s['xi'] for s in S])[star]; ETp = np.array([s['eta'] for s in S])[star]
    y = d - Fp * u0; wt = 1. / (1. / w + (SYS * Fp * np.maximum(np.abs(u0 + MK[0]), np.abs(u0))) ** 2)
    def design(K, fp):
        cols = []
        for k in range(K):
            cols.append(Fp * MK[k])
            if fp: cols += [Fp * MK[k] * XIp, Fp * MK[k] * ETp]
        return np.vstack(cols + [np.ones(len(y))]).T
    def fit(X_, sel):
        ww = wt * sel; return np.linalg.lstsq(X_ * np.sqrt(ww)[:, None], y * np.sqrt(ww), rcond=None)[0]
    keep = np.ones(len(y), bool); X3 = design(KB, False)
    for it in range(3):
        p_ = fit(X3, keep); keep = np.abs(y - X3 @ p_) * np.sqrt(wt) < 5.
    groups = [(10.5, 13.), (13., 16.5)]; annuli = [(max(RMIN, lo_), hi_) for lo_, hi_ in ((0., 3.5), (3.5, 5.5), (5.5, 8.1)) if hi_ > RMIN]      # in poor seeing the small-scale map reaches beyond 3.5 arcsec
    acc = {}
    def add(name, res_, te):
        for g0, g1 in groups:
            for r0, r1 in annuli:
                m = te & (Gp >= g0) & (Gp < g1) & (rr >= r0) & (rr < r1)
                a = acc.setdefault((name, g0, r0), [0., 0]); a[0] += np.sum(wt[m] * res_[m] ** 2); a[1] += m.sum()
    models = [('pca K=%i' % K, K, False) for K in range(1, KB + 1)] + [('pca+fp K=%i' % KB, KB, True)]
    for h in (0, 1):
        fs = keep & (hp == h); te = keep & (hp != h)
        for name, K, fp in models:
            X_ = design(K, fp); p_ = fit(X_, fs); add(name, y - X_ @ p_, te)
            if name == 'pca K=%i' % KB: add('default', d - Fp * ud - p_[-1], te)
    names = ['default'] + [m[0] for m in models]; rows = []
    for n in names:
        rows.append(tuple([expnum, band, n] + [acc[(n, g0, r0)][0] / max(acc[(n, g0, r0)][1], 1) for g0, g1 in groups for r0, r1 in annuli]
                          + [acc[(names[0], g0, r0)][1] for g0, g1 in groups for r0, r1 in annuli]))
        print('  %-12s ' % n + ' '.join('%6.2f' % v for v in rows[-1][3:3 + len(groups) * len(annuli)]), flush=True)
    cn = ['chi2_G%g_r%g' % (g0, r0) for g0, g1 in groups for r0, r1 in annuli]
    t = Table(rows=rows, names=['expnum', 'band', 'model'] + cn + ['n' + c_[4:] for c_ in cn]); t.write(outfn, format='ascii.ecsv', overwrite=True)
    p_ = fit(X3, keep); C = np.zeros((KB, 3)); C[:, 0] = p_[:KB]
    print('  coefficients (all stars): %s; pedestal %.2e' % (' '.join('%.4g' % c for c in C[:, 0]), p_[-1]), flush=True)
    shutil.copy(outpsf, outpsf + '.tmp')
    old = 'WINGPCA' in [e.get_extname() for e in fitsio.FITS(outpsf)]
    # the maps are fixed to the telescope, which follows the pole of date: its position angle at the boresight (precession, 20.04 arcsec per year)
    mappa = -20.0419 / 3600. * (float(ccds.mjd_obs[0]) - 51544.5) / 365.25 * np.sin(np.deg2rad(float(ccds.ra_bore[0]))) / np.cos(np.deg2rad(float(ccds.dec_bore[0])))
    if old: raise SystemExit('the PSF file already has an HDU WINGPCA: ' + outpsf)
    with fitsio.FITS(outpsf + '.tmp', 'rw') as Fo:
        Fo.write([C[:, 0], C[:, 1], C[:, 2]], names=['C0', 'CXI', 'CETA'], extname='WINGPCA',
                 header=[dict(name='BASISFN', value=basisrel, comment='maps (HDU U), relative to FORWARD_CALIB_DIR'), dict(name='KHALF', value=KHALF, comment='core kernel half-size [nodes]'),
                         dict(name='PEDESTAL', value=float(p_[-1]), comment='[nanomaggy/pixel] fitted with the coefficients'), dict(name='FSCALE', value=float(kscale)), dict(name='MAPPA', value=float(mappa), comment='[deg] position angle at the boresight of the pole of date'),
                         dict(name='ORIGIN', value='legacypipe.forward.fp_wingmaps')])
        Fo[0].write_key('WINGPCA', True, 'light beyond the core = sum_k c_k (core * U_k), HDU WINGPCA; WING, WINGQ not used')
    provenance.stamp(outpsf + '.tmp', final=outpsf); os.rename(outpsf + '.tmp', outpsf); print('wrote %s (%.0f s)' % (outpsf, time.time() - t0), flush=True)
