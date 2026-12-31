"""Light beyond the core of a DECam exposure (the default since 2026-12-22): three seeing-free maps per band, shared by all exposures and convolved with
the exposure's own core (fprender.Calib.pca_outer), c_1 (core * U_1) + c_2 (core * U_2) + c_3 (core * U_3).  The diffraction spikes are not in the maps
(since 2026-12-30; before, they were, with one strength for all stars): each of the four arms has a light that depends on the place of the star in the field and on the
exposure, sum_c b_c E_c(arm, place, distance), with patterns E_c shared by all exposures (fp_spikes.py; HDUs SPIKES and SPKPRIOR of the file of the maps).
The coefficients c may change linearly over the field (columns CXI, CETA), if that describes the stars left out of the fit better.  This step fits the coefficients c and the strengths b of one exposure, and one background level, to the pixels between the taper of the small-scale map
and 8.1 arcsec of isolated Gaia stars of G 10.5-16.5 (DR11 neighbors masked), and writes them into the PSF file as HDU WINGPCA (columns C0, CXI, CETA;
header BASISFN, KHALF, PEDESTAL) with WINGPCA = T in the primary header, and HDU SPIKEPCA (column B).  The b are held to their mean over the exposures of the static fit with
the scatter found there (HDU SPKPRIOR), which matters only where there are few bright stars.  Since the evening of 2026-12-30 the step also solves for the smooth light that the maps, being
the same for all exposures, cannot have: lopsided, elongated and more-cornered patterns whose strength changes over the field and from exposure to exposure (fp_wingterms.py; HDU WINGTERMS);
of a few such models, from none to azimuthal orders 0-8 with cubic terms in the field position, the one that describes the stars left out of the fit best is taken.  The HDUs WING and WINGQ (wing table and quadrupole, the default before) stay
in files that have them and are then not used.  The model columns come from the renderer itself, so fit and rendering agree.
Held-out test, printed and written to OUT.ecsv: fitted on the stars of one half, chi^2 per pixel on the other, both ways.
Maps: $FORWARD_CALIB_DIR/decam/static/wingmaps-v2/wingmaps-<band>.fits (HDU U, made from 144 exposures per band by studies/wing_stack2.py and wing_basis.py, the spikes taken out by studies/decam_spikes),
or wingmaps/ (with the spikes) for a band that has none; $FORWARD_WINGMAPS: another directory.
Run after fp_psf6 inside the legacypipe container.   usage: python -m legacypipe.forward.fp_wingmaps PREFIX EXPNUM [OUT.ecsv] [NPROC] [--redo]
   --redo: replace the HDUs of an earlier run of this step; the test then compares with the model of the file as it was
   PREFIX: PREFIX-psf.fits (changed in place) and PREFIX-astrom.fits; or run:RUN for the files of a calibration run (OUT.ecsv is then needed)"""
import os, sys, time, shutil, numpy as np, fitsio
from legacypipe.forward import fprender, fppaths, provenance, fp_spikes, fp_wingterms as WT
provenance.begin()
REDO = '--redo' in sys.argv; sys.argv = [a for a in sys.argv if a != '--redo']
pre, expnum = sys.argv[1], int(sys.argv[2]); outpsf, astromfn = [fppaths.find_product(fppaths.run_dir('decam', pre[4:]), k, expnum) if pre.startswith('run:') else pre + '-%s.fits' % k for k in ('psf', 'astrom')]; outfn = sys.argv[3] if len(sys.argv) > 3 else pre + '-wingmaps.ecsv'
KB = 3; nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 32
for _d in [d for d in (os.environ.get('FORWARD_WINGMAPS'), 'wingmaps-v2', 'wingmaps') if d]:
    basisrel = os.path.join('decam', 'static', _d, 'wingmaps-%s.fits' % str(fitsio.read_header(outpsf)['BAND']).strip()); basisfn = os.path.join(fppaths.root('FORWARD_CALIB_DIR'), basisrel)
    if os.path.exists(basisfn): break
if not os.path.exists(basisfn): print('no wing maps for this band (%s): PSF file unchanged' % basisfn); sys.exit(0)
MASK = 'dr11'; TDIR = os.path.join(os.environ.get('FORWARD_REFCAT_DIR', '/dvs_ro/cfs/cdirs/cosmo/data/legacysurvey/dr11/south/tractor'))
BR = fitsio.read('/dvs_ro/cfs/cdirs/cosmo/data/legacysurvey/dr11/south/survey-bricks-dr11-south.fits.gz', columns=['brickname', 'ra1', 'ra2', 'dec1', 'dec2'])
CB = fprender.Calib(outpsf, astromfn); CB.wing = None; CB.wingq = None; CB.outer = None; CB.pca = None; CB.spikes = None; CB.wterms = None
CD = fprender.Calib(outpsf, astromfn)
CP = fprender.Calib(outpsf, astromfn); CP.wing = None; CP.wingq = None; CP.outer = None; CP.wterms = None
_U = fitsio.read(basisfn, ext='U').astype(float); _uh = fitsio.read_header(basisfn, ext='U')
# core kernel half-size [basis nodes]: 9 nodes (2.36") at the default map radius of 2.5", grown in proportion when the map
# radius grows with poor seeing (fixed 9 truncated the core of 784309-g, map radius 3.37")
KHALF = max(9, int(round(9 * CB.rcore / 2.5)))
CP.pca = (np.zeros((KB, 3)), _U[:KB], float(_uh['CDELT1']), int(round(float(_uh['CRPIX1']))) - 1, KHALF)
CP.spikes = fp_spikes.Spikes(basisfn) if 'SPIKES' in [e.get_extname() for e in fitsio.FITS(basisfn)] else None; KS = 0 if CP.spikes is None else len(CP.spikes.E); CP.spkb = np.zeros(KS)
MMAX = 8; FPOW = 3; SIGT = 3.          # smooth terms: azimuthal orders, power of the field position, prior scatter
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

def _mean_strength(S, b):
    """Light of the four arms at 6 arcsec, mean over the field."""
    g = np.linspace(-.9, .9, 7); return np.mean([[np.interp(np.log(6.), np.log(S.T), v * S.T ** 2) for v in S.strength(b, x, y)] for x in g for y in g if np.hypot(x, y) < 1.05])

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
    fl = 10 ** (-0.4 * np.where(np.isfinite(g) & (g != 0), g, 30.)); tree = cKDTree(np.vstack([gx, gy]).T)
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
        for ks in range(KS):
            e_ = np.zeros(KS); e_[ks] = 1.
            cols.append(CP.render(name, float(ra_e[j]), float(dec_e[j]), 1.0, bprp=float(bprp[j]), half=R, bf=False, pca_coefs=np.zeros((KB, 3)), spkb=e_)['unit'] - r0)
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

def _run_task(q): return _task(q)

if __name__ == '__main__':
    from legacypipe.survey import LegacySurveyData
    from multiprocessing import get_context
    from astropy.table import Table
    t0 = time.time(); SURVEY = LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])
    ccds = SURVEY.find_ccds(expnum=expnum); ccds.cut(ccds.ccd_cuts == 0); band = str(ccds.filter[0]).strip()
    if os.environ.get('PCA_TEST'): ccds.cut(np.arange(len(ccds)) < 3)
    # the maps and the spikes are fixed to the telescope, which follows the pole of date: its position angle at the boresight (precession, 20.04 arcsec per year)
    mappa = -20.0419 / 3600. * (float(ccds.mjd_obs[0]) - 51544.5) / 365.25 * np.sin(np.deg2rad(float(ccds.ra_bore[0]))) / np.cos(np.deg2rad(float(ccds.dec_bore[0]))); CP.mappa = float(np.deg2rad(mappa))
    with get_context('fork').Pool(nproc) as P_:
        res = P_.map(one_ccd, [ccds[j] for j in range(len(ccds))], chunksize=1)
    S = [s for r in res for s in r]; print('%i %s: %i stars (%.0f s), core kernel half-size %i nodes' % (expnum, band, len(S), time.time() - t0, KHALF), flush=True)
    G = np.array([s['g'] for s in S]); fpred = 10 ** (-0.4 * (np.array([s['mpred'] for s in S]) - 22.5))
    sat = np.array([s['sat'] for s in S]); fc = np.array([s['fcore'] for s in S]); hf = half_of([s['sid'] for s in S])
    k0 = (sat == 0) & (G >= 14.5) & (G < 16.5) & (fc > 0); kscale = np.median(fc[k0] / fpred[k0]); F = kscale * fpred
    cat = lambda key: np.concatenate([s[key] for s in S]).astype(float)
    star = np.concatenate([np.full(len(s['d']), i) for i, s in enumerate(S)])
    d, w, ud, u0, rr = cat('d'), cat('w'), cat('ud'), cat('u0'), cat('r'); Fp = F[star]; Gp = G[star]; hp = hf[star]
    MK = np.concatenate([s['mk'] for s in S], axis=1).astype(float)              # (KB + KS, npix)
    XIp = np.array([s['xi'] for s in S])[star]; ETp = np.array([s['eta'] for s in S])[star]
    y = d - Fp * u0; wt = 1. / (1. / w + (SYS * Fp * np.maximum(np.abs(u0 + MK[0]), np.abs(u0))) ** 2)
    if KS: pq = fitsio.read(basisfn, ext='SPKPRIOR'); pm = pq['MEAN'].astype(float); pc = np.linalg.cholesky(pq['INVCOV'].astype(float)).T          # prior of the strengths of the spikes: |pc (b - pm)|^2
    # ---- all models from one set of columns: normal equations per half of the stars, group of magnitudes and ring.  Columns: background; maps x (1, xi, eta); spikes; smooth terms (pattern, knot, field term)
    RK = WT.knots(RMIN); NP, NK, NF = 2 * MMAX + 1, len(RK), len(WT.powers(FPOW)); BI = WT.basis_images(RK, MMAX); NC = 1 + 3 * KB + KS + NP * NK * NF; NG_, NA = 2, 3
    Pf = WT.field_terms(XIp, ETp, FPOW); fn_ = np.array([CP.field_north(s['xi'], s['eta']) for s in S]); cn_, sn_ = np.cos(fn_)[star], np.sin(fn_)[star]; qE, qN = cat('qE'), cat('qN')
    BIX, BWT = CP.outer_basis(qE * cn_ - qN * sn_, qE * sn_ + qN * cn_, .262, 31., 63); BIX = BIX.astype(np.int32); BWT = BWT.astype(np.float32); del qE, qN, cn_, sn_
    def columns(q):
        b_ = np.zeros((len(BI), len(q)))
        for v in range(4): b_ += BI[:, BIX[q, v]] * BWT[q, v]
        b_ *= Fp[q]
        return np.vstack([np.ones(len(q))] + [Fp[q] * MK[k][q] * p_ for k in range(KB) for p_ in (1., XIp[q], ETp[q])] + [Fp[q] * MK[KB + k][q] for k in range(KS)] + [(b_[:, None, :] * Pf[None][:, :, q]).reshape(-1, len(q))])
    def normal(keep):
        global _task
        def _task(q):
            X = columns(q) * np.sqrt(wt[q]); yy = y[q] * np.sqrt(wt[q]); return X @ X.T, X @ yy, yy @ yy, len(q)
        ib = np.where(keep & (Gp >= 10.5) & (Gp < 16.5), hp * NG_ * NA + (Gp >= 13.) * NA + np.digitize(rr, [3.5, 5.5]), 99); J = [(b, q_[a:a + 12000]) for b in range(2 * NG_ * NA) for q_ in [np.flatnonzero(ib == b)] for a in range(0, len(q_), 12000)]
        A, B_, C_, N_ = np.zeros((2 * NG_ * NA, NC, NC)), np.zeros((2 * NG_ * NA, NC)), np.zeros(2 * NG_ * NA), np.zeros(2 * NG_ * NA)
        with get_context('fork').Pool(nproc) as P_:
            for (b, _), (a_, b_, c_, n_) in zip(J, P_.imap(_run_task, [q for _, q in J], chunksize=1)): A[b] += a_; B_[b] += b_; C_[b] += c_; N_[b] += n_
        return A, B_, C_, N_
    nsm = 1 + 3 * KB + KS                                                   # first column of the smooth terms
    def smooth(sel): return [nsm + (p * NK + j_) * NF + l for p, (m_, _) in enumerate(WT.patterns(MMAX)) for j_ in range(NK) for l, ab in enumerate(WT.powers(FPOW)) if sum(ab) <= sel(m_)]
    maps = lambda K, fp: [0] + [1 + 3 * k + l for k in range(K) for l in range(3 if fp else 1)]; spk_ = list(range(1 + 3 * KB, nsm))
    models = [('pca K=%i' % K, maps(K, False) + spk_) for K in range(1, KB + 1)] + ([('no spikes', maps(KB, False))] if KS else []) + [('pca+fp K=%i' % KB, maps(KB, True) + spk_), ('+ m0-3 lin', maps(KB, True) + spk_ + smooth(lambda m: 1 if m < 4 else -1)), ('+ m0-6 quad', maps(KB, True) + spk_ + smooth(lambda m: 2 if m < 7 else -1)), ('+ m0-8 cubic', maps(KB, True) + spk_ + smooth(lambda m: 3))]
    def solve(nq, halves, use):
        use = np.array(use); b = [h * NG_ * NA + k for h in halves for k in range(NG_ * NA)]; A_ = nq[0][b].sum(0)[np.ix_(use, use)]; b_ = nq[1][b].sum(0)[use]; d_ = np.zeros(len(use))
        k = np.flatnonzero(use >= nsm); d_[k] = SIGT ** -2.; A_[np.diag_indices(len(use))] += d_                          # wide prior of the smooth terms (0 +- SIGT), for corners without stars
        k = np.flatnonzero((use >= 1 + 3 * KB) & (use < nsm))
        if len(k): A_[np.ix_(k, k)] += pc.T @ pc; b_[k] += pc.T @ (pc @ pm)
        s_ = np.sqrt(np.maximum(np.diag(A_), 1e-300)); p_ = np.zeros(NC); p_[use] = np.linalg.lstsq(A_ / s_ / s_[:, None], b_ / s_, rcond=1e-11)[0] / s_; return p_
    def predict(p_):
        global _task
        def _task(q): return p_ @ columns(q)
        with get_context('fork').Pool(nproc) as P_: return np.concatenate(P_.map(_run_task, [np.arange(a, min(a + 12000, len(y))) for a in range(0, len(y), 12000)], chunksize=4))
    # pixels more than 5 sigma from the model are left out: first the model of maps and spikes with one coefficient each, then the full one
    X3 = np.vstack([np.ones(len(y))] + [Fp * MK[k] for k in range(KB + KS)]).T; keep = np.ones(len(y), bool)
    for it in range(3):
        ww = np.sqrt(wt * keep); A_ = X3 * ww[:, None]; b_ = y * ww
        if KS: Z_ = np.zeros((KS, X3.shape[1])); Z_[:, -KS:] = pc; A_ = np.vstack([A_, Z_]); b_ = np.r_[b_, pc @ pm]
        keep = np.abs(y - X3 @ np.linalg.lstsq(A_, b_, rcond=None)[0]) * np.sqrt(wt) < 5.
    del X3, A_, b_, ww
    nq = normal(keep); keep = np.abs(y - predict(solve(nq, (0, 1), models[-1][1]))) * np.sqrt(wt) < 5.; nq = normal(keep)
    groups = [(10.5, 13.), (13., 16.5)]; annuli = [(max(RMIN, lo_), hi_) for lo_, hi_ in ((0., 3.5), (3.5, 5.5), (5.5, 8.1)) if hi_ > RMIN]; ka = NA - len(annuli); acc = {}
    def add(name, h, chi):
        for g_ in range(NG_):
            for a_ in range(len(annuli)): a = acc.setdefault((name, groups[g_][0], annuli[a_][0]), [0., 0]); k = h * NG_ * NA + g_ * NA + a_ + ka; a[0] += chi(k); a[1] += nq[3][k]
    r_ = None
    for h in (0, 1):                                                        # fitted on half h of the stars, chi^2 per pixel on the other
        for name, use in models:
            p_ = solve(nq, (h,), use); add(name, 1 - h, lambda k: nq[2][k] - 2 * p_ @ nq[1][k] + p_ @ nq[0][k] @ p_)
            if name == 'pca K=%i' % KB:
                r_ = wt * keep * (d - Fp * ud - p_[0]) ** 2; ib = hp * NG_ * NA + (Gp >= 13.) * NA + np.digitize(rr, [3.5, 5.5]); add('default', 1 - h, lambda k: r_[ib == k].sum())
    names = ['default'] + [m[0] for m in models]; rows = []; tot = lambda n: sum(acc[k][0] for k in acc if k[0] == n)
    for n in names:
        rows.append(tuple([expnum, band, n] + [acc[(n, g0, r0)][0] / max(acc[(n, g0, r0)][1], 1) for g0, g1 in groups for r0, r1 in annuli]
                          + [int(acc[(names[0], g0, r0)][1]) for g0, g1 in groups for r0, r1 in annuli]))
        print('  %-12s ' % n + ' '.join('%6.2f' % v for v in rows[-1][3:3 + len(groups) * len(annuli)]), flush=True)
    cn = ['chi2_G%g_r%g' % (g0, r0) for g0, g1 in groups for r0, r1 in annuli]
    t = Table(rows=rows, names=['expnum', 'band', 'model'] + cn + ['n' + c_[4:] for c_ in cn]); t.write(outfn, format='ascii.ecsv', overwrite=True)
    best = min([m for m in models if m[0] == 'pca K=%i' % KB or 'fp' in m[0] or m[0][0] == '+'], key=lambda m: tot(m[0]))          # the model that describes the stars left out best
    p_ = solve(nq, (0, 1), best[1]); C = p_[1:1 + 3 * KB].reshape(KB, 3); B = p_[1 + 3 * KB:nsm]; W = p_[nsm:].reshape(NP, NK, NF); HT = best[0][0] == '+'
    print('  model taken: %s; coefficients (all stars): %s; change over the field per deg: %s; pedestal %.2e%s' % (best[0], ' '.join('%.4g' % c for c in C[:, 0]), ' '.join('%.3g' % c for c in C[:, 1:].ravel()), p_[0], '; spikes: ' + ' '.join('%.3f' % b for b in B) if KS else ''), flush=True)
    shutil.copy(outpsf, outpsf + '.tmp')
    old = 'WINGPCA' in [e.get_extname() for e in fitsio.FITS(outpsf)]
    if old and not REDO: raise SystemExit('the PSF file already has an HDU WINGPCA (--redo replaces it): ' + outpsf)
    if old:
        from astropy.io import fits
        with fits.open(outpsf + '.tmp') as F_:
            for n_ in ('WINGPCA', 'SPIKEPCA', 'WINGTERMS'):
                if n_ in F_: del F_[n_]
            F_.writeto(outpsf + '.tmp2', overwrite=True)
        shutil.copymode(outpsf, outpsf + '.tmp2'); os.replace(outpsf + '.tmp2', outpsf + '.tmp')
    with fitsio.FITS(outpsf + '.tmp', 'rw') as Fo:
        Fo.write([C[:, 0], C[:, 1], C[:, 2]], names=['C0', 'CXI', 'CETA'], extname='WINGPCA',
                 header=[dict(name='BASISFN', value=basisrel, comment='maps (HDU U), relative to FORWARD_CALIB_DIR'), dict(name='KHALF', value=KHALF, comment='core kernel half-size [nodes]'),
                         dict(name='PEDESTAL', value=float(p_[0]), comment='[nanomaggy/pixel] fitted with the coefficients'), dict(name='FSCALE', value=float(kscale)), dict(name='MAPPA', value=float(mappa), comment='[deg] position angle at the boresight of the pole of date'),
                         dict(name='ORIGIN', value='legacypipe.forward.fp_wingmaps')])
        if KS:
            Fo.write([B], names=['B'], extname='SPIKEPCA', header=[dict(name='BASISFN', value=basisrel, comment='patterns (HDU SPIKES), relative to FORWARD_CALIB_DIR'), dict(name='SPKMEAN', value=float(_mean_strength(CP.spikes, B) / _mean_strength(CP.spikes, pm)), comment='mean light of the spikes over the field / its mean over exposures'),
                     dict(name='ORIGIN', value='legacypipe.forward.fp_wingmaps')])
        if HT:
            Fo.write(W.astype(np.float32), extname='WINGTERMS', header=[dict(name='RKNOTS', value=','.join('%.4f' % v for v in RK), comment='[arcsec] knots in radius (axis 2)'), dict(name='MMAX', value=MMAX, comment='axis 3: 1, cos, sin, cos 2, sin 2, ... to this order'),
                     dict(name='FIELDPOW', value=FPOW, comment='axis 1: xi^a eta^b [deg], a + b = 0 ... this, b rising'), dict(name='BUNIT', value='1e-6 (10 arcsec/r)^3 / arcsec2', comment='per unit flux of the star'), dict(name='MODEL', value=best[0][2:], comment='terms solved for; the others are 0'),
                     dict(name='SIGPRIOR', value=SIGT), dict(name='NSTAR', value=len(S)), dict(name='CHI2OUT', value=tot(best[0]) / tot('pca+fp K=%i' % KB), comment='chi2 of stars left out / without these terms'), dict(name='ORIGIN', value='legacypipe.forward.fp_wingmaps')])
        Fo[0].write_key('WINGPCA', True, 'light beyond the core = sum_k c_k (core * U_k), HDU WINGPCA; WING, WINGQ not used')
    provenance.stamp(outpsf + '.tmp', final=outpsf); os.rename(outpsf + '.tmp', outpsf); print('wrote %s (%.0f s)' % (outpsf, time.time() - t0), flush=True)
