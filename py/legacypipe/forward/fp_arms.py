"""Diffraction spikes of an LSSTCam visit: the light of each of the four arms on its bright stars, and the five numbers per visit that describe them (HDU ARMPCA of the PSF file; see ARMS in fp_outer.py).

Measured on the stamps of fp_outer_stamps.py (frame of the telescope), for stars of G 10 to 16: in rings between 2 and 12 arcsec the four arms together with a smooth light (slopes and azimuthal orders 1 and 2),
farther out (stars of G < 13) each arm by itself over a parabola across it.  Across an arm: the core of the visit projected on a line, and its derivative.  What this estimator makes of arms of
known light (0.8 to 1) is taken out.  The strengths b of the patterns of the static file are then a linear fit to all stars, held to their mean over the visits with the scatter found there.
The sideways offsets of the four arms (4 to 30 arcsec from the star) give the displacement of their common center from the core, six numbers per visit: linear in the position in the field.

usage: python -m legacypipe.forward.fp_arms RUN STAMPDIR VISIT ... [--static DIR] [--nproc N] [--test]
   DIR: directory with arms-<band>.fits, default $FORWARD_CALIB_DIR/lsstcam/static/psfarms-v1.  Replaces the HDUs ARMS and ARMPCA of the PSF file and takes out WING_ADD, CORE_ADD and WINGTERMS, which were made with the spikes as they were:
   the steps fp_wingadd, fp_coreadd and fp_wingterms have to follow."""
import os, sys, argparse, shutil, numpy as np
from math import lgamma
from legacypipe.forward.fp_outer import SHIFT_KEYS
TI = np.array([2., 2.5, 3., 3.6, 4.4, 5.4, 6.6, 8., 9.8, 12.]); TO = np.array([12., 15., 19., 24., 30., 40., 55.]); TED = np.r_[TI, TO[1:]]; NB = len(TED) - 1; TC = np.sqrt(TED[1:] * TED[:-1]); ARM = np.radians([45., 135., 225., 315.]); PIX = .2; GMIN, GMAX = 10., 16.
def moffat_line(u, fw, beta=3.5):
    a2 = (fw / 2. / np.sqrt(2. ** (1. / beta) - 1.)) ** 2; k = np.exp(lgamma(beta - .5) - lgamma(beta - 1.)) / np.sqrt(np.pi * a2); v = k * (1. + u ** 2 / a2) ** (.5 - beta); return v, v * (2. * beta - 1.) * u / a2 / (1. + u ** 2 / a2)
def solve(A, z, nit=3):
    """Least squares with rejection beyond 4 sigma: (values, errors) or None."""
    ok = np.ones(len(z), bool)
    for _ in range(nit):
        M = A[ok]; N = M.T @ M; N[np.diag_indices(len(N))] *= 1. + 1e-10; p = np.linalg.solve(N, M.T @ z[ok]); r = z - A @ p; sc = 1.4826 * np.median(np.abs(r[ok])); ok = np.abs(r) < 4. * sc
        if ok.sum() < A.shape[1] + 10: return None
    return p, np.sqrt(np.maximum(np.diag(np.linalg.inv(N)), 0.)) * sc
def grid(n, d): x = (np.arange(n) - n // 2) * d; return np.meshgrid(x, x)
FINE, COARSE = grid(97, .25), grid(241, .5)
def designs(fw):
    """Rings of the fine stamp: (pixels, flattening factor, columns); arms of the coarse stamp: (pixels, factor, columns) by arm and range."""
    X, Y = FINE; r = np.hypot(X, Y).ravel(); D, C = [], []
    for b in range(len(TI) - 1):
        m = np.flatnonzero((r >= TI[b]) & (r < TI[b + 1])); rc = np.sqrt(TI[b] * TI[b + 1]); x, y = X.ravel()[m], Y.ravel()[m]; l = np.log(r[m] / rc); fl = (r[m] / rc) ** 3; p = np.arctan2(y, x); az = [np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)]; c = [np.ones(len(m)), l, l * l] + az + [l * a for a in az]
        for k in range(4): al = x * np.cos(ARM[k]) + y * np.sin(ARM[k]); L0, L1 = moffat_line(-x * np.sin(ARM[k]) + y * np.cos(ARM[k]), fw); c += [np.where(al > 0, L0, 0.) * fl ** (1.1 / 3.), np.where(al > 0, L1, 0.) * fl ** (1.1 / 3.)]
        D.append((m, fl, np.array(c).T))
    X, Y = [v.ravel() for v in COARSE]
    for b in range(len(TO) - 1):
        tc = np.sqrt(TO[b] * TO[b + 1]); hw = 4.2 + .03 * tc
        for k in range(4): al = X * np.cos(ARM[k]) + Y * np.sin(ARM[k]); u = -X * np.sin(ARM[k]) + Y * np.cos(ARM[k]); m = np.flatnonzero((al >= TO[b]) & (al < TO[b + 1]) & (np.abs(u) < hw)); L0, L1 = moffat_line(u[m], np.hypot(fw, .5)); C.append((k, b + len(TI) - 1, m, (al[m] / tc) ** 1.9, np.c_[L0, L1, np.ones(len(m)), u[m], u[m] ** 2]))
    return D, C
def star_arms(fine, coarse, des):
    """Light per arcsec of the arms (arm, range), its error, and light times sideways offset [arcsec], from a star's stamps [per flux and arcsec^2]."""
    S = np.full((4, NB), np.nan); E, O = S.copy(), S.copy(); D, C = des; im = fine.ravel()
    for b, (m, fl, A) in enumerate(D):
        z = im[m] * fl; ok = np.isfinite(z)
        if ok.sum() < .7 * len(m) or ok.sum() < 40: continue
        s = solve(A[ok], z[ok])
        if s is not None: S[:, b] = s[0][11::2]; E[:, b] = s[1][11::2]; O[:, b] = s[0][12::2]
    if coarse is not None:
        im = coarse.ravel()
        for k, b, m, fl, A in C:
            z = im[m] * fl; ok = np.isfinite(z)
            if ok.sum() < .6 * len(m): continue
            s = solve(A[ok], z[ok])
            if s is not None: S[k, b] = s[0][0]; E[k, b] = s[1][0]; O[k, b] = s[0][1]
    return S, E, O
def displacement(S, E, O, tx, ty, fw):
    """(2 x 3 numbers [arcsec; arcsec per deg], scatter of the offsets [arcsec] before and after): center of the spikes less that of the core, linear in the field position tx, ty [deg]."""
    J = np.flatnonzero((TC > 4.4) & (TC < 30.)); s, e, o = S[:, :, J], E[:, :, J], O[:, :, J]; ok = np.isfinite(s) & np.isfinite(o) & np.isfinite(e) & (s > 6. * e); r = np.where(ok, o / np.where(ok, s, 1.), 0.); sg = np.hypot(np.where(ok, 1.6 * e / np.where(ok, s, 1.) * fw, 9.), .04)
    n = np.stack([-np.sin(ARM), np.cos(ARM)], 1); X = np.einsum('kc,sf->skcf', n, np.stack([np.ones(len(tx)), tx, ty], 1)).reshape(len(tx), 4, 6); q = ok.copy(); p = np.zeros(6)
    if ok.sum() < 60: return p.reshape(2, 3), np.nan, np.nan
    for _ in range(5): w = np.where(q, 1. / sg ** 2, 0.); p = np.linalg.solve(np.einsum('skj,ska,skb->ab', w, X, X) + np.eye(6) / .2 ** 2, np.einsum('skj,ska->a', w * r, X)); d = r - (X @ p)[:, :, None]; q = ok & (np.abs(d) < 4. * sg)
    t = ok & (sg < .1); sc = lambda v: 1.4826 * np.median(np.abs(v[t])) if t.sum() > 20 else np.nan; return p.reshape(2, 3), sc(r), sc(d)
def closure(outer, fw, des):
    """What the estimator makes of arms with S T^2 = constant, over the truth, by range."""
    from legacypipe.forward.fp_outer import lsf
    a = outer.arms
    def lines(X, Y):
        v = np.zeros(X.shape)
        for t in ARM: al = X * np.cos(t) + Y * np.sin(t); q = al > 0; v[q] += 1e-3 / np.maximum(al[q], 1.5) ** 2 * lsf((-X * np.sin(t) + Y * np.cos(t))[q], fw, 3., a['w0'] ** 2 + (a['al'] * al[q]) ** 2)
        return v
    f, c = lines(*FINE).ravel(), lines(*COARSE).ravel(); out = np.zeros((4, NB))
    for b, (m, fl, A) in enumerate(des[0]): out[:, b] = np.linalg.lstsq(A, f[m] * fl, rcond=None)[0][11::2]
    for k, b, m, fl, A in des[1]: out[k, b] = np.linalg.lstsq(A, c[m] * fl, rcond=None)[0][0]
    return out.mean(0) * TC ** 2 / 1e-3
def seeing(D):
    """FWHM [arcsec] of the unsaturated stars of the stamps."""
    q = np.flatnonzero((D['g'] > 16.6) & np.isfinite(D['f35']))[:60]
    if len(q) < 6: return 1.
    p = np.nanmedian(D['fine'][q] / np.nanmax(D['fine'][q], (1, 2))[:, None, None], 0); return float(np.clip(2 * np.sqrt((p > .5).sum() * .0625 / np.pi), .6, 2.))
_G = {}
def _one(j):
    D, f, wi, des = _G['v']; return star_arms(D['fine'][j] / PIX ** 2 / f[j], D['coarse'][wi[j]] / PIX ** 2 / f[j] if D['wide'][j] else None, des)
def strengths(stampfile, static_fn, psf_fn, nproc=8, log=print):
    """(b, scatter of the well measured arms about the model with them [fraction], the same with the model of the PSF file as it is, number of stars, seeing, displacement())"""
    import fitsio
    from multiprocessing import get_context
    from legacypipe.forward.fp_outer import Outer, gaia_poly
    D = dict(np.load(stampfile)); f = gaia_poly(D); g = D['g']; fw = seeing(D); des = designs(fw); _G['v'] = D, f, np.cumsum(D['wide']) - 1, des; J = np.flatnonzero((g > GMIN) & (g < GMAX) & np.isfinite(f) & (f > 0))
    with get_context('fork').Pool(nproc) as P: R = P.map(_one, J, chunksize=16)
    S = np.array([r[0] for r in R]); E = np.array([r[1] for r in R]); O = np.array([r[2] for r in R]); dsp = displacement(S, E, O, D['tx'][J], D['ty'][J], fw); o = Outer(psf_fn); F = fitsio.FITS(static_fn); ha = F['ARMS'].read_header(); nod = lambda k: np.array([float(t) for t in str(ha[k]).split(',')]); o.arms = dict(E=F['ARMS'].read().astype(float), P=nod('PNODES'), T=nod('TNODES'), QN=nod('QNODES'), QF=nod('QFACT'), ang=[float(ha['ANGLE%d' % (k + 1)]) for k in range(4)], w0=float(ha['W0']), al=float(ha['ALPHA']))
    pr = F['ARMPRIOR'].read(); pm, pi = pr['MEAN'].astype(float), pr['INVCOV'].astype(float); clo = closure(o, max(fw - .15, .5), des); use = np.flatnonzero(TC >= (12. if str(D['band']) == 'y' else 3.)); lt = np.log(o.arms['T'])
    K = len(pm); T2 = TC[use] ** 2; X = np.zeros((len(J), 4, len(use), K))
    for i, j in enumerate(J):
        for c in range(K): st = o.arm_strength(np.eye(K)[c], (D['tx'][j], D['ty'][j])); X[i, :, :, c] = [np.interp(np.log(TC[use]), lt, s) for s in st]
    y = (S / clo)[:, :, use] * T2; e = np.abs(E / clo)[:, :, use] * T2; md = np.nanmedian(y, (0, 1)); e = np.sqrt(e ** 2 + (.08 * np.maximum(np.abs(y), .3 * md)) ** 2); ok = np.isfinite(y) & np.isfinite(e) & (e < 1.5 * md); b = pm
    for it in range(6):
        r = (y - X @ b) / e; k = ok & (np.abs(r) < 4.5); A = X[k] / e[k][:, None]; b = np.linalg.solve(A.T @ A + pi, A.T @ (y[k] / e[k]) + pi @ pm)
    old = Outer(psf_fn); hp = fitsio.read_header(psf_fn); old.armb = None; old.spk = (float(hp.get('SPKAMP', 1.)), float(hp.get('SPKSLOPE', 0.))); t = TC[use]; Z = np.zeros_like(y); an = np.deg2rad(old.ang)
    for i, j in enumerate(J):
        for k in range(4): par = abs(D['tx'][j] * np.cos(an[k]) + D['ty'][j] * np.sin(an[k])); L = np.exp(np.interp(np.log(t), np.log(old.T), [np.interp(par, old.P, np.log(old.L[:, n])) for n in range(len(old.T))])); Z[i, k] = L * old.spk[0] * (np.clip(t, 3.5, 35.) / 9.) ** old.spk[1] * T2
    w = ok & (np.abs(E / clo)[:, :, use] * T2 < .1 * md) & (t > 4.)[None, None]; sc = lambda m: 1.4826 * np.median(np.abs((y - m) / np.maximum(y, .3 * md))[w]); return b, sc(X @ b), sc(Z), len(J), fw, dsp
def write(psf_fn, static_fn, b, info):
    from astropy.io import fits
    import time
    tmp = psf_fn + '.tmp'
    with fits.open(psf_fn) as F, fits.open(static_fn) as Q:
        N = [h for h in F if h.name not in ('ARMS', 'ARMPCA', 'WING_ADD', 'CORE_ADD', 'WINGTERMS')]; a = fits.ImageHDU(Q['ARMS'].data, Q['ARMS'].header, name='ARMS'); a.header['CONTENTS'] = 'diffraction spikes, arm by arm: patterns shared by all visits (strengths: ARMPCA)'
        p = fits.BinTableHDU.from_columns([fits.Column('B', 'D', array=b)], name='ARMPCA'); p.header['CONTENTS'] = 'strengths of the patterns of ARMS in this visit; they replace SPIKES, SPKAMP, SPKSLOPE'; p.header['ARMFILE'] = os.path.basename(static_fn); p.header['NSTAR'] = info[2]; p.header['SCATTER'] = (float(np.nan_to_num(info[0], nan=-1.)), 'scatter of well measured arms about the model / light; -1: none'); p.header['SCATOLD'] = (float(np.nan_to_num(info[1], nan=-1.)), 'the same with SPIKES, SPKAMP, SPKSLOPE'); 
        for i, q in enumerate(SHIFT_KEYS):
            for j, k in enumerate(q): p.header[k] = (float(info[3][0][i, j]), '[arcsec%s] center of the spikes less that of the core, %s' % (('', ' / deg') [j > 0], ('x_t', 'y_t')[i]) + ('', ' per deg of tx', ' per deg of ty')[j])
        p.header['OFFSCAT0'] = (float(np.nan_to_num(info[3][1], nan=-1.)), '[arcsec] scatter of sideways offsets of the arms'); p.header['OFFSCAT'] = (float(np.nan_to_num(info[3][2], nan=-1.)), '[arcsec] the same about the displacement'); p.header['ORIGIN'] = 'legacypipe.forward.fp_arms'; p.header['DATE'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())
        i = [x.name for x in N].index('SPIKES') + 1; N[i:i] = [a, p]; fits.HDUList(N).writeto(tmp, overwrite=True)
    shutil.copymode(psf_fn, tmp); os.replace(tmp, psf_fn)
def main():
    from legacypipe.forward import fppaths
    import fitsio
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('stamps'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--static', default=None); p.add_argument('--nproc', type=int, default=8); p.add_argument('--test', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir('lsstcam', a.run); sd = a.static or os.path.join(fppaths.root('FORWARD_CALIB_DIR'), 'lsstcam', 'static', 'psfarms-v1')
    for v in a.visits:
        pf = fppaths.find_product(rd, 'psf', v); band = str(fitsio.read_header(pf)['BAND']).strip(); sf = os.path.join(sd, 'arms-%s.fits' % band)
        if not os.path.exists(sf): print('%d %s: no patterns of the arms (%s), file unchanged' % (v, band, sf)); continue
        b, s1, s0, n, fw, dsp = strengths('%s/stamps-%d.npz' % (a.stamps, v), sf, pf, a.nproc); print('%d %s: %d stars, seeing %.2f; strengths %s; scatter of the light of well measured arms about the model %.0f%% (before: %.0f%%); center of the spikes at (%.3f, %.3f) arcsec, per deg (%.3f, %.3f; %.3f, %.3f), scatter of the offsets %.3f, less this %.3f arcsec' % (v, band, n, fw, ' '.join('%.2f' % x for x in b), 100 * s1, 100 * s0, dsp[0][0, 0], dsp[0][1, 0], *dsp[0][0, 1:], *dsp[0][1, 1:], dsp[1], dsp[2]), flush=True)
        if not a.test: write(pf, sf, b, (s1, s0, n, dsp))
if __name__ == '__main__': main()
