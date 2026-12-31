"""Smooth light between the small-scale map and 8 arcsec (DECam) or 12 arcsec (LSSTCam), solved for in every exposure (since 2026-12-30).

The wing maps of a DECam band (fp_wingmaps.py) and the fixed outer light of LSSTCam (fp_outer.py) are shared by all exposures, but the light at 2-10 arcsec from a star is lopsided, elongated
and three- and more-cornered by an amount that changes from exposure to exposure and over the field (alignment and focus of the telescope).  It is described by
      A(r, phi) = 1e-6 (10 / r)^3 sum_p sum_j sum_l a_pjl h_j(r) f_p(phi) g_l(xi, eta)     [per arcsec^2 and unit flux of the star, r in arcsec],
p the patterns 1, cos phi, sin phi, cos 2 phi, sin 2 phi, ...  (phi from East, i.e. the direction of xi at the boresight, towards North), h_j hat functions in log r with the knots RKNOTS, g_l the
products xi^a eta^b [deg] up to the total power FIELDPOW.  A is the light as it is seen (the seeing of the exposure is in it) and comes in with the complement of the taper of the small-scale map.
Coefficients: HDU WINGTERMS of the PSF file, image (pattern, knot, field term).
DECam: solved for together with the wing maps and the spikes (fp_wingmaps.py), and added to the maps after their convolution with the core, on the same grid.
LSSTCam: this program, from the stamps of bright stars of the visit (fp_outer_stamps.py), after fp_wingadd and fp_coreadd; added to the fixed outer light; goes to zero between ROLL0 and ROLL1.

usage (LSSTCam): python -m legacypipe.forward.fp_wingterms RUN STAMPDIR VISIT ... [--nproc N] [--test]      --test: prints how well the terms from one half of the stars describe the other half, writes nothing"""
import os, sys, argparse, numpy as np
NTRIG = lambda m: 1 if m == 0 else 2
def powers(n):
    """(a, b) of the field terms xi^a eta^b up to total power n, in the order of WINGTERMS."""
    return [(k - b, b) for k in range(n + 1) for b in range(k + 1)]
def field_terms(xi, eta, n): return np.array([np.asarray(xi, float) ** a * np.asarray(eta, float) ** b for a, b in powers(n)])
def knots(rmin, rmax=8.1): return rmin * (rmax / rmin) ** np.array([0., .13, .33, .55, 1.])
def patterns(mmax): return [(m, t) for m in range(mmax + 1) for t in range(NTRIG(m))]
def basis_images(rk, mmax, n=63, step=.262):
    """Images (pattern x knot, n x n) of the terms, light per node of the grid."""
    c0 = (n - 1) // 2; y, x = (np.mgrid[:n, :n] - c0) * step; r = np.maximum(np.hypot(x, y), .5 * rk[0]); ph = np.arctan2(y, x); L = np.log(rk)
    H = np.array([np.interp(np.log(r), L, np.eye(len(rk))[j]) for j in range(len(rk))]) * 1e-6 * (10. / r) ** 3 * step ** 2
    return np.array([(h * (np.cos if t == 0 else np.sin)(m * ph)).ravel() for m, t in patterns(mmax) for h in H])
def radial(r, rk, roll=None):
    """The radial factors of the terms at the radii r: (knot, ...) [per arcsec^2]."""
    r = np.maximum(r, .5 * rk[0]); L = np.log(rk); lr = np.log(r); H = np.array([np.interp(lr, L, np.eye(len(rk))[j]) for j in range(len(rk))]) * 1e-6 * (10. / r) ** 3
    return H if roll is None else H * .5 * (1. + np.cos(np.pi * np.clip((r - roll[0]) / (roll[1] - roll[0]), 0., 1.)))
def angular(x, y, mmax):
    """The angular factors 1, cos phi, sin phi, cos 2 phi, ... at the offsets (x, y): (2 mmax + 1, ...)."""
    r = np.maximum(np.hypot(x, y), 1e-9); z = (x + 1j * y) / r; out = [np.ones_like(r)]; p = np.ones_like(z)
    for m in range(mmax): p = p * z; out += [p.real, p.imag]
    return np.array(out)
class WingTerms(object):
    def __init__(self, coef, rk, n=63, step=.262, roll=None):
        """coef: (pattern, knot, field term); roll: (r0, r1) [arcsec], the terms go to zero between them"""
        self.coef = np.asarray(coef, float); self.rk = np.asarray(rk, float); np_, nk, nf = self.coef.shape; self.mmax = np_ // 2; self.pow = [k for k in range(12) if len(powers(k)) == nf][0]; self.roll = roll
        self.img = None if roll is not None else np.tensordot(self.coef.reshape(np_ * nk, nf).T, basis_images(self.rk, self.mmax, n, step), axes=1).reshape(nf, n, n)
    def image(self, xi, eta):
        """Light per node of the grid (n x n) for a star at the field position (xi, eta) [deg] (DECam)."""
        return np.tensordot(field_terms(xi, eta, self.pow), self.img, axes=1)
    def light(self, xi, eta, qE, qN, north):
        """Light [per arcsec^2] at the sky offsets (qE, qN) [arcsec] (local East, North) from a star at (xi, eta) [deg]; north: position angle [rad] of the direction of eta there (fprender.field_north)."""
        qE, qN = np.asarray(qE, float), np.asarray(qN, float); r = np.hypot(qE, qN); k = r < self.roll[1]; out = np.zeros(r.shape); c, s = np.cos(north), np.sin(north); x, y = qE[k] * c - qN[k] * s, qE[k] * s + qN[k] * c
        out[k] = np.einsum('pj,pn,jn->n', self.coef @ field_terms(xi, eta, self.pow), angular(x, y, self.mmax), radial(r[k], self.rk, self.roll), optimize=True); return out
def read(fits_or_fn):
    import fitsio
    h = fitsio.read_header(fits_or_fn, ext='WINGTERMS'); return WingTerms(fitsio.read(fits_or_fn, ext='WINGTERMS'), [float(t) for t in str(h['RKNOTS']).split(',')], roll=(float(h['ROLL0']), float(h['ROLL1'])) if 'ROLL0' in h else None)
# ---- the fit for LSSTCam
MMAX, SIGT, SYS, PIX = 8, 3., .03, .2; ROLL = (10.5, 12.); GR = (12.5, 14.8, 17.2); AN = (0., 3.5, 5.5, 8., 12.); _G = {}
def _one(j):
    """Bins of star j (0.25 arcsec, beyond 5 arcsec 0.5): star less PSF file, model, both per unit flux and arcsec^2, positions in the frame of the field, number of pixels."""
    D, f, cal, X, Y = _G['v']; c = str(D['ccd'][j]).strip(); n = X.shape[0]; H = 62
    try: m = cal.render(c, float(D['ra'][j]), float(D['dec'][j]), 1., np.nan, np.nan, np.nan, float(D['bp_rp'][j]), half=H)
    except KeyError: return None                                # CCD not in the astrometry file
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]; dx = (xx - (m['x'] - m['ix'])) * PIX; dy = (yy - (m['y'] - m['iy'])) * PIX; p = np.deg2rad(D['q'][j]); x = m['qE'] * np.cos(p) - m['qN'] * np.sin(p); y = m['qE'] * np.sin(p) + m['qN'] * np.cos(p)
    a = np.floor(x / .25 + n / 2.).astype(int); b = np.floor(y / .25 + n / 2.).astype(int); k = (a >= 0) & (a < n) & (b >= 0) & (b < n); q = b[k] * n + a[k]; cnt = np.bincount(q, minlength=n * n); mod = (np.bincount(q, weights=m['image'][k], minlength=n * n) / np.maximum(cnt, 1)).reshape(n, n) / m['image'][np.hypot(dx, dy) < 3.5].sum()
    o = D['fine'][j] / f[j]; g = np.isfinite(o) & (cnt.reshape(n, n) > 0); o = np.where(g, o, 0.); mod = np.where(g, mod, 0.); r = np.hypot(X, Y); s = g & (r >= cal.rcore - cal.taperw) & (r < 5.); u = n - 1
    B = lambda v: v[:u, :u].reshape(u // 2, 2, u // 2, 2).sum((1, 3)); gb = B(g * 1.); xb, yb = B(X) / 4., B(Y) / 4.; rb = np.hypot(xb, yb); sb = (gb == 4) & (rb >= 5.) & (rb < AN[-1])
    return j, m['xi'], m['eta'], np.r_[(o - mod)[s], (B(o - mod) / 4.)[sb]] / PIX ** 2, np.r_[mod[s], (B(mod) / 4.)[sb]] / PIX ** 2, np.r_[X[s], xb[sb]], np.r_[Y[s], yb[sb]], np.r_[np.ones(s.sum()), np.full(sb.sum(), 4.)]
def _run(q): return _G['task'](q)
def fit(visit, psf_fn, ast_fn, stampdir, rundir, nproc=8, log=print):
    """(coefficients or None, knots, held-out table)"""
    import time
    from multiprocessing import get_context
    from legacypipe.forward.fprender import Calib
    from legacypipe.forward.fp_outer import gaia_poly
    t0 = time.time(); D = dict(np.load('%s/stamps-%d.npz' % (stampdir, visit))); g = D['g']; cal = Calib(psf_fn, ast_fn, calib_dir=rundir); cal.wterms = None; n = D['fine'].shape[1]; X, Y = np.meshgrid((np.arange(n) - n // 2) * .25, (np.arange(n) - n // 2) * .25); f = gaia_poly(D); _G['v'] = D, f, cal, X, Y
    J = np.flatnonzero((g > GR[0]) & (g < GR[-1]) & np.isfinite(D['bp_rp']) & (D['bp_rp'] > .4) & (D['bp_rp'] < 1.8) & np.isfinite(f) & (f > 0))
    with get_context('fork').Pool(nproc) as P: S = [x for x in P.imap(_one, J, chunksize=8) if x is not None]
    t1 = time.time(); j = np.array([s[0] for s in S]); L = np.array([len(s[3]) for s in S]); star = np.repeat(np.arange(len(S)), L); cat = lambda i: np.concatenate([s[i] for s in S]); y, mod, xt, yt, npx = [cat(i) for i in range(3, 8)]; F = f[j][star]; r = np.hypot(xt, yt)
    q0 = np.deg2rad(float(D['q0'])); xf = xt * np.cos(q0) + yt * np.sin(q0); yf = -xt * np.sin(q0) + yt * np.cos(q0); xi, eta = np.array([s[1] for s in S]), np.array([s[2] for s in S])          # telescope frame (y_t: zenith, position angle q0 at the boresight) -> xi, eta
    # noise of a bin [per unit flux and arcsec^2]: that of the sky, from the faint stars at 8 to 12 arcsec, and SYS of the model
    k = (g[j][star] > 16.) & (r > 8.); v = (y * F)[k]; sky = 1.4826 * np.median(np.abs(v - np.median(v))) * 2.; var = (sky / F) ** 2 / npx + (SYS * mod) ** 2; wt = 1. / var
    rmin = cal.rcore - cal.taperw; RK = rmin * (12. / rmin) ** np.array([0., .12, .3, .5, .75, 1.]); NP, NK = 2 * MMAX + 1, len(RK); tz = np.clip((r - rmin) / cal.taperw, 0., 1.); R_ = radial(r, RK, ROLL) * .5 * (1. - np.cos(np.pi * tz)); A_ = angular(xf, yf, MMAX); PW = _G.get('pow', 3); Z = field_terms(xi, eta, PW); NF = len(Z); NC = NP * NK * NF
    hf = ((D['source_id'][j].astype(np.uint64) * np.uint64(11400714819323198485)) >> np.uint64(63)).astype(int); gr = np.digitize(g[j], GR[1:-1]); an = np.digitize(r, AN[1:-1]); NB = len(AN) - 1
    e0 = np.r_[0, np.cumsum(L)]; keep = np.ones(len(y), bool)
    def columns(i):
        """Terms of star i at its bins, less their weighted mean (the level of the sky under every star is free), with the residual treated alike."""
        s = slice(e0[i], e0[i + 1]); q = np.flatnonzero(keep[s]) + e0[i]; w = wt[q]; B = np.einsum('pn,jn->pjn', A_[:, q], R_[:, q]).reshape(NP * NK, -1); B = B - (B @ w)[:, None] / w.sum(); yy = y[q] - (y[q] @ w) / w.sum(); return q, w, B, yy
    def normal():
        """Normal matrices per half, magnitude group and ring; the field terms enter as an outer product, star by star."""
        def task(I):
            A = np.zeros((NB, NC, NC)); b = np.zeros((NB, NC)); c = np.zeros(NB); m = np.zeros(NB)
            for i in I:
                q, w, B, yy = columns(i); z = Z[:, i]; zz = np.outer(z, z)
                for a in range(NB):
                    k = an[q] == a
                    if not k.any(): continue
                    Bw = B[:, k] * w[k]; G = Bw @ B[:, k].T; A[a] += np.kron(G, zz); b[a] += np.kron(Bw @ yy[k], z); c[a] += w[k] @ yy[k] ** 2; m[a] += k.sum()
            return A, b, c, m
        _G['task'] = task; T = [np.flatnonzero((hf == h) & (gr == u)) for h in (0, 1) for u in range(len(GR) - 1)]; J_ = [(t, I[a:a + 40]) for t, I in enumerate(T) for a in range(0, len(I), 40)]; A = np.zeros((len(T), NB, NC, NC)); b = np.zeros((len(T), NB, NC)); c = np.zeros((len(T), NB)); m = np.zeros((len(T), NB))
        with get_context('fork').Pool(nproc) as P:
            for (t, _), o in zip(J_, P.imap(_run, [I for _, I in J_], chunksize=1)): A[t] += o[0]; b[t] += o[1]; c[t] += o[2]; m[t] += o[3]
        return A, b, c, m
    pw = powers(PW); use = lambda sel: np.array([(p * NK + k_) * NF + l for p, (m_, _) in enumerate(patterns(MMAX)) for k_ in range(NK) for l, ab in enumerate(pw) if sum(ab) <= sel(m_)], int)
    models = [('none', use(lambda m: -1)), ('m0-3 lin', use(lambda m: 1 if m < 4 else -1)), ('m0-6 quad', use(lambda m: 2 if m < 7 else -1)), ('m0-8 cubic', use(lambda m: 3))] + ([('m0-8 power %d' % PW, use(lambda m: PW))] if PW > 3 else [])
    def solve(nq, t, u):
        p = np.zeros(NC)
        if not len(u): return p
        A = nq[0][t].sum((0, 1))[np.ix_(u, u)]; b = nq[1][t].sum((0, 1))[u]; A[np.diag_indices(len(u))] += SIGT ** -2.; s = np.sqrt(np.diag(A)); p[u] = np.linalg.lstsq(A / s / s[:, None], b / s, rcond=1e-11)[0] / s; return p
    def clip(p):
        """Bins less than 5 sigma from the model with the terms p, star by star."""
        C = p.reshape(NP, NK, NF); k = np.zeros(len(y), bool)
        for i in range(len(S)):
            s = slice(e0[i], e0[i + 1]); d = y[s] - np.einsum('pj,pn,jn->n', C @ Z[:, i], A_[:, s], R_[:, s], optimize=True); q = keep[s]; d = d - np.median(d[q] if q.any() else d); k[s] = np.abs(d) * np.sqrt(wt[s]) < 5.
        return k
    keep = clip(np.zeros(NC)); NG = len(GR) - 1; al = list(range(2 * NG)); nq = normal(); keep = clip(solve(nq, al, models[2][1])); nq = normal(); X2 = np.zeros((len(models), NG, NB)); N2 = np.zeros((NG, NB))
    for h in (0, 1):
        for i, (nm, u) in enumerate(models):
            p = solve(nq, [h * NG + a for a in range(NG)], u)
            for a in range(NG): t = (1 - h) * NG + a; X2[i, a] += nq[2][t] - 2 * nq[1][t] @ p + np.einsum('i,aij,j->a', p, nq[0][t], p, optimize=True); N2[a] += nq[3][t] / len(models)
    tot = X2.sum((1, 2)); best = int(np.argmin(tot)); log('%d %s: %d stars (%.0f s + %.0f s), noise of the sky %.2g nmgy/arcsec2 in 0.25 arcsec bins; chi2 per bin of the stars left out, G %g-%g and %g-%g, at %s arcsec' % (visit, cal.band, len(S), t1 - t0, time.time() - t1, sky, GR[0], GR[1], GR[1], GR[2], ' '.join('%.1f-%g' % (max(AN[a], rmin), AN[a + 1]) for a in range(NB))))
    for i, (nm, u) in enumerate(models): log('   %-12s %s' % (nm, ' '.join('%6.2f' % v for v in (X2[i] / N2).ravel())) + ('   <- taken' if i == best else ''))
    return (None if best == 0 else solve(nq, al, models[best][1]).reshape(NP, NK, NF)), RK, dict(model=models[best][0], nstar=len(S), gain=tot[best] / tot[0])
def write(psf_fn, C, RK, info):
    from astropy.io import fits
    import shutil, subprocess, time
    tmp = psf_fn + '.tmp'; gv = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    with fits.open(psf_fn) as F:
        N = [h for h in F if h.name != 'WINGTERMS']
        if C is not None:
            h = fits.ImageHDU(C.astype(np.float32), name='WINGTERMS'); H = h.header; H['RKNOTS'] = (','.join('%.4f' % v for v in RK), '[arcsec] knots in radius (axis 2)'); H['MMAX'] = (C.shape[0] // 2, 'axis 3: 1, cos, sin, cos 2, sin 2, ...'); H['FIELDPOW'] = ([k for k in range(12) if len(powers(k)) == C.shape[2]][0], 'axis 1: xi^a eta^b [deg], a + b = 0 ... this'); H['ROLL0'] = (ROLL[0], '[arcsec] the terms go to zero from here'); H['ROLL1'] = (ROLL[1], '[arcsec] to here')
            H['BUNIT'] = ('1e-6 (10 arcsec/r)^3 / arcsec2', 'per unit flux of the star'); H['MODEL'] = (info['model'], 'terms solved for; the others are 0'); H['NSTAR'] = info['nstar']; H['CHI2OUT'] = (info['gain'], 'chi2 of stars left out / without these terms'); H['ORIGIN'] = 'legacypipe.forward.fp_wingterms'; H['DATE'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()); H['CODEVER'] = (gv, 'commit of legacypipe')
            i = [x.name for x in N].index('PROVENANCE') if 'PROVENANCE' in [x.name for x in N] else len(N); N.insert(i, h)
        fits.HDUList(N).writeto(tmp, overwrite=True)
    shutil.copymode(psf_fn, tmp); os.replace(tmp, psf_fn)
def main():
    from legacypipe.forward import fppaths
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('stamps'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--power', type=int, default=3); p.add_argument('--test', action='store_true'); a = p.parse_args(); rd = fppaths.run_dir('lsstcam', a.run); _G['pow'] = a.power
    for v in a.visits:
        pf = fppaths.find_product(rd, 'psf', v); C, RK, info = fit(v, pf, fppaths.find_product(rd, 'astrom', v), a.stamps, rd, a.nproc, lambda s: print(s, flush=True))
        if not a.test: write(pf, C, RK, info); print('wrote %s' % pf, flush=True)
if __name__ == '__main__': main()
