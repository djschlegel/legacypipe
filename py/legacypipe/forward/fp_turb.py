"""Kernel of the turbulence map of an exposure by maximum likelihood, and the program that makes the maps of finished calibration files again with it.

The positions of the Gaia stars, less what the static model, the WCS and a cubic over the field give, are a Gaussian process: turbulence with the correlation

    A exp(-(rho / L)^g),   rho^2 = u^2 q + w^2 / q,   (u, w): separation along and across the direction theta,

plus noise of each star, n0 + n1 10^(0.4 (m - 19)) + n2 10^(0.8 (m - 19)) [mas^2], m: magnitude in the band, shifted so that the median of the 500 brightest stars is 17.  East and North have
their own eight parameters.  Turbulence is carried along by the wind, so its pattern is long in one direction (typically 3 to 5 times).  The parameters maximize the likelihood of
the offsets in 40 patches of 160 neighboring stars; most patches hold only the brightest third of the stars, which carry the information about small separations.

Until 2026-12-28 the kernel was fitted to the correlation function in bins of separation weighted by their pairs (gp_iso_kernel of fp_psf6.py).  Large separations decided its
shape, the fit could end at g = 2, and structure below about 3 arcmin was then taken for noise: bright stars outside the map were left with up to 10 mas (DECam: 18).

usage: python -m legacypipe.forward.fp_turb CAMERA RUN VISIT ... [--outdir DIR] [--test]
Reads the star table (offsets dra_free, ddec_free measured before the map) and writes HDU SMOOTH of the astrometry file again, everything else in it unchanged.  --test: writes nothing,
prints the scatter of bright stars that no map has used."""
import os, sys, argparse, time, shutil, numpy as np
MREF, GMAX, SIGCLIP = 17., 20.7, 5.
LMIN, LMAX = np.log(.7), np.log(90.)               # [arcmin]
def mad(x): return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else 0.
def reference_mag(m):
    """m shifted so that the median of the 500 brightest is MREF."""
    return m - np.median(np.sort(m)[:500]) + MREF
def scaled(xy, t):
    """Positions [arcmin] -> coordinates in which the kernel is round, with unit length."""
    L, lq, th = np.exp(t[1]), t[3], t[4]; c, s = np.cos(th), np.sin(th); x, y = xy[..., 0], xy[..., 1]
    return np.stack([(x * c + y * s) * np.exp(.5 * lq), (-x * s + y * c) * np.exp(-.5 * lq)], -1) / L
def power(t): return 2. / (1. + np.exp(-t[2]))
def noise(m, t): return np.exp(t[5]) + np.exp(t[6]) * 10 ** (.4 * (m - 19.)) + np.exp(t[7]) * 10 ** (.8 * (m - 19.))
def kernel(d, t): r = scaled(d, t); return np.exp(t[0]) * np.exp(-(r[..., 0] ** 2 + r[..., 1] ** 2 + 1e-300) ** (.5 * power(t)))
def _cost(t, patches):
    pen = 50. * (max(LMIN - t[1], 0) + max(t[1] - LMAX, 0) + max(abs(t[3]) - 2.5, 0) + max(abs(t[2]) - 4., 0) + max(-2. - t[5], 0)); s = 0.; t = np.array(t); t[1] = np.clip(t[1], LMIN, LMAX); t[3] = np.clip(t[3], -2.5, 2.5); t[2] = np.clip(t[2], -4., 4.); t[5] = max(t[5], -2.)
    if np.any(np.abs(t[[0, 5, 6, 7]]) > 16.): return 1e12
    for d, m, z in patches:
        C = kernel(d, t); C[np.diag_indices(len(m))] += noise(m, t)
        try: L = np.linalg.cholesky(C)
        except np.linalg.LinAlgError: return 1e12
        a = np.linalg.solve(L, z); s += .5 * a @ a + np.sum(np.log(np.diag(L)))
    return s + pen
def _min(f, x0, step, n):
    from scipy.optimize import minimize; x0 = np.asarray(x0, float); return minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=n, xatol=.02, fatol=.5, adaptive=True, initial_simplex=np.r_[x0[None], x0 + np.diag(step)]))
def fit_kernel(xy, m, z, seed=1, npatch=40, nst=160):
    """Eight parameters (ln A, ln L, power, ln axis ratio, angle, ln n0, ln n1, ln n2) from offsets z [mas] at xy [arcmin] of stars of magnitude m; None with fewer than 200 stars."""
    from scipy.spatial import cKDTree
    if len(z) < 200: return None
    rg = np.random.default_rng(seed); P = []; br = np.argsort(m)[:max(len(m) // 3, min(len(m), 2 * nst))]
    for k in range(npatch):
        J = br if k % 4 else np.arange(len(m)); tr = cKDTree(xy[J]); q = J[tr.query(xy[J[rg.integers(len(J))]], k=min(3 * nst, len(J)))[1]]; q = rg.permutation(q)[:nst]; P.append((xy[q][:, None] - xy[q][None], m[q], z[q]))
    v = max(np.var(z[br]), 1.); b = max(mad(z[br]) ** 2 * .1, 1.); wrap = lambda f: (lambda p: _cost(np.r_[p[:3], 0., 0., p[3:]], f)); best = None
    for L0 in (3., 10., 25.):
        r = _min(wrap(P[::2]), [np.log(v), np.log(L0), .3, np.log(b), np.log(b), np.log(b)], [.5, .5, .5, -1., 1., 1.], 250); best = r if best is None or r.fun < best.fun else best
    p = np.r_[best.x[:3], 0., 0., best.x[3:]]; b2 = None
    for th in (0., np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        r = _min(lambda q: _cost(q, P[::2]), np.r_[p[:3], -1., th, p[5:]], [.3, .3, .4, -.5, .3, -.7, .5, .5], 150); b2 = r if b2 is None or r.fun < b2.fun else b2
    t = _min(lambda q: _cost(q, P), b2.x, [.2, .3, .4, -.3, .2, -.7, .3, .3], 500).x; t[1] = np.clip(t[1], LMIN, LMAX); t[3] = np.clip(t[3], -2.5, 2.5); t[2] = np.clip(t[2], -4., 4.); t[5] = max(t[5], -2.)
    if t[3] > 0: t[3] = -t[3]; t[4] += np.pi / 2                 # theta: the long direction
    t[4] %= np.pi; return t
def matrix(xy, t, var):
    """Covariance of the offsets (kernel plus noise), in rows of 1000 to save memory."""
    q = scaled(xy, t); n = len(q); C = np.empty((n, n)); h = .5 * power(t); A = np.exp(t[0])
    for i in range(0, n, 1000): d2 = (q[i:i + 1000, None, 0] - q[None, :, 0]) ** 2 + (q[i:i + 1000, None, 1] - q[None, :, 1]) ** 2 + 1e-300; C[i:i + 1000] = A * np.exp(-d2 ** h)
    C[np.diag_indices(n)] += var; return C
def solve(xy, t, var, z, loo=True):
    """Weights al of the stars (the map at x is the sum of al_i K(x - x_i)) after stars more than SIGCLIP sigma from what the others predict have been given no weight; the prediction for each star
    from all others (loo); which stars count."""
    import scipy.linalg as sla
    var = var.copy(); keep = np.ones(len(z), bool)
    for it in range(3):
        cf = sla.cholesky(matrix(xy, t, var), lower=True, overwrite_a=True, check_finite=False); al = sla.cho_solve((cf, True), z, check_finite=False)
        di = np.diag(sla.lapack.dpotri(cf, lower=1, overwrite_c=1)[0]).copy(); out = al / di; s = np.abs(out) * np.sqrt(di); new = keep & (s > SIGCLIP)                  # residual from the others, and in units of its error
        if it == 2 or new.sum() == 0: break
        keep[new] = False; var[new] = 1e8
    return al, z - out, keep
def evaluate(xy0, xy, t, al, lib=None):
    """Sum of the kernels at xy0 [arcmin]."""
    a, b = scaled(np.asarray(xy0, float), t), scaled(xy, t); g = power(t); A = np.exp(t[0])
    if lib is not None and hasattr(lib, 'gp_sum'):
        import ctypes; cp = lambda v: np.ascontiguousarray(v, float).ctypes.data_as(ctypes.POINTER(ctypes.c_double)); q = [np.ascontiguousarray(v, float) for v in (a[:, 0], a[:, 1], b[:, 0], b[:, 1], al)]; o = np.empty(len(a)); d = ctypes.c_double
        lib.gp_sum(ctypes.c_int(len(a)), cp(q[0]), cp(q[1]), ctypes.c_int(len(al)), cp(q[2]), cp(q[3]), cp(q[4]), d(0.), d(1.), d(1.), d(A), d(1.), d(g), o.ctypes.data_as(ctypes.POINTER(ctypes.c_double))); return o
    o = np.empty(len(a))
    for i in range(0, len(a), 2000): o[i:i + 2000] = A * np.exp(-((a[i:i + 2000, None, 0] - b[None, :, 0]) ** 2 + (a[i:i + 2000, None, 1] - b[None, :, 1]) ** 2 + 1e-300) ** (.5 * g)) @ al
    return o
def cubic(xy): x, y = xy[:, 0] / 60., xy[:, 1] / 60.; return np.array([x ** i * y ** j for i in range(4) for j in range(4 - i)]).T
def usable(z, m):
    """Offsets within 4 sigma of the stars of the same magnitude."""
    b = np.floor(m * 2); ok = np.zeros(len(z), bool)
    for x in np.unique(b): q = b == x; ok[q] = np.abs(z[q] - np.median(z[q])) < 4. * max(mad(z[q]), 1.) if q.sum() > 10 else False
    return ok
def make_map(xy, off, m, verbose=''):
    """Map from offsets off (n, 2) [mas] of n stars at xy [arcmin].  Returns function(xy0) -> (k, 2) [mas], the predictions for the stars from the others, parameters (2, 8)."""
    PA = cubic(xy); sol = []; pred = np.zeros_like(off); m = reference_mag(m); par = []; nn = []
    try: from legacypipe.forward import cpu_one_source as c1; lib = c1.LIB
    except Exception: lib = None
    for k in range(2):
        c = np.zeros(PA.shape[1]); ok = np.abs(off[:, k] - np.median(off[:, k])) < 150.
        for _ in range(3): c = np.linalg.lstsq(PA[ok], off[ok, k], rcond=None)[0]; z = off[:, k] - PA @ c; ok = usable(z, m)
        t = fit_kernel(xy[ok], m[ok], z[ok])
        if t is None: sol.append((c, None)); pred[:, k] = PA @ c; par.append(np.full(8, np.nan)); nn.append(0); continue
        al, p, keep = solve(xy[ok], t, noise(m[ok], t), z[ok]); sol.append((c, (xy[ok], t, al))); pred[ok, k] = p; pred[~ok, k] = evaluate(xy[~ok], xy[ok], t, al, lib) if (~ok).any() else 0.; pred[:, k] += PA @ c; par.append(t); nn.append(int(keep.sum()))
    def at(q): q = np.asarray(q, float); P = cubic(q); return np.stack([P @ c + (0. if s is None else evaluate(q, *s, lib=lib)) for c, s in sol], -1)
    return at, pred, np.array(par), nn
def describe(t): return 'rms %.1f mas, length %.1f arcmin, power %.2f, axis ratio %.2f, long at %.0f deg (from East to North), noise of bright stars %.1f mas' % (np.exp(.5 * t[0]), np.exp(t[1]), power(t), np.exp(t[3]), np.degrees(t[4]), np.sqrt(noise(MREF, t)))
def cards(par):
    c = []
    for t, n in zip(par, 'EN'): c += [('GPAMP' + n, float(np.exp(.5 * t[0])), '[mas] kernel: rms of the turbulence'), ('GPLEN' + n, float(np.exp(t[1])), '[arcmin] length'), ('GPPOW' + n, float(power(t)), 'power of the distance'), ('GPAXR' + n, float(np.exp(t[3])), 'axis ratio, short / long, of the ellipse'), ('GPANG' + n, float(np.degrees(t[4])), '[deg] long direction, from East toward North'), ('GPNOI' + n, float(np.sqrt(noise(MREF, t))), '[mas] noise of a bright star')]
    return [(k, 0. if not np.isfinite(v) else v, s) for k, v, s in c]
def remake(camera, run, visit, outdir=None, test=False):
    import fitsio; from astropy.io import fits; from legacypipe.forward import fppaths; from legacypipe.forward.fprender import Calib
    t0 = time.time(); rd = fppaths.run_dir(camera, run); pf, af, sf = [fppaths.find_product(rd, k, visit) for k in ('psf', 'astrom', 'stars')]; T = fitsio.read(sf, ext='STARS'); T = T[(T['half'] < 2) & np.isfinite(T['dra_free'] + T['ddec_free']) & (T['flux_sky'] > 0)]
    xy = np.c_[T['xi'], T['eta']].astype(float) * 60.; off = np.c_[T['dra_free'], T['ddec_free']].astype(float); m = 22.5 - 2.5 * np.log10(T['flux_sky'].astype(float)); tr = (T['half'] == 0) & ~T['clipped'] & (T['gmag_gaia'] < GMAX) & (np.abs(off) < 400).all(1); at, pred, par, nn = make_map(xy[tr], off[tr], m[tr])
    h = np.flatnonzero((T['half'] == 1) & ~T['bad'] & (T['nmask'] < 40) & (T['gmag_gaia'] > 15.)); h = h[np.argsort(m[h])[:500]]; old = np.c_[T['map_e'], T['map_n']]; new = at(xy[h]); s = [mad(off[h, k] - q[:, k]) for q in (old[h], new) for k in (0, 1)]
    msg = '%d %s stars %d; bright stars outside the map [mas]: old map E %.1f N %.1f, new map E %.1f N %.1f; E: %s; N: %s' % (visit, fitsio.read_header(pf)['BAND'].strip(), tr.sum(), *s, describe(par[0]), describe(par[1]))
    if test: return msg + '; %.0f s' % (time.time() - t0)
    # the position correction in the file: polynomial of the fit (columns ast_e, ast_n; degree 4) plus the map
    cal = Calib(pf, af, calib_dir=rd); q4 = lambda u: np.array([(u[:, 0] / 60.) ** i * (u[:, 1] / 60.) ** j for i in range(5) for j in range(5 - i)]).T; ast = np.c_[T['ast_e'], T['ast_n']].astype(float); C = np.linalg.lstsq(q4(xy), ast, rcond=None)[0]; e = np.abs(q4(xy) @ C - ast).max()
    if e > .05: raise RuntimeError('%d: polynomial of the fit not of degree 4 (%.2f mas)' % (visit, e))
    S = cal.smooth; ny, nx = S.shape[-2:]; gx, gy = [v.ravel() for v in np.meshgrid(cal.node0 + cal.step * np.arange(nx), cal.node0 + cal.step * np.arange(ny))]; names = sorted(cal.ic, key=cal.ic.get); Q = []
    for n in names:
        w = cal.wcs[cal.ic[n]]; xi, eta = np.full(len(gx), float(w['XI0'])), np.full(len(gx), float(w['ETA0'])); J = np.linalg.inv(cal._dpix_dxieta(n, float(w['XI0']), float(w['ETA0'])))
        for _ in range(12): px, py = cal.xieta2pix0(n, xi, eta); d = J @ np.array([gx - px, gy - py]); xi, eta = xi + d[0], eta + d[1]
        Q.append(np.c_[xi, eta] * 60.)
    q = np.concatenate(Q); N = (at(q) + q4(q) @ C).reshape(len(names), ny, nx, 2).transpose(0, 3, 1, 2); O = S[[cal.ic[n] for n in names]]; out = S.astype(np.float32).copy(); out[[cal.ic[n] for n in names]] = N; dst = af if outdir is None else os.path.join(outdir, os.path.basename(af)); tmp = dst + '.tmp'
    with fits.open(af) as F:
        F['SMOOTH'].data = out.astype(F['SMOOTH'].data.dtype); hd = F['SMOOTH'].header; F[0].header['GPKERN'] = ('ellipse', 'kernel of the Gaussian process'); hd['MAPCODE'] = ('fp_turb.py', 'this map; the PSF was fitted with an earlier one'); hd['MAPDATE'] = (time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), 'UTC'); hd['CODEVER'] = (commit(), 'commit of legacypipe'); hd['NMAP'] = (min(nn), 'stars in the map')
        for k, v, c in cards(par): hd[k] = (v, c)
        F.writeto(tmp, overwrite=True)
    shutil.copymode(af, tmp); os.replace(tmp, dst); return msg + '; change of the map rms E %.1f N %.1f mas; %.0f s' % (*(N - O).std(axis=(0, 2, 3)), time.time() - t0)
def commit():
    import subprocess; return subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
def main():
    p = argparse.ArgumentParser(); p.add_argument('camera'); p.add_argument('run'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--outdir'); p.add_argument('--test', action='store_true'); a = p.parse_args()
    for v in a.visits: print(remake(a.camera, a.run, v, a.outdir, a.test), flush=True)
if __name__ == '__main__': main()
