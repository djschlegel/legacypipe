"""Kernel of the turbulence map of an exposure by maximum likelihood, and the program that makes the maps of finished calibration files again with it.

The positions of the Gaia stars, less what the static model, the WCS and a cubic over the field give, are a Gaussian process: turbulence with the correlation

    A exp(-(rho / L)^g),   rho^2 = u^2 q + w^2 / q,   (u, w): separation along and across the direction theta,

plus noise of each star, n0 + n1 10^(0.4 (m - 19)) + n2 10^(0.8 (m - 19)) [mas^2], m: magnitude in the band, shifted so that the median of the 500 brightest stars is 17.  East and North have
their own eight parameters.  Turbulence is carried along by the wind, so its pattern is long in one direction (typically 3 to 5 times).  The parameters maximize the likelihood of
the offsets in 40 patches of 160 neighboring stars; most patches hold only the brightest third of the stars, which carry the information about small separations.

Each CCD has an offset and linear terms (scale, rotation, shear) of its own in every exposure besides (since 2026-12-30), solved together with the turbulence: Gaussian with the scatter S0, S1 [mas]
for a normal CCD (the static model puts it right to a few mas), free (S0FREE, S1FREE, and a smooth surface over the CCD of scatter SSFREE and length LSFREE) for one that does not fit: a detector that has
moved since the static model was made, or the distortion at the outermost corners of the LSSTCam field, which rises steeply beyond 1.78 deg from the center, by up to 0.3 arcsec, and differs from visit to visit.  Outliers are judged against the stars of the same CCD, never against the field: before, all the stars of such a CCD were thrown out as
outliers without a word, and its positions stayed wrong by up to 0.25 arcsec.

Until 2026-12-28 the kernel was fitted to the correlation function in bins of separation weighted by their pairs (gp_iso_kernel of fp_psf6.py).  Large separations decided its
shape, the fit could end at g = 2, and structure below about 3 arcmin was then taken for noise: bright stars outside the map were left with up to 10 mas (DECam: 18).

usage: python -m legacypipe.forward.fp_turb CAMERA RUN VISIT ... [--outdir DIR] [--test]
Reads the star table (offsets dra_free, ddec_free measured before the map) and writes HDU SMOOTH of the astrometry file again, everything else in it unchanged.  --test: writes nothing,
prints the scatter of bright stars that no map has used."""
import os, sys, argparse, time, shutil, numpy as np
MREF, GMAX, SIGCLIP = 17., 20.7, 5.
LMIN, LMAX = np.log(.7), np.log(90.)               # [arcmin]
S0, S1, S0FREE, S1FREE, UCCD = 4., 4., 500., 200., 6.          # [mas] terms of the CCDs: scatter of the offset and of each linear term (per UCCD arcmin from the CCD center)
SSFREE, LSFREE = 60., 6.                           # [mas], [arcmin] smooth surface over a CCD with free terms: SSFREE^2 exp(-(distance / LSFREE)^2 / 2)
def smooth_ccd(a, b): return SSFREE ** 2 * np.exp(-.5 * ((a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2) * (UCCD / LSFREE) ** 2)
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
def matrix(xy, t, var, blk=None):
    """Covariance of the offsets (kernel plus noise), in rows of 1000 to save memory.  blk: (CCD number, position (n, 2) relative to the CCD center, S0, S1 per CCD, free or not): terms of the CCDs."""
    q = scaled(xy, t); n = len(q); C = np.empty((n, n)); h = .5 * power(t); A = np.exp(t[0])
    for i in range(0, n, 1000): d2 = (q[i:i + 1000, None, 0] - q[None, :, 0]) ** 2 + (q[i:i + 1000, None, 1] - q[None, :, 1]) ** 2 + 1e-300; C[i:i + 1000] = A * np.exp(-d2 ** h)
    if blk is not None:
        ci, uv, s0, s1, fr = blk
        for c in np.unique(ci): j = np.flatnonzero(ci == c); C[np.ix_(j, j)] += s0[c] ** 2 + s1[c] ** 2 * (uv[j] @ uv[j].T) + (smooth_ccd(uv[j], uv[j]) if fr[c] else 0.)
    C[np.diag_indices(n)] += var; return C
def solve(xy, t, var, z, loo=True, blk=None):
    """Weights al of the stars (the map at x is the sum of al_i K(x - x_i)) after stars more than SIGCLIP sigma from what the others predict have been given no weight; the prediction for each star
    from all others (loo); which stars count."""
    import scipy.linalg as sla
    var = var.copy(); keep = np.ones(len(z), bool)
    for it in range(3):
        cf = sla.cholesky(matrix(xy, t, var, blk), lower=True, overwrite_a=True, check_finite=False); al = sla.cho_solve((cf, True), z, check_finite=False)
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
def usable_ccd(z, m, ci, xy, nnb=10):
    """Outliers against the neighbors: a star counts if it is within 4 sigma (of the stars of its magnitude) of the median of its nnb nearest stars on the same CCD, or within 4 times the scatter of these
    neighbors, so that a steep change of the offsets inside a CCD is no reason to drop its stars."""
    from scipy.spatial import cKDTree
    d = z.copy(); s = np.zeros(len(z)); few = np.zeros(len(z), bool)
    for c in np.unique(ci):
        q = np.flatnonzero(ci == c)
        if len(q) < 8: few[q] = True; continue
        nb = z[q][cKDTree(xy[q]).query(xy[q], k=min(nnb + 1, len(q)))[1][:, 1:]]; md = np.median(nb, 1); d[q] = z[q] - md; s[q] = 1.4826 * np.median(np.abs(nb - md[:, None]), 1)
    ok = usable(z, m) if few.all() else np.zeros(len(z), bool); b = np.floor(m * 2)
    for x in np.unique(b): q = np.flatnonzero((b == x) & ~few); ok[q] = np.abs(d[q]) < np.maximum(4. * max(mad(d[q]) if len(q) > 10 else 0., 1.), 4. * s[q])
    if few.any() and not few.all(): ok[few] = usable(z, m)[few]
    return ok
def make_map(xy, off, m, ccd=None, verbose=''):
    """Map from offsets off (n, 2) [mas] of n stars at xy [arcmin] with magnitudes m on the CCDs ccd (names; None: no terms per CCD).  Returns function(xy0, ccd=None) -> (k, 2) [mas] (ccd: the name
    of the CCD on which all of xy0 lie, None: without its terms), the predictions for the stars from the others, parameters (2, 8), numbers of stars; function.ccd: {name: (center [arcmin],
    (2, 3) offset and linear terms per UCCD arcmin [mas])}, function.free: names of the CCDs with free terms."""
    PA = cubic(xy); sol = []; pred = np.zeros_like(off); m = reference_mag(m); par = []; nn = []; n = len(m)
    names, ci = (np.unique(ccd, return_inverse=True)) if ccd is not None else (np.array(['']), np.zeros(n, int)); nc = len(names); cen = np.array([xy[ci == c].mean(0) for c in range(nc)]); uv = (xy - cen[ci]) / UCCD; ns = np.bincount(ci, minlength=nc); terms = np.zeros((nc, 2, 3)); isfree = np.zeros(nc, bool); surf = [{}, {}]
    try: from legacypipe.forward import cpu_one_source as c1; lib = c1.LIB
    except Exception: lib = None
    med = lambda v: np.array([np.median(v[ci == c]) if ns[c] >= 8 else 0. for c in range(nc)])
    for k in range(2):
        y = off[:, k]; c = np.zeros(PA.shape[1])
        if ccd is None:
            ok = np.abs(y - np.median(y)) < 150.; free = np.zeros(nc, bool)
            for _ in range(3): c = np.linalg.lstsq(PA[ok], y[ok], rcond=None)[0]; z = y - PA @ c; ok = usable(z, m)
        else:                                                              # the cubic from the CCDs that agree with each other
            rm = med(y); good = np.abs(rm - np.median(rm[ns >= 8]) if (ns >= 8).any() else rm) < 200.; ok = usable_ccd(y, m, ci, xy)
            for _ in range(8):
                w = ok & good[ci]; c = np.linalg.lstsq(PA[w], y[w], rcond=None)[0]; z = y - PA @ c; rm = med(z); g_ = ns >= 8; s_ = max(mad(rm[g_ & good]), 5.); new = np.abs(rm - np.median(rm[g_ & good])) < 6. * s_
                if (new == good).all(): break
                good = new
            free = ~good & (ns >= 8)
        w = ok & ~free[ci]; t = fit_kernel(xy[w], m[w], z[w])
        if t is None: sol.append((c, None)); pred[:, k] = PA @ c + (rm[ci] if ccd is not None else 0.); par.append(np.full(8, np.nan)); nn.append(0); terms[:, k, 0] = rm if ccd is not None else 0.; continue
        var = noise(m[ok], t); blk = None
        for it in range(4):
            if ccd is not None: blk = (ci[ok], uv[ok], np.where(free, S0FREE, S0), np.where(free, S1FREE, S1), free)
            al, p, keep = solve(xy[ok], t, var, z[ok], blk=blk)
            if ccd is None: break
            q = al * keep; a_ = np.stack([np.bincount(ci[ok], q, nc) * blk[2] ** 2] + [np.bincount(ci[ok], q * uv[ok][:, j], nc) * blk[3] ** 2 for j in (0, 1)], -1); more = ~free & (ns >= 8) & (np.abs(a_) > 3. * np.array([S0, S1, S1])).any(1)          # a term far beyond what a normal CCD has: free
            lost = np.bincount(ci[ok], ~keep, nc); more |= (lost > np.maximum(.12 * np.bincount(ci[ok], minlength=nc), 5)) & ~free & (ns >= 8)          # or many of its stars do not agree with the map
            terms[:, k] = a_
            if not more.any(): break
            free = free | more
        isfree |= free; sol.append((c, (xy[ok], t, al))); pred[ok, k] = p; surf[k] = {i: (uv[ok][ci[ok] == i], al[ci[ok] == i]) for i in np.flatnonzero(free)} if ccd is not None else {}
        if (~ok).any():
            pred[~ok, k] = evaluate(xy[~ok], xy[ok], t, al, lib) + (np.sum(np.c_[np.ones((~ok).sum()), uv[~ok]] * terms[ci[~ok], k], 1) if ccd is not None else 0.)
            for i, (u_, a_) in surf[k].items(): q = np.flatnonzero(~ok & (ci == i)); pred[q, k] += smooth_ccd(uv[q], u_) @ a_
        pred[:, k] += PA @ c; par.append(t); nn.append(int(keep.sum()))
    idx = {str(x): i for i, x in enumerate(names)} if ccd is not None else {}
    def at(q, ccd=None):
        q = np.asarray(q, float); P = cubic(q); v = np.stack([P @ c + (0. if s is None else evaluate(q, *s, lib=lib)) for c, s in sol], -1)
        if ccd is not None and str(ccd) in idx:
            i = idx[str(ccd)]; u = (q - cen[i]) / UCCD; v = v + np.c_[np.ones(len(q)), u] @ terms[i].T
            for k in range(2):
                if i in surf[k]: v[:, k] += smooth_ccd(u, surf[k][i][0]) @ surf[k][i][1]
        return v
    at.ccd = {x: (cen[i], terms[i]) for x, i in idx.items()}; at.free = [x for x, i in idx.items() if isfree[i]]
    return at, pred, np.array(par), nn
def describe(t): return 'rms %.1f mas, length %.1f arcmin, power %.2f, axis ratio %.2f, long at %.0f deg (from East to North), noise of bright stars %.1f mas' % (np.exp(.5 * t[0]), np.exp(t[1]), power(t), np.exp(t[3]), np.degrees(t[4]), np.sqrt(noise(MREF, t)))
def cards(par):
    c = []
    for t, n in zip(par, 'EN'): c += [('GPAMP' + n, float(np.exp(.5 * t[0])), '[mas] kernel: rms of the turbulence'), ('GPLEN' + n, float(np.exp(t[1])), '[arcmin] length'), ('GPPOW' + n, float(power(t)), 'power of the distance'), ('GPAXR' + n, float(np.exp(t[3])), 'axis ratio, short / long, of the ellipse'), ('GPANG' + n, float(np.degrees(t[4])), '[deg] long direction, from East toward North'), ('GPNOI' + n, float(np.sqrt(noise(MREF, t))), '[mas] noise of a bright star')]
    return [(k, 0. if not np.isfinite(v) else v, s) for k, v, s in c]
def remake(camera, run, visit, outdir=None, test=False):
    import fitsio; from astropy.io import fits; from legacypipe.forward import fppaths; from legacypipe.forward.fprender import Calib
    t0 = time.time(); rd = fppaths.run_dir(camera, run); pf, af, sf = [fppaths.find_product(rd, k, visit) for k in ('psf', 'astrom', 'stars')]; T = fitsio.read(sf, ext='STARS'); T = T[(T['half'] < 2) & np.isfinite(T['dra_free'] + T['ddec_free']) & (T['flux_sky'] > 0)]
    xy = np.c_[T['xi'], T['eta']].astype(float) * 60.; off = np.c_[T['dra_free'], T['ddec_free']].astype(float); m = 22.5 - 2.5 * np.log10(T['flux_sky'].astype(float)); nm = np.char.strip(T['ccd'].astype(str)); tr = (T['half'] == 0) & (T['gmag_gaia'] < GMAX) & (np.abs(off) < 600).all(1); lost = {c for c in np.unique(nm[tr]) if T['clipped'][tr & (nm == c)].mean() > .4}; tr &= ~T['clipped'] | np.isin(nm, list(lost)); at, pred, par, nn = make_map(xy[tr], off[tr], m[tr], nm[tr])          # a CCD with most of its stars marked as outliers of the PSF fit is off as a whole: its stars count
    atc = lambda q, c: np.concatenate([at(q[c == x], x) for x in np.unique(c)])[np.argsort(np.argsort(c, kind='stable'), kind='stable')]
    h = np.flatnonzero((T['half'] == 1) & ~T['bad'] & (T['nmask'] < 40) & (T['gmag_gaia'] > 15.)); h = h[np.argsort(m[h])[:500]]; old = np.c_[T['map_e'], T['map_n']]; new = atc(xy[h], nm[h]); s = [mad(off[h, k] - q[:, k]) for q in (old[h], new) for k in (0, 1)]
    msg = '%d %s stars %d; bright stars outside the map [mas]: old map E %.1f N %.1f, new map E %.1f N %.1f; E: %s; N: %s' % (visit, fitsio.read_header(pf)['BAND'].strip(), tr.sum(), *s, describe(par[0]), describe(par[1]))
    msg += '; CCDs with free terms: ' + (', '.join('%s (%.0f, %.0f)' % (c, *at.ccd[c][1][:, 0]) for c in at.free) if at.free else 'none') + '; offsets of the others rms %.1f, %.1f mas' % tuple(np.std([at.ccd[c][1][:, 0] for c in at.ccd if c not in at.free], axis=0))
    if test: return msg + '; %.0f s' % (time.time() - t0)
    # the position correction in the file: polynomial of the fit (columns ast_e, ast_n; degree 4) plus the map
    cal = Calib(pf, af, calib_dir=rd); q4 = lambda u: np.array([(u[:, 0] / 60.) ** i * (u[:, 1] / 60.) ** j for i in range(5) for j in range(5 - i)]).T; ast = np.c_[T['ast_e'], T['ast_n']].astype(float); C = np.linalg.lstsq(q4(xy), ast, rcond=None)[0]; e = np.abs(q4(xy) @ C - ast).max()
    if e > .05: raise RuntimeError('%d: polynomial of the fit not of degree 4 (%.2f mas)' % (visit, e))
    S = cal.smooth; ny, nx = S.shape[-2:]; gx, gy = [v.ravel() for v in np.meshgrid(cal.node0 + cal.step * np.arange(nx), cal.node0 + cal.step * np.arange(ny))]; names = sorted(cal.ic, key=cal.ic.get); Q = []
    for n in names:
        w = cal.wcs[cal.ic[n]]; xi, eta = np.full(len(gx), float(w['XI0'])), np.full(len(gx), float(w['ETA0'])); J = np.linalg.inv(cal._dpix_dxieta(n, float(w['XI0']), float(w['ETA0'])))
        for _ in range(12): px, py = cal.xieta2pix0(n, xi, eta); d = J @ np.array([gx - px, gy - py]); xi, eta = xi + d[0], eta + d[1]
        Q.append(np.c_[xi, eta] * 60.)
    N = np.stack([(at(q, n) + q4(q) @ C).reshape(ny, nx, 2).transpose(2, 0, 1) for n, q in zip(names, Q)]); O = S[[cal.ic[n] for n in names]]; out = S.astype(np.float32).copy(); out[[cal.ic[n] for n in names]] = N; dst = af if outdir is None else os.path.join(outdir, os.path.basename(af)); tmp = dst + '.tmp'
    with fits.open(af) as F:
        F['SMOOTH'].data = out.astype(F['SMOOTH'].data.dtype); hd = F['SMOOTH'].header; F[0].header['GPKERN'] = ('ellipse', 'kernel of the Gaussian process'); hd['MAPCODE'] = ('fp_turb.py', 'this map; the PSF was fitted with an earlier one'); hd['MAPDATE'] = (time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()), 'UTC'); hd['CODEVER'] = (commit(), 'commit of legacypipe'); hd['NMAP'] = (min(nn), 'stars in the map')
        for k, v, c in cards(par): hd[k] = (v, c)
        if 'CCDASTRO' in F: del F['CCDASTRO']
        F.append(terms_hdu(at)); F.writeto(tmp, overwrite=True)
    shutil.copymode(af, tmp); os.replace(tmp, dst); return msg + '; change of the map rms E %.1f N %.1f mas; %.0f s' % (*(N - O).std(axis=(0, 2, 3)), time.time() - t0)
def terms_hdu(at):
    """Table of the terms of the CCDs, which the map (HDU SMOOTH) contains."""
    from astropy.io import fits; c = sorted(at.ccd); v = np.array([at.ccd[x][1] for x in c]).reshape(len(c), 6) if c else np.zeros((0, 6)); cn = np.array([at.ccd[x][0] / 60. for x in c]).reshape(len(c), 2) if c else np.zeros((0, 2))
    h = fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '8A', array=np.array(c, 'S8')), fits.Column('XI0', 'D', unit='deg', array=cn[:, 0]), fits.Column('ETA0', 'D', unit='deg', array=cn[:, 1])] + [fits.Column(k, 'E', unit='mas', array=v[:, i]) for i, k in enumerate(('E0', 'EX', 'EY', 'N0', 'NX', 'NY'))] + [fits.Column('FREE', 'L', array=np.array([x in at.free for x in c], bool))], name='CCDASTRO')
    h.header['COMMENT'] = 'offset (E0, N0) and linear terms of each CCD in this exposure, per %g arcmin from (XI0, ETA0) towards East and North; contained in HDU SMOOTH, with a smooth surface besides where FREE' % UCCD; h.header['COMMENT'] = 'FREE: a CCD that did not fit the static model within the scatter of the others (moved, or strong distortion)'; return h
def commit():
    import subprocess; return subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
def main():
    p = argparse.ArgumentParser(); p.add_argument('camera'); p.add_argument('run'); p.add_argument('visits', type=int, nargs='+'); p.add_argument('--outdir'); p.add_argument('--test', action='store_true'); a = p.parse_args()
    for v in a.visits: print(remake(a.camera, a.run, v, a.outdir, a.test), flush=True)
if __name__ == '__main__': main()
