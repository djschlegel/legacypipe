"""Fit of one source to many images on a CPU: the calculation of tractor's GpuOptimizer (one-source update and line search), one image at a time.

GpuOptimizer holds the models of all images and all trial steps in single arrays.  With numpy and 20 images these are 10 to 50 MB, far more than the
cache of a core, and 128 workers on a node then wait for the memory: a fit takes 10 to 30 times longer than on an idle node.  Here every image is
handled by itself, only on the pixels that count, and only the normal equations (a small matrix) are carried from image to image.  The model is the same:
galaxy profiles as mixtures of Gaussians, transformed, times the transform of the PSF (small Gaussians) or convolved with its Gaussian approximation
(large ones), moved by a fraction of a pixel with the Lanczos-3 kernel.

The inner loops are in one_source.c (and those of the PSF fitter fp_psf6.py in fp_render.c, in the same library).  Build the library once per system with
  python -m legacypipe.forward.cpu_one_source --build
Without it (or with $LEGACYPIPE_FORWARD_NOLIB set) the same is done in numpy, several times slower.
"""
import os, ctypes, math
import numpy as np
from scipy import fft as sfft
from tractor import ProfileGalaxy, PointSource, LinearPhotoCal

SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_one_source.so')
def build():
    import subprocess
    subprocess.check_call(['gcc', '-O3', '-march=x86-64-v3', '-ffast-math', '-fopenmp-simd', '-shared', '-fPIC', '-o', SO + '.new', SO.replace('_one_source.so', 'one_source.c'), SO.replace('_one_source.so', 'fp_render.c'), SO.replace('_one_source.so', 'coadd_accum.c'), '-lmvec', '-lm']); os.replace(SO + '.new', SO)

def _load():
    if os.environ.get('LEGACYPIPE_FORWARD_NOLIB') or not os.path.exists(SO): return None
    try: L = ctypes.CDLL(SO)
    except OSError: return None
    L.dchisq.restype = ctypes.c_double
    return L
LIB = _load(); _i = ctypes.c_int; _f = ctypes.c_float; _v = ctypes.c_void_p
def _p(a): return _v(a.__array_interface__['data'][0])          # the caller holds the array until the function returns

def _fast_ft():
    """Tractor's transform of a mixture of Gaussians by mog_ft (the same to 1e-13)"""
    from tractor import mp_fourier
    if LIB is None or not hasattr(LIB, 'mog_ft') or hasattr(mp_fourier, '_slow_ft'): return
    slow = mp_fourier._slow_ft = mp_fourier.gaussian_fourier_transform_zero_mean
    def ft(amp, var, v, w, out):
        amp, var, v, w = [np.ascontiguousarray(a, np.float64) for a in (amp, var, v, w)]
        if out.dtype != np.float64 or not out.flags.c_contiguous or v[0] != 0. or LIB.mog_ft(_i(len(amp)), _p(amp), _p(var), _i(len(v)), _p(v), _i(len(w)), _p(w), _p(out)) != 0: slow(amp, var, v, w, out)
    mp_fourier.gaussian_fourier_transform_zero_mean = ft
_fast_ft()

_grid = {}
def _freq(n):
    if n not in _grid:
        v = np.fft.rfftfreq(n); w = np.fft.fftfreq(n); t = -2. * np.pi ** 2
        _grid[n] = [(t * f).astype(np.float32) for f in (v[None, :] ** 2 + 0. * w[:, None], 2. * v[None, :] * w[:, None], w[:, None] ** 2 + 0. * v[None, :])]
    return _grid[n]

def _lanczos(d):
    d = float(d); o = []
    for i in range(-3, 4):
        x = i + d
        if x == 0.: o.append(1.)
        elif abs(x) < 3.: p = math.pi * x; o.append(3. * math.sin(p) * math.sin(p / 3.) / p ** 2)
        else: o.append(0.)
    s = math.fsum(o)
    return np.array([v / s for v in o], np.float32)

def _shift(G, y0, y1, x0, x1, dx, dy):
    """G (..., n, n) moved by (dx, dy) pixels (whole pixels and a fraction), on rows y0:y1 and columns x0:x1; zero outside G."""
    n = G.shape[-1]; ix, iy = int(np.round(dx)), int(np.round(dy)); fx, fy = _lanczos(dx - ix), _lanczos(dy - iy)
    if LIB is not None:
        nx, ny = int(x1 - x0), int(y1 - y0); H = G.reshape(-1, n, n); O = np.empty((len(H), ny, nx), np.float32); W = np.empty((ny + 6, nx), np.float32)
        for g, o in zip(H, O): LIB.shift_block(_i(n), _p(g), _i(int(y0)), _i(ny), _i(int(x0)), _i(nx), _i(ix), _i(iy), _p(fx), _p(fy), _p(W), _p(o))
        return O.reshape(G.shape[:-2] + (ny, nx))
    x0 -= ix; x1 -= ix; y0 -= iy; y1 -= iy
    a0, a1, b0, b1 = y0 - 3, y1 + 3, x0 - 3, x1 + 3
    if a0 < 0 or b0 < 0 or a1 > n or b1 > n:
        S = np.zeros(G.shape[:-2] + (a1 - a0, b1 - b0), np.float32); p0, p1, q0, q1 = max(a0, 0), min(a1, n), max(b0, 0), min(b1, n)
        if p1 > p0 and q1 > q0: S[..., p0 - a0:p1 - a0, q0 - b0:q1 - b0] = G[..., p0:p1, q0:q1]
    else: S = G[..., a0:a1, b0:b1]
    nx, ny = x1 - x0, y1 - y0; T = S[..., :, 0:nx] * fx[0]
    for k in range(1, 7): T += S[..., :, k:k + nx] * fx[k]
    O = T[..., 0:ny, :] * fy[0]
    for k in range(1, 7): O += T[..., k:k + ny, :] * fy[k]
    return O

class _Image(object):
    """What stays the same for one image while sources are fitted to it: pixels, weights, transform of the PSF."""
    def __init__(self, tim, mask, n):
        x0, x1, y0, y1 = [int(e) for e in mask.extent]; ie = tim.getInvError()[y0:y1, x0:x1]; r, c = np.flatnonzero(ie.any(axis=1)), np.flatnonzero(ie.any(axis=0))
        self.tim = tim; self.empty = len(r) == 0
        if self.empty: return
        self.y0, self.y1, self.x0, self.x1 = y0 + r[0], y0 + r[-1] + 1, x0 + c[0], x0 + c[-1] + 1; sl = slice(self.y0, self.y1), slice(self.x0, self.x1)
        self.pix = np.array(tim.getImage()[sl], np.float32); self.ie = np.array(tim.getInvError()[sl], np.float32); self.n = n
        psf = tim.getPsf(); assert psf.sampling == 1.; im = psf.img; h, w = im.shape; c = n // 2; self.pad = np.zeros((n, n), np.float32); a, b = c - h // 2, c - w // 2
        self.pad[max(a, 0):min(a + h, n), max(b, 0):min(b + w, n)] = im[max(-a, 0):max(-a, 0) + min(a + h, n) - max(a, 0), max(-b, 0):max(-b, 0) + min(b + w, n) - max(b, 0)]
        self.P = None; m = psf.getMixtureOfGaussians(); self.mog = (np.array(m.amp, float), np.array(m.var, float)); self.pc = tim.getPhotoCal(); assert isinstance(self.pc, LinearPhotoCal)
    def profiles(self, mogs):
        """Unit-flux galaxies (len(mogs), n, n), centered on the middle pixel."""
        n = self.n; sz = n / 2.; F = None; G = None
        if LIB is not None: return self._profiles_lib(mogs)
        A, B, D = _freq(n)
        for j, m in enumerate(mogs):
            for amp, V in zip(m.amp, m.var):
                if amp == 0: continue
                ns = sz / max(1e-6, np.sqrt(V[0, 0] + V[1, 1])); wf = min(max(ns - 3., 0.), 1.); wm = min(max(4. - ns, 0.), 1.)
                if wf > 0:
                    if F is None: F = np.zeros((len(mogs), n, n // 2 + 1), np.float32)
                    E = np.float32(V[0, 0]) * A; E += np.float32(V[0, 1]) * B; E += np.float32(V[1, 1]) * D; np.exp(E, out=E); E *= np.float32(amp * wf); F[j] += E
                if wm > 0:
                    if G is None: G = np.zeros((len(mogs), n, n), np.float32)
                    x = np.arange(n, dtype=np.float32) - n // 2
                    for pa, pv in zip(*self.mog):
                        S = V + pv; det = S[0, 0] * S[1, 1] - S[0, 1] ** 2
                        E = np.float32(-0.5 * S[1, 1] / det) * x[None, :] ** 2 + np.float32(S[0, 1] / det) * x[None, :] * x[:, None] + np.float32(-0.5 * S[0, 0] / det) * x[:, None] ** 2
                        G[j] += np.float32(amp * wm * pa / (2. * np.pi * np.sqrt(det))) * np.exp(E)
        if F is not None:
            if self.P is None: self.P = sfft.rfft2(self.pad)
            H = sfft.irfft2(F * self.P, s=(n, n)); G = H if G is None else G + H
        return G if G is not None else np.zeros((len(mogs), n, n), np.float32)
    def _profiles_lib(self, mogs):
        n = self.n; K = max(len(m.amp) for m in mogs); amp = np.zeros((len(mogs), K)); V = np.zeros((len(mogs), K, 3))
        for j, m in enumerate(mogs):
            k = len(m.amp); amp[j, :k] = m.amp; v = np.asarray(m.var); V[j, :k, 0] = v[:, 0, 0]; V[j, :k, 1] = v[:, 0, 1]; V[j, :k, 2] = v[:, 1, 1]
        ns = (n / 2.) / np.maximum(1e-6, np.sqrt(V[..., 0] + V[..., 2])); wf = amp * np.clip(ns - 3., 0., 1.); wm = amp * np.clip(4. - ns, 0., 1.); G = None
        if np.any(wf != 0):
            if self.P is None: self.P = np.ascontiguousarray(sfft.rfft2(self.pad)).astype(np.complex64)
            F = np.empty((len(mogs), n, n // 2 + 1), np.complex64); a, b, d = [np.ascontiguousarray(V[..., k]) for k in range(3)]
            LIB.gal_ft(_i(len(mogs)), _i(K), _i(n), _p(wf), _p(a), _p(b), _p(d), _p(self.P), _p(F)); G = sfft.irfft2(F, s=(n, n), overwrite_x=True)
        if np.any(wm != 0):
            x = np.arange(n, dtype=np.float32) - n // 2; G = np.zeros((len(mogs), n, n), np.float32) if G is None else G
            for j, k in zip(*np.nonzero(wm)):
                for pa, pv in zip(*self.mog):
                    s0, s1, s2 = V[j, k, 0] + pv[0, 0], V[j, k, 1] + pv[0, 1], V[j, k, 2] + pv[1, 1]; det = s0 * s2 - s1 ** 2
                    G[j] += np.float32(wm[j, k] * pa / (2. * np.pi * np.sqrt(det))) * np.exp(np.float32(-0.5 * s2 / det) * x[None, :] ** 2 + np.float32(s1 / det) * x[None, :] * x[:, None] + np.float32(-0.5 * s0 / det) * x[:, None] ** 2)
        return np.ascontiguousarray(G)
    def place(self, G, px, py, edge=0):
        """G moved so that its middle pixel lands on (px, py), on the pixels in use and `edge` more on every side."""
        c = self.n // 2; return _shift(G, self.y0 - edge + c, self.y1 + edge + c, self.x0 - edge + c, self.x1 + edge + c, px, py)

def prepare(tr, src, margin=5):
    """The images of a tractor object, for sources near src."""
    out = []; px = []; ext = []
    for tim in tr.images:
        m = tr._getModelMaskFor(tim, src)
        if m is None: continue
        ext.append((tim, m)); x, y = tim.getWcs().positionToPixel(src.getPosition(), src); px.append((np.round(x), np.round(y)))
    if not ext: return []
    half = margin + max(max(1 + x - m.extent[0], 1 + m.extent[1] - x, 1 + y - m.extent[2], 1 + m.extent[3] - y) for (t, m), (x, y) in zip(ext, px)); n = 2 ** int(np.ceil(np.log2(2. * half)))
    out = [_Image(t, m, n) for t, m in ext]; return [o for o in out if not o.empty]

def covered(images, src):
    """Do the models of src, on the grids the images were prepared with, reach all pixels in use?"""
    for o in images:
        x, y = o.tim.getWcs().positionToPixel(src.getPosition(), src); h = o.n // 2 - 4
        if not (o.x0 - x >= -h and o.x1 - x <= h and o.y0 - y >= -h and o.y1 - y <= h): return False
    return True

def update(tr, src, images, priors=True):
    """Direction of the least-squares step for the thawed parameters of src, or None."""
    gal = isinstance(src, ProfileGalaxy); npos = src.pos.numberOfParams() if src.isParamThawed('pos') else 0; bands = list(src.getBrightness().getParamNames()); ntot = src.numberOfParams(); nshape = ntot - npos - len(bands)
    N = np.zeros((ntot, ntot)); R = np.zeros(ntot)
    for o in images:
        tim = o.tim; px, py = tim.getWcs().positionToPixel(src.getPosition(), src); px, py = np.float32(px), np.float32(py); f = o.pc.brightnessToCounts(src.brightness); band = o.pc.band; cols = []; idx = []
        if gal:
            D = src.getDerivativeShearedProfiles(tim, px, py); G = o.place(o.profiles([src._getShearedProfile(tim, px, py)] + [m for _, m, _ in D]), px, py, edge=1 if npos else 0)
        else: G = o.place(o.pad[None], px, py, edge=1 if npos else 0)
        if LIB is not None:
            nc = npos + len(G); n_ = np.zeros((nc, nc)); r_ = np.zeros(nc); cd = np.ascontiguousarray(tim.getWcs().cdInverseAtPixel(px, py), float) if npos else np.zeros((2, 2)); st = np.array([q[2] for q in D], float) if gal else np.zeros(1)
            G = np.ascontiguousarray(G); LIB.normal(_i(len(G)), _i(npos), _i(o.pix.shape[0]), _i(o.pix.shape[1]), _p(G), _p(o.pix), _p(o.ie), ctypes.c_double(f), _p(cd), _p(st), _p(n_), _p(r_))
            idx = np.array(list(range(npos)) + [npos + bands.index(band) if band in bands else -1] + [npos + len(bands) + k for k in range(len(G) - 1)]); k = idx >= 0
            N[np.ix_(idx[k], idx[k])] += n_[np.ix_(k, k)]; R[idx[k]] += r_[k]; continue
        U = G[:, 1:-1, 1:-1] if npos else G
        if npos:
            gx = (G[0, 1:-1, :-2] - G[0, 1:-1, 2:]) * 0.5; gy = (G[0, :-2, 1:-1] - G[0, 2:, 1:-1]) * 0.5; cd = tim.getWcs().cdInverseAtPixel(px, py)
            for k in range(2): cols.append(np.float32(f) * (gx * np.float32(cd[0][k]) + gy * np.float32(cd[1][k])) * o.ie); idx.append(k)
        if band in bands: cols.append(U[0] * o.ie); idx.append(npos + bands.index(band))
        if gal:
            for k, (_, _, step) in enumerate(D): cols.append(np.float32(f / step) * (U[k + 1] - U[0]) * o.ie); idx.append(npos + len(bands) + k)
        b = ((o.pix - np.float32(f) * U[0]) * o.ie).ravel().astype(float); A = np.array(cols, float).reshape(len(cols), -1); idx = np.array(idx)
        N[np.ix_(idx, idx)] += A @ A.T; R[idx] += A @ b
    if priors:
        pr = tr.getLogPriorDerivatives()
        if pr is not None:
            rA, cA, vA, pb, _ = pr; n = 1 + max(max(r) for r in rA); A = np.zeros((n, ntot)); b = np.zeros(n)
            for ri, ci, vi, bi in zip(rA, cA, vA, pb):
                for rij, vij, bij in zip(ri, vi, bi): A[rij, ci] = vij; b[rij] += bij
            live = np.diag(N) > 0; A[:, ~live & np.isin(np.arange(ntot), np.arange(npos, npos + len(bands)))] = 0.; N += A.T @ A; R += A.T @ b
    s = np.sqrt(np.diag(N)); k = np.flatnonzero(s)
    if len(k) == 0: return None
    x = np.linalg.lstsq(N[np.ix_(k, k)] / s[k][:, None] / s[k][None, :], R[k] / s[k], rcond=1e-10)[0] / s[k]; X = np.zeros(ntot, np.float32); X[k] = x; return X

def try_steps(opt, tr, src, images, X, alphas=None):
    """Line search along X (tractor's rule): sets the best parameters, returns (gain in ln p, alpha)."""
    gal = isinstance(src, ProfileGalaxy); p0 = tr.getParams(); steps = [(0., p0, False, False)] + opt.getParameterSteps(tr, X, alphas); lp = []; P = [[] for _ in images]
    # pixel positions: at the start and at the longest step, in between in proportion (the steps are arcseconds at most)
    ends = []
    for p in (p0, steps[-1][1]):
        tr.setParams(p); ends.append([o.tim.getWcs().positionToPixel(src.getPosition(), src) for o in images])
    amax = steps[-1][0]
    for k, (al, p, _, _) in enumerate(steps):
        tr.setParams(p); l = tr.getLogPrior(); q = []; t = al / amax if amax > 0 else 0.
        for i, o in enumerate(images):
            x, y = [a + t * (b - a) for a, b in zip(ends[0][i], ends[1][i])]
            if abs(x) > 1e6 or abs(y) > 1e6 or not np.isfinite(x + y): break
            q.append((np.float32(x), np.float32(y), o.pc.brightnessToCounts(src.brightness), src._getShearedProfile(o.tim, np.float32(x), np.float32(y)) if gal else None))
        if len(q) < len(images): steps = steps[:k]; break
        lp.append(l); [a.append(b) for a, b in zip(P, q)]
    if len(steps) == 0:
        tr.setParams(p0); return 0., 0.
    d = np.zeros(len(steps)); start = {}
    def chi2(ks):
        # change of chi^2 against step 0 for the steps ks
        for io, (o, q) in enumerate(zip(images, P)):
            first = io not in start; kk = ([0] if first else []) + list(ks); G = o.profiles([q[k][3] for k in kk]) if gal else None; last = None
            if not first: U0, f0, c0 = start[io]
            for g, k in enumerate(kk):
                x, y, f, _ = q[k]; U = o.place(G[g] if gal else o.pad, x, y) if gal or last is None or (x, y) != last[0] else last[1]; last = ((x, y), U)
                if first and g == 0: U0, f0 = U, f; c0 = None if LIB is not None else (o.pix - np.float32(f) * U) * o.ie; start[io] = (U0, f0, c0); continue
                if LIB is not None: d[k] += LIB.dchisq(ctypes.c_long(o.pix.size), _p(o.pix), _p(o.ie), _p(U0), _f(f0), _p(U), _f(f)); continue
                e = ((np.float32(f0) * U0 - np.float32(f) * U) * o.ie).ravel(); d[k] += 2. * float(np.dot(c0.ravel(), e)) + float(np.dot(e, e))
    # the long steps first (a quarter of the step and longer); the short ones only if the best of these is the shortest, or none is a gain
    ns = len(steps); big = [k for k in range(1, ns) if steps[k][0] >= 0.24] or list(range(1, ns)); small = [k for k in range(1, ns) if k not in big]
    def search(ks):
        g = np.array(lp) - lp[0] - 0.5 * d; best, ab, pb, kb = 0., 0., p0, 0
        for k in ks:
            al, p, sl, hit = steps[k]
            if hit: opt.stepLimited = True; opt.hit_limit = True
            if not np.isfinite(g[k]) or g[k] < best - 1.: break
            if g[k] > best: opt.last_step_hit_limit = hit; ab, best, pb, kb = al, g[k], p, k
        return ab, best, pb, kb
    chi2(big); ab, best, pb, kb = search(big)
    if small and (kb == 0 or kb == big[0]): chi2(small); ab, best, pb, kb = search(small + big)
    tr.setParams(pb); return best, ab

if __name__ == '__main__':
    import sys
    if '--build' in sys.argv: build(); print('built', SO)
