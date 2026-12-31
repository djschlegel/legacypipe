"""Shape of the PSF of an exposure between the scale of a CCD and that of single stars, in more patterns than the three second moments of the moment map.

What polynomial, per-CCD terms and moment map leave in the images of the stars is not random: stars within an arcminute of each other share 70% of it, and it changes over
about 10 arcmin (studies/psf_error).  Here it is described by J smooth patterns B_j on the grid of the small-scale map (Gauss-Hermite functions of the width of the PSF, to
order NMAX, without net flux and without net shift).  Every fitting star gives normal equations (M, v) for their coefficients, its own flux, sky and position eliminated.
population(): covariance C of the coefficients over the stars (EM, noise taken out).  In units of C a star's information is the matrix M' and its vector v'.
Shape.at(): coefficients at a position from the NEAR stars around it, a Gaussian process for every pattern (in units of C: covariance A0 exp(-d / LENGTH), the rest scatter from
star to star, plus the noise of each star).  A0 = 0.95 and LENGTH = 7 arcmin predicted stars that were left out as well as any other choice (5 to 15 arcmin), in every filter tried.
A renderer needs the patterns times the square root of C (HDU SHAPE_BASIS) and the coefficients on a grid of the focal plane (HDU SHAPE_MAP).
A star that would need more than its neighbors allow stays as it is: predictions shrink to zero where there is little information.
Where the PSF deviates more than elsewhere, all stars of that part of the field do: at the outermost corners of LSSTCam (partly vignetted, more than 1.78 deg from the axis) by 3 to 5 times as
much.  So the size of the deviations is taken from the NAMP nearest stars (amp, at least 1; beyond EDGE for every pattern by itself), it scales the covariance there, and a star is an outlier
only against its neighbors.  Most stars are faint and say little about it, so every star counts with its information (size()).  Until 2026-12-30 stars were compared with the whole field, and
up to 40% of those at the corners were thrown out.  Error of the PSF per pixel in four visits (u, g, r, i), 326 to 332 mm and beyond 332 mm from the axis: 3.7 and 7.2% then, 3.2 and 6.0% now;
closer to the axis it is the same, 1.2 to 1.7%."""
import numpy as np
from scipy.spatial import cKDTree
NMAX = 6
def hermite(x, y, sigma, nmax=NMAX):
    """Raw functions H_a(x / sigma) H_b(y / sigma) exp(-r^2 / 2 sigma^2), a + b <= nmax, normalized to unit rms weight; shape (J, ...)."""
    from numpy.polynomial.hermite_e import hermeval
    from math import factorial
    x, y = np.asarray(x, float) / sigma, np.asarray(y, float) / sigma; g = np.exp(-.5 * (x * x + y * y)); H = lambda n, t: hermeval(t, np.eye(nmax + 1)[n]) / np.sqrt(factorial(n))
    hx, hy = [H(n, x) for n in range(nmax + 1)], [H(n, y) for n in range(nmax + 1)]; return np.array([hx[a] * hy[k - a] * g for k in range(nmax + 1) for a in range(k + 1)])
def constraint(sigma, taper, half, nmax=NMAX, step=0.05):
    """Matrix K (J - 3, J raw): combinations of the raw functions times taper(r) without net flux and first moments."""
    t = np.arange(-half, half + step / 2, step); X, Y = np.meshgrid(t, t); B = hermite(X, Y, sigma, nmax) * taper(np.hypot(X, Y)); B = B.reshape(len(B), -1); A = np.array([B.sum(1), B @ X.ravel(), B @ Y.ravel()])      # 3 x J
    u, s, vt = np.linalg.svd(A); return vt[3:]
def population(M, v, nit=25, ridge=1e-3):
    """Covariance of the coefficients over the stars: EM for c_i ~ N(0, C), v_i = M_i c_i + noise of covariance M_i."""
    J = v.shape[1]; T = np.einsum('ijj->ij', M).sum(1); d = np.median(np.einsum('ijj->ij', M), 0); C = np.diag(1. / d) * 1.
    for _ in range(nit):
        S = np.linalg.inv(M + np.linalg.inv(C + ridge * np.diag(np.diag(C)) * 1e-3)[None]); m = np.einsum('ijk,ik->ij', S, v); r = np.einsum('ij,jk,ik->i', m, np.linalg.inv(C), m); k = r < 6. * np.median(r); C = np.einsum('ij,ik->jk', m[k], m[k]) / k.sum() + S[k].mean(0); C = .5 * (C + C.T)
    return C
def wmedian(z, w):
    """Weighted median along the last axis."""
    i = np.argsort(z, -1); z = np.take_along_axis(z, i, -1); c = np.cumsum(np.take_along_axis(w, i, -1), -1); return np.take_along_axis(z, np.argmax(c >= .5 * c[..., -1:], -1)[..., None], -1)[..., 0]
def size(e2, var, a, least):
    """Size A of deviations whose squares e2 are A + var on average (last axis): median of e2 / (A + var) over the values, each with the weight of its information, (A / (A + var))^2, set to that of a normal deviation."""
    for _ in range(12): t = a[..., None] + var; a = np.maximum(a * np.clip(wmedian(e2 / t, (a[..., None] / t) ** 2) / .4549, .3, 3.), least)
    return a
class Shape(object):
    A0, LENGTH, NEAR, NAMP = 0.95, 7., 100, 40
    EDGE = 108.6                    # [arcmin] distance from the axis (326 mm) beyond which every pattern has a size of its own
    def __init__(self, xy, M, v, C=None):
        """xy: positions of the fitting stars [arcmin]; M (n, J, J), v (n, J): their normal equations."""
        o = np.isfinite(v).all(1) & np.isfinite(M).all((1, 2)); self.index = np.flatnonzero(o); self.xy = np.asarray(xy, float)[o]; M, v = M[o], v[o]; J = v.shape[1]
        inf = np.einsum('ijj->ij', M).sum(1); s = np.argsort(-inf)[:max(1500, min(len(inf) // 3, 4000))]; self.C = population(M[s], v[s]) if C is None else C
        e, U = np.linalg.eigh(self.C); e = np.maximum(e, 1e-12 * e.max()); self.L = (U * np.sqrt(e))[:, ::-1]                          # C = L L^T, strongest pattern first
        Mw = np.einsum('ja,ijk,kb->iab', self.L, M, self.L, optimize=True); vw = v @ self.L; S = np.linalg.inv(Mw + .02 * np.eye(J)); g = np.maximum(np.einsum('ijk,ikj->ij', S, Mw), 1e-6)
        self.est = np.einsum('iab,ib->ia', S, vw) / g; self.var = np.einsum('ijk,ikl,ilj->ij', S, Mw, S, optimize=True) / g ** 2                     # one number and its noise per star and pattern
        self.tree = cKDTree(self.xy); n = len(self.xy); i = self.tree.query(self.xy, k=min(self.NAMP, n))[1]; e2, va = self.est[i] ** 2, self.var[i]                    # (star, neighbor, pattern)
        amp = size(e2.reshape(n, -1), va.reshape(n, -1), np.ones(n), 1.); self.amp = np.repeat(amp[:, None], J, 1); f = np.flatnonzero(np.hypot(*self.xy.T) > self.EDGE)
        if len(f): self.amp[f] = size(e2[f].transpose(0, 2, 1), va[f].transpose(0, 2, 1), self.amp[f], amp[f, None])
        near = wmedian(self.est[i][:, 1:].transpose(0, 2, 1), 1. / (1. + va[:, 1:].transpose(0, 2, 1)) ** 2); t = self.amp + self.var; d = ((self.est - near) ** 2 / t).mean(1)
        self.ok = ((self.est ** 2 / t).mean(1) < 8.) & (d < 8. * max(np.median(d), .5))
    def at(self, q, own=None, block=1500):
        """Coefficients (n, J), in units of the patterns L, at the positions q [arcmin]; own: index (of the input lists) of the star that sits there and is not to be used, -1 for none."""
        q = np.atleast_2d(np.asarray(q, float)); J = self.est.shape[1]; k = min(self.NEAR, len(self.xy)); out = np.zeros((len(q), J)); I = np.eye(k); pos = np.full(self.index.max() + 2, -1); pos[self.index] = np.arange(len(self.index))
        for a in range(0, len(q), block):
            d, i = self.tree.query(q[a:a + block], k=k); w = self.ok[i].copy(); D = np.linalg.norm(self.xy[i][:, :, None] - self.xy[i][:, None], axis=-1); K = self.A0 * np.exp(-D / self.LENGTH); c = self.A0 * np.exp(-d / self.LENGTH)
            if own is not None: o = np.asarray(own[a:a + block]); w &= i != np.where(o >= 0, pos[o], -1)[:, None]
            for j in range(J):
                g = self.amp[i, j]; t = np.sqrt(g); out[a:a + block, j] = np.einsum('ij,ij->i', np.linalg.solve(K * t[:, :, None] * t[:, None] + ((self.var[i, j] + (1. - self.A0) * g + 1e6 * ~w)[:, :, None] * I), (c * t * np.sqrt(np.median(g[:, :5], 1))[:, None])[..., None])[..., 0], self.est[i, j])
        return out
