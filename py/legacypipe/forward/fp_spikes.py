"""Diffraction spikes of DECam: four arms whose light depends on where the star is in the field and on the exposure (since 2026-12-30).

The light of an arm, per arcsec of its length at the distance T from the star and per unit flux of the star, is
      S(arm, P, T) = sum_c b_c E_c(arm, P, T)   [1/arcsec],
P [deg] the component of the field position (tangent plane about the boresight, xi East, eta North) along the arm, counted positive if the star lies on the side of the
field to which the arm points.  The patterns E_c are the same for every exposure and are kept with the wing maps of the filter (decam/static/wingmaps-v2/wingmaps-<band>.fits,
HDU SPIKES: image (c, arm, P, T), header PNODES, TNODES, ANGLE1..4 (from xi towards eta), OFFSET1..4 [arcsec] (the arm passes the star at this distance, counted to its left)).
The strengths b_c are fitted to the bright stars of each exposure (fp_wingmaps.py) and are in its PSF file (HDU SPIKEPCA, column B).  HDU SPKPRIOR of the
static file: mean and inverse covariance of the b_c over the exposures from which the patterns were made.
Between the nodes S T^2 is linear in log T and in P; inside the first node of T it is constant.  Where a star is does not matter for the direction of the arms: they are straight
lines in the tangent plane, as the wing maps.  The arms have no width of their own: image() draws lines on the grid of the wing maps, which are then convolved with the core of the exposure."""
import numpy as np, fitsio
def keys(t):
    a = np.abs(t); return np.where(a < 1., (1.5 * a - 2.5) * a * a + 1., np.where(a < 2., ((-.5 * a + 2.5) * a - 4.) * a + 2., 0.))
class Spikes(object):
    TIN = 1.5                    # [arcsec] the arms start here (the wing maps too); inside, they are part of the small-scale map
    def __init__(self, fn=None, E=None, P=None, T=None, ang=None, off=None, n=81, step=.262):
        if fn is not None:
            h = fitsio.read_header(fn, ext='SPIKES'); E = fitsio.read(fn, ext='SPIKES'); nod = lambda k: np.array([float(t) for t in str(h[k]).split(',')]); P, T = nod('PNODES'), nod('TNODES'); ang = [float(h['ANGLE%d' % (k + 1)]) for k in range(4)]; off = [float(h['OFFSET%d' % (k + 1)]) for k in range(4)]
            uh = fitsio.read_header(fn, ext='U'); n, step = int(uh['NAXIS1']), float(uh['CDELT1'])
        self.E = np.asarray(E, float); self.P = np.asarray(P, float); self.T = np.asarray(T, float); self.ang = np.deg2rad(ang); self.off = np.asarray(off, float); self.n, self.step = int(n), float(step); self.V = self._lines(); self.fn = fn
    def _lines(self):
        """Images (arm, T node, n, n) of lines with the light S = 1 at one node of T and 0 at the others, per node of the grid."""
        n, st, c0 = self.n, self.step, (self.n - 1) // 2; V = np.zeros((4, len(self.T), n * n)); d = .02; t = np.arange(self.TIN + d / 2, 1.5 * c0 * st, d); lt, lT = np.log(t), np.log(self.T)
        for a in range(4):
            x = (t * np.cos(self.ang[a]) - self.off[a] * np.sin(self.ang[a])) / st + c0; y = (t * np.sin(self.ang[a]) + self.off[a] * np.cos(self.ang[a])) / st + c0; jx, jy = np.floor(x).astype(int), np.floor(y).astype(int)
            for k in range(len(self.T)):
                w = np.interp(lt, lT, np.eye(len(lT))[k]) * (self.T[k] / t) ** 2 * d; u = w > 0
                if not u.any(): continue
                for i in range(-1, 3):
                    for j in range(-1, 3):
                        X, Y = jx[u] + i, jy[u] + j; o = (X >= 0) & (X < n) & (Y >= 0) & (Y < n); V[a, k] += np.bincount((Y * n + X)[o], (w[u] * keys(x[u] - X) * keys(y[u] - Y))[o], n * n)
        return V
    def position(self, xi, eta):
        """P [deg] of the four arms."""
        return xi * np.cos(self.ang) + eta * np.sin(self.ang)
    def strength(self, b, xi, eta):
        """S (arm, T node) [1/arcsec] of a star at the field position (xi, eta) [deg]."""
        p = np.clip(self.position(xi, eta), self.P[0], self.P[-1]); j = np.clip(np.searchsorted(self.P, p, side='right') - 1, 0, len(self.P) - 2); t = (p - self.P[j]) / (self.P[j + 1] - self.P[j]); a = np.arange(4)
        return np.tensordot(b, self.E[:, a, j] * (1. - t)[None, :, None] + self.E[:, a, j + 1] * t[None, :, None], axes=1)
    def image(self, b, xi, eta):
        """Light per node of the grid of the wing maps (n x n), without seeing."""
        return (self.strength(b, xi, eta).ravel() @ self.V.reshape(-1, self.n * self.n)).reshape(self.n, self.n)
