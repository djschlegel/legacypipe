"""Smooth light between the small-scale map and 8 arcsec, solved for in every exposure (since 2026-12-30).

The wing maps of a band (fp_wingmaps.py) are shared by all exposures, but the light at 2-8 arcsec from a star is lopsided, elongated and three- and more-cornered by an amount that changes from
exposure to exposure and over the field (alignment and focus of the telescope).  It is described by
      A(r, phi) = 1e-6 (10 / r)^3 sum_p sum_j sum_l a_pjl h_j(r) f_p(phi) g_l(xi, eta)     [per arcsec^2 and unit flux of the star, r in arcsec],
p the patterns 1, cos phi, sin phi, cos 2 phi, sin 2 phi, ...  (phi from East, i.e. the direction of xi at the boresight, towards North), h_j hat functions in log r with the knots RKNOTS, g_l the
products xi^a eta^b [deg] up to a total power that depends on the azimuthal order (FIELDPOW).  A is the light as it is seen (the seeing of the exposure is in it): it is added to the wing maps after their
convolution with the core, on the same grid, and comes in with the complement of the taper of the small-scale map.  Coefficients: HDU WINGTERMS of the PSF file, image (pattern, knot, field term)."""
import numpy as np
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
class WingTerms(object):
    def __init__(self, coef, rk, n=63, step=.262):
        """coef: (pattern, knot, field term)"""
        self.coef = np.asarray(coef, float); self.rk = np.asarray(rk, float); np_, nk, nf = self.coef.shape; self.mmax = np_ // 2; self.pow = [k for k in range(12) if len(powers(k)) == nf][0]
        self.img = np.tensordot(self.coef.reshape(np_ * nk, nf).T, basis_images(self.rk, self.mmax, n, step), axes=1).reshape(nf, n, n)
    def image(self, xi, eta):
        """Light per node of the grid (n x n) for a star at the field position (xi, eta) [deg]."""
        return np.tensordot(field_terms(xi, eta, self.pow), self.img, axes=1)
def read(fits_or_fn):
    import fitsio
    h = fitsio.read_header(fits_or_fn, ext='WINGTERMS'); return WingTerms(fitsio.read(fits_or_fn, ext='WINGTERMS'), [float(t) for t in str(h['RKNOTS']).split(',')])
