"""Errors of the PSF model per CCD (legacypipe.forward.fp_moderr): a deep and a shallow exposure with one bad CCD"""
import unittest
import numpy as np

def stars(peak, bad=.15, f0=.02, nccd=30, per=60, used=.97, seed=3):
    """Made-up stars: profile with a share of light per pixel, noise of the sky and of the star, error f0 of the model (CCD 7: bad); residuals of stars of the fit smaller by sqrt(used)"""
    rng = np.random.default_rng(seed); y, x = np.mgrid[-15:16, -15:16]; r = np.hypot(x, y); k = r <= 15.; p = np.exp(-.5 * (r[k] / 2.) ** 2); n = nccd * per
    G = rng.uniform(16., 19., n); ccd = np.repeat(['C%02d' % i for i in range(nccd)], per); held = np.arange(n) % 5 == 0; f = np.where(ccd == 'C07', bad, f0)
    M = peak * 10 ** (-.4 * (G - 16.))[:, None] * p; V = 1. + M / 100.; E = rng.normal(size=M.shape) * np.sqrt(V + (f[:, None] * M) ** 2) * np.where(held, 1., np.sqrt(used))[:, None]
    X = np.mean(E ** 2 / (V + (.02 * M) ** 2), axis=1); b = np.floor(G * 2); rat = np.array([X[i] / np.median(X[b == b[i]]) for i in range(n)])
    return dict(M=M, V=V, E=E, L=np.zeros_like(M), R=np.tile(r[k], (n, 1)), G=G, held=held, ccd=ccd, off=np.hstack([rng.normal(size=(n, 2)) * .02, np.full((n, 2), .02)]), chi2=X, ratio=rat, good=rat < 3.)

class TestModelError(unittest.TestCase):
    def check(self, peak):
        from legacypipe.forward.fp_moderr import ccd_errors
        T, f = ccd_errors(stars(peak), .2); b = T['CCDNAME'] == 'C07'
        self.assertEqual(T['CCDNAME'][T['FAIL']].tolist(), ['C07'])
        self.assertLess(abs(T['FERR'][b][0] - .15), .03)
        self.assertLess(T['FERR'][~b].max(), .08)
        self.assertLess(abs(np.median(T['FERR'][~b]) - f), .6 * f)
    def test_deep(self):
        self.check(3000.)
    def test_shallow(self):
        self.check(30.)          # noise far above the error of the model: the error of the stars of the fit alone is zero

if __name__ == '__main__':
    unittest.main()
