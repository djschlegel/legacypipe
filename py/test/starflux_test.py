'''Brightness of bright and variable stars in single exposures (legacypipe.forward.fp_starflux) and the halos that are made with it.'''
import os
import unittest
import numpy as np

def halo(r):
    return 3e-7 * (r / 30.)**-2.4

class TestStarFlux(unittest.TestCase):

    def rings(self, ratio, beside=False, seed=1):
        from legacypipe.forward import fp_starflux as F
        rng = np.random.default_rng(seed)
        # bins of 1.6 arcsec around a star of flux 1e7; sky 50, noise .1 per bin
        x, y = np.meshgrid(np.arange(-120., 121., 1.6), np.arange(-120., 121., 1.6))
        r, az = np.hypot(x, y), np.arctan2(y, x)
        m = np.where(r > 5., 1e7 * halo(np.maximum(r, 5.)), 0.)
        sky = 50.
        d = ratio * m + rng.normal(0., .1, r.shape) + .02
        # a neighbor, and a masked bleed trail
        d += 5. * np.exp(-.5 * ((x - 30.)**2 + (y + 20.)**2) / 3.**2)
        d[np.abs(x) < 3.] = np.nan
        if beside:
            d[x < 15.] = np.nan
            keep = x > 15.
            r, az, d, m = r[keep], az[keep], d[keep], m[keep]
        g = r > 9.
        t = F.sectors(r[g], az[g], d[g], m[g])
        return F.solve(t[:, 1], t[:, 2], t[:, 3], sky)

    def test_rings(self):
        from legacypipe.forward import fp_starflux as F
        for ratio in (.3, 1., 4.):
            a, e = self.rings(ratio)
            self.assertLess(abs(a / ratio - 1.), .04)
            a, e = self.rings(ratio, beside=True)
            self.assertLess(abs(a / ratio - 1.), .1)
        self.assertGreater(F.ring_error(1., .02, True), F.ring_error(1., .02, False))
        # a constant star, a Mira in i, and light that cannot be that of a star
        self.assertTrue(F.plausible(1.1, .05, 1., .04))
        self.assertFalse(F.plausible(1.4, .05, 1., .04))
        self.assertTrue(F.plausible(2.9, .06, 1., .5, F.most(3.6)))
        self.assertTrue(F.plausible(.03, .03, 1., 1.4, F.most(3.6)))
        self.assertFalse(F.plausible(20., .3, 1., 1.4, F.most(3.6)))
        self.assertFalse(F.plausible(4., .2, 1., .5, F.most(.6)))

    def test_combine(self):
        from legacypipe.forward import fp_starflux as F
        # well measured, not measured, a constant star, and a weak measurement below zero of a Mira
        a, e = F.combine([.05, np.nan, 1.05, -.5], [.005, np.inf, .03, .9], [1., 1.1, 1., 1.3], [3., 2., .05, 3.7])
        self.assertTrue(abs(a[0] - .05) < .001 and abs(e[0] - .005) < .001)
        self.assertTrue(a[1] == 1.1 and e[1] == 2.)
        self.assertTrue(abs(a[2] - 1.037) < .002 and abs(e[2] - .0257) < .001)
        self.assertTrue(.1 < a[3] < .6 and .1 < e[3] < .6)

    def curves(self, rows):
        from legacypipe.forward import fp_starflux as F
        t = np.zeros(len(rows), dtype=[('SOURCE_ID', 'i8'), ('MJD', 'f8'), ('BAND', 'U4'), ('RATIO', 'f4'), ('ERROR', 'f4'),
                                       ('BP_RP', 'f4'), ('SG', 'f4'), ('SBP', 'f4'), ('SRP', 'f4')])
        for q, (mjd, band, ratio) in zip(t, rows):
            q['SOURCE_ID'], q['MJD'], q['BAND'], q['RATIO'], q['ERROR'] = 7, mjd, band, ratio, .03 * ratio
            q['BP_RP'], q['SG'], q['SBP'], q['SRP'] = 3.2, .7, 1.2, .6
        return F.LightCurves.__new__(F.LightCurves).use(t, 'decam')

    def test_light_curves(self):
        L = self.curves([(58000., 'i', 2.), (58001., 'i', 2.1), (58400., 'i', .5)])
        self.assertIsNone(L.value(8, 'i', 58000.5))
        # between two measurements of the same filter
        r, e = L.value(7, 'i', 58000.5)
        self.assertLess(abs(r / 2.05 - 1.), .08)
        self.assertLess(e / r, .15)
        # 200 days from any: about the mean flux, with the scatter of the star as the error
        r, e = L.value(7, 'i', 58200.)
        self.assertTrue(.4 < r < 2.2)
        self.assertGreater(e / r, .4)
        # the measurement at the time itself is not used
        r, e = L.value(7, 'i', 58400.)
        self.assertGreater(e / r, .4)
        # a red giant changes more in the blue
        r, e = L.value(7, 'g', 58000.5)
        self.assertGreater(r, 2.3)
        self.assertGreater(e / r, .15)
        # epochs of Gaia
        t = np.arange(57900., 58100., 10.)
        L = self.curves([(x, 'BP', 10.**(-.4 * np.sin(x / 40.))) for x in t] + [(x, 'RP', 10.**(-.2 * np.sin(x / 40.))) for x in t])
        r, e = L.value(7, 'i', 58003.)
        self.assertLess(abs(-2.5 * np.log10(r) / (.5 * np.sin(58003. / 40.)) - 1.), .5)

    def test_red(self):
        from legacypipe.forward import fp_starflux as F
        self.assertEqual(float(F.red('lsstcam', 'y', 1.)), 0.)
        self.assertEqual(float(F.red('lsstcam', 'y', np.nan)), 0.)
        self.assertLess(float(F.red('lsstcam', 'y', 4.5)), -.5)
        self.assertEqual(float(F.red('lsstcam', 'u', 4.5)), 0.)

class TestDecamHalo(unittest.TestCase):

    def setUp(self):
        self.env = {k: os.environ.pop(k, None) for k in ('LEGACYPIPE_FORWARD_CALIB_DIR', 'LEGACYPIPE_FORWARD_RUN')}

    def tearDown(self):
        for k, v in self.env.items():
            if v is not None:
                os.environ[k] = v

    def test_part_of_a_ccd(self):
        '''The halo of a star on the CCD is the same in an image of the whole CCD and in one of the part without the star.'''
        from astrometry.util.util import Tan
        from astrometry.util.fits import fits_table
        from legacypipe.halos import decam_halo_model
        W, H = 2046, 4094
        cd = .262 / 3600.
        wcs = Tan(150., 2., W/2. + .5, H/2. + .5, -cd, 0., 0., cd, float(W), float(H))
        class Im(object):
            expnum, ccdname, width, height = 1, 'N4', W, H
        refs = fits_table()
        # one star on the CCD at pixel (1000, 1500), one 30 arcsec off it
        ra, dec = zip(*[wcs.pixelxy2radec(x, y)[-2:] for x, y in ((1001., 1501.), (W + 115., 1501.))])
        refs.ra, refs.dec = np.array(ra), np.array(dec)
        for c in ('pmra', 'pmdec', 'parallax'):
            refs.set(c, np.zeros(2))
        refs.ref_epoch = np.zeros(2) + 2016.
        refs.ref_cat = np.array(['G3', 'G3'])
        refs.ref_id = np.array([1, 2])
        refs.radius = np.zeros(2) + 60. / 3600.
        for band in 'griz':
            refs.set('decam_mag_' + band, np.zeros(2) + 8.)
            for k in ([0], [1], [0, 1]):
                full = decam_halo_model(refs[np.array(k)], 57388., wcs, .262, band, Im(), False)
                x0, y0 = 1100, 1400
                part = decam_halo_model(refs[np.array(k)], 57388., wcs.get_subimage(x0, y0, 800, 700), .262, band, Im(), False, x0=x0, y0=y0)
                self.assertGreater(full[y0:y0+700, x0:x0+800].max(), 0.)
                self.assertTrue(np.allclose(part, full[y0:y0+700, x0:x0+800], rtol=1e-3, atol=1e-6))

class TestHalosBeforeOutliers(unittest.TestCase):
    '''The light of subtracted halos that the outlier rejection takes into account.'''

    def test_blocks(self):
        from legacypipe.halos import halo_blocks
        h = np.outer(np.arange(20.), np.ones(30)).astype(np.float32)
        b = halo_blocks(h)
        self.assertEqual(b.shape, (3, 4))
        self.assertTrue(np.allclose(b[:, 0], [3.5, 11.5, 17.5]) and np.allclose(b[:, 3], b[:, 0]))
        self.assertIsNone(halo_blocks(0.))
        self.assertIsNone(halo_blocks(np.zeros((10, 10))))

    def test_light_on_brick(self):
        from astrometry.util.util import Tan
        from legacypipe.halos import halo_blocks
        from legacypipe.outliers import subtracted_halos, HALO_STEP
        W, H = 400, 320
        cd = .262 / 3600.
        brick = Tan(150., 2., W/2. + .5, H/2. + .5, -cd, 0., 0., cd, float(W), float(H))
        class Tim(object):
            pass
        y, x = np.mgrid[0:H, 0:W]
        light = lambda f: f * np.exp(-np.hypot(x - 180., y - 150.) / 60.)
        tims = []
        # three images of parts of the brick, one of them without a halo
        for f, x0, y0, w, h in ((1., 96, 48, 200, 160), (3., 0, 0, 144, 320), (0., 0, 0, W, H)):
            t = Tim()
            t.subwcs = brick.get_subimage(x0, y0, w, h)
            t.halo_light = halo_blocks(light(f)[y0:y0+h, x0:x0+w])
            tims.append(t)
        self.assertIsNone(tims[2].halo_light)
        L = subtracted_halos(tims, brick, None)
        self.assertEqual(L.shape, (H // HALO_STEP, W // HALO_STEP))
        want = np.zeros((H, W))
        want[48:208, 96:296] = light(1.)[48:208, 96:296]
        want[:, :144] = np.maximum(want[:, :144], light(3.)[:, :144])
        want = want.reshape(H // HALO_STEP, HALO_STEP, W // HALO_STEP, HALO_STEP).mean((1, 3))
        self.assertTrue(np.allclose(L, want, rtol=.02, atol=1e-6))
        self.assertIsNone(subtracted_halos(tims[2:], brick, None))

if __name__ == '__main__':
    unittest.main()
