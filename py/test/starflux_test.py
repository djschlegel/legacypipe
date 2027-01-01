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

    def variable_stars(self, camera='decam', measured=None):
        from legacypipe.forward import fp_starflux as F
        from legacypipe.forward.make_variable_stars import KMAX, levels
        f = [(k, 'f8') for k in ('T0', 'MJD1', 'MJD2', 'BP_RP', 'ERR_BP', 'ERR_RP', 'M_BP', 'M_RP')]
        t = np.zeros(3, dtype=[('SOURCE_ID', 'i8'), ('TYPE', 'U5'), ('NTERM', 'i2'), ('NMAIN', 'i2'), ('F', 'f8', (KMAX,))] + f +
                     [(k, 'f4', (KMAX,)) for k in ('A_BP', 'B_BP', 'A_RP', 'B_RP')])
        # a Mira with two rows, and a Cepheid
        t['SOURCE_ID'] = 7, 7, 9
        t['TYPE'] = 'LPV', 'LPV', 'CEP'
        t['NTERM'] = 3, 1, 1
        t['NMAIN'] = 2, 1, 1
        t['F'][0, :3] = .004, .008, .0035
        t['F'][1, 0] = .0041
        t['F'][2, 0] = .2
        t['T0'] = 58000., 60500., 58000.
        t['MJD1'] = 57000., 60000., 57000.
        t['MJD2'] = 58800., 61000., 58800.
        t['BP_RP'] = 3.2, 3.2, .9
        t['ERR_BP'], t['ERR_RP'] = (.2, .2, .01), (.1, .1, .01)
        t['A_BP'][:, 0] = -1.5, -1.4, -.4
        t['A_RP'][:, 0] = -.8, -.7, -.25
        t['A_BP'][0, 2] = .3
        b = np.array([(c, q, k, x, y) for k, d in (('red', (.14, .87)), ('blue', (0., 1.))) for c in ('decam', 'lsstcam') for q, (x, y) in (('i', d), ('g', (1.05, .05)))],
                     dtype=[('CAMERA', 'U8'), ('BAND', 'U2'), ('KIND', 'U5'), ('C_BP', 'f4'), ('C_RP', 'f4')])
        lev = () if measured is None else np.array(levels(t, b, measured), dtype=[('SOURCE_ID', 'i8'), ('CAMERA', 'U8'), ('BAND', 'U2'), ('DM', 'f4'), ('DM_ERR', 'f4'), ('NDATE', 'i2')])
        return F.VariableStars.__new__(F.VariableStars).use(t, b, camera, lev)

    def test_variable_stars(self):
        V = self.variable_stars()
        mag = lambda v: -2.5 * np.log10(v[0])
        self.assertIsNone(V.value(8, 'i', 58000.))
        self.assertIsNone(V.value(7, 'N419', 58000.))
        # at the maximum and half a period later; the change is larger in the blue
        hi, lo = V.value(7, 'g', 58000.), V.value(7, 'g', 58125.)
        self.assertGreater(hi[0], 2.)
        self.assertLess(lo[0], .6)
        self.assertGreater(mag(lo) - mag(hi), mag(V.value(7, 'i', 58125.)) - mag(V.value(7, 'i', 58000.)) + .8)
        # the row with the nearest dates
        self.assertGreater(V.value(7, 'i', 60500.)[0], 1.5)
        # far from all dates: toward the mean, with a larger error
        x, far = V.change(0, 58000.), V.change(0, 58800. + 5400.)
        self.assertGreater(far[0][1], 3. * x[0][1])
        self.assertLess(abs(far[0][0]), .1)
        # strictly periodic: 400 periods later the same as now
        a, b = V.value(9, 'i', 58000.), V.value(9, 'i', 58000. + 2000.)
        self.assertLess(abs(a[0] / b[0] - 1.), 1e-3)
        self.assertLess(a[1] / a[0], .1)

    def test_levels(self):
        # a Mira that is .3 mag brighter in i than predicted, on four dates
        V = self.variable_stars()
        m = np.zeros(5, dtype=[('SOURCE_ID', 'i8'), ('MJD', 'f8'), ('BAND', 'U2'), ('RATIO', 'f8'), ('ERROR', 'f8')])
        m['SOURCE_ID'] = 7
        m['MJD'] = 58000., 58100., 58200., 58300., 58301.
        m['BAND'] = 'i'
        m['RATIO'] = [10. ** (-.4 * (V.magnitude(7, 'i', t)[0] - .3)) for t in m['MJD']]
        m['ERROR'] = .03 * m['RATIO']
        W = self.variable_stars(measured={'decam': m})
        dm, e = W.level[7, 'i']
        self.assertTrue(-.3 < dm < -.15)
        self.assertLess(e, .12)
        # part of it also in the other filter, with a larger error
        self.assertTrue(dm < W.level[7, 'g'][0] < 0.)
        self.assertGreater(W.level[7, 'g'][1], e)
        a, b = V.value(7, 'i', 58050.), W.value(7, 'i', 58050.)
        self.assertGreater(b[0], 1.1 * a[0])
        self.assertLess(b[1] / b[0], a[1] / a[0])
        self.assertEqual(V.value(9, 'i', 58000.), W.value(9, 'i', 58000.))

    def test_fit(self):
        from legacypipe.forward.make_variable_stars import Sines
        rng = np.random.default_rng(3)
        t = np.sort(rng.uniform(57000., 58800., 90))
        m = lambda x, a, p: a * np.cos(2. * np.pi * (x - 57900.) / p)
        S = Sines({'BP': (t, m(t, 1.2, 310.) + rng.normal(0., .03, 90)), 'RP': (t, m(t, .7, 310.) + rng.normal(0., .03, 90))}, 300., False)
        self.assertLess(abs(1. / S.F[0] / 310. - 1.), .01)
        self.assertLess(S.err['BP'], .1)
        S = Sines({'BP': (t, m(t, .3, 3.7)), 'RP': (t, m(t, .2, 3.7))}, 3.7003, True)
        self.assertLess(abs(1. / S.F[0] / 3.7 - 1.), 1e-4)
        self.assertLess(S.err['RP'], .011)

    def test_old_dates(self):
        # a Mira with epochs of Gaia, and with visual observations around one date in 2003, when its phase was different
        import tempfile, os
        from legacypipe.forward.make_variable_stars import star
        from legacypipe.forward import fp_starflux as F
        rng = np.random.default_rng(5)
        t = np.sort(rng.uniform(56900., 58800., 60))
        mag = lambda x, a, shift=0.: a * np.cos(2. * np.pi * (x - 57000. - shift) / 330.)
        e = np.full(60, .01)
        u = np.sort(rng.uniform(52800., 52890., 30))
        # BP = .964 V + .638 - .046 (BP - RP) for the mean relation
        V = (9. + mag(u, 1.5, 90.) - .638 + .046 * 3.) / .964
        mean = lambda a: -2.5 * np.log10(np.mean(10. ** (-.4 * mag(t, a))))
        r = dict(id=77, ra=10., dec=20., g=7., bp=9., rp=6., Gm=7. + mean(1.), Bm=9. + mean(1.5), Rm=6. + mean(.7))
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(d + '/epochs')
            os.mkdir(d + '/aavso')
            np.savez(d + '/epochs/77.npz', mjd=t, bp=9. + mag(t, 1.5), rp=6. + mag(t, .7), g=7. + mag(t, 1.), bpe=e, rpe=e, ge=e)
            with open(d + '/aavso/77.csv', 'w') as f:
                for a, b in zip(u, V):
                    f.write('%.3f,%.2f,0.1,0,1,0,XX\n' % (a + 2400000.5, b))
            self.assertEqual(len([x for x in star((r, 'LPV', 330., d)) if x['ORIGIN'] == 'AAVSO']), 0)          # only for dates that are asked for
            R = star((r, 'LPV', 330., d, [52845.]))
        self.assertEqual(len([x for x in R if x['ORIGIN'] == 'AAVSO']), 1)
        x = [x for x in R if x['ORIGIN'] == 'AAVSO'][0]
        self.assertTrue(52790. < x['MJD1'] < x['MJD2'] < 52900.)
        from legacypipe.forward.make_variable_stars import basis
        y = (basis(np.array([52845.]) - x['T0'], x['F']) @ x['c']['BP'])[0]
        self.assertLess(abs(y - (mag(52845., 1.5, 90.) - mean(1.5))), .15)

    def test_asas(self):
        # ASAS, 2001 to 2009: a Mira whose V magnitudes there are 0.4 mag off, and the period of a Cepheid
        import tempfile, os
        from legacypipe.forward.make_variable_stars import star, basis
        rng = np.random.default_rng(6)
        t = np.sort(rng.uniform(56900., 58800., 60))
        e = np.full(60, .01)
        u = np.sort(rng.uniform(52000., 55000., 400))
        u = u[(u % 365.25) < 220.]
        mira = lambda x, a, shift=0.: a * np.cos(2. * np.pi * (x - 57000. - shift) / 330.)
        ceph = lambda x, a: a * (np.cos(2. * np.pi * (x - 57000.) / 5.1234) + .3 * np.sin(4. * np.pi * (x - 57000.) / 5.1234))
        mean = lambda m: -2.5 * np.log10(np.mean(10. ** (-.4 * m)))
        for typ, P, col, f in (('LPV', 330., 3., mira), ('CEP', 5.1234, .8, ceph)):
            A = (1.5, .7) if typ == 'LPV' else (.4, .25)
            noise = rng.normal(0., .02, (3, 60))
            r = dict(id=78, ra=10., dec=20., g=7., bp=6. + col, rp=6., Gm=7., Bm=6. + col + mean(f(t, A[0])), Rm=6. + mean(f(t, A[1])))
            y = (6. + col + (f(u, 1.5, 60.) if typ == 'LPV' else f(u, .4)) - .638 + .046 * col) / .964 + .4 + rng.normal(0., .05, len(u))
            with tempfile.TemporaryDirectory() as d:
                os.mkdir(d + '/epochs')
                np.savez(d + '/epochs/78.npz', mjd=t, bp=6. + col + f(t, A[0]) + noise[0], rp=6. + f(t, A[1]) + noise[1], g=7. + noise[2], bpe=e, rpe=e, ge=e)
                p = P * (1. + 3e-5) if typ == 'CEP' else P
                R0 = star((r, typ, p, d, [52845.]))
                os.mkdir(d + '/asas')
                with open(d + '/asas/78.csv', 'w') as g:
                    g.write('mjd,V,err,grade,dataset\n')
                    for a, b in zip(u, y):
                        g.write('%.4f,%.3f,0.05,A,1\n' % (a, b))
                R = star((r, typ, p, d, [52845.]))
            if typ == 'LPV':
                x = [x for x in R if x['ORIGIN'] == 'ASAS']
                self.assertEqual(len(x), 1)
                z = (basis(np.array([52845.]) - x[0]['T0'], x[0]['F']) @ x[0]['c']['BP'])[0]
                self.assertLess(abs(z - (mira(52845., 1.5, 60.) - mean(mira(t, 1.5)))), .2)
            else:
                self.assertEqual(len(R), 1)
                self.assertEqual(R[0]['ORIGIN'], 'Gaia DR4, ASAS')
                self.assertLess(abs(R[0]['PERIOD'] - P), abs(R0[0]['PERIOD'] - P))
                self.assertLess(abs(R[0]['PERIOD'] - P) / P * 5000. / P, .01)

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
