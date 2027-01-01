import os
import unittest
import numpy as np
from legacypipe import gaiabright

class TestGaiaBright(unittest.TestCase):

    def setUp(self):
        self.env = dict([(k, os.environ.pop(k, None)) for k in ['GAIA_CAT_VER', 'GAIA_CAT_BRIGHT']])

    def tearDown(self):
        for k, v in self.env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def table(self, hp):
        '''A small gaia_source for one pixel: the rows that our file removes or replaces, and two others'''
        T = gaiabright.read_corrections('4')
        I = gaiabright.rows_of_pixel(T, hp)
        J = I[T['action'][I] != 'add']
        sid = np.append(T['source_id'][J], [12345, 67890])
        n = len(sid)
        g = np.append(np.where(np.isfinite(T['g_released'][J]), T['g_released'][J], 10.), [10., 11.]).astype(np.float32)
        cols = dict(source_id=sid, ra=np.zeros(n) + 1., dec=np.zeros(n), ref_epoch=np.zeros(n) + 2017.5,
                    pmra=np.zeros(n) + 7., phot_g_mean_mag=g, phot_g_mean_flux=10.**(-0.4 * (g - 25.)),
                    phot_bp_mean_mag=g + 0.5, phot_rp_mean_mag=g - 0.5, bp_rp=np.zeros(n, np.float32) + 1.,
                    ruwe=np.arange(n) + 1., unreliable_astrometry=np.array([b'False'] * n),
                    astrometric_params=np.zeros(n, np.int16) + 95)
        return T, I, cols

    def test_switch(self):
        self.assertIsNone(gaiabright.bright_star_file('3'))
        self.assertTrue(os.path.exists(gaiabright.bright_star_file('4')))
        os.environ['GAIA_CAT_VER'] = '4'
        self.assertIsNotNone(gaiabright.read_corrections())
        os.environ['GAIA_CAT_BRIGHT'] = '0'
        self.assertIsNone(gaiabright.read_corrections())

    def test_file(self):
        T = gaiabright.read_corrections('4')
        n = len(T['source_id'])
        self.assertEqual(n, len(np.unique(T['source_id'])))
        self.assertEqual(sorted(np.unique(T['action'])), ['add', 'remove', 'replace'])
        self.assertTrue(np.all(np.diff(T['healpix32']) >= 0))
        self.assertTrue(np.all(np.isfinite(T['ra']) & np.isfinite(T['dec'])))
        add = (T['action'] == 'add')
        self.assertTrue(np.all(np.isfinite(T['phot_g_mean_mag'][add])))
        self.assertTrue(np.all(T['astrometric_params'][add] > 0))
        # what is given for a row that is replaced is given completely
        rep = (T['action'] == 'replace')
        some = np.isfinite(T['phot_g_mean_mag']) | np.isfinite(T['phot_bp_mean_mag']) | (T['astrometric_params'] > 0)
        self.assertTrue(np.all(some[rep]))
        # Sirius A is there, once
        s = np.hypot((T['ra'] - 101.2845) * np.cos(np.deg2rad(16.722)), T['dec'] + 16.7221) * 3600. < 10.
        s &= (T['action'] == 'add') & (T['phot_g_mean_mag'] < 0)
        self.assertEqual(np.sum(s), 1)
        self.assertLess(T['phot_g_mean_mag'][s][0], -1.)

    def test_variable(self):
        T = gaiabright.read_corrections('4')
        V = np.flatnonzero(T['reason'] == 'variable')
        self.assertGreater(len(V), 30000)
        self.assertTrue(np.all(T['action'][V] == 'replace'))
        for c in ['phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_scatter', 'rp_scatter']:
            self.assertTrue(np.all(np.isfinite(T[c][V])))
        self.assertTrue(np.all(T['g_scatter'][V] > 0.099))
        # Mira: the mean of gaia_source favors the faint epochs
        i, = np.flatnonzero(T['name'] == 'omi Cet')
        self.assertLess(T['phot_g_mean_mag'][i], T['g_released'][i] - 1.)

    def test_correct(self):
        T = gaiabright.read_corrections('4')
        # a pixel where all three actions occur
        hps = [set(T['healpix32'][T['action'] == a]) for a in ['add', 'remove', 'replace']]
        hp = sorted(hps[0] & hps[1] & hps[2])[0]
        T, I, cols = self.table(hp)
        act = T['action'][I]
        new, nremove, nreplace, nadd = gaiabright.correct_healpix(cols, hp, '4')
        self.assertEqual([nremove, nreplace, nadd], [np.sum(act == a) for a in ['remove', 'replace', 'add']])
        self.assertEqual(sorted(new['source_id']), sorted(np.append(T['source_id'][I][act != 'remove'], [12345, 67890])))
        for c in cols:
            self.assertEqual(new[c].dtype, cols[c].dtype)
            self.assertEqual(len(new[c]), len(new['source_id']))
        old = dict([(s, k) for k, s in enumerate(cols['source_id'])])
        now = dict([(s, k) for k, s in enumerate(new['source_id'])])
        for i in I[act == 'replace']:
            k, j = old[T['source_id'][i]], now[T['source_id'][i]]
            g = T['phot_g_mean_mag'][i]
            if not np.isfinite(g):
                g = cols['phot_g_mean_mag'][k]
            self.assertAlmostEqual(new['phot_g_mean_mag'][j], g, places=4)
            self.assertAlmostEqual(-2.5 * np.log10(new['phot_g_mean_flux'][j]) + 25., g, places=3)
            # columns that our file does not have stay
            self.assertEqual(new['ruwe'][j], cols['ruwe'][k])
        for i in I[act == 'add']:
            j = now[T['source_id'][i]]
            self.assertAlmostEqual(new['ra'][j], T['ra'][i], places=9)
            self.assertAlmostEqual(new['phot_g_mean_mag'][j], T['phot_g_mean_mag'][i], places=4)
            self.assertEqual(new['ref_epoch'][j], 2017.5)
        # the two other stars are as before
        for s in [12345, 67890]:
            for c in cols:
                self.assertEqual(new[c][now[s]], cols[c][old[s]])
        # the input is not changed
        self.assertTrue(np.all(cols['ra'] == 1.))
        # nothing happens in a release without a file
        same = gaiabright.correct_healpix(cols, hp, '3')
        self.assertTrue(same[0] is cols)
        self.assertEqual(same[1:], (0, 0, 0))

    def test_values_that_are_not_given(self):
        # a star of a pair: only G changes
        T = gaiabright.read_corrections('4')
        pair = (T['reason'] == 'pair') & (T['astrometric_params'] == 0) & np.isnan(T['phot_bp_mean_mag'])
        i = np.flatnonzero(pair)[0]
        T, I, cols = self.table(T['healpix32'][i])
        new = gaiabright.correct_healpix(cols, T['healpix32'][i], '4')[0]
        j = np.flatnonzero(new['source_id'] == T['source_id'][i])[0]
        k = np.flatnonzero(cols['source_id'] == T['source_id'][i])[0]
        self.assertGreater(new['phot_g_mean_mag'][j], cols['phot_g_mean_mag'][k])
        for c in ['pmra', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'bp_rp', 'astrometric_params', 'unreliable_astrometry']:
            self.assertEqual(new[c][j], cols[c][k])

if __name__ == '__main__':
    unittest.main()
