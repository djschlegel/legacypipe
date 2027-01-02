"""Maps of the PSF over the focal plane hold all stars; outside of the map the edge value counts, not zero"""
import unittest
import numpy as np

class TestGrid(unittest.TestCase):
    def test_extent(self):
        from legacypipe.forward import fp_lsst
        self.assertGreaterEqual(fp_lsst.FP_HALF_ARCMIN, 118)          # corners of the CCDs of LSSTCam: 117.5 arcmin from the axis, along XI or ETA at some rotator angles
    def test_edge(self):
        from legacypipe.forward.fprender import Calib
        c = Calib.__new__(Calib); c.cstat = {}; c.betaw = 0.; c.mom = (np.full((3, 21, 21), .04), 1., 10.)
        for xi in (0., 9.9 / 60, 10.5 / 60, 14. / 60):
            self.assertTrue(np.allclose(c.moments('x', 0., 0., xi, 0., None, 0., 0.)[0], .04))

if __name__ == '__main__':
    unittest.main()
