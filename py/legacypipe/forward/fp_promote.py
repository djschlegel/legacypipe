"""Copy the calibration files of one exposure from one run to another (e.g. a test run into dp2-v1), rewrite the paths in
the astrometry file's FILES extension to the new run, and rebuild the destination run's index.ecsv.
usage: python -m legacypipe.forward.fp_promote CAMERA SRC_RUN DST_RUN EXPNUM      (CAMERA = decam or lsstcam)"""
import sys, os, glob, shutil, numpy as np
from legacypipe.forward import fppaths
from astropy.io import fits
from astropy.table import Table
cam, src, dst, e = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); os.umask(0o027); cd = fppaths.CAMDIR[cam]
for kind in ('psf', 'astrom', 'stars'):
    f = fppaths.find_product(fppaths.run_dir(cam, src), kind, e)
    if f is None: print('no', kind, 'in', src); continue
    night = int(f.split('/')[-2]); o = fppaths.product(cam, dst, kind, e, night, mkdir=True); shutil.copyfile(f, o); os.chmod(o, 0o640); print('copied', kind, '->', o)
    if kind == 'astrom':
        with fits.open(o, mode='update') as H:
            t = H['FILES'].data; roles = [str(r).strip() for r in t['ROLE']]; paths = [str(p).strip().replace('%s/%s/' % (cd, src), '%s/%s/' % (cd, dst)) for p in t['PATH']]
            hd = fits.BinTableHDU.from_columns([fits.Column('ROLE', format='12A', array=np.array(roles)), fits.Column('PATH', format='%dA' % max(len(p) for p in paths), array=np.array(paths))], name='FILES')
            hd.header['COMMENT'] = 'Files this astrometry goes with; PATH is relative to the calibration root ($FORWARD_CALIB_DIR).'; H['FILES'] = hd; H.flush()
        print('  FILES:', dict(zip(roles, paths)))
from legacypipe.forward import fp_index
fp_index.build(cam, dst)
