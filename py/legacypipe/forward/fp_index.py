"""Rebuild the index.ecsv of a calibration run: one row per exposure, with a true/false column per kind of file.
usage: python -m legacypipe.forward.fp_index CAMERA RUN      (CAMERA = decam or lsstcam; RUN e.g. dr11-v1, dp2-v1)"""
import sys, os, glob, numpy as np
from legacypipe.forward import fppaths, provenance
from astropy.io import fits
from astropy.table import Table
KINDS = ['psf', 'astrom', 'wcsmap', 'stars', 'imcal']
def build(cam, run):
    os.umask(0o027); rd = fppaths.run_dir(cam, run); have = {}
    for pf in glob.glob(rd + '/*/[0-9]*/*-*.fits'):
        kind = pf.split('/')[-3]
        if kind in KINDS: have[(int(os.path.basename(pf)[:-5].split('-')[-1]), int(pf.split('/')[-2]), kind)] = pf
    rows = []
    for x, n in sorted({(x, n) for x, n, k in have}):
        band = ''
        for k in ('imcal', 'psf'):                                   # either file names the band in its primary header
            if (x, n, k) in have: band = str(fits.getheader(have[(x, n, k)]).get('BAND', '')).strip(); break
        f = np.nan
        if (x, n, 'psf') in have:                                    # error of the PSF model per pixel (fpcalib.model_error)
            h = fits.getheader(have[(x, n, 'psf')]); f = h.get('FERR', h.get('C_MOD', np.nan) / 0.77)
        rows.append((x, n, band, round(float(f), 5)) + tuple((x, n, k) in have for k in KINDS))
    T = Table(rows=rows, names=['expnum', 'night', 'band', 'psf_moderr'] + KINDS)
    T.meta['comments'] = ['Calibration run %s/%s: one row per exposure; the columns %s say which files exist: <kind>/<night>/<kind>-<expnum>.fits' % (fppaths.CAMDIR[cam], run, ', '.join(KINDS))]
    T['psf_moderr'].description = 'error of the PSF model per pixel, as a fraction of the light in the pixel'
    provenance.begin(dict(camera=cam, run=run)); T.meta['provenance'] = provenance.meta(files=False)
    T.write(rd + '/index.ecsv', format='ascii.ecsv', overwrite=True); os.chmod(rd + '/index.ecsv', 0o640)
    print('index %s/%s: %d exposures; ' % (fppaths.CAMDIR[cam], run, len(T)) + ', '.join('%d %s' % (int(np.sum(T[k])), k) for k in KINDS) + '; bands ' + ' '.join('%s:%d' % (b, int(np.sum(T['band'] == b))) for b in sorted(set(T['band']))))
    return T
if __name__ == '__main__': build(sys.argv[1], sys.argv[2])
