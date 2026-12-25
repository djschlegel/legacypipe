"""Per-exposure astrometric solutions of a static-model fit (fp_distort.py), one file per exposure:
$FORWARD_CALIB_DIR/<camera>/<run>/astrom/<night>/astrom-<expnum>.fits.  Each file holds what turns the static model of the
filter (distortion-<band>.fits) into the positions of that exposure: the sky position of the focal-plane origin, the 2x2
matrix, the offset, the polynomial of the exposure, and every value the solution used (time, pressure, temperature), so that
nothing has to be read from an image header.  Files of this format (ASTROMV = 2) are replaced; files of an older format
are kept.
--only: write these exposures and no others.  --resume: leave files alone that already belong to the present static file (STATMD5).
usage: python -m legacypipe.forward.fp_distort_export FIT.fits STARDIR RUN [STATIC.fits] [--only EXPNUM[,EXPNUM...]] [--resume]"""
import sys, os, json, hashlib, numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from legacypipe.forward.fp_distort import check_converged
from legacypipe.forward import provenance

def main():
    only = None; resume = '--resume' in sys.argv
    if resume: sys.argv.remove('--resume')
    if '--only' in sys.argv: k = sys.argv.index('--only'); only = set(int(v) for v in sys.argv[k + 1].split(',')); del sys.argv[k:k + 2]
    provenance.begin(); cards = provenance.cards(); fn, sd, run = sys.argv[1:4]; F = fits.open(fn); h = F[0].header; h.get('EXPSOLVE', False) or check_converged(h, fn); X = F['EXPOSURES'].data; xh = F['EXPOSURES'].header; CE = F['CCDEXP'].data; names = F['POLY'].data['CCDNAME']
    src = json.load(open(sd + '/meta.json')).get('source', '') if os.path.exists(sd + '/meta.json') else ''
    cen, cenc = ('fp_centroid', 'star positions: ours, PSF fits to the pixels') if 'fp_centroid' in src else ('catalog', 'star positions: pipeline catalog centroids')
    E = Table.read(sd + '/exposures.ecsv'); cam = h['CAMERA']; band = h['BAND']; key = X.columns.names[0]; nh = X['H'].shape[1] if 'H' in X.columns.names else 0
    static = '%s/static/distortion/distortion-%s.fits' % (cam, band); root = os.environ['FORWARD_CALIB_DIR']; sp = sys.argv[4] if len(sys.argv) > 4 else os.path.join(root, static)
    md5 = hashlib.md5(open(sp, 'rb').read()).hexdigest() if os.path.exists(sp) else ''
    st = F['INTERVALS'].data['NIGHT_END'][:-1] if 'INTERVALS' in F else np.zeros(0, int); mjd = np.asarray(X['MJD'], float); nmj = np.floor(mjd - 0.7).astype(int)
    night = Time(mjd - 0.5, format='mjd').strftime('%Y%m%d'); nw = ns = nk = 0; cn = X.columns.names
    Pe = X['PRESSURE'] if 'PRESSURE' in cn else np.full(len(X), h['PRESSURE']); Te = X['TEMPER'] if 'TEMPER' in cn else np.full(len(X), h['TEMPER']); ms = X['MEASURED'] if 'MEASURED' in cn else np.zeros(len(X), bool)
    for i in range(len(X)):
        if only is not None and int(X[key][i]) not in only: continue
        if X['NSTAR'][i] <= 0 or not np.isfinite(X['RA_CEN'][i]): ns += 1; continue
        d = '%s/%s/%s/astrom/%s' % (root, cam, run, night[i]); out = '%s/astrom-%d.fits' % (d, X[key][i])
        if os.path.exists(out):
            try: ho = fits.getheader(out); old = ho.get('ASTROMV', 0)
            except Exception: ho = {}; old = 2
            if resume and old == 2 and md5 and ho.get('STATMD5') == md5: continue
            if old != 2: nk += 1; continue
        os.makedirs(d, exist_ok=True); p = fits.Header(); A = X['A'][i]
        for k, v, c in (('ASTROMV', 2, 'format: our own solution on the static model'), ('CAMERA', cam, ''), (key, int(X[key][i]), ''), ('BAND', band, ''), ('NIGHT', night[i], 'evening date of the night'),
                        ('NIGHTMJD', int(nmj[i]), 'floor(MJD - 0.7): key of NIGHTS (static file)'), ('INTERVAL', int(np.searchsorted(st, nmj[i], side='right')), 'row of INTERVALS in the static file'),
                        ('MJD', float(mjd[i]), '[d] mid-exposure (%s)' % ('TAI' if cam == 'lsstcam' else 'UTC')), ('EXPTIME', float(E['exptime'][i]), '[s]'), ('AIRMASS', float(E['airmass'][i]) if np.isfinite(E['airmass'][i]) else 1. / np.sin(float(X['ALT0'][i])), ''),
                        ('RA_CEN', float(X['RA_CEN'][i]), '[deg] ICRS position of the focal-plane origin'), ('DEC_CEN', float(X['DEC_CEN'][i]), '[deg]'),
                        ('AZ0', float(X['AZ0'][i]), '[rad] tangent point, apparent azimuth'), ('ALT0', float(X['ALT0'][i]), '[rad] tangent point, refracted altitude'),
                        ('A11', float(A[0]), 'matrix A: focal plane to tangent plane'), ('A12', float(A[1]), ''), ('A21', float(A[2]), ''), ('A22', float(A[3]), ''),
                        ('B1', float(X['B'][i, 0]), '[arcsec] offset left after the fit'), ('B2', float(X['B'][i, 1]), '[arcsec]'), ('EXPDEG', h.get('EXPDEG', 0), 'degree of the polynomial EXPOLY'),
                        ('RFIELD', h.get('RFIELD', 1.), '[arcsec] EXPOLY: (fx/RFIELD)^I (fy/RFIELD)^J'), ('LAMBDA', h['LAMBDA'], '[um] wavelength of the refraction'),
                        ('PRESSURE', float(Pe[i]), '[hPa] used for the refraction'), ('TEMPER', float(Te[i]), '[C] used for the refraction'), ('PTSOURCE', 'header' if ms[i] else 'nominal', 'header: measured; nominal: assumed'),
                        ('PRESS0', h['PRESSURE'], '[hPa] reference of the color refraction'), ('TEMPER0', h['TEMPER'], '[C] reference of the color refraction'),
                        ('NSTAR', int(X['NSTAR'][i]), 'Gaia stars in the solution'), ('RMS', float(X['RMS'][i]), '[mas] rms residual per star'), ('USED', bool(X['USED'][i]), 'exposure kept in the static fit'),
                        ('GAIADR', h.get('GAIADR', 'DR3'), 'Gaia release of the reference positions'), ('STATIC', static, 'in FORWARD_CALIB_DIR'), ('STATMD5', md5, 'md5 of that file'), ('CENTROID', cen, cenc),
                        ('PIXZERO', 0, 'pixel (0, 0) is the center of the first pixel')):
            p[k] = (v, c)
        for k, v, c in cards: p[k] = (v, c)          # the rest: provenance/ of the run directory
        hd = [fits.PrimaryHDU(header=p)]
        if nh: hd.append(fits.BinTableHDU.from_columns([fits.Column('I', 'J', array=np.array([xh['HU%d' % k] for k in range(nh)])), fits.Column('J', 'J', array=np.array([xh['HV%d' % k] for k in range(nh)])),
                                                       fits.Column('HX', 'D', unit='arcsec', array=X['H'][i][:, 0]), fits.Column('HY', 'D', unit='arcsec', array=X['H'][i][:, 1])], name='EXPOLY'))
        hd.append(fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '12A', array=names), fits.Column('DX', 'E', unit='mas', array=CE[i, :, 0]), fits.Column('DY', 'E', unit='mas', array=CE[i, :, 1]),
                                                 fits.Column('NSTAR', 'J', array=CE[i, :, 2].astype(int))], name='CCDS'))
        fits.HDUList(hd).writeto(out + '.part', overwrite=True); os.rename(out + '.part', out); os.chmod(out, 0o640); nw += 1
        if nw % 2000 == 0: print(band, nw, flush=True)
    if nw: print('provenance: ' + provenance.record('%s/%s/%s' % (root, cam, run), band))
    print('%s %s: wrote %d files, kept %d files of an older format, skipped %d exposures without a solution' % (cam, band, nw, nk, ns)); print('EXPORTDONE')

if __name__ == '__main__': main()
