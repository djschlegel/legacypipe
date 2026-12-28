"""survey-ccds table for legacypipe from the image-calibration files (imcal) of a calibration run.

legacypipe finds the CCDs that touch a brick in a table survey-ccds-*.fits.gz of its survey directory.  For a camera whose
images we calibrate ourselves (LSSTCam), this writes that table from imcal/<night>/imcal-<expnum>.fits of the run: one row per
CCD of every exposure that has all the products asked for (default: imcal, psf, astrom).

usage: python -m legacypipe.forward.fp_survey_ccds CAMERA RUN OUT.fits.gz [--need imcal,psf,astrom] [--expnum N[,N...]] [--max-moderr u:0.05,g:0.03]

LSSTCam: the column psf_moderr is the error of the PSF model of the exposure per pixel, as a fraction of the light in the pixel
(fpcalib.model_error).  --max-moderr sets the bit psf_model_error of ccd_cuts for all CCDs of the exposures above the limit of their band;
legacypipe leaves out CCDs whose ccd_cuts is not 0.  Without it no exposure is cut.

Columns (legacypipe's names; units in the FITS header): the image file and HDU, camera, expnum, ccdname, filter, exptime [s],
mjd_obs (UTC, start of the exposure), airmass, fwhm [pixel], width, height [pixel], ra_bore, dec_bore, ra, dec [deg] (CCD
center), crpix1/2, crval1/2, cd1_1 ... cd2_2 (the tangent-plane part of the WCS, used only to find overlaps; LSSTCam: from our
astrometry file, and fwhm from our PSF file, not Rubin's), skyrms
[image unit], sig1 [nanomaggy], ccdzpt and zpt = 22.5 - 2.5 log10(nanomaggy per image unit) (no exposure time in it),
ccdskycounts [image unit], ccdskysb [mag/arcsec2], ccdnastrom, ccdnphotom, pixscale_mean [arcsec/pixel], psfnorm_mean,
galnorm_mean (of a Gaussian of that FWHM; legacypipe recomputes them from the PSF model), ccd_cuts = 0."""
import os, sys, glob, gzip, shutil, argparse
import numpy as np

def exposures(rundir, need):
    """Exposure numbers of a run that have every product in `need` (files <kind>/<night>/<kind>-<expnum>.fits)."""
    have = None
    for k in need:
        s = set(int(os.path.basename(f)[len(k) + 1:-5]) for f in glob.glob(os.path.join(rundir, k, '*', '%s-*.fits' % k)))
        have = s if have is None else have & s
    return sorted(have)

def rows_of(fn, camera):
    import fitsio
    h = fitsio.read_header(fn, 0); T = fitsio.read(fn, 'CCDS'); n = len(T)
    tai_utc = 37. / 86400. if str(h.get('TIMESYS', 'UTC')).strip() == 'TAI' else 0.          # TAI - UTC since 2017
    S = lambda c: np.array([str(x).strip() for x in T[c]])
    pix = T['PIXSCALE'].astype(float); fw = T['FWHM'].astype(float) / pix; sig = np.maximum(fw, 1.) / 2.3548
    d = dict(image_filename=S('IMGPATH'), image_hdu=np.ones(n, 'i2'), camera=np.array([camera] * n), expnum=np.full(n, int(h['EXPNUM']), 'i8'),
             plver=np.array(['xxx'] * n), procdate=np.array(['xxx'] * n), plprocid=np.array(['xxx'] * n), ccdname=S('CCDNAME'),
             object=np.array([str(h.get('OBJECT', '')).strip()] * n), propid=np.array([str(h.get('INPUT', '')).strip().split()[0] if h.get('INPUT') else ''] * n),
             filter=np.array([str(h['BAND']).strip()] * n), exptime=np.full(n, float(h['EXPTIME']), 'f4'), mjd_obs=np.full(n, float(h['MJD-BEG']) - tai_utc),
             airmass=np.full(n, float(h.get('AIRMASS', 0.)), 'f4'), fwhm=fw.astype('f4'), width=T['NX'].astype('i2'), height=T['NY'].astype('i2'),
             ra_bore=np.full(n, float(h.get('RA_BORE', 0.))), dec_bore=np.full(n, float(h.get('DEC_BORE', 0.))),
             crpix1=T['CRPIX1'].astype('f4'), crpix2=T['CRPIX2'].astype('f4'), crval1=T['CRVAL1'].astype(float), crval2=T['CRVAL2'].astype(float),
             cd1_1=T['CD1_1'].astype('f4'), cd1_2=T['CD1_2'].astype('f4'), cd2_1=T['CD2_1'].astype('f4'), cd2_2=T['CD2_2'].astype('f4'),
             yshift=np.zeros(n, bool), ra=T['RA'].astype(float), dec=T['DEC'].astype(float), skyrms=T['SKYRMS'].astype('f4'),
             sig1=(T['SKYRMS'] * T['FLUXSCALE']).astype('f4'), ccdzpt=(22.5 - 2.5 * np.log10(T['FLUXSCALE'])).astype('f4'),
             ccdraoff=np.zeros(n, 'f4'), ccddecoff=np.zeros(n, 'f4'), ccdskycounts=T['SKYLEVEL'].astype('f4'),
             ccdskysb=(22.5 - 2.5 * np.log10(np.maximum(T['SKYLEVEL'] * T['FLUXSCALE'], 1e-30) / pix ** 2)).astype('f4'),
             ccdrarms=np.zeros(n, 'f4'), ccddecrms=np.zeros(n, 'f4'), ccdphrms=np.zeros(n, 'f4'), phrms=np.zeros(n, 'f4'),
             ccdnastrom=T['NPSFSTAR'].astype('i2'), ccdnphotom=T['NCAPER'].astype('i2'), ccd_cuts=np.zeros(n, 'i4'),
             pixscale_mean=pix.astype('f4'), psfnorm_mean=(1. / (2. * np.sqrt(np.pi) * sig)).astype('f4'),
             galnorm_mean=(1. / (2. * np.sqrt(np.pi) * np.hypot(sig, 0.45 / pix))).astype('f4'))
    d['zpt'] = d['ccdzpt'].copy()
    return ours(d, fn) if camera == 'lsstcam' else d

def ours(d, fn):
    """LSSTCam: the WCS columns (crpix, crval, cd, ra, dec), the FWHM and what follows from it replaced by those of our own
    astrometry and PSF files of the exposure (the imcal file lists Rubin's); CCDs that these files do not hold are dropped."""
    from legacypipe.forward import fppaths, fprender
    from legacypipe.forward.fp_wcs import sip_from_poly, calib_pix2sky
    from scipy.ndimage import zoom
    run = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(fn)))) if not RUNDIR else RUNDIR; e = int(d['expnum'][0])
    cal = fprender.Calib(fppaths.find_product(run, 'psf', e), fppaths.find_product(run, 'astrom', e), calib_dir=run)
    keep = np.array([str(c).strip() in cal.ic for c in d['ccdname']]); d = dict((k, v[keep]) for k, v in d.items())
    d['psf_moderr'] = np.full(len(d['ccdname']), cal.ferr, 'f4')
    for i, c in enumerate(d['ccdname']):
        W, H = int(d['width'][i]), int(d['height'][i]); h, _, _ = sip_from_poly(lambda x, y: calib_pix2sky(cal, c, x, y), W, H, order=3)
        for k in ('crpix1', 'crpix2', 'crval1', 'crval2', 'cd1_1', 'cd1_2', 'cd2_1', 'cd2_2'): d[k][i] = h[k.upper()]
        d['ra'][i], d['dec'][i] = h['CRVAL1'], h['CRVAL2']
        p = zoom(cal.psf_image(c, 0.5 * (W - 1), 0.5 * (H - 1), half=15), 5, order=3, grid_mode=True, mode='nearest'); d['fwhm'][i] = 2. * np.sqrt((p > 0.5 * p.max()).sum() / 25. / np.pi)      # [pixel] diameter of the circle with the area above half maximum
    pix = d['pixscale_mean']; sig = np.maximum(d['fwhm'], 1.) / 2.3548
    d['psfnorm_mean'] = (1. / (2. * np.sqrt(np.pi) * sig)).astype('f4'); d['galnorm_mean'] = (1. / (2. * np.sqrt(np.pi) * np.hypot(sig, 0.45 / pix))).astype('f4')
    return d
RUNDIR = None

UNITS = dict(exptime='s', mjd_obs='d', fwhm='pixel', width='pixel', height='pixel', ra_bore='deg', dec_bore='deg', crval1='deg', crval2='deg', ra='deg', dec='deg',
             cd1_1='deg/pixel', cd1_2='deg/pixel', cd2_1='deg/pixel', cd2_2='deg/pixel', sig1='nanomaggy', ccdzpt='mag', zpt='mag', ccdskysb='mag/arcsec2',
             pixscale_mean='arcsec/pixel', ccdraoff='arcsec', ccddecoff='arcsec')

def main():
    import fitsio
    from legacypipe.forward import fppaths, provenance
    ap = argparse.ArgumentParser(); ap.add_argument('camera'); ap.add_argument('run'); ap.add_argument('out'); ap.add_argument('--need', default='imcal,psf,astrom'); ap.add_argument('--expnum', default=''); ap.add_argument('--max-moderr', default=''); ap.add_argument('--nproc', type=int, default=8)
    a = ap.parse_args(); provenance.begin(a); rundir = os.path.join(os.environ['FORWARD_CALIB_DIR'], a.camera, a.run); need = [k for k in a.need.split(',') if k]
    global RUNDIR; RUNDIR = rundir
    if not 'imcal' in need: need = ['imcal'] + need
    ex = exposures(rundir, need)
    if a.expnum: ex = [e for e in ex if e in set(int(x) for x in a.expnum.split(','))]
    if a.camera == 'lsstcam':                                   # what is listed as bad (raw manifests, bad DP2 images) is left out
        from legacypipe.forward import bad_images
        for e in ex:
            if bad_images.why('lsstcam', e): print('left out: %d %s' % (e, bad_images.why('lsstcam', e)))
        ex = bad_images.usable('lsstcam', ex)
    if not ex: sys.exit('no exposure of %s has %s' % (rundir, need))
    from multiprocessing import get_context
    with get_context('fork').Pool(a.nproc) as P: D = P.starmap(rows_of, [(fppaths.find_product(rundir, 'imcal', e), a.camera) for e in ex], chunksize=1)
    if a.camera == 'lsstcam':
        for j, e in enumerate(ex):
            b = bad_images.bad_ccds('lsstcam', e)
            if b: k = ~np.isin(np.array([str(c).strip() for c in D[j]['ccdname']]), list(b)); D[j] = dict((c, v[k]) for c, v in D[j].items()); print('%d: detectors left out: %s' % (e, ', '.join(sorted(b))))
    if a.max_moderr:
        from legacypipe.bits import CCD_CUTS
        lim = dict((x.split(':')[0], float(x.split(':')[1])) for x in a.max_moderr.split(','))
        for e, d in zip(ex, D):
            if len(d['filter']) and d['psf_moderr'][0] > lim.get(str(d['filter'][0]), np.inf):
                d['ccd_cuts'] = d['ccd_cuts'] | CCD_CUTS['psf_model_error']; print('cut: %d (%s), error of the PSF model %.4f' % (e, d['filter'][0], d['psf_moderr'][0]))
    cols = list(D[0].keys()); arr = [np.concatenate([d[c] for d in D]) for c in cols]
    arr = [x.astype('S%d' % max(len(s) for s in x)) if x.dtype.kind == 'U' else x for x in arr]
    tmp = a.out[:-3] if a.out.endswith('.gz') else a.out
    hdr = [dict(name='CAMERA', value=a.camera), dict(name='FPRUN', value=a.run, comment='calibration run under $FORWARD_CALIB_DIR/<camera>'),
           dict(name='NEED', value=','.join(need), comment='products every exposure listed has'), dict(name='NEXP', value=len(ex)),
           dict(name='ZPDEF', value='22.5 - 2.5 log10(nanomaggy per image unit)'), dict(name='MJDSYS', value='UTC', comment='time system of mjd_obs')]
    fitsio.write(tmp, arr, names=cols, units=[UNITS.get(c, '') for c in cols], header=hdr, extname='CCDS', clobber=True); provenance.stamp(tmp, final=a.out)
    if a.out.endswith('.gz'):
        with open(tmp, 'rb') as f, gzip.open(a.out, 'wb', compresslevel=4) as g: shutil.copyfileobj(f, g)
        os.remove(tmp)
    b, c = np.unique(np.concatenate([d['filter'] for d in D]), return_counts=True)
    print('%s: %d exposures, %d CCDs; CCDs per band %s' % (a.out, len(ex), len(arr[0]), dict(zip(b.tolist(), c.tolist()))))

if __name__ == '__main__':
    main()
