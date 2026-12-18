"""Test of the LSSTCam image class in legacypipe: one CCD section of a Rubin visit read through imcal + our PSF + our astrometry,
then a bright Gaia star fitted with the Tractor.  usage (in the legacypipe container): python -m legacypipe.forward.lsst_tim_test VISIT CCDNAME"""
import sys, os, numpy as np, fitsio
from legacypipe.forward import fppaths
from astrometry.util.fits import fits_table
from legacypipe.survey import LegacySurveyData
from legacypipe.lsstcam import LsstCamImage
from legacypipe.forward.fpcalib import get_imcal, run_dirs
from tractor import Tractor, PointSource, NanoMaggies
from legacypipe.survey import RaDecPos
v, ccdname = int(sys.argv[1]), sys.argv[2]; cal = get_imcal(v); r = cal.row(ccdname); h = cal.h
ccd = fits_table(); z = lambda x: np.array([x])
ccd.image_filename = z(str(r['IMGPATH']).strip()); ccd.image_hdu = z(1); ccd.expnum = z(v); ccd.ccdname = z(ccdname); ccd.filter = z(str(h['BAND']).strip()); ccd.exptime = z(float(h['EXPTIME']))
ccd.camera = z('lsstcam'); ccd.fwhm = z(float(r['FWHM'] / r['PIXSCALE'])); ccd.propid = z('dp2'); ccd.mjd_obs = z(float(h['MJD-BEG'])); ccd.width = z(int(r['NX'])); ccd.height = z(int(r['NY']))
ccd.sig1 = z(float(r['SKYRMS'] * r['FLUXSCALE'])); ccd.ccdzpt = z(22.5 - 2.5 * np.log10(float(r['FLUXSCALE']))); ccd.ccdraoff = z(0.); ccd.ccddecoff = z(0.)
p = float(r['PIXSCALE']) / 3600.; ccd.cd1_1 = z(p); ccd.cd1_2 = z(0.); ccd.cd2_1 = z(0.); ccd.cd2_2 = z(p); ccd.ra = z(float(r['RA'])); ccd.dec = z(float(r['DEC']))
survey = LegacySurveyData(survey_dir=os.environ.get('LEGACY_SURVEY_DIR', '/tmp')); im = LsstCamImage(survey, ccd[0]); print('image object:', im, im.print_imgpath)
S = fitsio.read([p for p in (fppaths.find_product(d, 'stars', v) for d in run_dirs()) if p][0]); cn = np.array([str(c).strip() for c in S['ccd']])
m = (cn == ccdname) & (S['sid'] > 0) & (S['bad'] == 0) & (S['flux_sky'] > 150) & (S['flux_sky'] < 700) & (S['xmod'] > 200) & (S['xmod'] < r['NX'] - 200) & (S['ymod'] > 200) & (S['ymod'] < r['NY'] - 200)
j = np.where(m)[0][np.argmax(S['flux_sky'][m])]; cx, cy = int(S['xmod'][j]), int(S['ymod'][j]); slc = (slice(cy - 150, cy + 150), slice(cx - 150, cx + 150))
tim = im.get_tractor_image(slc=slc, hybridPsf=False, normalizePsf=False); img = tim.getImage(); iv = tim.getInvvar(); ok = iv > 0
print('tim: shape %s, zpscale %.2f image units per nanomaggy, sig1 %.5f nanomaggy; pixels with weight %.1f%%' % (img.shape, tim.zpscale, tim.sig1, 100 * ok.mean()))
far = ok & (np.hypot(*np.mgrid[-150:150, -150:150]) > 60); chi = (img * np.sqrt(iv))[far]; c = chi[np.abs(chi) < 4]
print('sky pixels: median %.4f nanomaggy, rms of chi (clipped at 4) %.3f; median sigma %.5f nanomaggy' % (np.median(img[far]), c.std(), np.median(1 / np.sqrt(iv[far]))))
from legacypipe.astrom_corr import SourceColor
ra, dec = float(S['ra'][j]), float(S['dec'][j]); f0 = float(S['flux_sky'][j]); wcs = tim.getWcs(); x, y = wcs.positionToPixel(RaDecPos(ra, dec)); print('star: Gaia position at epoch -> pixel in the section (%.2f, %.2f); fitter had (%.2f, %.2f); difference %.3f, %.3f pixel' % (x, y, S['xmod'][j] - (cx - 150), S['ymod'][j] - (cy - 150), x - (S['xmod'][j] - (cx - 150)), y - (S['ymod'][j] - (cy - 150))))
src = PointSource(RaDecPos(ra, dec), NanoMaggies(**{tim.band: f0 * float(r['FLUXSCALE']) * 3631.})); tr = Tractor([tim], [src]); tr.freezeParam('images'); src.freezeParam('pos')
for it in range(20):
    dlnp, X, alpha = tr.optimize(shared_params=False)
    if dlnp < 1e-3: break
mod = tr.getModelImage(0); yy, xx = np.mgrid[:300, :300]; near = (np.hypot(xx - x, yy - y) < 9.5) & ok; fl = src.getBrightness().getFlux(tim.band)
print('star, position fixed at Gaia: flux %.2f nanomaggy; PSF-fit flux of the fitter in the same units %.2f; ratio %.4f' % (fl, f0 * 3631. * float(r['FLUXSCALE']), fl / (f0 * 3631. * float(r['FLUXSCALE']))))
print('  reduced chi2 within 9.5 pixels: %.2f (%d pixels); with the source Poisson noise added back: %.2f' % (np.sum(((img - mod) ** 2 * iv)[near]) / near.sum(), near.sum(),
      np.sum(((img - mod) ** 2 / (1 / iv + np.maximum(mod, 0) / (tim.zpscale * float(r['ELECPERUNIT']))))[near]) / near.sum()))
src.thawParam('pos')
for it in range(20):
    dlnp, X, alpha = tr.optimize(shared_params=False)
    if dlnp < 1e-3: break
x2, y2 = wcs.positionToPixel(src.getPosition()); mod = tr.getModelImage(0)
print('  position free: moves %.1f mas; flux %.2f; reduced chi2 %.2f' % (np.hypot(x2 - x, y2 - y) * 200., src.getBrightness().getFlux(tim.band), np.sum(((img - mod) ** 2 * iv)[near]) / near.sum()))
print('TIMTEST OK')
