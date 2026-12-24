"""Smoke test of the focal-plane calibrations inside legacypipe: PSF class and image against PsfEx, WCS correction against the
fitter's model positions, color shift, pickling, timing.  Run in the legacypipe container with $LEGACYPIPE_FORWARD_RUN set (e.g. decam=dr11-v1).
usage: python -m legacypipe.forward.test_fpcalib EXPNUM CCDNAME STARS.fits"""
import os, sys, time, pickle, numpy as np, fitsio
from legacypipe.survey import LegacySurveyData, ColorRaDecPos
from legacypipe.astrom_corr import SourceColor
from tractor import RaDecPos, PointSource, NanoMaggies
import tractor
print('tractor from', tractor.__file__)
expnum, ccdname, starfn = int(sys.argv[1]), sys.argv[2], sys.argv[3]
survey = LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])
ccds = survey.find_ccds(expnum=expnum); ccd = ccds[np.flatnonzero(np.array([c.strip() == ccdname for c in ccds.ccdname]))[0]]
im = survey.get_image_object(ccd)
t0 = time.time(); tim = im.get_tractor_image(pixPsf=True, hybridPsf=True, normalizePsf=True); t1 = time.time()
print('tim read %.1f s; psf: %s; wcs corr: %s' % (t1 - t0, tim.psf, type(tim.wcs.astrom_corr).__name__))
_sav = {k: os.environ.pop(k) for k in ('LEGACYPIPE_FORWARD_CALIB_DIR', 'LEGACYPIPE_FORWARD_RUN') if k in os.environ}; tim0 = im.get_tractor_image(pixPsf=True, hybridPsf=True, normalizePsf=True); os.environ.update(_sav)
print('without: psf: %s; wcs corr: %s' % (tim0.psf, type(tim0.wcs.astrom_corr).__name__))
for (x, y) in ((1023, 2047), (200, 300), (1800, 3800)):
    t0 = time.time(); p = tim.psf.constantPsfAt(x, y); dt = time.time() - t0; q = tim0.psf.constantPsfAt(x, y)
    a, b = p.getPixelCenteredImage(x, y), q.getPixelCenteredImage(x, y); yy, xx = np.mgrid[-31:32, -31:32]
    mom = lambda im_: (np.sum(im_ * xx) / im_.sum(), np.sum(im_ * yy) / im_.sum(), np.sqrt(np.sum(im_ * (xx ** 2 + yy ** 2)) / im_.sum() / 2.))
    print('  (%4i, %4i): ours %s sum %.4f peak %.4f centroid %+.3f %+.3f rms %.2f | PsfEx sum %.4f peak %.4f centroid %+.3f %+.3f rms %.2f | max diff %.4f | %.0f ms' %
          (x, y, type(p.pix).__name__, a.sum(), a.max(), *mom(a), b.sum(), b.max(), *mom(b), np.abs(a - b).max(), 1e3 * dt))
S = fitsio.read(starfn); S = S[(np.array([c.strip() for c in S['ccd']]) == ccdname) & (S['sid'] > 0) & (S['half'] == 1) & np.isfinite(S['xmod'])]
dd = []; t0 = time.time()
for s in S:
    x, y = tim.wcs.positionToPixel(RaDecPos(float(s['ra']), float(s['dec']))); x0, y0 = tim0.wcs.positionToPixel(RaDecPos(float(s['ra']), float(s['dec'])))
    ox, oy = tim.x0, tim.y0                     # the tim is a trimmed part of the CCD; the fitter's positions are in CCD pixels
    dd.append((x + ox - s['xmod'], y + oy - s['ymod'], x0 + ox - s['xmod'], y0 + oy - s['ymod']))
dd = np.array(dd) * 262.; dt = (time.time() - t0) / max(len(S), 1) / 2
print('%i held-out Gaia stars: tractor pixel minus fitter model position [mas]: with the correction x %+.3f +- %.3f, y %+.3f +- %.3f; plain WCS x %+.1f +- %.1f, y %+.1f +- %.1f; %.0f us per call' %
      (len(S), dd[:, 0].mean(), dd[:, 0].std(), dd[:, 1].mean(), dd[:, 1].std(), dd[:, 2].mean(), dd[:, 2].std(), dd[:, 3].mean(), dd[:, 3].std(), 1e6 * dt))
s = S[0]; ra, dec = float(s['ra']), float(s['dec'])
for lab, fl in (('blue g-r 0.3', dict(g=1., r=10 ** (0.4 * 0.3), z=10 ** (0.4 * 0.4))), ('red g-r 1.4', dict(g=1., r=10 ** (0.4 * 1.4), z=10 ** (0.4 * 2.2)))):
    pc = ColorRaDecPos(ra, dec, color=SourceColor(fl)); x, y = tim.wcs.positionToPixel(pc); x0, y0 = tim.wcs.positionToPixel(RaDecPos(ra, dec))
    print('  color shift %s: %+.2f, %+.2f mas in x, y' % (lab, 262 * (x - x0), 262 * (y - y0)))
t0 = time.time(); n = 2000
for i in range(n): tim.wcs.positionToPixel(pc)
print('positionToPixel with color: %.0f us per call' % (1e6 * (time.time() - t0) / n))
tp = pickle.loads(pickle.dumps(tim)); print('pickled tim: %.2f MB; psf after pickle: %s' % (len(pickle.dumps(tim)) / 1e6, tp.psf))
src = PointSource(pc, NanoMaggies(**{tim.band: 100.})); psfc = tim.psf.constantPsfAt(1000, 2000); tim.psf = psfc
os.environ['LEGACYPIPE_FORWARD_COLOR_PSF'] = '1'; pa = src.getUnitFluxModelPatch(tim)
os.environ.pop('LEGACYPIPE_FORWARD_COLOR_PSF'); pb = src.getUnitFluxModelPatch(tim)
print('point source patch: shape %s sum %.4f; color PSF minus reference PSF: max %.5f of peak %.4f (hook %s)' %
      (pa.patch.shape, pa.patch.sum(), np.abs(pa.patch - pb.patch).max(), pb.patch.max(), 'active' if np.abs(pa.patch - pb.patch).max() > 0 else 'NOT active'))
