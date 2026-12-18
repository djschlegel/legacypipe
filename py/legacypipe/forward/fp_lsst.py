"""Rubin LSSTCam single-visit images (DP2 visit_image files) as input to the focal-plane PSF fit (fp_psf6.py --instrument
lsst): the list of detectors of a visit, and for one detector the image, inverse variance, WCS, observing conditions and
the Rubin PSF as the reference model.  The images are read in place from the per-visit zip under $FORWARD_DATA_DIR
(fppaths.py), each CCD by its byte offset; decoding by rubin_svi.py with astropy (no LSST software)."""
import os, glob, types, numpy as np
from legacypipe.forward import rubin_svi
PIX = 0.2                       # [arcsec] nominal pixel
SITE_LAT = -30.244639           # [deg] Rubin Observatory
SITE_LON = -70.749417           # [deg] East longitude
NJY_PER_NMGY = 3631.            # 1 nanomaggy = 3631 nJy
FP_HALF_ARCMIN = 110            # half-width of focal-plane maps
# reference wavelength, red end [nm], model error (placeholder until measured), wing index (placeholder: DECam r value)
LREF = {'u': 370., 'g': 480., 'r': 620., 'i': 755., 'z': 870., 'y': 975.}
LRED = {'u': 400., 'g': 552., 'r': 691., 'i': 818., 'z': 922., 'y': 1060.}
MODERR = {b: 0.02 for b in 'ugrizy'}
BWING = {b: 1.55 for b in 'ugrizy'}
LAT0 = {b: (0., 0., 0.) for b in 'ugrizy'}      # lateral color of the optics: not measured yet
CATBAND = {'u': 'g', 'g': 'g', 'r': 'r', 'i': 'r', 'z': 'z', 'y': 'z'}     # DR11 band standing in for each Rubin band (brightness only)
BADPL = ('BAD', 'SATURATED', 'INTERPOLATED', 'COSMIC_RAY', 'SUSPECT', 'NO_DATA', 'UNMASKED_NAN', 'ITL_DIP', 'SPIKE', 'CROSSTALK')

class SipWcs(object):
    """The header TAN-SIP WCS with the calling convention of the astrometry.net objects the fitter uses (1-indexed pixels)."""
    def __init__(self, svi, W, H): self.s = svi; self.W = W; self.H = H
    def pixelxy2radec(self, x, y):
        r, d = self.s.pix2sky(np.asarray(x, float) - 1., np.asarray(y, float) - 1.)
        return (float(r), float(d)) if np.ndim(r) == 0 else (r, d)
    def radec2pixelxy(self, ra, dec):
        x, y = self.s.sky2pix(ra, dec); sc = np.ndim(ra) == 0
        return (True, float(x[0]) + 1., float(y[0]) + 1.) if sc else (np.ones(len(x), bool), x + 1., y + 1.)
    def get_width(self): return self.W
    def get_height(self): return self.H
    def radec_box(self, pad=0.02):
        r, d = self.s.pix2sky(np.array([0., self.W, 0., self.W]), np.array([0., 0., self.H, self.H])); c = np.cos(np.deg2rad(d.mean()))
        return r.min() - pad / c, r.max() + pad / c, d.min() - pad, d.max() + pad

class PiffRef(object):
    """Rubin's own PSF (PIFF pixel grid) with the at(x, y) call of a PsfEx model: the 25 x 25 image for a star centered on
    the central pixel, for the PSF at 0-indexed detector pixel (x, y).  Unit sum."""
    def __init__(self, svi): self.s = svi; self.alt = []
    def at(self, x, y): return self.s.psf_grid(float(x), float(y))

def _ns(s, fn, zipfn=None, offset=0, size=0):
    m = s.meta; o = m['obs_info']
    jb = sum(o['datetime_begin']) - 2400000.5; je = sum(o['datetime_end']) - 2400000.5            # TAI
    rc, dc = s.pix2sky(2047.5, 2001.5)
    return types.SimpleNamespace(fn=fn, zipfn=zipfn, offset=int(offset), size=int(size),
                                 expnum=int(o['exposure_id']), ccdname=str(o['detector_unique_name']), detector=int(o['detector_num']),
                                 filter=str(m['band']), exptime=float(o['exposure_time']), mjd_obs=jb - 37. / 86400., mjd_tai_mid=0.5 * (jb + je),
                                 ra_bore=float(o['tracking_radec'][0]), dec_bore=float(o['tracking_radec'][1]), airmass=float(o['boresight_airmass']),
                                 ra=float(rc), dec=float(dc), pressure=float(o['pressure']), outtemp=float(o['temperature']) - 273.15,
                                 zd=90. - float(o['altaz_begin'][1]), fwhm=float(m['summary_stats']['psfSigma']) * 2.3548 * float(m['summary_stats']['pixelScale']),
                                 ccdzpt=float(m['summary_stats']['zeroPoint']))

_VISITS = {}
def visit_ccds(visit, imgdir=None):
    """One record per detector of a visit.  Default: the per-visit zip under $FORWARD_DATA_DIR (fppaths.rubin_visit_zip), each CCD
    found by the byte offset in the night's index.ecsv; only the headers and the JSON tree of each member are read here.
    imgdir: a directory of loose visit_image_LSSTCam_<band>_<visit>_<det>.fits files instead."""
    key = (int(visit), imgdir)
    if key in _VISITS: return _VISITS[key]
    out = []
    if imgdir:
        fns = sorted(glob.glob('%s/visit_image_LSSTCam_?_%d_???.fits' % (imgdir, int(visit))))
        if not fns: raise RuntimeError('no visit_image files for visit %s in %s' % (visit, imgdir))
        for fn in fns:
            try:
                with open(fn, 'rb') as f: out.append(_ns(rubin_svi.SVI(parts=rubin_svi.read_meta(f)), fn))
            except Exception as ex: print('unreadable', os.path.basename(fn), repr(ex)[:100], flush=True)
    else:
        from legacypipe.forward import fppaths
        zfn = fppaths.rubin_visit_zip(visit)
        with open(zfn, 'rb') as f:
            for name, det, off, size in fppaths.rubin_members(zfn):
                try: out.append(_ns(rubin_svi.SVI(parts=rubin_svi.read_meta(f, off)), name, zfn, off, size))
                except Exception as ex: print('unreadable', name, repr(ex)[:100], flush=True)
    _VISITS[key] = out
    return out

def load_image(ccd):
    """dict: img [nanomaggy], iv [nanomaggy^-2] (0 on masked pixels), wcs (SipWcs), psf (PiffRef).  The whole per-CCD file
    is read into memory (from its byte range in the visit zip, or the loose file) and decoded by astropy: fitsio 1.3.0
    (legacypipe container) returns a constant for these compressed images."""
    if ccd.zipfn:
        with open(ccd.zipfn, 'rb') as f: f.seek(ccd.offset); data = f.read(ccd.size)
    else:
        with open(ccd.fn, 'rb') as f: data = f.read()
    s = rubin_svi.SVI(data=data); del data
    img = s.img / NJY_PER_NMGY; var = s.var / NJY_PER_NMGY ** 2; mk = s.mask
    if not np.nanstd(img[::50, ::50]) > 0: raise RuntimeError('image of %s read as a constant' % ccd.fn)
    if mk.ndim == 3: mk = mk[..., 0]
    bits = sum(1 << s.planes.index(p) for p in BADPL if p in s.planes)
    bad = ((mk.astype(np.int64) & bits) != 0) | ~np.isfinite(img) | ~(var > 0)
    iv = np.where(bad, 0., 1. / np.where(var > 0, var, 1.)); img = np.where(np.isfinite(img), img, 0.)
    H, W = img.shape; del s.img, s.var, s.mask
    return dict(img=img, iv=iv, wcs=SipWcs(s, W, H), psf=PiffRef(s), H=H, W=W)

def quick_fwhm(visit, imgdir=None, ccd_list=None):
    """(FWHM [arcsec], number of detectors): median over the detectors of the PSF width in the Rubin summary statistics
    (2.3548 x psfSigma).  Used only to scale the small-scale PSF map and the stamps with the seeing."""
    cc = visit_ccds(visit, imgdir)
    if ccd_list: cc = [c for c in cc if c.ccdname in ccd_list.split(',')]
    return float(np.median([c.fwhm for c in cc])), len(cc)
