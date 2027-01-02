"""Rubin LSSTCam single-visit images (DP2 visit_image files) as input to the focal-plane PSF fit (fp_psf6.py --instrument
lsst): the list of detectors of a visit, and for one detector the image, inverse variance, WCS and observing conditions.
The WCS is ours alone (fp_wcs.py: static model of the camera and our solution of the visit); Rubin's WCS and PSF are not
used (with --ref-psf rubin the fitter scores Rubin's PSF on the same stamps, for comparison only).  The images are read in place from the per-visit zip under $FORWARD_DATA_DIR
(fppaths.py), each CCD by its byte offset; decoding by rubin_svi.py with astropy (no LSST software)."""
import os, glob, types, numpy as np
from legacypipe.forward import rubin_svi
PIX = 0.2                       # [arcsec] nominal pixel
SITE_LAT = -30.244639           # [deg] Rubin Observatory
SITE_LON = -70.749417           # [deg] East longitude
NJY_PER_NMGY = 3631.            # 1 nanomaggy = 3631 nJy
FP_HALF_ARCMIN = 120            # half-width of focal-plane maps (MOMENT_MAP, SHAPE_MAP): stars reach 117 arcmin along XI or ETA, depending on the rotator.  (110 until 2027-01-02: there the moment map was zero beyond)
# reference wavelength, red end [nm], model error (placeholder until measured), wing index (placeholder: DECam r value)
LREF = {'u': 370., 'g': 480., 'r': 620., 'i': 755., 'z': 870., 'y': 975.}
LRED = {'u': 400., 'g': 552., 'r': 691., 'i': 818., 'z': 922., 'y': 1060.}
MODERR = {b: 0.02 for b in 'ugrizy'}
BWING = {b: 11. / 6. for b in 'ugrizy'}     # wing of the atmosphere, r^(-11/3) (Kolmogorov); scattered light and spikes: fp_outer.py
LAT0 = {b: (0., 0., 0.) for b in 'ugrizy'}      # lateral color of the optics: not measured yet
CATBAND = {'u': 'g', 'g': 'g', 'r': 'r', 'i': 'r', 'z': 'z', 'y': 'z'}     # DR11 band standing in for each Rubin band (brightness only)
BADPL = rubin_svi.REJECT_PLANES          # mask planes with zero weight, the same as in the brick reader

class PiffRef(object):
    """Rubin's own PSF (PIFF pixel grid) with the at(x, y) call of a PsfEx model: the 25 x 25 image for a star centered on
    the central pixel, for the PSF at 0-indexed detector pixel (x, y).  Unit sum."""
    def __init__(self, svi): self.s = svi; self.alt = []
    def at(self, x, y): return self.s.psf_grid(float(x), float(y))

def _ns(s, fn, zipfn=None, offset=0, size=0):
    m = s.meta; o = m['obs_info']
    jb = sum(o['datetime_begin']) - 2400000.5; je = sum(o['datetime_end']) - 2400000.5            # TAI
    return types.SimpleNamespace(fn=fn, zipfn=zipfn, offset=int(offset), size=int(size),
                                 expnum=int(o['exposure_id']), ccdname=str(o['detector_unique_name']), detector=int(o['detector_num']),
                                 filter=str(m['band']), exptime=float(o['exposure_time']), mjd_obs=jb - 37. / 86400., mjd_tai_mid=0.5 * (jb + je),
                                 ra_bore=float(o['tracking_radec'][0]), dec_bore=float(o['tracking_radec'][1]), airmass=float(o['boresight_airmass']),
                                 width=int(s.h['ZNAXIS1']), height=int(s.h['ZNAXIS2']), ra=np.nan, dec=np.nan, wcs=None, pressure=float(o['pressure']), outtemp=float(o['temperature']) - 273.15,
                                 zd=90. - float(o['altaz_begin'][1]))

_VISITS = {}
def visit_ccds(visit, imgdir=None, run=None):
    """One record per detector of a visit.  Default: the per-visit zip under $FORWARD_DATA_DIR (fppaths.rubin_visit_zip), each CCD
    found by the byte offset in the night's index.ecsv; only the headers and the JSON tree of each member are read here.
    Each record gets our WCS (fp_wcs.CcdWcs) from the solution of the visit in the calibration run `run` or, if that run has none, the
    default run; a CCD without a static solution is left out.  imgdir: a directory of loose visit_image_LSSTCam_<band>_<visit>_<det>.fits files instead."""
    key = (int(visit), imgdir, run)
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
    from legacypipe.forward import fp_wcs, bad_images
    w_ = bad_images.why('lsst', visit); b_ = bad_images.bad_ccds('lsst', visit)          # raw manifests and the list of bad DP2 images
    if w_: raise RuntimeError('visit %s is not to be used: %s' % (visit, w_))
    if b_: print('visit %s: detectors not used (bad_images): %s' % (visit, ', '.join(sorted(b_))), flush=True); out = [c for c in out if c.ccdname not in b_]
    S = fp_wcs.ExposureSolution(fp_wcs.find_solution('lsst', visit, run)); W = S.ccd_wcs({c.ccdname: (c.width, c.height) for c in out})
    miss = [c.ccdname for c in out if c.ccdname not in W]; out = [c for c in out if c.ccdname in W]
    for c in out: c.wcs = W[c.ccdname]; c.ra, c.dec = c.wcs.pixelxy2radec(0.5 * (c.width + 1.), 0.5 * (c.height + 1.))
    print('WCS of %d CCDs from our static model and exposure solution (%s; %s); largest residual of the per-CCD polynomials %.1e pixel%s' % (len(out), S.fn, os.path.basename(S.static_fn), max(c.wcs.residpix for c in out), '; no static solution, left out: %s' % ','.join(miss) if miss else ''), flush=True)
    _VISITS[key] = out
    return out

def load_image(ccd, refpsf=False):
    """dict: img [nanomaggy], iv [nanomaggy^-2] (0 on masked pixels), wcs (ours: fp_wcs.CcdWcs), psf (None, or with refpsf Rubin's PSF for comparison: PiffRef).  The whole per-CCD file
    is read into memory (from its byte range in the visit zip, or the loose file) and decoded by astropy: fitsio 1.3.0
    (legacypipe container) returns a constant for these compressed images."""
    import time; t0_ = time.time()
    if ccd.zipfn:
        with open(ccd.zipfn, 'rb') as f: f.seek(ccd.offset); data = f.read(ccd.size)
    else:
        with open(ccd.fn, 'rb') as f: data = f.read()
    t1_ = time.time(); s = rubin_svi.SVI(data=data); del data; t2_ = time.time()
    img = s.img / NJY_PER_NMGY; var = s.var / NJY_PER_NMGY ** 2; mk = s.mask
    if not np.nanstd(img[::50, ::50]) > 0: raise RuntimeError('image of %s read as a constant' % ccd.fn)
    if mk.ndim == 3: mk = mk[..., 0]
    bits = sum(1 << s.planes.index(p) for p in BADPL if p in s.planes)
    spike = (mk.astype(np.int64) & (1 << s.planes.index('SPIKE'))) != 0 if 'SPIKE' in s.planes else np.zeros(mk.shape, bool)          # good pixels, but no star centered on one is fitted (fp_psf6)
    bad = ((mk.astype(np.int64) & bits) != 0) | ~np.isfinite(img) | ~(var > 0)
    from legacypipe.forward import pixel_masks
    own = pixel_masks.zero_weight(ccd.expnum, ccd.ccdname)          # tracks of satellites, bars of stray light
    if own is not None: bad |= own
    iv = np.where(bad, 0., 1. / np.where(var > 0, var, 1.)); img = np.where(np.isfinite(img), img, 0.)
    H, W = img.shape; del s.img, s.var, s.mask
    return dict(img=img, iv=iv, spike=spike, wcs=ccd.wcs, psf=PiffRef(s) if refpsf else None, H=H, W=W, tread=t1_ - t0_, tdecode=t2_ - t1_)          # tread, tdecode: seconds to read the bytes and to decode the planes

def quick_fwhm(visit, imgdir=None, ccd_list=None, run=None, nccd=6):
    """(FWHM [arcsec], number of stars): full width at half maximum of the mean star image of the visit, measured on the pixels of
    a few CCDs spread over the focal plane (Gaia stars 16 < G < 18.5 at their epoch positions through our WCS, each re-centered on
    its own light; median radial profile per unit flux), as fp_psf6.quick_fwhm does for DECam.  Used only to scale the small-scale
    PSF map and the stamps with the seeing."""
    from legacypipe.survey import radec_at_mjd
    from legacypipe.gaiacat import GaiaCatalog
    from scipy.spatial import cKDTree
    cc = visit_ccds(visit, imgdir, run)
    if ccd_list: cc = [c for c in cc if c.ccdname in ccd_list.split(',')]
    rr, vv, nst = [], [], 0; h = 13; py, px = np.mgrid[-h:h + 1, -h:h + 1]
    for i in np.unique(np.linspace(0, len(cc) - 1, min(nccd, len(cc))).round().astype(int)):
        c = cc[int(i)]; L = load_image(c); img, iv, H, W = L['img'], L['iv'], L['H'], L['W']; g = GaiaCatalog().get_catalog_radec_box(*c.wcs.radec_box()); ep = g.ref_epoch.astype(float); ep[ep == 0] = 2017.5
        ra, dec = radec_at_mjd(g.ra, g.dec, ep, np.nan_to_num(g.pmra), np.nan_to_num(g.pmdec), np.nan_to_num(g.parallax), c.mjd_tai_mid); ok, x, y = c.wcs.radec2pixelxy(ra, dec); G = g.phot_g_mean_mag[ok]; x = x[ok] - 1.; y = y[ok] - 1.
        if not len(x): continue
        tree = cKDTree(np.c_[x, y])
        for j in np.flatnonzero((G > 16.) & (G < 18.5) & (x > h + 3) & (x < W - h - 4) & (y > h + 3) & (y < H - h - 4)):
            if len(tree.query_ball_point([x[j], y[j]], 33.)) > 1: continue
            ix, iy = int(round(x[j])), int(round(y[j])); sl = (slice(iy - h, iy + h + 1), slice(ix - h, ix + h + 1))
            if np.any(iv[sl] <= 0): continue
            d = img[sl]; cx, cy = x[j] - ix, y[j] - iy
            for _ in range(5):                                       # Gaussian-weighted centroid
                q = np.maximum(d, 0.) * np.exp(-0.5 * ((px - cx) ** 2 + (py - cy) ** 2) / 2.5 ** 2); t = q.sum()
                if not t > 0: break
                cx, cy = 2. * (q * px).sum() / t - cx, 2. * (q * py).sum() / t - cy
            if not np.hypot(cx - (x[j] - ix), cy - (y[j] - iy)) < 2.: continue
            r = np.hypot(px - cx, py - cy) * PIX; f = d[r < 2.36].sum()
            if not f > 0: continue
            m = r < 2.1; rr.append(r[m]); vv.append(d[m] / f); nst += 1
    if nst < 20: return np.nan, nst
    rr = np.concatenate(rr); vv = np.concatenate(vv); e = np.arange(0., 2.11, 0.05); rc = 0.5 * (e[:-1] + e[1:])
    prof = np.array([np.median(vv[(rr >= lo) & (rr < hi)]) if np.any((rr >= lo) & (rr < hi)) else np.nan for lo, hi in zip(e[:-1], e[1:])])
    inner = (rc < 0.25) & np.isfinite(prof); c1, c0 = np.polyfit(rc[inner] ** 2, prof[inner], 1); below = np.flatnonzero(np.isfinite(prof) & (prof < 0.5 * c0))
    if not len(below) or below[0] == 0: return np.nan, nst
    k = below[0]; return float(2. * (rc[k - 1] + (prof[k - 1] - 0.5 * c0) / (prof[k - 1] - prof[k]) * (rc[k] - rc[k - 1]))), nst
