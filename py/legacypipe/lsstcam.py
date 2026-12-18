import io
import os
import numpy as np
from legacypipe.image import LegacySurveyImage
from legacypipe.bits import DQ_BITS

'''
Rubin Observatory LSSTCam single-visit images (Data Preview 2 "visit_image").

The pixels are read from the per-visit zip of the per-CCD FITS files (one stored
member per CCD; byte offset and size from the image-calibration file of the
visit), and everything else comes from our own calibration files in the run
directory $FORWARD_CALIB_DIR/lsstcam/<run> ($LEGACYPIPE_FORWARD_RUN=lsstcam=<run>):

  imcal/<night>/imcal-<visit>.fits    where the pixels are, the flux scale, electrons
                                      per image unit, mask bits (legacypipe.forward.fpcalib.ImCal)
  psf/<night>/psf-<visit>.fits        focal-plane PSF model
  astrom/<night>/astrom-<visit>.fits  astrometry on top of the image-header WCS

Nothing of Rubin's own PSF model or aperture corrections is used.  The images are
sky-subtracted and in nJy; the VARIANCE plane includes the Poisson noise of the
sources, which is taken out again here (VARIANCE - image / electrons per nJy).

The compressed image planes are decoded with astropy: fitsio 1.3 returns a
constant for them.
'''

class _AstropyHdu(object):
    '''One HDU read with astropy, with the few fitsio.hdu methods legacypipe uses.'''
    def __init__(self, hdu):
        self.hdu = hdu
    @staticmethod
    def _native(a):
        a = np.asarray(a)
        if a.dtype.byteorder not in ('=', '|'):
            a = a.astype(a.dtype.newbyteorder('='))
        return np.ascontiguousarray(a)
    def read(self, **kwargs):
        return self._native(self.hdu.data)
    def __getitem__(self, slc):
        return self._native(self.hdu.section[slc])
    def read_header(self, **kwargs):
        import fitsio
        hdr = fitsio.FITSHDR()
        for c in self.hdu.header.cards:
            if c.keyword in ('', 'COMMENT', 'HISTORY') or len(c.keyword) > 8:
                continue
            try:
                hdr.add_record(dict(name=c.keyword, value=c.value, comment=c.comment))
            except Exception:
                pass
        return hdr
    def get_info(self):
        return dict(dims=list(self.hdu.shape), hdunum=0)

class _AstropyFits(object):
    def __init__(self, data):
        from astropy.io import fits
        self.hdus = fits.open(io.BytesIO(data))
    def __len__(self):
        return len(self.hdus)
    def __getitem__(self, i):
        return _AstropyHdu(self.hdus[i])

class LsstCamImage(LegacySurveyImage):
    def __init__(self, survey, ccd, image_fn=None, image_hdu=0, **kwargs):
        if ccd is not None:
            ccd.plver = 'xxx'
            ccd.procdate = 'xxx'
            ccd.plprocid = 'xxx'
        self._lsstfits = None
        super().__init__(survey, ccd, image_fn=image_fn, image_hdu=image_hdu, **kwargs)
        # HDUs of the per-CCD file: IMAGE, MASK, VARIANCE
        self.hdu = 1
        self.dq_hdu = 2
        self.wt_hdu = 3
        # sky is subtracted and the PSF is ours: no SourceExtractor / PsfEx / sky calibration files
        self.sefn = None
        self.psffn = None
        self.skyfn = None
        self.merged_psffn = None
        self.merged_skyfn = None
        self.old_merged_skyfns = []
        self.old_merged_psffns = []
        self.old_single_psffn = None
        self.old_single_skyfn = None
        cal = self.imcal()
        # the image paths of the imcal file are relative to the directory named
        # by the environment variable in its IMGROOT keyword
        rootvar = str(cal.h.get('IMGROOT', 'FORWARD_DATA_DIR')).strip()
        root = os.environ.get(rootvar)
        if not root:
            raise RuntimeError('LSSTCam images: environment variable %s is not set' % rootvar)
        row = cal.row(self.ccdname)
        self.imgfn = os.path.join(root, str(row['IMGPATH']).strip())
        self.dqfn = self.imgfn
        self.wtfn = self.imgfn
        self._member = (int(row['OFFSET']), int(row['SIZE']))
        self.print_imgpath = '/'.join(self.imgfn.split('/')[-3:]) + ' ' + self.ccdname

    def imcal(self):
        from legacypipe.forward.fpcalib import get_imcal
        cal = get_imcal(self.expnum)
        if cal is None:
            raise RuntimeError('No image-calibration file (imcal) for LSSTCam visit %i in the run directories of $LEGACYPIPE_FORWARD_RUN' % self.expnum)
        return cal

    def __getstate__(self):
        d = super().__getstate__()
        d['_lsstfits'] = None
        return d

    @classmethod
    def get_nominal_pixscale(cls):
        return 0.2

    def set_ccdzpt(self, ccdzpt):
        # the CCDs table holds 22.5 - 2.5 log10(nanomaggies per image unit): no exposure time
        self.ccdzpt = ccdzpt

    def compute_filenames(self):
        self.dqfn = self.imgfn
        self.wtfn = self.imgfn

    def get_extension_list(self, debug=False):
        return [1,]

    def has_astrometric_calibration(self, ccd):
        return True

    def validate_version(self, *args, **kwargs):
        return True

    def check_image_header(self, imghdr):
        pass

    def get_fwhm(self, primhdr, imghdr):
        return self.fwhm

    def read_image_fits(self):
        if self._lsstfits is None:
            off, size = self._member
            with open(self.imgfn, 'rb') as f:
                f.seek(off)
                self._lsstfits = _AstropyFits(f.read(size))
        return self._lsstfits

    def _read_fits(self, fn, hdu, slc=None, header=None, fitsobj=None, **kwargs):
        f = self.read_image_fits()[hdu]
        img = f[slc] if slc is not None else f.read()
        if header:
            return img, f.read_header()
        return img

    def read_image(self, header=False, **kwargs):
        r = super().read_image(header=header, **kwargs)
        img = r[0] if header else r
        img = img.astype(np.float32)
        img[np.logical_not(np.isfinite(img))] = 0.
        return (img, r[1]) if header else img

    def remap_dq(self, dq, header, slc):
        '''Rubin mask bits -> legacypipe DQ bits, for the bits the imcal file marks REJECT.'''
        cal = self.imcal()
        new_dq = np.zeros(dq.shape, np.int16)
        names = dict(SATURATED='satur', INTERPOLATED='interp', COSMIC_RAY='cr')
        dq = dq.astype(np.int64)
        for bit, name in cal.reject_bits():
            new_dq |= (DQ_BITS[names.get(name, 'badpix')] * ((dq & (1 << bit)) != 0)).astype(np.int16)
        return new_dq

    def read_invvar(self, clip=True, clipThresh=0.1, dq=None, slc=None, **kwargs):
        '''Inverse variance without the Poisson noise of the sources [1 / image unit^2].'''
        v = self._read_fits(self.wtfn, self.wt_hdu, slc=slc).astype(np.float64)
        img = self._read_fits(self.imgfn, self.hdu, slc=slc).astype(np.float64)
        if slc is None:
            y0, x0 = 0, 0
        else:
            y0, x0 = slc[0].start or 0, slc[1].start or 0
        h, w = v.shape
        e = self.imcal().map_on_grid('ELECMAP', self.ccdname, x0, w, y0, h) * float(self.imcal().row(self.ccdname)['ELECPERUNIT'])
        vs = v - img / e
        ok = np.isfinite(vs) & np.isfinite(v) & (v > 0)
        med = np.median(vs[ok]) if np.any(ok) else 0.
        iv = np.zeros(v.shape, np.float32)
        ok &= (vs > 0.25 * med)
        iv[ok] = 1. / vs[ok]
        if dq is not None:
            iv[dq != 0] = 0.
        return iv

    def get_wcs(self, hdr=None):
        '''The TAN-SIP WCS of the image header (the FITS approximation of Rubin's WCS); our astrometry
        (legacypipe.forward.fpcalib.FpAstromCorr) is applied on top of it in get_tractor_wcs.'''
        from astrometry.util.util import Sip
        from astropy.io import fits
        from legacypipe.survey import create_temp
        h = self.read_image_fits().hdus[self.hdu].header
        out = fits.Header()
        for c in h.cards:
            k = c.keyword
            if k.startswith(('CTYPE', 'CRVAL', 'CRPIX', 'CD1_', 'CD2_', 'A_', 'B_', 'AP_', 'BP_', 'CUNIT', 'RADESYS', 'EQUINOX')) and not k.endswith('A'):
                out[k] = c.value
        if not 'CD1_1' in out:
            # PC matrix x CDELT in place of the CD matrix
            for i in (1, 2):
                for j in (1, 2):
                    out['CD%i_%i' % (i, j)] = float(h['PC%i_%i' % (i, j)]) * float(h.get('CDELT%i' % i, 1.))
        out['IMAGEW'] = int(self.width)
        out['IMAGEH'] = int(self.height)
        fn = create_temp(suffix='.fits')
        fits.PrimaryHDU(header=out).writeto(fn, overwrite=True)
        wcs = Sip(fn, 0)
        os.remove(fn)
        if wcs.ap_order == 0:
            # the header has only the forward polynomials: fit the inverse ones (sky -> pixel) on a grid over the CCD
            from astrometry.util.util import sip_compute_inverse_polynomials
            wcs.ap_order = wcs.bp_order = wcs.a_order + 1
            sip_compute_inverse_polynomials(wcs, 40, 40, 1, int(self.width), 1, int(self.height))
        wcs.version = ''
        wcs.plver = ''
        return wcs

    def read_sky_model(self, **kwargs):
        from tractor import ConstantSky
        return ConstantSky(0.)

    def get_sky_template(self, **kwargs):
        return None

    def read_psf_model(self, x0, y0, gaussPsf=False, pixPsf=False, hybridPsf=False,
                       normalizePsf=False, old_calibs_ok=False, psf_sigma=1., w=0, h=0):
        assert(gaussPsf or pixPsf or hybridPsf)
        if gaussPsf:
            from tractor import GaussianMixturePSF
            v = psf_sigma**2
            psf = GaussianMixturePSF(1., 0., 0., v, v, 0.)
            psf.version = '0'
            psf.plver = ''
            return psf
        from legacypipe.forward.fpcalib import get_fp_psf
        psf = get_fp_psf(self.expnum, self.ccdname, normalizePsf=normalizePsf, w=self.width, h=self.height)
        if psf is None:
            raise RuntimeError('No focal-plane PSF for LSSTCam visit %i %s in the run directories of $LEGACYPIPE_FORWARD_RUN' % (self.expnum, self.ccdname))
        psf.version = 'fpcalib'
        psf.plver = ''
        psf.procdate = ''
        psf.plprocid = ''
        psf.datasum = ''
        psf.header = None
        psf.fwhm = self.fwhm
        psf.shift(x0, y0)
        if hybridPsf:
            from tractor.psf import HybridPixelizedPSF, NCircularGaussianPSF
            psf = HybridPixelizedPSF(psf, cx=w/2., cy=h/2.,
                                     gauss=NCircularGaussianPSF([psf.fwhm / 2.35], [1.]))
        return psf

    def estimate_sky(self, img, invvar, dq, primhdr, imghdr):
        row = self.imcal().row(self.ccdname)
        return 0., float(row['SKYLEVEL']), float(row['SKYRMS'])
