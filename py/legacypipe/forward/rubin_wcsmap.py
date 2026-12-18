"""Rubin visit: the full WCS (AST mapping in the JSON tree of each CCD) relative to the header TAN-SIP WCS, as a map of
pixel shifts per detector, written to $FORWARD_CALIB_DIR/lsstcam/<run>/wcsmap/<night>/wcsmap-<visit>.fits in the format of the
static astrometric maps the focal-plane fit reads: one image HDU '<DETECTOR NAME>-<band>' per detector, NAXIS (2, NX, NY),
bins of BINNING pixels, component 0 = x shift, 1 = y shift [pixel], to ADD to the 0-indexed pixel position that the
header WCS gives for a sky position.  The difference is smooth (bilinear between bins of 64 pixels is good to 0.01 mas).
Reads only the headers and JSON tree of each CCD from the per-visit zip under $FORWARD_DATA_DIR.  Run under the LSST stack.
usage: python -m legacypipe.forward.rubin_wcsmap VISIT [RUN]        (RUN default dp2-v1)"""
import sys, os, numpy as np, astshim, warnings
from legacypipe.forward import fppaths, rubin_svi
from astropy.io import fits
from astropy.wcs import WCS
warnings.simplefilter('ignore')
visit = int(sys.argv[1]); run = sys.argv[2] if len(sys.argv) > 2 else fppaths.DEFAULT_RUN['lsst']; B = 32; os.umask(0o027)
zfn = fppaths.rubin_visit_zip(visit); hl = [fits.PrimaryHDU()]
with open(zfn, 'rb') as f:
    for name, det, off, size in fppaths.rubin_members(zfn):
        h0, h, D = rubin_svi.read_meta(f, off)
        cname = D['obs_info']['detector_unique_name']; band = D['band']
        fs = astshim.Channel(astshim.StringStream(D['sky_projection']['pixel_to_sky']['mappings'][0]['ast'])).read()
        w = WCS(h); ny, nx = int(h['ZNAXIS2']), int(h['ZNAXIS1'])
        cx = (B - 1) / 2. + B * np.arange(int(np.ceil(nx / B))); cy = (B - 1) / 2. + B * np.arange(int(np.ceil(ny / B)))
        CX, CY = np.meshgrid(np.minimum(cx, nx - 1.), np.minimum(cy, ny - 1.))            # bins past the edge take the edge value
        rd = np.degrees(fs.applyForward(np.array([CX.ravel(), CY.ravel()])))
        px, py = w.all_world2pix(rd[0], rd[1], 0, tolerance=1e-7, maxiter=50)             # where the header WCS puts what AST puts at the bin center
        M = np.stack([(CX.ravel() - px).reshape(CX.shape), (CY.ravel() - py).reshape(CX.shape)], axis=-1).astype(np.float32)
        hd = fits.ImageHDU(M, name='%s-%s' % (cname, band)); hd.header['BINNING'] = (B, '[pixel] bin size; bin i is centered on pixel B i + (B-1)/2')
        hd.header['BUNIT'] = 'pixel'; hd.header['DETECTOR'] = (D['obs_info']['detector_num'], 'LSSTCam detector number'); hd.header['VISIT'] = visit
        hd.header['RMS_X'] = (float(M[..., 0].std()), '[pixel] rms of the x shift'); hd.header['RMS_Y'] = (float(M[..., 1].std()), '[pixel] rms of the y shift')
        hl.append(hd)
hl[0].header['INSTRUME'] = 'LSSTCam'; hl[0].header['VISIT'] = visit; hl[0].header['SOURCE'] = (os.path.basename(zfn), 'images the WCS was read from')
hl[0].header['COMMENT'] = 'Full Rubin WCS (AST) minus header TAN-SIP, as pixel shifts to add to the header-WCS pixel (rubin_wcsmap.py).'
out = fppaths.product('lsst', run, 'wcsmap', visit, fppaths.night_of('lsst', visit), mkdir=True)
fits.HDUList(hl).writeto(out, overwrite=True); print('wrote', out, len(hl) - 1, 'detectors')
