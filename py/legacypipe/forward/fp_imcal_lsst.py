"""Image-calibration file of a Rubin LSSTCam visit (DP2 visit images): everything Tractor needs about the pixels besides the
PSF and the astrometry.  One FITS file per visit, $FORWARD_CALIB_DIR/lsstcam/<run>/imcal/<night>/imcal-<visit>.fits, HDUs by name:
  primary     exposure: times, pointing, weather, the unit of the pixels, the flux-scale convention (CAPER)
  CCDS        one row per CCD: where the pixels are, nanomaggies per image unit, electrons per image unit, sky, noise, seeing
  AMPS        one row per amplifier: pixel box, gain, read noise, saturation
  FLUXMAP     cube (CCD, y, x): flux scale across each CCD relative to CCDS.FLUXSCALE  (1 for these calibrated images)
  ELECMAP     cube: electrons per image unit across each CCD relative to CCDS.ELECPERUNIT
  SKYMAP      cube: the sky that was subtracted from the pixels [image unit]
  MASKBITS    bit, name, description, whether Tractor rejects the pixel
  PROCESSING  detector steps already applied to the pixels
  FILES       role and path of the related files (relative to $FORWARD_DATA_DIR or $FORWARD_CALIB_DIR)
Maps: plane i belongs to row i of CCDS; each map HDU has BINNING = B pixels; bin j of an axis is centered on pixel
min(B j + (B-1)/2, n-1); bilinear interpolation between bin centers, constant beyond the outer centers.
A CCD of NX x NY pixels uses the first ceil(NX / B) x ceil(NY / B) bins of its plane (planes are padded to the largest CCD).
Flux convention (as for DECam in legacypipe): a star's flux within 3.5 arcsec radius is its calibrated flux.  Rubin's nJy scale
makes the flux within 12 pixels (2.4 arcsec) the calibrated flux, so nanomaggy = nJy / (3631 CAPER), CAPER = flux(3.5")/flux(2.4")
of bright stars of the visit, from Rubin's catalog apertures (dp2_visit_apcorr.py).
Noise: the VARIANCE plane holds sky + read noise + source Poisson noise; without the sources: VARIANCE - image / (electrons
per image unit) [image unit^2].
usage: python -m legacypipe.forward.fp_imcal_lsst APSRCDIR VISIT [VISIT ...] [--run dp2-v1] [--check]"""
import sys, os, io, json, numpy as np
from legacypipe.forward import fppaths, rubin_svi
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial.chebyshev import chebval2d
from scipy.interpolate import RectBivariateSpline
from legacypipe.forward import provenance; provenance.begin()
args = [a for a in sys.argv[1:] if not a.startswith('--')]; run = sys.argv[sys.argv.index('--run') + 1] if '--run' in sys.argv else 'dp2-v1'
if '--run' in sys.argv: args.remove(run)
apdir, visits = args[0], [int(v) for v in args[1:]]; check = '--check' in sys.argv; os.umask(0o027)
BS, BE = 64, 128; REJECT = rubin_svi.REJECT_PLANES          # mask planes with zero weight
def cheb(o, X, Y):
    """Chebyshev field at pixel (X, Y): coefficient [i][j] multiplies T_i(y') T_j(x'), the box of the CCD scaled to [-1, 1]."""
    c = np.array(o['coefficients']['data'], float); b = o['bounds']; x0, x1, y0, y1 = b['x']['start'], b['x']['stop'], b['y']['start'], b['y']['stop']
    return chebval2d((2. * Y - (y0 + y1 - 1)) / (y1 - y0), (2. * X - (x0 + x1 - 1)) / (x1 - x0), c)
def field(fld, X, Y, H):
    """A field of the JSON tree (CHEBYSHEV, SPLINE on a grid of nodes, or PRODUCT / SUM of fields) at pixel (X, Y)."""
    t = fld['field_type']
    if t == 'CHEBYSHEV': return cheb(fld, X, Y)
    if t in ('PRODUCT', 'SUM'):
        parts = [field(o, X, Y, H) for o in fld['operands']]; return np.prod(parts, axis=0) if t == 'PRODUCT' else np.sum(parts, axis=0)
    if t == 'SPLINE':
        src = fld['data']['source'].split(':', 1)[1].split(','); d = np.asarray(H[(src[0], int(src[1]) if len(src) > 1 else 1)].data, float)
        yn, xn = np.array(fld['y']['data'], float), np.array(fld['x']['data'], float); S = RectBivariateSpline(yn, xn, d, kx=min(3, len(xn) - 1), ky=min(3, len(yn) - 1))
        return S.ev(np.clip(Y, yn[0], yn[-1]), np.clip(X, xn[0], xn[-1]))
    raise ValueError('field type ' + t)
def tail(f, off):
    """Primary header, JSON tree and the small HDUs after the pixel planes of one CCD file inside the zip, without the pixels."""
    f.seek(off); h0 = fits.Header.fromfile(f); n0 = f.tell() - off; h1 = fits.Header.fromfile(f); f.seek(off); prim = f.read(n0)      # h1: header of the IMAGE HDU (WCS)
    f.seek(off + int(h0['INDXADDR'])); ix = fits.open(io.BytesIO(prim + f.read(int(h0['INDXSIZE']))))[1].data
    a0 = min(int(r['HDRADDR']) for r in ix if str(r['EXTNAME']).startswith('BACKGROUNDS') or str(r['EXTNAME']) == 'JSON'); f.seek(off + a0)
    H = fits.open(io.BytesIO(prim + f.read(int(h0['INDXADDR']) - a0))); return h0, H, rubin_svi.read_meta(f, off)[2], h1
def bins(n, b): return np.minimum(b * np.arange(int(np.ceil(n / b))) + (b - 1) / 2., n - 1.)
def med(a): return float(np.median(a)) if len(a) else np.nan
for v in visits:
    provenance.item()
    z = fppaths.rubin_visit_zip(v); night = fppaths.night_of('lsst', v); mem = fppaths.rubin_members(z); nc = len(mem); rel = z[z.index('/lsstcam/') + 1:]
    A = Table.read('%s/apsrc-%d.ecsv' % (apdir, v)); g = lambda c: np.ma.filled(np.ma.asarray(A[c], float), np.nan)
    a12, a17, a25, ain, ext, ax, ay, adet = g('ap12Flux'), g('ap17Flux'), g('ap25Flux'), g('apFlux_12_0_instFlux'), g('extendedness'), g('x'), g('y'), np.asarray(A['detector'])
    star = (ext == 0) & np.isfinite(a12 * a17 * a25) & (a12 > 0); r17 = a17 / a12; r25 = a25 / a17; star &= (np.abs(r17 - med(r17[star])) < 0.03) & (np.abs(r25 - med(r25[star])) < 0.03)
    cap = lambda m: med(r17[m]) * (1. + 0.09 * (med(r25[m]) - 1.))       # 17 -> 17.5 pixels: 9% of the growth from 17 to 25 pixels (wing falling as r^-3.1)
    CAPER = cap(star); csig = 1.4826 * med(np.abs(r17[star] - med(r17[star])))
    rows, amps, emap, smap, chk = [], [], [], [], []; D0 = None
    with open(z, 'rb') as f:
        for name, det, off, size in mem:
            h0, H, D, h1 = tail(f, int(off)); D0 = D0 or D; cdm = [float(h1['PC%d_%d' % (i, j)]) * float(h1.get('CDELT%d' % i, 1.)) for i in (1, 2) for j in (1, 2)]; nx, ny = D['image']['data']['value']['shape'][1], D['image']['data']['value']['shape'][0]; ss = D['summary_stats']; dnum = int(D['obs_info']['detector_num'])
            X, Y = np.meshgrid(bins(nx, BS), bins(ny, BS)); S = field(D['photometric_scaling'], X, Y, H); XE, YE = np.meshgrid(bins(nx, BE), bins(ny, BE)); S0 = float(field(D['photometric_scaling'], np.array((nx - 1) / 2.), np.array((ny - 1) / 2.), H))
            bg = D['backgrounds']; sky_e = field(bg['fields'][bg['subtracted']], X, Y, H); emap.append(S0 / field(D['photometric_scaling'], XE, YE, H)); smap.append(sky_e * S)
            m = star & (adet == dnum) & np.isfinite(ain) & (ain > 0)
            if m.sum() >= 5: chk.append(med(a12[m] / ain[m] / field(D['photometric_scaling'], ax[m], ay[m], H)))
            g_ = lambda k: float(ss[k]) if ss.get(k) is not None else np.nan; sky, mv = g_('skyBg'), g_('meanVar'); am = D['detector']['amplifiers']; mc = adet == dnum
            rows.append((str(det), dnum, nx, ny, str(D['detector']['attributes'].get('physical_type', '')), rel, str(name), int(off), int(size), 1. / (3631. * CAPER), 1. / S0, sky, sky * S0, g_('skyNoise') * S0, mv,
                         float(np.sqrt(max(mv - sky, 0.))), float(min(a['nominal_calibrations']['saturation'] for a in am)) * S0, 2.3548 * g_('psfSigma') * g_('pixelScale'), g_('pixelScale'), g_('ra'), g_('dec'), g_('zeroPoint'),
                         int(ss.get('nPsfStar') or 0), cap(star & mc) if (star & mc).sum() >= 5 else np.nan, int((star & mc).sum()), float(h1['CRPIX1']), float(h1['CRPIX2']), float(h1['CRVAL1']), float(h1['CRVAL2'])) + tuple(cdm))
            for a in am:
                c = a['nominal_calibrations']; b = a['bbox']; amps.append((str(det), str(a['name']), b['x']['start'], b['x']['stop'], b['y']['start'], b['y']['stop'], str(a['readout_corner']), float(c['gain']), float(c['read_noise']), float(c['saturation'])))
    C = Table(rows=rows, names=['CCDNAME', 'DETECTOR', 'NX', 'NY', 'PHYSTYPE', 'IMGPATH', 'MEMBER', 'OFFSET', 'SIZE', 'FLUXSCALE', 'ELECPERUNIT', 'SKY_E', 'SKYLEVEL', 'SKYRMS', 'MEANVAR_E', 'RDNOISE', 'SATURATE', 'FWHM', 'PIXSCALE', 'RA', 'DEC', 'ZPT_E', 'NPSFSTAR', 'CAPER_CCD', 'NCAPER', 'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'])
    for k, u in (('OFFSET', 'byte'), ('SIZE', 'byte'), ('FLUXSCALE', 'nanomaggy / nJy'), ('ELECPERUNIT', 'electron / nJy'), ('SKY_E', 'electron'), ('SKYLEVEL', 'nJy'), ('SKYRMS', 'nJy'), ('MEANVAR_E', 'electron2'), ('RDNOISE', 'electron'), ('SATURATE', 'nJy'), ('FWHM', 'arcsec'),
                 ('PIXSCALE', 'arcsec'), ('CRPIX1', 'pixel'), ('CRPIX2', 'pixel'), ('CRVAL1', 'deg'), ('CRVAL2', 'deg'), ('CD1_1', 'deg / pixel'), ('CD1_2', 'deg / pixel'), ('CD2_1', 'deg / pixel'), ('CD2_2', 'deg / pixel'), ('RA', 'deg'), ('DEC', 'deg'), ('ZPT_E', 'mag')): C[k].unit = u
    C['IMGHDU'] = 'IMAGE'; C['DQPATH'] = C['IMGPATH']; C['DQHDU'] = 'MASK'; C['WTPATH'] = C['IMGPATH']; C['WTHDU'] = 'VARIANCE'      # the three planes: file (relative to IMGROOT) and HDU name
    Am = Table(rows=amps, names=['CCDNAME', 'AMPNAME', 'X0', 'X1', 'Y0', 'Y1', 'CORNER', 'GAIN', 'RDNOISE', 'SATURATE']); Am['GAIN'].unit = 'electron / adu'; Am['RDNOISE'].unit = 'electron'; Am['SATURATE'].unit = 'adu'
    for k in ('X0', 'X1', 'Y0', 'Y1'): Am[k].unit = 'pixel'
    planes = D0['mask']['planes']; M = Table(rows=[(i, p['name'], p.get('description', ''), p['name'] in REJECT) for i, p in enumerate(planes)], names=['BIT', 'NAME', 'DESCRIPTION', 'REJECT'])
    doc = 'Rubin DP1/DP2 documentation of instrument signature removal; the visit image does not record the steps'
    P = Table(rows=[('overscan and bias', 'T', doc), ('linearity', 'T', doc), ('crosstalk', 'T', 'pixels flagged CROSSTALK were corrected'), ('dark', 'T', doc), ('brighter-fatter', 'T', doc + '; not verified by us'),
                    ('flat field', 'T', doc), ('illumination correction', 'U', 'not established'), ('fringe', 'U', 'not established'), ('defect interpolation', 'T', 'pixels flagged INTERPOLATED'), ('cosmic-ray interpolation', 'T', 'pixels flagged COSMIC_RAY'),
                    ('sky subtraction', 'T', 'the %s background of the visit image; in SKYMAP' % bg['subtracted']), ('photometric scaling', 'T', 'pixels are in nJy; ELECPERUNIT and ELECMAP give electrons')], names=['STEP', 'APPLIED', 'NOTE'])
    cd = fppaths.CAMDIR['lsst']; F = Table(rows=[('image', 'FORWARD_DATA_DIR', rel), ('psf', 'FORWARD_CALIB_DIR', '%s/%s/psf/%d/psf-%d.fits' % (cd, run, night, v)), ('astrom', 'FORWARD_CALIB_DIR', '%s/%s/astrom/%d/astrom-%d.fits' % (cd, run, night, v)),
                                                  ('static_map', 'FORWARD_CALIB_DIR', '%s/dp2-v1/wcsmap/%d/wcsmap-%d.fits' % (cd, night, v))], names=['ROLE', 'ROOT', 'PATH'])
    o = D0['obs_info']; jd = lambda t: (t[0] - 2400000.5) + t[1]; mb, me = jd(o['datetime_begin']), jd(o['datetime_end']); p = fits.PrimaryHDU(); h = p.header
    for k, val, com in (('INSTRUME', 'LSSTCam', ''), ('EXPNUM', v, 'visit'), ('NIGHT', night, 'YYYYMMDD the night starts'), ('BAND', str(D0['band']), ''), ('FILTER', str(o['physical_filter']), 'physical filter'), ('INPUT', 'dp2 visit_image', 'what the pixels are'),
                        ('IMGUNIT', 'nJy', 'unit of the pixels'), ('IMGROOT', 'FORWARD_DATA_DIR', 'environment variable IMGPATH etc. are relative to'), ('WTKIND', 'variance', 'the weight plane holds: variance or invvar'), ('MASKKIND', 'bits', 'mask plane: bits (MASKBITS.BIT = bit number) or codes'), ('TIMESYS', 'TAI', 'time scale of MJD-BEG and MJD-MID'), ('MJD-BEG', mb, '[d] start of the exposure'), ('MJD-MID', 0.5 * (mb + me), '[d] middle of the exposure'), ('EXPTIME', float(o['exposure_time']), '[s]'),
                        ('AIRMASS', float(o['boresight_airmass']), 'at the boresight'), ('ROTANGLE', float(o['boresight_rotation_angle']), '[deg] camera rotation on the sky'), ('AZ', float(o['altaz_begin'][0]), '[deg] at the start'),
                        ('ALT', float(o['altaz_begin'][1]), '[deg] at the start'), ('RA_BORE', float(o['tracking_radec'][0]), '[deg]'), ('DEC_BORE', float(o['tracking_radec'][1]), '[deg]'), ('PRESSURE', float(o['pressure']), '[hPa]'),
                        ('TEMP', float(o['temperature']), '[K]'), ('HUMIDITY', float(o['relative_humidity']), '[percent]'), ('NCCD', nc, 'CCDs with a visit image'), ('CAPER', CAPER, 'flux(3.5 arcsec) / flux(2.4 arcsec) of bright stars'),
                        ('CAPERSIG', csig, 'star-to-star scatter of the 17/12 pixel ratio'), ('NCAPER', int(star.sum()), 'stars used for CAPER'), ('FLUXCONV', 'aperture 3.5 arcsec radius', 'a star has its calibrated flux within this'),
                        ('ZPREF', 'Rubin DP2 nJy scale', 'source of the absolute calibration'), ('VARSRC', True, 'VARIANCE plane includes source Poisson noise'), ('SKYSUB', str(bg['subtracted']), 'background model subtracted from the pixels'),
                        ('SCALCHK', med(np.array(chk)) if chk else np.nan, 'catalog nJy/electron over our scaling field, median'), ('RUBINRUN', str(D0['butler_info']['dataset']['run'])[-68:], 'end of the Butler run name')): h[k] = (val, com)
    h['COMMENT'] = 'Image calibration of one exposure (fp_imcal_lsst.py).  HDUs are found by name; plane i of a map is row i of CCDS.'
    def cube(name, a, unit, com, b):
        ny_, nx_ = max(np.shape(x)[0] for x in a), max(np.shape(x)[1] for x in a); a = [np.pad(x, ((0, ny_ - np.shape(x)[0]), (0, nx_ - np.shape(x)[1])), mode='edge') for x in a]   # CCDs of different sizes: padded to the largest
        hd = fits.ImageHDU(np.asarray(a, np.float32), name=name); hd.header['BINNING'] = (b, '[pixel] bin size; bin j centered on min(B j + (B-1)/2, n-1)'); hd.header['BUNIT'] = unit; hd.header['COMMENT'] = com; return hd
    def tab(t, name, com):
        hd = fits.table_to_hdu(t); hd.name = name; hd.header['COMMENT'] = com; return hd
    hl = [p, tab(C, 'CCDS', 'One row per CCD.  nanomaggy = pixel x FLUXSCALE x FLUXMAP; electrons = pixel x ELECPERUNIT x ELECMAP.'), tab(Am, 'AMPS', 'One row per amplifier; pixel boxes in the assembled image, X1 and Y1 exclusive; nominal values.'),
          cube('FLUXMAP', np.ones((nc, 1, 1)), '', 'Flux scale relative to CCDS.FLUXSCALE: 1 everywhere (pixels are calibrated).', b=8192),
          cube('ELECMAP', emap, '', 'Electrons per image unit relative to CCDS.ELECPERUNIT.', BE), cube('SKYMAP', smap, 'nJy', 'Sky subtracted from the pixels (Rubin background %s).' % bg['subtracted'], BS),
          tab(M, 'MASKBITS', 'Bits of the MASK plane; REJECT: Tractor gives the pixel zero weight.'), tab(P, 'PROCESSING', 'APPLIED: T already applied to the pixels, F not applied, U not established.'),
          tab(F, 'FILES', 'PATH is relative to the directory named by the environment variable ROOT.')]
    out = fppaths.product('lsst', run, 'imcal', v, night, mkdir=True); fits.HDUList(hl).writeto(out, overwrite=True); provenance.stamp(out); os.chmod(out, 0o640)
    print('%d %s: %d CCDs, CAPER %.4f (%d stars, scatter %.4f), catalog/our scaling %.5f, seeing %.2f", sky %.0f e-, %.1f MB -> %s' % (v, D0['band'], nc, CAPER, star.sum(), csig, h['SCALCHK'], np.nanmedian(C['FWHM']), np.nanmedian(C['SKY_E']), os.path.getsize(out) / 1e6, out.split('calib/')[1]), flush=True)
    if check:
        r = np.array(chk); print('  per-CCD catalog/our scaling: min %.5f max %.5f rms %.5f over %d CCDs' % (r.min(), r.max(), r.std(), len(r)))
        e = np.concatenate([x.ravel() for x in emap]); print('  ELECMAP range %.4f-%.4f; SKYMAP median %.1f nJy, within-CCD rms (median over CCDs) %.2f nJy; per-CCD CAPER rms %.4f' % (e.min(), e.max(), np.median(np.concatenate([x.ravel() for x in smap])), np.median([x.std() for x in smap]), np.nanstd(C['CAPER_CCD'])))
        from scipy.interpolate import RegularGridInterpolator
        with open(z, 'rb') as f:
            for name, det, off, size in mem[::40]:
                h0, H, D, h1 = tail(f, int(off)); nx, ny = D['image']['data']['value']['shape'][1], D['image']['data']['value']['shape'][0]; bg = D['backgrounds']
                XX, YY = np.meshgrid(np.arange(0, nx, 3.), np.arange(5, ny, 97.)); F = lambda X, Y: field(bg['fields'][bg['subtracted']], X, Y, H) * field(D['photometric_scaling'], X, Y, H); full = F(XX, YY); o = []
                for b in (32, 64, 128):
                    xb, yb = bins(nx, b), bins(ny, b); G = F(*np.meshgrid(xb, yb)); it = RegularGridInterpolator((yb, xb), G, bounds_error=False, fill_value=None)
                    ap = it(np.stack([np.clip(YY, yb[0], yb[-1]).ravel(), np.clip(XX, xb[0], xb[-1]).ravel()], axis=-1)).reshape(full.shape); o.append('B=%d: rms %.3f max %.3f' % (b, (ap - full).std(), np.abs(ap - full).max()))
                alt = [k for k in bg['fields'] if k != bg['subtracted']][0]; d2 = field(bg['fields'][alt], XX, YY, H) * field(D['photometric_scaling'], XX, YY, H) - full
                print('  %s sky %.1f nJy, rms within the CCD %.2f; binned-map error [nJy]: %s; other background model (%s) minus this: mean %.2f rms %.2f nJy' % (det, full.mean(), full.std(), '; '.join(o), alt, d2.mean(), d2.std()))
print('IMCALDONE')
