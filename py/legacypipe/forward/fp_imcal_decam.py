"""Image-calibration file of a DECam exposure processed by the Community Pipeline (CP), in the same format as for Rubin
(fp_imcal_lsst.py; design document, tab "Data model"): $FORWARD_CALIB_DIR/decam/<run>/imcal/<night>/imcal-<expnum>.fits.
The pixels stay where they are (CP files, read in place): IMGROOT = FORWARD_CP_DIR, the environment variable that IMGPATH, WTPATH
and DQPATH are relative to.  Zero points, sizes and seeing are those of the DR11 CCDs table; gain, read noise and saturation
of the two amplifiers from the CP image headers; electrons per image unit and the sky from our PSF file of the exposure.
The CP zero points already use a 3.5 arcsec aperture: CAPER = 1.  The images are not sky-subtracted (SKYMAP is zero; the sky
level is in CCDS, the legacypipe sky model is a separate calibration).  Run in the legacypipe container.
usage: python -m legacypipe.forward.fp_imcal_decam EXPNUM [EXPNUM ...] [--run dr11-v1]"""
import sys, os, numpy as np, fitsio
from legacypipe.forward import fppaths
from astropy.io import fits
from astropy.table import Table
from legacypipe.survey import LegacySurveyData
from legacypipe.forward import provenance; provenance.begin()
run = sys.argv[sys.argv.index('--run') + 1] if '--run' in sys.argv else 'dr11-v1'; exps = [int(a) for a in sys.argv[1:] if a.isdigit()]; os.umask(0o027)
CP = fppaths.cp_dir(); survey = LegacySurveyData(); rd = fppaths.run_dir('decam', run)
CODES = [(1, 'BAD', 'bad pixel', True), (2, 'NO_VALUE', 'no value', True), (3, 'SATURATED', 'saturated', True), (4, 'BLEED', 'bleed trail', True), (5, 'COSMIC_RAY', 'cosmic ray', True), (6, 'LOW_WEIGHT', 'low weight', True),
         (7, 'DIFF_DETECT', 'multi-exposure difference detection', True), (8, 'STREAK', 'long streak, e.g. a satellite trail', True)]
doc = 'DECam Community Pipeline'
for e in exps:
    provenance.item()
    cc = survey.find_ccds(expnum=e, camera='decam'); cc = cc[np.argsort([c.strip() for c in cc.ccdname])]; pf = fppaths.find_product(rd, 'psf', e); night = int(pf.split('/')[-2]); ph = fitsio.read_header(pf)
    pc = fitsio.read(pf, ext='CCDS'); pcn = {str(n).strip(): i for i, n in enumerate(pc['CCDNAME'])}; fn0 = cc.image_filename[0].strip(); h0 = fitsio.read_header(os.path.join(CP, fn0)); band = cc.filter[0].strip(); exptime = float(cc.exptime[0])
    rawfn = fppaths.data_dir() + '/decam/raw/%d/DECam_%08d.fits.fz' % (night, e); raw = fitsio.FITS(rawfn) if os.path.exists(rawfn) else None; rows, amps = [], []
    for c in cc:
        name = c.ccdname.strip(); fn = c.image_filename.strip(); hh = fitsio.read_header(os.path.join(CP, fn), ext=name); i = pcn.get(name); gain = 0.5 * (float(hh['GAINA']) + float(hh['GAINB']))
        fs = 10. ** (-0.4 * (float(c.ccdzpt) + 2.5 * np.log10(exptime) - 22.5)); eper = float(pc['GAIN'][i]) if i is not None else gain;      # electrons per adu: the gain our PSF fit used (its EPER is adu per nanomaggy)
        sky_e = float(pc['SKY_E'][i]) if i is not None else float(c.ccdskycounts) * exptime * gain
        rows.append((name, int(hh['CCDNUM']), int(c.width), int(c.height), fn, name, fn.replace('_ooi_', '_ood_'), name, fn.replace('_ooi_', '_oow_'), name, fs, eper, sky_e, sky_e / eper, float(c.sig1) / fs, float(np.sqrt(0.5 * (hh['RDNOISEA'] ** 2 + hh['RDNOISEB'] ** 2))),
                     float(min(hh['SATURATA'], hh['SATURATB'])), float(c.fwhm) * 0.262, 0.262, float(c.ra), float(c.dec), float(c.ccdzpt), int(c.ccd_cuts), float(c.crpix1), float(c.crpix2), float(c.crval1), float(c.crval2), float(c.cd1_1), float(c.cd1_2), float(c.cd2_1), float(c.cd2_2)))
        box = {}
        if raw is not None and name in raw:
            rh = raw[name].read_header(); sec = lambda k: [int(x) for x in str(rh[k]).strip('[] ').replace(',', ':').split(':')]; d0 = sec('DATASEC')
            for a in 'AB': s_ = sec('DATASEC' + a); box[a] = (s_[0] - d0[0], s_[1] - d0[0] + 1, s_[2] - d0[2], s_[3] - d0[2] + 1)
        for a in 'AB': amps.append((name, a) + box.get(a, (-1, -1, -1, -1)) + (float(hh['GAIN' + a]), float(hh['RDNOISE' + a]), float(hh['SATURAT' + a])))
    C = Table(rows=rows, names=['CCDNAME', 'DETECTOR', 'NX', 'NY', 'IMGPATH', 'IMGHDU', 'DQPATH', 'DQHDU', 'WTPATH', 'WTHDU', 'FLUXSCALE', 'ELECPERUNIT', 'SKY_E', 'SKYLEVEL', 'SKYRMS', 'RDNOISE', 'SATURATE', 'FWHM', 'PIXSCALE', 'RA', 'DEC', 'CCDZPT', 'CCD_CUTS',
                            'CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2'])
    for k, u in (('FLUXSCALE', 'nanomaggy / adu'), ('ELECPERUNIT', 'electron / adu'), ('SKY_E', 'electron'), ('SKYLEVEL', 'adu'), ('SKYRMS', 'adu'), ('RDNOISE', 'electron'), ('SATURATE', 'adu'), ('FWHM', 'arcsec'), ('PIXSCALE', 'arcsec'), ('RA', 'deg'), ('DEC', 'deg'),
                 ('CCDZPT', 'mag'), ('CRPIX1', 'pixel'), ('CRPIX2', 'pixel'), ('CRVAL1', 'deg'), ('CRVAL2', 'deg'), ('CD1_1', 'deg / pixel'), ('CD1_2', 'deg / pixel'), ('CD2_1', 'deg / pixel'), ('CD2_2', 'deg / pixel')): C[k].unit = u
    Am = Table(rows=amps, names=['CCDNAME', 'AMPNAME', 'X0', 'X1', 'Y0', 'Y1', 'GAIN', 'RDNOISE', 'SATURATE']); Am['GAIN'].unit = 'electron / adu'; Am['RDNOISE'].unit = 'electron'; Am['SATURATE'].unit = 'adu'
    M = Table(rows=CODES, names=['BIT', 'NAME', 'DESCRIPTION', 'REJECT'])
    P = Table(rows=[('overscan and bias', 'T', doc), ('linearity', 'T', doc), ('crosstalk', 'T', doc), ('dark', 'F', 'not needed for DECam'), ('brighter-fatter', 'F', 'not corrected; the PSF model carries a brighter-fatter term'), ('flat field', 'T', doc + ': dome flat'),
                    ('illumination correction', 'T', doc + ': star flat'), ('fringe', 'T', doc + ': z and Y'), ('pupil ghost', 'T', doc), ('defect interpolation', 'F', 'flagged in the data-quality plane'), ('cosmic-ray interpolation', 'F', 'flagged in the data-quality plane'),
                    ('sky subtraction', 'F', 'legacypipe fits its own sky model (FILES: sky)'), ('photometric scaling', 'F', 'pixels are in CP counts; FLUXSCALE gives nanomaggies')], names=['STEP', 'APPLIED', 'NOTE'])
    F_ = Table(rows=[('image', 'FORWARD_CP_DIR', fn0), ('psf', 'FORWARD_CALIB_DIR', 'decam/%s/psf/%d/psf-%d.fits' % (run, night, e)), ('astrom', 'FORWARD_CALIB_DIR', 'decam/%s/astrom/%d/astrom-%d.fits' % (run, night, e)), ('static_map', 'FORWARD_CALIB_DIR', 'decam/static/treerings/ringmaps-dr10.fits'),
                     ('raw', 'FORWARD_DATA_DIR', 'decam/raw/%d/DECam_%08d.fits.fz' % (night, e) if raw is not None else 'none')], names=['ROLE', 'ROOT', 'PATH'])
    hms = lambda s: (lambda p: (abs(float(p[0])) + float(p[1]) / 60. + float(p[2]) / 3600.) * (-1 if str(s).strip().startswith('-') else 1))(str(s).strip().split(':')); mjd = float(cc.mjd_obs[0]); p = fits.PrimaryHDU(); h = p.header
    for k, val, com in (('INSTRUME', 'DECam', ''), ('EXPNUM', e, 'exposure number'), ('NIGHT', night, 'YYYYMMDD the night starts'), ('BAND', band, ''), ('FILTER', str(h0.get('FILTER', band)).strip()[:60], 'physical filter'), ('INPUT', 'cp instcal', 'what the pixels are'),
                        ('IMGUNIT', 'adu', 'unit of the pixels (CP counts)'), ('IMGROOT', 'FORWARD_CP_DIR', 'environment variable IMGPATH etc. are relative to'), ('WTKIND', 'invvar', 'the weight plane holds: variance or invvar'),
                        ('MASKKIND', 'codes', 'mask plane: bits (MASKBITS.BIT = bit number) or codes'), ('TIMESYS', 'UTC', 'time scale of MJD-BEG and MJD-MID'), ('MJD-BEG', mjd, '[d] start of the exposure'), ('MJD-MID', mjd + 0.5 * exptime / 86400., '[d] middle of the exposure'),
                        ('EXPTIME', exptime, '[s]'), ('AIRMASS', float(cc.airmass[0]), 'at the boresight'), ('HA', 15. * hms(h0['HA']), '[deg] hour angle in the image header (start)'), ('AZ', float(h0['AZ']), '[deg]'), ('ALT', 90. - float(h0['ZD']), '[deg]'),
                        ('RA_BORE', float(cc.ra_bore[0]), '[deg]'), ('DEC_BORE', float(cc.dec_bore[0]), '[deg]'), ('PRESSURE', float(h0.get('PRESSURE', np.nan)), '[hPa]'), ('TEMP', float(h0.get('OUTTEMP', np.nan)) + 273.15, '[K]'),
                        ('HUMIDITY', float(h0.get('HUMIDITY', np.nan)), '[percent]'), ('NCCD', len(C), 'CCDs in the DR11 CCDs table'), ('CAPER', 1.0, 'zero points are for the 3.5 arcsec aperture already'), ('FLUXCONV', 'aperture 3.5 arcsec radius', 'a star has its calibrated flux within this'),
                        ('ZPREF', 'Legacy Surveys DR11 ccdzpt', 'source of the absolute calibration'), ('VARSRC', False, 'weight plane includes source Poisson noise'), ('SKYSUB', 'none', 'background model subtracted from the pixels'), ('PLVER', str(cc.plver[0]).strip(), 'CP version')):
        if not (isinstance(val, float) and not np.isfinite(val)): h[k] = (val, com)       # a value missing in the image header is left out
    h['COMMENT'] = 'Image calibration of one exposure (fp_imcal_decam.py).  HDUs are found by name; plane i of a map is row i of CCDS.'
    def cube(name, val, unit, com):
        hd = fits.ImageHDU(np.full((len(C), 1, 1), val, np.float32), name=name); hd.header['BINNING'] = (8192, '[pixel] bin size; bin j centered on min(B j + (B-1)/2, n-1)'); hd.header['BUNIT'] = unit; hd.header['COMMENT'] = com; return hd
    def tab(t, name, com):
        hd = fits.table_to_hdu(t); hd.name = name; hd.header['COMMENT'] = com; return hd
    hl = [p, tab(C, 'CCDS', 'One row per CCD.  nanomaggy = pixel x FLUXSCALE x FLUXMAP; electrons = pixel x ELECPERUNIT x ELECMAP.'), tab(Am, 'AMPS', 'One row per amplifier; pixel boxes in the trimmed CP image, X1 and Y1 exclusive (-1: raw file not at hand).'),
          cube('FLUXMAP', 1., '', 'Flux scale relative to CCDS.FLUXSCALE: 1 (the star flat is applied).'), cube('ELECMAP', 1., '', 'Electrons per image unit relative to CCDS.ELECPERUNIT: 1 (amplifier gains are in AMPS).'),
          cube('SKYMAP', 0., 'adu', 'Sky subtracted from the pixels: none.'), tab(M, 'MASKBITS', 'Codes of the data-quality plane (MASKKIND = codes: BIT is the code value); REJECT: zero weight.'),
          tab(P, 'PROCESSING', 'APPLIED: T already applied to the pixels, F not applied, U not established.'), tab(F_, 'FILES', 'PATH is relative to the directory named by the environment variable ROOT.')]
    out = fppaths.product('decam', run, 'imcal', e, night, mkdir=True); fits.HDUList(hl).writeto(out, overwrite=True); provenance.stamp(out); os.chmod(out, 0o640)
    print('%d %s night %d: %d CCDs, FLUXSCALE median %.5g nanomaggy/adu, electrons/adu %.2f, sky %.0f e-, amplifier boxes %s -> %s' % (e, band, night, len(C), np.median(C['FLUXSCALE']), np.median(C['ELECPERUNIT']), np.median(C['SKY_E']), 'from raw' if raw is not None else 'missing', out.split('calib/')[1]), flush=True)
print('IMCALDONE')
