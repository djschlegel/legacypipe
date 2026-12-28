"""
File formats of the focal-plane PSF and astrometry calibrations (legacypipe.forward).
Every product is FITS (or JSON for small parameter sets) with units in TUNITn / BUNIT and
plain-English header comments, so a person can read it with any FITS viewer.
Readers return plain dicts of numpy arrays.
"""
import numpy as np
import fitsio

def _hdr(d):
    """dict of key -> value or (value, comment) -> list of fitsio header records."""
    out = []
    for k, v in d.items():
        if isinstance(v, tuple):
            out.append(dict(name=k, value=v[0], comment=v[1]))
        else:
            out.append(dict(name=k, value=v))
    return out

def _comments(F, texts):
    for t in texts:
        while t:
            F.write_comment(t[:70]); t = t[70:]

def write_table(fn, ext, cols, units, desc, header=None, comments=(), clobber=False):
    """cols: dict name -> array; units: dict name -> unit string; desc: dict name -> description."""
    names = list(cols.keys())
    with fitsio.FITS(fn, 'rw', clobber=clobber) as F:
        F.write([np.asarray(cols[k]) for k in names], names=names, units=[units.get(k, '') for k in names],
                extname=ext, header=_hdr(header or {}))
        h = F[-1]
        for i, k in enumerate(names):
            if k in desc:
                h.write_key('TCOMM%i' % (i + 1), desc[k][:68])
        _comments(h, comments)

# ---------------------------------------------------------------- stellar library
def write_starlib(fn, teff, logg, gr, rz, gz, bprp_ab, W, L, edges, band, source, template_id, feh):
    cols = dict(TEFF=teff, LOGG=logg, GR=gr, RZ=rz, GZ=gz, BPRP_AB=bprp_ab, WEIGHT=W, LAMBDA=L, TEMPLATEID=np.asarray(template_id, np.int32), FEH=np.asarray(feh, np.float32))
    units = dict(TEMPLATEID='', FEH='dex', TEFF='K', LOGG='dex(cm s-2)', GR='mag', RZ='mag', GZ='mag', BPRP_AB='mag', WEIGHT='', LAMBDA='nm')
    desc = dict(TEMPLATEID='TEMPLATEID in HDU METADATA of the file SOURCE',
                FEH='metallicity [Fe/H] of the template',
                TEFF='effective temperature of the template',
                LOGG='surface gravity of the template',
                GR='synthetic DECam g-r (AB)', RZ='synthetic DECam r-z (AB)', GZ='synthetic DECam g-z (AB)',
                BPRP_AB='synthetic Gaia BP-RP on the AB system (observed Vega BP-RP = this + 0.357)',
                WEIGHT='fraction of detected photons in each wavelength bin (sums to 1)',
                LAMBDA='photon-weighted mean wavelength of each bin')
    write_table(fn, 'TEMPLATES', cols, units, desc, clobber=True,
                header=dict(BAND=(band, 'DECam band of WEIGHT and LAMBDA'), NBIN=(W.shape[1], 'wavelength bins'),
                            SOURCE=(source[-68:], 'template file')),
                comments=['Stellar SED library for chromatic PSF fits: one row per DESI star template (dwarfs, '
                          'logg>=4, 3000<Teff<12000 K). A star with DECam colors uses the mean WEIGHT/LAMBDA of the '
                          '5 templates nearest in (GR, RZ).'])
    write_table(fn, 'BIN_EDGES', dict(EDGE=edges), dict(EDGE='nm'), dict(EDGE='wavelength bin edges'))

def read_starlib(fn):
    T = fitsio.read(fn, ext='TEMPLATES'); E = fitsio.read(fn, ext='BIN_EDGES')
    return dict(teff=T['TEFF'], logg=T['LOGG'], gr=T['GR'], rz=T['RZ'], gz=T['GZ'], bprp_ab=T['BPRP_AB'],
                W=T['WEIGHT'].astype(float), L=T['LAMBDA'].astype(float), edges=E['EDGE'])

# ---------------------------------------------------------------- optics table
def write_optics(fn, band, images, centroid, moments, unvig, scale, radii, lams, lref, pixscale):
    nr, nl, ny, nx = images.shape
    with fitsio.FITS(fn, 'rw', clobber=True) as F:
        F.write(None, header=_hdr(dict(BAND=(band, 'DECam band'), LREF=(float(lref), '[nm] reference wavelength'),
                                       MODEL=('batoid DECam.yaml', 'optical design, nominal focus'))))
        _comments(F[0], ['DECam optical PSF from the batoid ray trace of the design at nominal focus, versus field '
                         'radius and wavelength. Design is axisymmetric: rotate a star\'s image to its position angle. '
                         'Image frame: x points radially outward from the field center, y tangential, both in arcsec '
                         'on the sky. Images are positioned relative to the chief ray at LREF, so their centroids '
                         'are the lateral color. Each image = geometric ray spot convolved with the diffraction '
                         'pattern of the obscured 3.934-m pupil (GalSim Airy, obscuration 0.33).'])
        F.write(images.astype(np.float32), extname='IMAGES', header=_hdr(dict(
            BUNIT=('', 'fraction of flux per image pixel'),
            CTYPE1=('X_RADIAL', 'radially outward'), CUNIT1='arcsec', CRPIX1=(nx // 2 + 1), CRVAL1=0.0, CDELT1=float(pixscale),
            CTYPE2=('Y_TANG', 'tangential'), CUNIT2='arcsec', CRPIX2=(ny // 2 + 1), CRVAL2=0.0, CDELT2=float(pixscale),
            CTYPE3=('WAVE', 'wavelength'), CUNIT3='nm', CRPIX3=1, CRVAL3=float(lams[0]), CDELT3=float(lams[1] - lams[0]),
            CTYPE4=('FIELDRAD', 'field radius from the optical axis'), CUNIT4='deg', CRPIX4=1, CRVAL4=float(radii[0]),
            CDELT4=float(radii[1] - radii[0]))))
        rr, ll = np.meshgrid(radii, lams, indexing='ij')
        cols = [rr.ravel(), ll.ravel(), centroid[..., 0].ravel(), centroid[..., 1].ravel(),
                moments[..., 0].ravel(), moments[..., 1].ravel(), moments[..., 2].ravel(), unvig.ravel()]
        names = ['RADIUS', 'LAMBDA', 'CEN_RAD', 'CEN_TAN', 'MXX', 'MYY', 'MXY', 'UNVIGNETTED']
        F.write(cols, names=names, units=['deg', 'nm', 'arcsec', 'arcsec', 'arcsec2', 'arcsec2', 'arcsec2', ''],
                extname='PROPERTIES')
        for i, c in enumerate(['field radius', 'wavelength', 'ray centroid, radial (lateral color)', 'ray centroid, tangential',
                               'geometric spot 2nd moment, radial', 'geometric spot 2nd moment, tangential',
                               'geometric spot cross moment', 'fraction of rays not vignetted']):
            F[-1].write_key('TCOMM%i' % (i + 1), c)
        F.write([radii, scale[:, 0] / 1000., scale[:, 1] / 1000.], names=['RADIUS', 'SCALE_RAD', 'SCALE_TAN'],
                units=['deg', 'arcsec/mm', 'arcsec/mm'], extname='PLATESCALE')

def read_optics(fn):
    I = fitsio.read(fn, ext='IMAGES'); h = fitsio.read_header(fn, ext='IMAGES')
    P = fitsio.read(fn, ext='PROPERTIES'); S = fitsio.read(fn, ext='PLATESCALE')
    nr, nl = I.shape[:2]
    radii = h['CRVAL4'] + h['CDELT4'] * np.arange(nr); lams = h['CRVAL3'] + h['CDELT3'] * np.arange(nl)
    cen = np.stack([P['CEN_RAD'], P['CEN_TAN']], axis=-1).reshape(nr, nl, 2)
    mom = np.stack([P['MXX'], P['MYY'], P['MXY']], axis=-1).reshape(nr, nl, 3)
    return dict(images=I, centroid=cen, moments=mom, unvignetted=P['UNVIGNETTED'].reshape(nr, nl),
                scale=np.stack([S['SCALE_RAD'], S['SCALE_TAN']], axis=-1) * 1000., radii=np.round(radii, 4),
                lams=lams, lref=fitsio.read_header(fn, ext=0)['LREF'], pixscale=h['CDELT1'])

# ---------------------------------------------------------------- PSF fitter outputs
STAR_UNITS = dict(expnum='', ccd='', sid='', half='', g='mag', gmag_gaia='mag', gr='mag', sedsrc='', xi='deg', eta='deg',
                  airmass='', eper='adu/nanomaggy', dof='', dra_chrom='mas', ddec_chrom='mas', dra_free='mas',
                  ddec_free='mas', map_e='mas', map_n='mas', aff_k='', aff_g1='', aff_g2='', clipped='', nmask='pixel', ast_e='mas', ast_n='mas', mom_xx='arcsec2', mom_yy='arcsec2', mom_xy='arcsec2',
                  sub='', bad='', dra_fit='mas', ddec_fit='mas', dofin='', chi2in_ours='', chi2infree_ours='', chi2w_ours='', chi2wfree_ours='', chi2w_psfex='', chi2wfree_psfex='', neff='pixel',
                  chi2in_psfex='', chi2infree_psfex='', flux='nanomaggy', flux_sky='nanomaggy', pixarea='', flux_psfex='nanomaggy', sky='nanomaggy', sky_wide='nanomaggy', nsky_wide='pixel')
STAR_DESC = dict(expnum='DECam exposure number', ccd='CCD name', sid='Gaia source_id of the release GAIADR (-1: not a Gaia source)',
                 half='0 Gaia, in the fit; 1 Gaia, held out; 2 non-Gaia, held out; 3 non-Gaia, in the fit',
                 sub='random half (0 or 1) used for split-half checks', bad='center fit failed (non-Gaia); not used',
                 dra_fit='fitted center minus DR11 position, East (non-Gaia stars)', ddec_fit='the same, North',
                 dofin='unmasked pixels within RIN pixels of the star minus 2',
                 chi2in_ours='chi^2 within RIN pixels, our final model, position fixed',
                 chi2w_ours='flux-weighted reduced chi^2, our final model, position fixed',
                 chi2wfree_ours='flux-weighted reduced chi^2, our final model, position refit',
                 chi2w_psfex='flux-weighted reduced chi^2, PSFEx, position fixed',
                 chi2wfree_psfex='flux-weighted reduced chi^2, PSFEx, position refitted',
                 neff='effective pixels of the flux weights, (sum p)^2 / sum p^2',
                 chi2infree_ours='chi^2 within RIN pixels, our final model, position refitted',
                 chi2in_psfex='chi^2 within RIN pixels, PSFEx, position fixed',
                 chi2infree_psfex='chi^2 within RIN pixels, PSFEx, position refitted',
                 g='magnitude in the exposure band (DR11 flux; Gaia G if not positive)', gmag_gaia='Gaia G',
                 gr='g-r used for the SED (NaN unless from two DECam colors)',
                 sedsrc='SED from: 3 g-r & r-z, 2 one DECam color, 1 Gaia BP-RP, 0 ref star; +10: with Gaia spectrum',
                 xi='focal-plane offset from boresight, East', eta='focal-plane offset from boresight, North',
                 airmass='airmass of the exposure', eper='zeropoint conversion, counts (ADU) per nanomaggy',
                 dof='unmasked pixels in the stamp minus 2',
                 dra_chrom='refitted position offset East, chromatic stage', ddec_chrom='refitted position offset North, chromatic stage',
                 dra_free='refitted position offset East, affine stage', ddec_free='refitted position offset North, affine stage',
                 map_e='astrometric map correction applied, East', map_n='astrometric map correction applied, North',
                 ast_e='astrometric polynomial and zero point applied, East', ast_n='astrometric polynomial and zero point applied, North',
                 mom_xx='smooth moment map at the star, East-East', mom_yy='smooth moment map at the star, North-North',
                 mom_xy='smooth moment map at the star, East-North',
                 aff_k='CCD PSF size term kappa', aff_g1='CCD PSF shear term gamma1', aff_g2='CCD PSF shear term gamma2',
                 flux='fitted flux, last fit stage, for a PSF that is normalized within NORMRAD and sums to 1 on the pixels of the star (= flux_sky / pixarea; the convention for CP images, which have star flats applied)', flux_sky='amplitude of the model as fitted: the PSF in sky coordinates times the nominal pixel area of (0.262 arcsec)^2', pixarea='true area of the pixels at the star from the WCS, in units of the nominal pixel area', flux_psfex='flux fitted with the DR11 PSFEx model on the same stamp, position fixed, the model normalized to unit sum over its own stamp as in DR11', sky='fitted sky per pixel under the star (0 unless SKYMODE is fit)',
                 sky_wide='sky per pixel measured in a wide region 10.5-21 arcsec from the star', nsky_wide='pixels used for sky_wide',
                 clipped='rejected from the fit by the reduced-chi2 clip', nmask='pixels masked because of neighboring sources')
for _s in ('psfex', 'achro', 'chrom', 'affine', 'affmap'):
    STAR_UNITS['chi2_' + _s] = ''; STAR_UNITS['chi2free_' + _s] = ''
    STAR_DESC['chi2_' + _s] = 'chi^2 over the stamp, %s model, position fixed' % _s
    STAR_DESC['chi2free_' + _s] = 'chi^2 over the stamp, %s model, position refitted' % _s

def write_stars(fn, T, header):
    write_table(fn, 'STARS', T, STAR_UNITS, STAR_DESC, header=header, clobber=True,
                comments=['One row per star stamp ((2 STAMPR + 1)^2 pixels) used or evaluated by the focal-plane PSF fit. '
                          'Reduced chi^2 of a set of stars = sum(chi2_*) / sum(dof). Positions of Gaia stars are fixed '
                          '(position fixed) or refitted (position refitted); positions of non-Gaia stars are always fitted.'])

def write_psf_model(fn, psfs, terms, gstep, ghalf, header, ccd_terms, noise, smooth=None, bfamp=None, wing=None, astpoly=None, mommap=None, ccds=None, ccdstatic=None, shape=None):
    """psfs: dict stage -> (NT, NG, NG) grid values; terms: list of (i, j) exponents of (xi/1.1)^i (eta/1.1)^j."""
    NT, NG, _ = next(v for v in psfs.values() if v is not None).shape
    with fitsio.FITS(fn, 'rw', clobber=True) as F:
        F.write(None, header=_hdr(header))
        _comments(F[0], [
            'Focal-plane PSF model of one DECam exposure: the effective PSF (already convolved with the 0.262-arcsec '
            'pixel) of monochromatic light, in sky coordinates (E = East, N = North, arcsec), as a fraction of the flux '
            'per 0.262-arcsec pixel. It is the sum of two parts. (1) An analytic profile spanning core and wings, the '
            'same everywhere in the field: with r the radius in arcsec, '
            'A(r) = ANA_NORM * 0.262^2 * [(1 - ANA_FW) M(r; a, ANA_BETA) + ANA_FW M(r; ANA_AW, ANA_BW)], where '
            'M(r; s, b) = (b - 1) / (pi s^2) (1 + r^2/s^2)^(-b) is a Moffat profile of unit integral and '
            'a = ANA_FWHM / (2 sqrt(2^(1/ANA_BETA) - 1)), and r measured from (E, N) = (ANA_CE, ANA_CN). (2) A small-scale PSF map (HDUs PSF_*), zero outside a circle '
            'of radius RCORE arcsec and already tapered to zero over its last TAPERW arcsec: at focal-plane position '
            '(xi, eta) [deg from the boresight] it is G(E, N) = sum_t term_t(xi, eta) * PSF[t, N, E], with '
            'term_t = (xi/1.1)^i (eta/1.1)^j (exponents in HDU TERMS), on a regular grid (axes described by '
            'CRPIX/CRVAL/CDELT) interpolated with a Keys cubic kernel (a = -0.5). The PSF is A + G. '
            'A star image is the sum over the wavelength bins of its SED of this PSF shifted by refraction and lateral '
            'color, evaluated at A^-1 J (pixel - center) with J the WCS Jacobian and A the size and shape distortion '
            '(HDUs TERMS and CCD_TERMS), plus the brighter-fatter charge transfer (HDU BF_AMP). Normalization: at the '
            'field center the PSF integrates to 1 within a circle of radius NORMRAD arcsec about the star position '
            '(default 3.5: the 7-arcsec-diameter aperture by which PSFEx scaled its stars in DR9 and DR11; 0 = over the '
            'whole sky). The integral within the circle is ANA_NORM times the enclosed fraction of the analytic profile plus '
            'the sum of the grid values inside it times (grid step / 0.262)^2. ANA_NORM is the integral of the analytic '
            'profile over the whole sky; ENC_SKY is the integral of the whole PSF over the whole sky (it relies on the '
            'extrapolated wings), ENC_B63 its sum over a centered 63 x 63 pixel box (the DR11 PSFEx stamp, over which '
            'legacypipe normalizes PSFEx models) and ENC_STMP its sum over the fitted stamp: divide the PSF by one of '
            'these to change convention.'])
        for stage, P in psfs.items():
            if P is None: continue
            F.write(P.astype(np.float64), extname='PSF_' + stage.upper(), header=_hdr(dict(
                BUNIT=('', 'fraction of flux per 0.262-arcsec pixel'),
                CTYPE1=('OFFSET_E', 'East'), CUNIT1='arcsec', CRPIX1=(NG // 2 + 1), CRVAL1=0.0, CDELT1=float(gstep),
                CTYPE2=('OFFSET_N', 'North'), CUNIT2='arcsec', CRPIX2=(NG // 2 + 1), CRVAL2=0.0, CDELT2=float(gstep),
                CTYPE3=('TERM', 'spatial term index (HDU TERMS)'), CRPIX3=1, CRVAL3=0, CDELT3=1,
                STAGE=(stage, 'fit stage'))))
        if wing is not None:
            Wim, wstep = wing; nw = Wim.shape[0]
            F.write(Wim.astype(np.float32), extname='WING', header=_hdr(dict(
                BUNIT=('', 'fraction of flux per 0.262-arcsec pixel'),
                CTYPE1=('OFFSET_E', 'East'), CUNIT1='arcsec', CRPIX1=(nw // 2 + 1), CRVAL1=0.0, CDELT1=float(wstep),
                CTYPE2=('OFFSET_N', 'North'), CUNIT2='arcsec', CRPIX2=(nw // 2 + 1), CRVAL2=0.0, CDELT2=float(wstep))))
            _comments(F[-1], ['Two-dimensional correction to the wings (WINGGRID true): added to the analytic profile and the '
                              'core correction, the same everywhere in the field, on a coarse grid interpolated with the Keys '
                              'cubic kernel; zero inside the core aperture (it rises across the core taper) and tapered to zero '
                              'at its outer edge. Already tapered.'])
        I = np.array([t[0] for t in terms]); J = np.array([t[1] for t in terms])
        cols = [np.arange(len(terms)), I, J, np.array(['(xi/1.1)^%i (eta/1.1)^%i' % (i, j) for i, j in terms])]
        cn = ['TERM', 'I', 'J', 'FORMULA']; un = [''] * 4
        if astpoly is not None:
            cols += [astpoly[:, 0], astpoly[:, 1]]; cn += ['AST_E', 'AST_N']; un += ['mas', 'mas']
        if smooth is not None:
            cols += [smooth[:, 0], smooth[:, 1], smooth[:, 2]]; cn += ['KAPPA', 'GAMMA1', 'GAMMA2']; un += [''] * 3
        F.write(cols, names=cn, units=un, extname='TERMS')
        if astpoly is not None:
            _comments(F[-1], ['AST_E, AST_N: the astrometric polynomial of the exposure. The position of every star was moved by '
                              'sum_t term_t(xi, eta) * (AST_E, AST_N)_t [mas, East and North] from its predicted position (Gaia at the '
                              'epoch through the CP WCS) before the PSF was evaluated; term 0 is the offset at the field center '
                              '(header AST_ZPE, AST_ZPN). It holds the center of the analytic profile and the first moment of the '
                              'small-scale PSF map, which was moved out of the PSF: the PSF in this file has zero first moment '
                              'within the map radius at every field position (CENMODE recenter). The per-exposure astrometric '
                              'map (turbulence) is applied on top and is not in this file.'])
        if smooth is not None:
            _comments(F[-1], ['KAPPA, GAMMA1, GAMMA2: coefficients of the smooth focal-plane part of the PSF size and '
                              'shape distortion, sum_t term_t(xi, eta) * coefficient_t. The distortion applied at a star '
                              'is this smooth part plus the step of its CCD (HDU CCD_TERMS).'])
        if mommap is not None:
            img, mstep, msig = mommap; nh = img.shape[-1] // 2
            F.write(img.astype(np.float64), extname='MOMENT_MAP', header=_hdr(dict(
                BUNIT=('arcsec2', 'second moments of the extra kernel'),
                CTYPE1=('XI', 'gnomonic offset from the boresight, East'), CUNIT1='arcmin', CRPIX1=nh + 1, CRVAL1=0.0, CDELT1=float(mstep),
                CTYPE2=('ETA', 'gnomonic offset from the boresight, North'), CUNIT2='arcmin', CRPIX2=nh + 1, CRVAL2=0.0, CDELT2=float(mstep),
                CTYPE3=('MOMENT', '0: SXX (East-East), 1: SYY (North-North), 2: SXY'), CRPIX3=1, CRVAL3=0, CDELT3=1,
                SIGMA=(float(msig), '[arcmin] Gaussian width of the map'))))
            _comments(F[-1], ['Smooth map of second moments of the exposure: the PSF size and shape that the focal-plane polynomial and '
                              'the static per-CCD table leave, on a grid over the focal plane (interpolate linearly; zero where there '
                              'were no stars). At a position with moments (SXX, SYY, SXY) [arcsec^2] the PSF of the field center P gets the '
                              'addition (SXX d2P/dE2 + SYY d2P/dN2) / 2 + SXY d2P/dEdN inside the map radius: to first order, P convolved '
                              'with a small kernel of those second moments (negative = sharper). The static per-CCD table (CCDSTAT) and '
                              'the width versus wavelength are added in the same form. Width versus wavelength (BETAW): a wavelength bin '
                              'at lambda is broader by a round second moment BETAW * SIGATMW^2 * (-2 ln(lambda / LREF)); the fit used the '
                              'difference of this from the median star, summed over the bins of each star with their photon weights.'])
        if ccd_terms:
            names = sorted(ccd_terms)
            k = np.array([ccd_terms[c] for c in names])
            cols = [np.array(names), k[:, 0], k[:, 1], k[:, 2]]; cn = ['CCDNAME', 'KAPPA', 'GAMMA1', 'GAMMA2']
            if k.shape[1] == 9:
                cols += [k[:, j] for j in range(3, 9)]
                cn += ['KAPPA_X', 'GAMMA1_X', 'GAMMA2_X', 'KAPPA_Y', 'GAMMA1_Y', 'GAMMA2_Y']
            F.write(cols, names=cn, units=[''] * len(cn), extname='CCD_TERMS')
            _comments(F[-1], ['Per-CCD affine distortion of the PSF (focus -> size, tilt/astigmatism -> shape): the '
                              'pixel-to-sky Jacobian at a star is replaced by inv(A) J, where kappa, gamma1, gamma2 are '
                              'the smooth focal-plane part (HDU TERMS, if present) plus the values here, and '
                              'A = [[1+KAPPA+GAMMA1, GAMMA2], [GAMMA2, 1+KAPPA-GAMMA1]]. With the _X and _Y columns, each term '
                              'varies across the CCD as T + T_X u + T_Y v, where u = x/width - 0.5 and v = y/height - 0.5.'])
        if bfamp is not None:
            names, amp, err = bfamp
            F.write([np.array(names), amp[:, 0], amp[:, 1], err[:, 0], err[:, 1]], names=['CCDNAME', 'A_SER', 'A_PAR', 'ERR_SER', 'ERR_PAR'],
                    units=['', 'pixel/electron', 'pixel/electron', 'pixel/electron', 'pixel/electron'], extname='BF_AMP')
            _comments(F[-1], ['Brighter-fatter amplitudes used (BFMODE fixed; errors 0) or fitted (BFMODE fit: one row ALL; '
                              'ccd: one row per CCD). A pixel boundary moves toward a source charge q [electron] at distance r '
                              '[pixel] by A q r_hat / (r^2 + BF_R0^2); A_SER for boundaries between columns (serial direction), '
                              'A_PAR for boundaries between rows (parallel direction).'])
        if ccds is not None:
            names, geo = ccds
            F.write([np.array(names), np.array([g['eper'] for g in geo], float), np.array([g['gain'] for g in geo], float),
                     np.array([g['skye'] for g in geo], float)], names=['CCDNAME', 'EPER', 'GAIN', 'SKY_E'],
                    units=['', 'adu/nanomaggy', 'electron/adu', 'electron'], extname='CCDS')
            _comments(F[-1], ['Per CCD, what the brighter-fatter term needs: EPER, counts (ADU) per nanomaggy (exposure time times the '
                              'DR11 zero point); GAIN, mean of the two amplifiers; SKY_E, sky level per pixel (header AVSKY times GAIN). '
                              'A star of flux f [nanomaggy] and unit model P holds f P EPER GAIN electrons per pixel on top of SKY_E.'])
        if ccdstatic is not None:
            tab, names = ccdstatic
            cols = [np.array(names)] + [tab[:, k, m] for k in range(3) for m in range(3)]
            cn = ['CCDNAME'] + ['%s_%s' % (m, k) for k in ('C', 'DX', 'DY') for m in ('SXX', 'SYY', 'SXY')]
            F.write(cols, names=cn, units=[''] + ['arcsec2'] * 9, extname='CCD_STATIC')
            _comments(F[-1], ['Static per-CCD second moments [arcsec^2] as used in this fit (the table CCDSTAT times SSTAT), East and '
                              'North axes, negative = sharper: at CCD pixel (x, y), 0-indexed, the moments are '
                              '*_C + *_DX (x - 1023.5) / 1024 + *_DY (y - 2047.5) / 2048. They add to those of HDU MOMENT_MAP. '
                              'The moments (SXX, SYY, SXY) of a star, plus BETAW SIGATMW^2 (Q - CW_Q0) on SXX and SYY for the width '
                              'versus wavelength (Q = photon-weighted mean of -2 ln(lambda/LREF) over the SED bins of the star), add '
                              'T (SXX Pxx/2 + SYY Pyy/2 + SXY Pxy) to the small-scale map, with Pxx, Pyy, Pxy the second derivatives '
                              '(numpy.gradient on the map grid) of the field-center PSF and T the taper: 1 within RCORE - TAPERW, '
                              '(1 + cos(pi (r - RCORE + TAPERW) / TAPERW)) / 2 to RCORE, 0 beyond. The width term also adds '
                              '-BETAW SIGATMW^2 T [(CovE - CW_CE0) d/dE + (CovN - CW_CN0) d/dN] (Pxx/2 + Pyy/2), CovE, CovN the '
                              'photon-weighted covariance of -2 ln(lambda/LREF) with the East, North displacement of the bins.'])
        if shape is not None:
            sb_, si_, ss_, nh_ = shape; ng_ = int(np.sqrt(sb_.shape[1])); F.write(sb_.reshape(-1, ng_, ng_).astype(np.float32), extname='SHAPE_BASIS', header=_hdr(dict(CONTENTS='patterns of the PSF shape on the grid of the small-scale map, tapered, per rms coefficient')))
            F.write(si_.astype(np.float32), extname='SHAPE_MAP', header=_hdr(dict(CONTENTS='coefficients of SHAPE_BASIS over the field, added to the small-scale map', CTYPE1=('XI', 'gnomonic offset from the boresight, East'), CUNIT1='arcmin', CRPIX1=nh_ + 1, CRVAL1=0.0, CDELT1=float(ss_), CTYPE2=('ETA', 'gnomonic offset from the boresight, North'), CUNIT2='arcmin', CRPIX2=nh_ + 1, CRVAL2=0.0, CDELT2=float(ss_))))
        if noise is not None:
            m, v, n, eper, c = noise
            F.write([m, v, n], names=['MODEL', 'EXCESS_VAR', 'NPIX'], units=['nanomaggy', 'nanomaggy2', ''],
                    extname='NOISE', header=_hdr(dict(EPER=(float(eper), '[adu/nanomaggy] median zeropoint conversion'),
                                                      C_MOD=(float(c), 'excess variance = (C_MOD*model)^2 fit'))))
            _comments(F[-1], ['Variance of held-out Gaia star residuals (final stage, positions fixed) beyond the CP '
                              'weight maps, which already include sky, read and source Poisson noise, in bins of model '
                              'value (per pixel, source part of the model only).'])

def read_psf_model(fn, stage='AFFMAP'):
    P = fitsio.read(fn, ext='PSF_' + stage.upper()); h = fitsio.read_header(fn, ext='PSF_' + stage.upper())
    T = fitsio.read(fn, ext='TERMS')
    return dict(psf=P, terms=list(zip(T['I'], T['J'])), step=h['CDELT1'], header=fitsio.read_header(fn, ext=0))

# ---------------------------------------------------------------- astrometry of one exposure
def write_astrom(fn, header, names, geo, smooth, wdeg, files=()):
    """names: CCD names; geo: per-CCD dicts from the fitter (polynomials, node grids, refraction vectors);
    smooth: (NCCD, 2, ny, nx) [mas] smooth position correction at the nodes, East and North."""
    step = header['NODESTEP'][0]
    ny = max(np.shape(v)[-2] for v in smooth); nx = max(np.shape(v)[-1] for v in smooth)
    # CCDs read in part have fewer nodes: every grid is padded to the common shape by repeating its outer nodes
    pad = lambda v: np.pad(np.asarray(v, float), ((0, 0), (0, ny - np.shape(v)[-2]), (0, nx - np.shape(v)[-1])), mode='edge')
    smooth = np.array([pad(v) for v in smooth]); refr = np.array([pad(g['refr']) for g in geo])
    with fitsio.FITS(fn, 'rw', clobber=True) as F:
        F.write(None, header=_hdr(header))
        _comments(F[0], [
            'Astrometry of one DECam exposure as used by the focal-plane PSF fit: how to go from a sky position (RA, Dec at the '
            'epoch of the exposure: for Gaia stars with proper motion and parallax applied) to the pixel position at which '
            'the model star is drawn. (1) Tangent-plane offsets (xi East, eta North) [deg] of the position from (RA_BORE, '
            'DEC_BORE) (gnomonic projection). (2) HDU WCS, per CCD: 0-indexed pixel x = sum_t CX[t] u^I v^J and y likewise '
            'with CY, u = (xi - XI0) / WCSSCALE, v = (eta - ETA0) / WCSSCALE, exponents (I, J) of term t in HDU WCS_TERMS. '
            'This reproduces, to WCSRES pixel, the WCS the fit started from: for DECam that of the image; with WCSFROM = static model '
            'our own, from the solution of the exposure in HDUs EXPSOL and EXPOLY (forward/fp_wcs.py). (3) The static astrometric map (file in HDU '
            'FILES; pixels; its HDU CCDNAME-BAND, bilinear between bins of BINNING pixels) times STATAMP is added at (x, y). '
            '(4) HDU SMOOTH, the smooth correction of this exposure [mas East, North] (zero point, polynomial and the '
            'turbulence map), interpolated bilinearly between nodes at the position of step 3, node k on pixel k NODESTEP '
            '(0-indexed; CRVAL, CDELT of the HDU), is converted to pixels with the inverse of the local Jacobian '
            'd(East, North)/d(x, y) of the polynomial and added. The result is the position of a star of the reference '
            'color (REFGR, REFRZ). (5) Color: the light of wavelength lambda of any star lands displaced from there by '
            'REFSCALE (n(lambda) - n(LREF)) (180/pi) 3.6e6 [mas] times the refraction vector of HDU REFRACT (tan of the '
            'zenith distance times the unit vector to the zenith, East and North; same nodes), plus the lateral color '
            '(LATL1 + LATL3 rho^2 + LATL5 rho^4) (lambda - LREF) (xi, eta) [mas, lambda in nm, rho^2 = xi^2 + eta^2 in '
            'deg^2], minus the photon-weighted mean of the same two terms over the SED of the reference star. n(lambda) - 1 '
            '= (8342.13 + 2406030 / (130 - s^2) + 15997 / (38.9 - s^2)) 1e-8, s = 1000 / lambda[nm]. The PSF model sums the '
            'PSF over the wavelength bins of the star with these displacements (PSF file; star library in HDU FILES).'])
        cols = [np.array(names), np.array([g['xi0'] for g in geo]), np.array([g['eta0'] for g in geo]),
                np.array([g['cx'] for g in geo]), np.array([g['cy'] for g in geo]), np.array([g['wres'] for g in geo]),
                np.array([g['W'] for g in geo]), np.array([g['H'] for g in geo]), np.array([g['x0'] for g in geo]), np.array([g['y0'] for g in geo])]
        F.write(cols, names=['CCDNAME', 'XI0', 'ETA0', 'CX', 'CY', 'RESID', 'NAXIS1', 'NAXIS2', 'X0', 'Y0'],
                units=['', 'deg', 'deg', 'pixel', 'pixel', 'pixel', 'pixel', 'pixel', 'pixel', 'pixel'], extname='WCS')
        _comments(F[-1], ['NAXIS1, NAXIS2, X0, Y0: size and first pixel of the part of the CCD that the fit read (pixel coordinates '
                          'everywhere in this file are those of the whole CCD, 0-indexed). RESID: largest residual of the polynomials from the WCS.'])
        ij = [(i, j) for i in range(wdeg + 1) for j in range(wdeg + 1 - i)]
        F.write([np.arange(len(ij)), np.array([t[0] for t in ij]), np.array([t[1] for t in ij])], names=['TERM', 'I', 'J'], extname='WCS_TERMS')
        for nm, arr, bu, what in (('SMOOTH', smooth, 'mas', 'smooth position correction'),
                                  ('REFRACT', refr, '', 'tan(zenith distance) x unit vector to the zenith')):
            F.write(np.asarray(arr, np.float64), extname=nm, header=_hdr(dict(
                BUNIT=(bu, what), CTYPE1=('CCD_X', 'node along x'), CUNIT1='pixel', CRPIX1=1, CRVAL1=0., CDELT1=float(step),
                CTYPE2=('CCD_Y', 'node along y'), CUNIT2='pixel', CRPIX2=1, CRVAL2=0., CDELT2=float(step),
                CTYPE3=('AXIS', '0: East, 1: North'), CTYPE4=('CCD', 'row of HDU WCS'))))
        F.write([np.array([f_[0] for f_ in files]), np.array([f_[1] for f_ in files])], names=['ROLE', 'PATH'], extname='FILES')
