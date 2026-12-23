import numpy as np

import logging
logger = logging.getLogger('legacypipe.halos')
def warning(*args):
    from legacypipe.utils import log_warning
    log_warning(logger, args)
def info(*args):
    from legacypipe.utils import log_info
    log_info(logger, args)
def debug(*args):
    from legacypipe.utils import log_debug
    log_debug(logger, args)

def subtract_halos(tims, refs, bands, mp, plots, ps, moffat=True,
                   old_calibs_ok=False, radius_scaling=1.0):
    args = [(itim, tim, refs, moffat, old_calibs_ok, radius_scaling)
            for itim,tim in enumerate(tims)]
    haloimgs = mp.imap_unordered(subtract_one, args)
    for itim,h in haloimgs:
        tims[itim].data -= h
        tims[itim].setImage(tims[itim].data)

def subtract_one(X):
    itim, tim, refs, moffat, old_calibs_ok, radius_scaling = X
    if tim.imobj.camera == 'lsstcam':
        try:
            return itim, forward_halo_model(refs, tim)
        except Exception:
            import traceback
            traceback.print_exc()
            warning('Halo subtraction failed for', str(tim))
            return itim, 0.
    if tim.imobj.camera != 'decam':
        info('Warning: Stellar halo subtraction is only implemented for DECam')
        return itim, 0.
    col = 'decam_mag_%s' % tim.band
    if not col in refs.get_columns():
        info('Warning: no support for halo subtraction in band %s' % tim.band)
        return itim, 0.
    return itim, decam_halo_model(refs, tim.time.toMjd(), tim.subwcs,
                                  tim.imobj.pixscale, tim.band, tim.imobj, moffat,
                                  old_calibs_ok=old_calibs_ok,
                                  radius_scaling=radius_scaling)

# Halos from our own PSF files (legacypipe.forward): Gaia stars brighter than this G, out to where the light falls below HALO_NSIG x the
# noise of a pixel, and never beyond HALO_RMAX [arcsec] (goes to zero over the last 10 arcsec): farther out the sky subtraction of the
# images has taken the light, and the profile was measured only to 60 arcsec.
HALO_GMAX = 18.
HALO_NSIG = 0.02
HALO_RMAX = 60.

def forward_halo_model(refs, tim):
    '''
    The light of Gaia stars beyond their PSF stamps on one image: the PSF model of the exposure itself (atmosphere wing, scattered light,
    diffraction spikes; fprender.Calib.wings), coming in where the stamps go out (fpcalib.halo_taper: 7 to 8 arcsec), times the flux
    predicted from Gaia G and BP-RP by the file of the fixed outer light.  Zero for an exposure without such a file.
    '''
    from legacypipe.survey import radec_at_mjd
    from legacypipe.forward.fpcalib import get_fp_calib, HALO_R0, HALO_R1
    cal = get_fp_calib(tim.imobj.expnum)
    if cal is None or cal.outstat is None or cal.outstat.gaia is None:
        warning('No halo model for', str(tim))
        return 0.
    ccd = tim.imobj.ccdname.strip()
    G = np.asarray(refs.phot_g_mean_mag, float)
    I = np.flatnonzero((G > 0) * (G < HALO_GMAX))
    bprp = np.asarray(refs.phot_bp_mean_mag, float) - np.asarray(refs.phot_rp_mean_mag, float)
    bprp[(np.asarray(refs.phot_bp_mean_mag) == 0) | (np.asarray(refs.phot_rp_mean_mag) == 0)] = np.nan
    flux = cal.outstat.gaia_flux(G, bprp)
    ra, dec = radec_at_mjd(refs.ra, refs.dec, refs.ref_epoch.astype(float), refs.pmra, refs.pmdec, refs.parallax, tim.time.toMjd())
    H, W = tim.shape
    halo = np.zeros((H, W), np.float32)
    rgrid = np.arange(HALO_R0, HALO_RMAX + 0.5, 0.5)
    # along a spike: the slowest decline
    a = np.deg2rad(cal.outstat.ang[0])
    prof = cal.outstat.density(rgrid * np.cos(a), rgrid * np.sin(a), 0., cal.prm[0], cal.prm[1], field=(0., 0.)) * cal.pix**2
    n = 0
    for i in I:
        x, y = cal.radec2pix(ccd, ra[i], dec[i])
        above = np.flatnonzero(flux[i] * prof > HALO_NSIG * tim.sig1)
        if len(above) == 0:
            continue
        rmax = rgrid[above[-1]] + 1.
        xt, yt = x - tim.x0, y - tim.y0
        pr = int(np.ceil(rmax / cal.pix))
        xlo, xhi = max(0, int(xt) - pr), min(W, int(xt) + pr + 2)
        ylo, yhi = max(0, int(yt) - pr), min(H, int(yt) + pr + 2)
        if xlo >= xhi or ylo >= yhi:
            continue
        dx = np.arange(xlo, xhi)[np.newaxis, :] - xt
        dy = np.arange(ylo, yhi)[:, np.newaxis] - yt
        rr = np.hypot(dx, dy) * cal.pix
        w = np.clip((rr - HALO_R0) / (HALO_R1 - HALO_R0), 0., 1.) * np.clip((rmax - rr) / min(10., 0.2 * rmax), 0., 1.)
        iy, ix = np.nonzero(w > 0)
        if len(iy) == 0:
            continue
        nx, ny = tim.imobj.width, tim.imobj.height
        v = cal.wings(ccd, min(max(x, 0.), nx - 1.), min(max(y, 0.), ny - 1.), dx[0, ix], dy[iy, 0])
        halo[ylo + iy, xlo + ix] += (flux[i] * w[iy, ix] * v).astype(np.float32)
        n += 1
    info('Halos of %i Gaia stars (G < %.0f) subtracted from expnum %i %s' % (n, HALO_GMAX, tim.imobj.expnum, ccd))
    return halo

def moffat(rr, alpha, beta):
    return (beta-1.)/(np.pi * alpha**2)*(1. + (rr/alpha)**2)**(-beta)


# Coefficients used in decam_halo_model.  The keys are also used to decide
# which filters are supported (hence the zero entry for z)
decam_outer_halo_coeffs = dict(
    g = [0.00045, -2],
    r = [0.00033, -2],
    i = [0.00033, -2],
    z = [0.0, 0.0],
    M411 = [0.00027125, -1.6901],
    M438 = [0.00023144, -1.6375],
    M464 = [0.00017692, -1.6324],
    M490 = [0.00016855, -1.5664],
    M517 = [0.00013529, -1.5163],
    )

def decam_halo_model(refs, mjd, wcs, pixscale, band, imobj, include_moffat,
                     old_calibs_ok=False, radius_scaling=1.0):
    from legacypipe.survey import radec_at_mjd
    assert(np.all(refs.ref_epoch > 0))
    rr,dd = radec_at_mjd(refs.ra, refs.dec, refs.ref_epoch.astype(float),
                         refs.pmra, refs.pmdec, refs.parallax, mjd)
    if band not in decam_outer_halo_coeffs.keys():
        warning('No halo subtraction for band', band)
        return 0.
    col = 'decam_mag_%s' % band
    if not col in refs.get_columns():
        warning('No reference mag was computed for band', band, 'so no halo subtraction can be done')
        return 0.
    mag = refs.get(col)
    good = np.flatnonzero((mag != 0.) * (refs.radius > 0))
    fluxes = 10.**((mag - 22.5) / -2.5)

    have_inner_moffat = False
    if include_moffat:
        psf = imobj.read_psf_model(0,0, pixPsf=True,
                                   old_calibs_ok=old_calibs_ok)
        if hasattr(psf, 'moffat'):
            have_inner_moffat = True
            inner_alpha, inner_beta = psf.moffat
            debug('Read inner Moffat parameters', (inner_alpha, inner_beta),
                  'from PsfEx file')

    debug('Halo subtraction: applying radius scaling of %.2f' % radius_scaling)
    H,W = wcs.shape
    H = int(H)
    W = int(W)
    halo = np.zeros((H,W), np.float32)
    for ref,flux,ra,dec in zip(refs[good], fluxes[good], rr[good], dd[good]):
        _,x,y = wcs.radec2pixelxy(ra, dec)
        x -= 1.
        y -= 1.

        rad_arcsec = ref.radius * 3600.
        # We subtract halos out to N x their masking radii.
        rad_arcsec *= 8.0
        # Rongpu says only apply within:
        rad_arcsec = np.minimum(rad_arcsec, 400.)
        # Extra scaling factor (LS DR11=1.0 vs IBIS DR1=2.0)
        rad_arcsec *= radius_scaling
        pixrad = int(np.ceil(rad_arcsec / pixscale))

        xlo = int(np.clip(np.floor(x - pixrad), 0, W-1))
        xhi = int(np.clip(np.ceil (x + pixrad), 0, W-1))
        ylo = int(np.clip(np.floor(y - pixrad), 0, H-1))
        yhi = int(np.clip(np.ceil (y + pixrad), 0, H-1))
        if xlo == xhi or ylo == yhi:
            continue

        rads = np.hypot(np.arange(ylo, yhi+1)[:,np.newaxis] - y,
                        np.arange(xlo, xhi+1)[np.newaxis,:] - x)
        maxr = pixrad
        # Outer apodization
        apr = maxr*0.5
        apodize = np.clip((rads - maxr) / (apr - maxr), 0., 1.)

        # Inner apodization: ramp from 0 up to 1 between Rongpu's "R3"
        # and "R4" radii
        apr_i0 = 7. / pixscale
        apr_i1 = 8. / pixscale
        apodize *= np.clip((rads - apr_i0) / (apr_i1 - apr_i0), 0., 1.)

        if band == 'z':
            '''
            For z band, the outer PSF is a weighted Moffat profile. For most
            CCDs, the Moffat parameters (with radius in arcsec and SB in nmgy per
            sq arcsec) and the weight are (for a 22.5 magnitude star):
                alpha, beta, weight = 17.650, 1.7, 0.0145

            However, a small subset of DECam CCDs (which are N20, S8,
            S10, S18, S21 and S27) have a more compact outer PSF in z
            band, which can still be characterized by a weigthed
            Moffat with the following parameters:
                alpha, beta, weight = 16, 2.3, 0.0095
            '''
            if imobj.ccdname.strip() in ['N20', 'S8', 'S10', 'S18', 'S21', 'S27']:
                alpha, beta, weight = 16, 2.3, 0.0095
            else:
                alpha, beta, weight = 17.650, 1.7, 0.0145

            if x < 0 or y < 0 or x > W-1 or y > H-1:
                # Reduce the weight by half for z-band halos that are off the chip.
                weight *= 0.5

            # The 'pixscale**2' is because Rongpu's formula is in nanomaggies/arcsec^2
            halo[ylo:yhi+1, xlo:xhi+1] += (flux * apodize * weight *
                                           moffat(rads*pixscale, alpha, beta) * pixscale**2)

        else:
             f, exp = decam_outer_halo_coeffs[band]

             halo[ylo:yhi+1, xlo:xhi+1] += (flux * apodize * f * (rads*pixscale)**exp
                                            * pixscale**2)

        if have_inner_moffat:
            weight = 1.
            halo[ylo:yhi+1, xlo:xhi+1] += (flux * apodize * weight *
                                           moffat(rads*pixscale, inner_alpha, inner_beta) * pixscale**2)

    return halo
