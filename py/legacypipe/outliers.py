import numpy as np
from legacypipe.forward import coadd_accum, shared
import fitsio
import os
from legacypipe.utils import EmptyContextManager

import logging
logger = logging.getLogger('legacypipe.outliers')
def info(*args):
    from legacypipe.utils import log_info
    log_info(logger, args)
def debug(*args):
    from legacypipe.utils import log_debug
    log_debug(logger, args)

from legacypipe.bits import OUTLIER_POS, OUTLIER_NEG

def get_bits_to_mask():
    return OUTLIER_POS | OUTLIER_NEG

def get_mask_extname(tim):
    return 'MASK-%s-%s-%s' % (tim.imobj.camera, tim.imobj.expnum, tim.imobj.ccdname)

def get_old_mask_extname(tim):
    return '%s-%s-%s' % (tim.imobj.camera, tim.imobj.expnum, tim.imobj.ccdname)

def find_mask_in_outlier_file(F, tim):
    # This function exists to handle a backward-compatibility case (hsc-co-4)
    # F: fitsio.FITS object
    extname = get_mask_extname(tim)
    if extname in F:
        return extname
    extname = get_old_mask_extname(tim)
    if extname in F:
        return extname
    return None

# Creates the outliers-masked-{pos,neg} JPEGs and also applies the mask.
# (does not create -pre and -post jpegs!)
def recreate_outlier_jpegs(survey, tims, bands, targetwcs, brickname):
    from astrometry.util.resample import resample_with_wcs, OverlapError
    from legacypipe.bits import DQ_BITS
    from legacypipe.survey import imsave_jpeg

    badcoadds_pos = []
    badcoadds_neg = []
    H,W = targetwcs.shape
    apply_masks = True

    maskfn = survey.find_file('outliers_mask', brick=brickname, output=True)
    if not os.path.exists(maskfn):
        info('Failed to apply outlier mask: No such file:', maskfn)
        return False
    F = fitsio.FITS(maskfn)

    for band in bands:
        btims = [tim for tim in tims if tim.band == band]
        if len(btims) == 0:
            continue

        badcoadd_pos = np.zeros((H,W), np.float32)
        badcon_pos   = np.zeros((H,W), np.int16)
        badcoadd_neg = np.zeros((H,W), np.float32)
        badcon_neg   = np.zeros((H,W), np.int16)

        for tim in btims:
            # Resample
            try:
                Yo,Xo,Yi,Xi,_ = resample_with_wcs(
                    targetwcs, tim.subwcs, [], intType=np.int16)
            except OverlapError:
                continue

            # Get the mask
            extname = find_mask_in_outlier_file(F, tim)
            if extname is None:
                name = get_mask_extname(tim)
                info('WARNING: Did not find extension', name, 'in outlier-mask file', maskfn)
                return False
            mask = F[extname].read()
            hdr = F[extname].read_header()
            if mask.shape != tim.shape:
                info('Warning: Outlier mask', maskfn, 'does not match shape of tim', tim)
                return False
            x0 = hdr['X0']
            y0 = hdr['Y0']
            maskbits = get_bits_to_mask()
            if x0 != tim.x0 or y0 != tim.y0:
                info('Warning: Outlier mask', maskfn, 'x0,y0 does not match that of tim', tim)
                return False
            if apply_masks:
                # Apply this mask!
                tim.dq |= tim.dq_type(((mask & maskbits) > 0) * DQ_BITS['outlier'])
                tim.inverr[(mask & maskbits) > 0] = 0.
                tim.setInvError(tim.inverr)

            # Accumulate pos/neg coadds
            Ibad = np.flatnonzero((mask[Yi,Xi] & OUTLIER_POS) != 0)
            badcoadd_pos[Yo[Ibad],Xo[Ibad]] += tim.getImage()[Yi[Ibad],Xi[Ibad]]
            badcon_pos  [Yo[Ibad],Xo[Ibad]] += 1
            Ibad = np.flatnonzero((mask[Yi,Xi] & OUTLIER_NEG) != 0)
            badcoadd_neg[Yo[Ibad],Xo[Ibad]] += tim.getImage()[Yi[Ibad],Xi[Ibad]]
            badcon_neg  [Yo[Ibad],Xo[Ibad]] += 1

        badcoadd_pos /= np.maximum(badcon_pos, 1)
        badcoadd_neg /= np.maximum(badcon_neg, 1)
        del badcon_pos, badcon_neg
        badcoadds_pos.append(badcoadd_pos)
        badcoadds_neg.append(badcoadd_neg)

    with survey.write_output('outliers-masked-pos', brick=brickname) as out:
        rgb,kwa = survey.get_rgb(badcoadds_pos, bands)
        imsave_jpeg(out.fn, rgb, origin='lower', **kwa)
        del rgb
    del badcoadds_pos
    with survey.write_output('outliers-masked-neg', brick=brickname) as out:
        rgb,kwa = survey.get_rgb(badcoadds_neg, bands)
        imsave_jpeg(out.fn, rgb, origin='lower', **kwa)
        del rgb
    del badcoadds_neg
    return True

def read_outlier_mask_file(survey, tims, brickname, subimage=True, output=True, ps=None,
                           pos_neg_mask=None,
                           outlier_mask_file=None, apply_masks=True, get_headers=False):
    '''if subimage=True, assume that 'tims' are subimages, and demand that they have the same
    x0,y0 pixel offsets and size as the outlier mask files.

    if subimage=False, assume that 'tims' are full-CCD images, and
    apply the mask to the relevant subimage.

    *output* determines where we search for the file: treating it as output, or input?
    '''
    from legacypipe.bits import DQ_BITS
    headers = []
    if outlier_mask_file is None:
        if output == 'both':
            # Try both output=True and then output=False.
            fn = survey.find_file('outliers-mask', brick=brickname, output=True)
            if not os.path.exists(fn):
                fn2 = survey.find_file('outliers-mask', brick=brickname, output=False)
                info('Outlier mask does not exist:', fn)
                info('Trying outlier mask:', fn2)
                fn = fn2
        else:
            fn = survey.find_file('outliers-mask', brick=brickname, output=output)
    else:
        fn = outlier_mask_file
    if not os.path.exists(fn):
        info('Failed to apply outlier mask: No such file:', fn)
        return False
    F = fitsio.FITS(fn)
    for tim in tims:
        extname = find_mask_in_outlier_file(F, tim)
        if extname is None:
            name = get_mask_extname(tim)
            info('WARNING: Did not find extension', name, 'in outlier-mask file', fn)
            return False
        mask = F[extname].read()
        hdr = F[extname].read_header()
        if subimage:
            if mask.shape != tim.shape:
                info('Warning: Outlier mask', fn, 'does not match shape of tim', tim)
                return False
        if get_headers:
            headers.append(hdr)
        x0 = hdr['X0']
        y0 = hdr['Y0']
        maskbits = get_bits_to_mask()
        if subimage:
            if x0 != tim.x0 or y0 != tim.y0:
                info('Warning: Outlier mask', fn, 'x0,y0 does not match that of tim', tim)
                return False
            if apply_masks:
                # Apply this mask!
                tim.dq |= tim.dq_type(((mask & maskbits) > 0) * DQ_BITS['outlier'])
                tim.inverr[(mask & maskbits) > 0] = 0.
                tim.setInvError(tim.inverr)
            if pos_neg_mask is not None:
                pos_neg_mask |= mask
        else:
            from astrometry.util.miscutils import get_overlapping_region
            mh,mw = mask.shape
            th,tw = tim.shape
            my,ty = get_overlapping_region(tim.y0, tim.y0 + th - 1, y0, y0 + mh - 1)
            mx,tx = get_overlapping_region(tim.x0, tim.x0 + tw - 1, x0, x0 + mw - 1)
            if my == [] or mx == []:
                # no overlap
                continue
            # have to shift the "m" slices down by x0,y0
            my = slice(my.start - y0, my.stop - y0)
            mx = slice(mx.start - x0, mx.stop - x0)
            if apply_masks:
                # Apply this mask!
                tim.dq[ty, tx] |= tim.dq_type(((mask[my, mx] & maskbits) > 0) * DQ_BITS['outlier'])
                tim.inverr[ty, tx][(mask[my, mx] & maskbits) > 0] = 0.
                tim.setInvError(tim.inverr)
            if pos_neg_mask is not None:
                pos_neg_mask[ty,tx] |= mask[my, mx]

            if ps is not None:
                import pylab as plt
                debug('Mask extent: x [%i, %i], vs tim extent x [%i, %i]' % (x0, x0+mw, tim.x0, tim.x0+tw))
                debug('Mask extent: y [%i, %i], vs tim extent y [%i, %i]' % (y0, y0+mh, tim.y0, tim.y0+th))
                debug('x slice: mask', mx, 'tim', tx)
                debug('y slice: mask', my, 'tim', ty)
                debug('tim shape:', tim.shape)
                debug('mask shape:', mask.shape)
                newdq = np.zeros(tim.shape, bool)
                newdq[ty, tx] = ((mask[my, mx] & maskbits) > 0)
                debug('Total of', np.sum(newdq), 'pixels masked')
                plt.clf()
                plt.imshow(tim.getImage(), interpolation='nearest', origin='lower', vmin=-2.*tim.sig1, vmax=5.*tim.sig1, cmap='gray')
                ax = plt.axis()
                from legacypipe.detection import plot_boundary_map
                plot_boundary_map(newdq, iterations=3, rgb=(0,128,255))
                plt.axis(ax)
                ps.savefig()
                plt.axis([tx.start, tx.stop, ty.start, ty.stop])
                ps.savefig()

    if get_headers:
        return headers
    return True

def mask_outlier_pixels(survey, tims, bands, targetwcs, brickname, version_header,
                        mp=None, plots=False, ps=None, make_badcoadds=True,
                        refobjs=None, write_mask_file=True):
    from legacypipe.bits import DQ_BITS
    from scipy.ndimage import binary_dilation

    H,W = targetwcs.shape

    if make_badcoadds:
        badcoadds_pos = []
        badcoadds_neg = []
    else:
        badcoadds_pos = None
        badcoadds_neg = None

    star_veto = np.zeros(targetwcs.shape, bool)
    if refobjs:
        gaia = refobjs[refobjs.isgaia]
        # Not moving Gaia stars to epoch of individual images...
        _,bx,by = targetwcs.radec2pixelxy(gaia.ra, gaia.dec)
        bx -= 1.
        by -= 1.
        # Radius to mask around Gaia stars, in arcsec
        radius = 1.0
        pixrad = radius / targetwcs.pixel_scale()
        for x,y in zip(bx,by):
            xlo = int(np.clip(np.floor(x - pixrad), 0, W-1))
            xhi = int(np.clip(np.ceil (x + pixrad), 0, W-1))
            ylo = int(np.clip(np.floor(y - pixrad), 0, H-1))
            yhi = int(np.clip(np.ceil (y + pixrad), 0, H-1))
            if xlo == xhi or ylo == yhi:
                continue
            r2 = (((np.arange(ylo,yhi+1) - y)**2)[:,np.newaxis] +
                  ((np.arange(xlo,xhi+1) - x)**2)[np.newaxis,:])
            star_veto[ylo:yhi+1, xlo:xhi+1] |= (r2 < pixrad**2)

    # if plots:
    #     import pylab as plt
    #     plt.clf()
    #     plt.imshow(star_veto, interpolation='nearest', origin='lower',
    #                vmin=0, vmax=1, cmap='hot')
    #     ax = plt.axis()
    #     plt.plot(bx, by, 'r.')
    #     plt.axis(ax)
    #     plt.title('Star vetos')
    #     ps.savefig()
 
    with (survey.write_output('outliers-mask', brick=brickname)
          if write_mask_file
          else EmptyContextManager()) as out:

        if write_mask_file:
            # empty Primary HDU
            out.fits.write(None, header=version_header)

        for band in bands:
            btims = [tim for tim in tims if tim.band == band]
            if len(btims) == 0:
                continue
            debug(len(btims), 'images for band', band)
            halolight = subtracted_halos(btims, targetwcs, mp)

            H,W = targetwcs.shape
            # Build blurred reference image
            sigs = np.array([tim.psf_sigma for tim in btims])
            debug('PSF sigmas:', sigs)
            targetsig = max(sigs) + 0.5
            addsigs = np.sqrt(targetsig**2 - sigs**2)
            debug('Target sigma:', targetsig)
            debug('Blur sigmas:', addsigs)
            coimg = np.zeros((H,W), np.float32)
            cow   = np.zeros((H,W), np.float32)
            # number of images near saturation, which are not in the coadd
            nsat  = np.zeros((H,W), np.int16)
            nimgs = np.zeros((H,W), np.int16)
            minimg = np.empty((H,W), np.float32)
            maximg = np.empty((H,W), np.float32)
            # weight of the min/max
            minwt = np.zeros((H,W), np.float32)
            maxwt = np.zeros((H,W), np.float32)
            # which image is the min/max (-1: none)
            minidx = np.full((H,W), -1, np.int32)
            maxidx = np.full((H,W), -1, np.int32)
            minimg[:,:] = +1e30
            maximg[:,:] = -1e30

            results = mp.imap_unordered(
                shared.returns(blur_resample_one, mp), [(i_btim,tim,sig,targetwcs)
                                    for i_btim,(tim,sig) in enumerate(zip(btims,addsigs))])
            for i_btim,r in results:
                if r is None:
                    continue
                Yo,Xo,iacc,wacc,sacc = r
                if sacc is not None:
                    nsat[Yo[sacc],Xo[sacc]] += 1
                if coadd_accum.blur(Yo,Xo,iacc,wacc, coimg,cow,nimgs, minimg,maximg,minwt,maxwt, minidx,maxidx, i_btim):
                    # compiled sums
                    del Yo,Xo,iacc,wacc,sacc,r
                    continue
                coimg[Yo,Xo] += iacc * wacc
                cow  [Yo,Xo] += wacc
                nimgs[Yo,Xo] += (wacc > 0)
                K = np.flatnonzero((iacc < minimg[Yo,Xo]) * (wacc > 0))
                if len(K) > 0:
                    minimg[Yo[K], Xo[K]] = iacc[K]
                    minwt [Yo[K], Xo[K]] = wacc[K]
                    minidx[Yo[K], Xo[K]] = i_btim
                K = np.flatnonzero((iacc > maximg[Yo,Xo]) * (wacc > 0))
                if len(K) > 0:
                    maximg[Yo[K], Xo[K]] = iacc[K]
                    maxwt [Yo[K], Xo[K]] = wacc[K]
                    maxidx[Yo[K], Xo[K]] = i_btim
                del Yo,Xo,iacc,wacc,sacc
                del r
            del results

            # Produce a clipped weighted coadd where we have enough overlapping pixels.
            K = np.flatnonzero(nimgs >= 5)
            info('Outliers in %s band: %i of %i coadd pixels have >= 5 exposures' %
                 (band, len(K), nimgs.size))
            if len(K):
                coimg.flat[K] -= (minwt.flat[K] * minimg.flat[K] + maxwt.flat[K] * maximg.flat[K])
                cow  .flat[K] -= (minwt.flat[K]                  + maxwt.flat[K])

            # where nothing was clipped, every exposure is still in the coadd
            minidx[nimgs < 5] = -1
            maxidx[nimgs < 5] = -1

            # Near its own saturated pixels, an image is neither in the coadd
            # nor tested (near_saturated).  The others are still tested there,
            # if more of the images they are compared with are usable than
            # near saturation (compare_one), but not around a star that
            # saturates in any image (sat_star_veto).
            veto = star_veto
            if refobjs:
                veto = np.logical_or(veto, (nsat > 0) * sat_star_veto(nsat, bx, by, targetwcs.pixel_scale()))

            # if plots:
            #     plt.clf()
            #     plt.imshow(veto, interpolation='nearest', origin='lower', cmap='gray')
            #     plt.title('SATUR, BLEED veto (%s band)' % band)
            #     ps.savefig()

            coimg, cow, minidx, maxidx, veto, nsat, nimgs = [shared.share(a) for a in (coimg, cow, minidx, maxidx, veto, nsat, nimgs)]
            if halolight is not None:
                halolight = shared.share(halolight)
            R = mp.imap(
                compare_one, [(i_btim, tim, sig, targetwcs, coimg, cow, minidx, maxidx, veto, nsat, nimgs, halolight, make_badcoadds, plots,ps)
                              for i_btim,(tim,sig) in enumerate(zip(btims,addsigs))])
            keep = (coimg, cow, minidx, maxidx, veto, nsat, nimgs, halolight)      # until the workers have read them
            del coimg, cow, veto, minidx, maxidx, nsat, nimgs, halolight

            badcoadd_pos = None
            badcoadd_neg = None
            if make_badcoadds:
                badcoadd_pos = np.zeros((H,W), np.float32)
                badcon_pos   = np.zeros((H,W), np.int16)
                badcoadd_neg = np.zeros((H,W), np.float32)
                badcon_neg   = np.zeros((H,W), np.int16)

            for i_btim,r in R:
                tim = btims[i_btim]
                if r is None:
                    # none masked
                    mask = np.zeros(tim.shape, np.uint8)
                else:
                    mask,badco = r
                    if make_badcoadds:
                        badhot, badcold = badco
                        yo,xo,bimg = badhot
                        badcoadd_pos[yo, xo] += bimg
                        badcon_pos  [yo, xo] += 1
                        yo,xo,bimg = badcold
                        badcoadd_neg[yo, xo] += bimg
                        badcon_neg  [yo, xo] += 1
                        del yo,xo,bimg, badhot,badcold
                    del badco
                del r

                # Apply the mask!
                maskbits = get_bits_to_mask()
                tim.inverr[(mask & maskbits) > 0] = 0.
                tim.setInvError(tim.inverr)
                tim.dq[(mask & maskbits) > 0] |= tim.dq_type(DQ_BITS['outlier'])

                if not write_mask_file:
                    continue
                # Write output!
                from legacypipe.utils import copy_header_with_wcs
                hdr = copy_header_with_wcs(None, tim.subwcs)
                hdr.add_record(dict(name='IMTYPE', value='outlier_mask',
                                    comment='LegacySurvey image type'))
                hdr.add_record(dict(name='CAMERA',  value=tim.imobj.camera))
                hdr.add_record(dict(name='EXPNUM',  value=tim.imobj.expnum))
                hdr.add_record(dict(name='CCDNAME', value=tim.imobj.ccdname))
                hdr.add_record(dict(name='X0', value=tim.x0))
                hdr.add_record(dict(name='Y0', value=tim.y0))

                extname = get_mask_extname(tim)
                out.fits.write(mask, header=hdr, extname=extname)
            del R, keep

            if make_badcoadds:
                badcoadd_pos /= np.maximum(badcon_pos, 1)
                badcoadd_neg /= np.maximum(badcon_neg, 1)
                del badcon_pos, badcon_neg
                badcoadds_pos.append(badcoadd_pos)
                badcoadds_neg.append(badcoadd_neg)

    return badcoadds_pos,badcoadds_neg

# The light of subtracted halos is looked up in cells of so many pixels of the
# brick.  HALO_TOL of it counts as light of the images in the relative
# difference, which has to be above 2 for an outlier.
HALO_STEP = 8
HALO_TOL = 0.5

def halo_light_one(X):
    '''Light of the halos that were subtracted from one image
    (halos.subtract_halos) in the middle of the cells of HALO_STEP x HALO_STEP
    pixels of the brick; zero outside of the image.'''
    from legacypipe.halos import HALO_BLOCK
    halo, subwcs, targetwcs = X
    H,W = targetwcs.shape
    h,w = subwcs.shape
    y,x = np.mgrid[0:H:HALO_STEP, 0:W:HALO_STEP] + (HALO_STEP + 1.) / 2.
    ra,dec = targetwcs.pixelxy2radec(x.ravel(), y.ravel())[-2:]
    _,xx,yy = subwcs.radec2pixelxy(ra, dec)
    xx = np.round(xx - 1.).astype(int)
    yy = np.round(yy - 1.).astype(int)
    light = np.zeros(x.size, np.float32)
    k = np.flatnonzero((xx >= 0) * (xx < w) * (yy >= 0) * (yy < h))
    light[k] = halo[yy[k] // HALO_BLOCK, xx[k] // HALO_BLOCK]
    return light.reshape(x.shape)

def subtracted_halos(tims, targetwcs, mp):
    '''The light of the halos that were subtracted from the images *tims*, in
    cells of the brick, where it was brightest of all images; None if none was
    subtracted yet.'''
    args = [(tim.halo_light, tim.subwcs, targetwcs) for tim in tims
            if getattr(tim, 'halo_light', None) is not None]
    light = None
    if len(args) == 0:
        return light
    for h in (mp.imap_unordered(halo_light_one, args) if mp is not None else map(halo_light_one, args)):
        light = h if light is None else np.maximum(light, h)
    return light

def sat_star_veto(nsat, bx, by, pixscale, center=1., radius=5.):
    '''Discs of *radius* arcsec around the stars at *bx*, *by* (0-indexed) that
    are saturated in any exposure (*nsat* > 0 within *center* arcsec).'''
    H,W = nsat.shape
    veto = np.zeros((H,W), bool)
    r1 = center / pixscale
    r2 = radius / pixscale
    for x,y in zip(bx,by):
        if not (x > -r2 and y > -r2 and x < W+r2 and y < H+r2):
            continue
        xlo,xhi = [int(np.clip(np.round(x+d), 0, W)) for d in (-r2, r2+1)]
        ylo,yhi = [int(np.clip(np.round(y+d), 0, H)) for d in (-r2, r2+1)]
        if xlo == xhi or ylo == yhi:
            continue
        d2 = (((np.arange(ylo,yhi) - y)**2)[:,np.newaxis] +
              ((np.arange(xlo,xhi) - x)**2)[np.newaxis,:])
        if np.any((nsat[ylo:yhi, xlo:xhi] > 0) * (d2 < r1**2)):
            veto[ylo:yhi, xlo:xhi] |= (d2 < r2**2)
    return veto

def near_saturated(tim, sig):
    '''Pixels of *tim* that may be affected by its saturated pixels once it is
    blurred by *sig* pixels; two boolean images, or (None, None) if there are
    no saturated pixels.

    The first is for the comparison coadd: within 10 pixels of a saturated
    pixel, 3 pixels of a bleed trail, or 4 *sig* (where gaussian_filter ends)
    if that is more, because masked pixels have been filled in from the coadd.

    The second is for testing the image itself: the same, but still 3 pixels
    for bleed trails, so that charge spilled beside a trail can be found.'''
    from legacypipe.bits import DQ_BITS
    from scipy.ndimage import maximum_filter
    blur = int(np.ceil(4. * sig))
    ref = own = None
    for bit,growref,growown in [('satur', max(10, blur), max(10, blur)),
                                ('bleed', max( 3, blur), 3)]:
        bad = ((tim.dq & DQ_BITS[bit]) != 0).astype(np.uint8)
        if not np.any(bad):
            continue
        bref = maximum_filter(bad, size=2*growref+1) > 0
        bown = bref if growown == growref else (maximum_filter(bad, size=2*growown+1) > 0)
        ref = bref if ref is None else (ref | bref)
        own = bown if own is None else (own | bown)
    return ref,own

def compare_one(X):
    from scipy.ndimage.filters import gaussian_filter
    from scipy.ndimage import binary_dilation
    from astrometry.util.resample import resample_with_wcs,OverlapError

    (i_tim,tim,sig,targetwcs, coimg,cow, minidx,maxidx, veto, nsat,nimgs, halolight, make_badcoadds, plots,ps) = X
    if plots:
        import pylab as plt
    H,W = targetwcs.shape
    img = gaussian_filter(tim.getImage(), sig)
    try:
        Yo,Xo,Yi,Xi,[rimg] = resample_with_wcs(
            targetwcs, tim.subwcs, [img], intType=np.int16)
    except OverlapError:
        return i_tim,None
    del img
    blurnorm = 1./(2. * np.sqrt(np.pi) * sig)
    wt = tim.getInvvar()[Yi,Xi] / np.float32(blurnorm**2)
    # near its own saturated pixels, this image is not in the coadd (blur_resample_one) and is not tested
    test = (veto[Yo,Xo] == False)
    sat,own = near_saturated(tim, sig)
    # how many of the other images are near saturation here, how many are usable
    nsat = nsat[Yo,Xo]
    nuse = nimgs[Yo,Xo] - (wt > 0)
    if sat is not None:
        sat = sat[Yi,Xi]
        test[own[Yi,Xi]] = False
        nsat = nsat - sat
        nuse += sat * (wt > 0)
    del own
    test[(nsat > 0) * (nsat >= nuse)] = False
    del nsat, nuse
    if Xi.dtype != np.int16:
        Yi = Yi.astype(np.int16)
        Xi = Xi.astype(np.int16)
    # Compare against reference image...
    maskedpix = np.zeros(tim.shape, np.uint8)
    # Subtract this image from the coadd
    # (unless it was already removed as the minimum or maximum)
    ownwt = np.where((minidx[Yo,Xo] == i_tim) | (maxidx[Yo,Xo] == i_tim), 0., wt).astype(np.float32)
    if sat is not None:
        ownwt[sat] = 0.
        del sat
    otherwt = cow[Yo,Xo] - ownwt
    otherimg = (coimg[Yo,Xo] - rimg*ownwt) / np.maximum(otherwt, 1e-16)
    this_sig1 = 1./np.sqrt(np.median(wt[wt>0]))

    ## FIXME -- this image edges??

    # Compute the error on our estimate of (thisimg - co) =
    # sum in quadrature of the errors on thisimg and co.
    with np.errstate(divide='ignore', invalid='ignore'):
        diffvar = 1./wt + 1./otherwt
        sndiff = (rimg - otherimg) / np.sqrt(diffvar)

    # Where the halos of stars have been subtracted already: an image is an
    # outlier only if it differs by more than the light that was subtracted,
    # because the models of the halos are right to 10 to 20% only.
    light = otherimg
    if halolight is not None:
        light = np.maximum(otherimg, HALO_TOL * halolight[Yo // HALO_STEP, Xo // HALO_STEP])

    with np.errstate(divide='ignore'):
        reldiff = ((rimg - otherimg) / np.maximum(light, this_sig1))
    del light

    if plots:
        plt.clf()
        showimg = np.zeros((H,W),np.float32)
        showimg[Yo,Xo] = otherimg
        plt.subplot(2,3,1)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=-0.01, vmax=0.1,
                   cmap='gray')
        plt.title('other images')
        showimg[Yo,Xo] = otherwt
        plt.subplot(2,3,2)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=0)
        plt.title('other wt')
        showimg[Yo,Xo] = sndiff
        plt.subplot(2,3,3)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=-10, vmax=10,cmap='RdBu_r')
        plt.title('S/N diff')
        showimg[Yo,Xo] = rimg
        plt.subplot(2,3,4)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=-0.01, vmax=0.1,
                   cmap='gray')
        plt.title('this image')
        showimg[Yo,Xo] = wt
        plt.subplot(2,3,5)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=0)
        plt.title('this wt')
        plt.suptitle(tim.name)
        showimg[Yo,Xo] = reldiff
        plt.subplot(2,3,6)
        plt.imshow(showimg, interpolation='nearest', origin='lower', vmin=-4, vmax=4, cmap='RdBu_r')
        plt.title('rel diff')
        ps.savefig()

        # from astrometry.util.plotutils import loghist
        # plt.clf()
        # loghist(sndiff.ravel(), reldiff.ravel(),
        #         bins=100)
        # plt.xlabel('S/N difference')
        # plt.ylabel('Relative difference')
        # plt.title('Outliers: ' + tim.name)
        # ps.savefig()

    del otherimg

    # Significant pixels
    hotpix = ((sndiff > 5.) * (reldiff > 2.) *
              (otherwt > 1e-16) * (wt > 0.) *
              test)

    coldpix = ((sndiff < -5.) * (reldiff < -2.) *
               (otherwt > 1e-16) * (wt > 0.) *
               test)

    del reldiff, otherwt

    if (not np.any(hotpix)) and (not np.any(coldpix)):
        return i_tim,None

    hot = np.zeros((H,W), bool)
    hot[Yo,Xo] = hotpix
    cold = np.zeros((H,W), bool)
    cold[Yo,Xo] = coldpix
    del hotpix, coldpix

    snmap = np.zeros((H,W), np.float32)
    snmap[Yo,Xo] = sndiff

    hot = binary_dilation(hot, iterations=1)
    cold = binary_dilation(cold, iterations=1)
    if plots:
        heat = np.zeros(hot.shape, np.int8)
        heat += hot
        heat -= cold
    # "warm"
    hot = np.logical_or(hot,
                        binary_dilation(hot, iterations=5) * (snmap > 3.))
    hot = binary_dilation(hot, iterations=1)
    cold = np.logical_or(cold,
                         binary_dilation(cold, iterations=5) * (snmap < -3.))
    cold = binary_dilation(cold, iterations=1)

    if plots:
        heat += hot
        heat -= cold
    # "lukewarm"
    hot = np.logical_or(hot,
                        binary_dilation(hot, iterations=5) * (snmap > 2.))
    hot = binary_dilation(hot, iterations=3)
    cold = np.logical_or(cold,
                         binary_dilation(cold, iterations=5) * (snmap < -2.))
    cold = binary_dilation(cold, iterations=3)

    if plots:
        heat += hot
        heat -= cold
        plt.clf()
        plt.imshow(heat, interpolation='nearest', origin='lower', cmap='RdBu_r', vmin=-3, vmax=+3)
        plt.title(tim.name + ': outliers')
        ps.savefig()
        del heat

    del snmap

    badco = None
    if make_badcoadds:
        bad, = np.nonzero(hot[Yo,Xo])
        badhot = (Yo[bad], Xo[bad], tim.getImage()[Yi[bad],Xi[bad]])
        bad, = np.nonzero(cold[Yo,Xo])
        badcold = (Yo[bad], Xo[bad], tim.getImage()[Yi[bad],Xi[bad]])
        badco = badhot,badcold

    # Actually do the masking!
    # Resample "hot" (in brick coords) back to tim coords.
    try:
        mYo,mXo,mYi,mXi,_ = resample_with_wcs(
            tim.subwcs, targetwcs, intType=np.int16)
    except OverlapError:
        return i_tim,None
    Ibad, = np.nonzero(hot[mYi,mXi])
    Ibad2, = np.nonzero(cold[mYi,mXi])
    info(tim, ': masking', len(Ibad), 'positive outlier pixels and', len(Ibad2), 'negative outlier pixels')
    maskedpix[mYo[Ibad],  mXo[Ibad]]  = OUTLIER_POS
    maskedpix[mYo[Ibad2], mXo[Ibad2]] = OUTLIER_NEG

    return i_tim, (maskedpix,badco)


def blur_resample_one(X):
    from scipy.ndimage.filters import gaussian_filter
    from astrometry.util.resample import resample_with_wcs,OverlapError

    i_tim,tim,sig,targetwcs = X

    img = gaussian_filter(tim.getImage(), sig)
    try:
        Yo,Xo,Yi,Xi,[rimg] = resample_with_wcs(
            targetwcs, tim.subwcs, [img], intType=np.int16)
    except OverlapError:
        return i_tim, None
    del img
    blurnorm = 1./(2. * np.sqrt(np.pi) * sig)
    wt = tim.getInvvar()[Yi,Xi] / np.float32(blurnorm**2)
    # no weight near saturated pixels of this image
    sat,_ = near_saturated(tim, sig)
    if sat is not None:
        sat = sat[Yi,Xi]
        wt[sat] = 0.
    return i_tim, (Yo, Xo, rimg, wt, sat)

def patch_from_coadd(coimgs, targetwcs, bands, tims, mp=None):
    H,W = targetwcs.shape
    ibands = dict([(b,i) for i,b in enumerate(bands)])
    for tim in tims:
        ie = tim.getInvError()
        img = tim.getImage()
        if np.any(ie == 0):
            # Patch from the coadd
            # resample from coadd to img -- nearest-neighbour
            iy,ix = np.nonzero(ie == 0)
            if len(iy) == 0:
                continue
            ra,dec = tim.subwcs.pixelxy2radec(ix+1, iy+1)[-2:]
            _,xx,yy = targetwcs.radec2pixelxy(ra, dec)
            xx = (xx - 1. + 0.5).astype(np.int16)
            yy = (yy - 1. + 0.5).astype(np.int16)
            keep = (xx >= 0) * (xx < W) * (yy >= 0) * (yy < H)
            if not np.any(keep):
                continue
            img[iy[keep],ix[keep]] = coimgs[ibands[tim.band]][yy[keep],xx[keep]]
