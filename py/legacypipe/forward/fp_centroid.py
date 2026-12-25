"""Centroids of Gaia stars on Community Pipeline DECam images with the existing PsfEx models (2026-12-21).

For each CCD of one exposure: Gaia stars (catalog of $FORWARD_GAIA_DIR, proper motion and parallax at mid-exposure) are placed
with the pipeline WCS of the image header; for every star a stamp of (2R+1)^2 pixels is fitted with sky + flux * PSF(x - x0, y - y0),
the PSF being the PsfEx model of the DR11 calibration file at the star (polynomial of degree POLDEG1 in x, y of the basis
images, sampling 1), shifted to the sub-pixel position with a Lanczos-3 kernel.  x0, y0, flux and sky are free; all stars
of a CCD are fitted at once (Gauss-Newton, linear in sky, flux, flux*dx, flux*dy).  Pixel convention: (0, 0) is the center of
the first pixel.  Weights: the pipeline weight map (--weights oow), or uniform within the stamp from the scatter of the stamp
border (--weights none: the weight file is then not read).  Pixels with a non-zero data-quality value get no weight.

usage: python -m legacypipe.forward.fp_centroid OOI.fits.fz PSFEX.fits OUT.fits [--weights oow|none] [--radius 10] [--gmin 13 --gmax 19.5]
           [--ccds N4,S4] [--photom FILE-photom.fits (compare with the legacyzpts centroids)]
       python -m legacypipe.forward.fp_centroid LIST.fits x OUTDIR --nproc N [--part K/M] [...]      (production)
Production: LIST.fits is a table of exposures (chunk, expnum, ooi, psfex; studies/centroid_chunks.py: sorted by sky position, so
that one process reads each part of the Gaia catalog once).  One output file per chunk, OUTDIR/centroid-<chunk>.fits: HDU STARS
(a row per fitted star) and HDU EXPOSURES (a row per exposure: expnum, band, mjd_mid, exptime, airmass, nstar, seconds, error).
A chunk whose file exists is skipped; --part K/M takes every M-th chunk starting at K of a fixed random order of the chunks.
--steal 1 (a helper started on a node whose own part is done): the chunks still missing of all parts, each part from its end.
STARS: expnum, ccdname, source_id, g, bp_rp, ra, dec (Gaia position at mid-exposure, deg), x_fit, y_fit, dx_ref, dy_ref (fit minus the
position of the pipeline WCS), x_err, y_err [pixel], flux, flux_err, sky [image units], rchi2, fracmasked, niter.  Stars whose
stamp is more than half masked or whose flux is not positive are not written (counted in EXPOSURES.nfail)."""
import sys, os, time, argparse, numpy as np, fitsio

def lanczos3(t):
    t = np.asarray(t, float); o = np.sinc(t) * np.sinc(t / 3.); o[np.abs(t) >= 3.] = 0.; return o

def psfex_terms(deg):                                  # order of the basis images of a PsfEx model: ii = j + (deg + 1) k - k (k - 1) / 2 for x^j y^k
    T = [None] * ((deg + 1) * (deg + 2) // 2)
    for d in range(deg + 1):
        for j in range(d + 1):
            k = d - j; T[j + (deg + 1) * k - (k * (k - 1)) // 2] = (j, k)
    return T

def fit_ccd(img, wt, dq, x0, y0, bases, pol, R=10, iters=6, xp=np, batch=4000):
    """fit_batch for all stars of a CCD, at most `batch` stars at a time (memory)."""
    if len(x0) <= batch: return fit_batch(img, wt, dq, x0, y0, bases, pol, R, iters, xp)
    P = [fit_batch(img, wt, dq, x0[i:i + batch], y0[i:i + batch], bases, pol, R, iters, xp) for i in range(0, len(x0), batch)]
    return {k: np.concatenate([p[k] for p in P]) for k in P[0]}

def fit_batch(img, wt, dq, x0, y0, bases, pol, R=10, iters=6, xp=np):
    """Fit all stars of one CCD.  img, wt (or None), dq (or None): 2-d arrays; x0, y0: starting positions (0-indexed); bases
    (nb, h, w) and pol = (deg, xzero, xscale, yzero, yscale) of the PsfEx model.  xp: numpy or cupy.  Returns a dict of arrays."""
    deg, xz, xs, yz, ys = pol; H, W = img.shape; N = len(x0); S = 2 * R + 1; pad = 4; hb = bases.shape[1] // 2
    xs = xs if xs else 1.; ys = ys if ys else 1.         # a constant PSF (degree 0) can come with POLSCAL = 0
    assert hb >= R + pad + 1
    nb = (deg + 1) * (deg + 2) // 2                    # a file can hold more planes than the degree of that CCD uses
    bc = xp.asarray(bases[:nb, hb - R - pad:hb + R + pad + 1, hb - R - pad:hb + R + pad + 1], dtype=xp.float64)      # (nb, S + 2 pad, S + 2 pad)
    x = xp.asarray(x0, dtype=xp.float64).copy(); y = xp.asarray(y0, dtype=xp.float64).copy(); img = xp.asarray(img); off = xp.arange(-R, R + 1); taps = xp.arange(-3, 4)
    ok = xp.ones(N, bool); nit = xp.zeros(N, xp.int32); tm = psfex_terms(deg)
    for it in range(iters):
        ix = xp.clip(xp.rint(x).astype(xp.int64), R, W - R - 1); iy = xp.clip(xp.rint(y).astype(xp.int64), R, H - R - 1); dx = x - ix; dy = y - iy
        yy = iy[:, None, None] + off[None, :, None]; xx = ix[:, None, None] + off[None, None, :]; D = img[yy, xx].astype(xp.float64)
        if True:
            if wt is not None: Wm = xp.asarray(wt)[yy, xx].astype(xp.float64)
            else:
                b = xp.concatenate([D[:, 0, :], D[:, -1, :], D[:, 1:-1, 0], D[:, 1:-1, -1]], 1); med = xp.median(b, 1); s = 1.4826 * xp.median(xp.abs(b - med[:, None]), 1)
                Wm = xp.broadcast_to((1. / xp.maximum(s, 1e-6) ** 2)[:, None, None], D.shape).copy()
            if dq is not None: Wm = Wm * (xp.asarray(dq)[yy, xx] == 0)
            Wm = xp.where(xp.isfinite(D) & xp.isfinite(Wm) & (Wm > 0), Wm, 0.); D = xp.where(Wm > 0, D, 0.)
        pv = xp.stack([((x - xz) / xs) ** j * ((y - yz) / ys) ** k for j, k in tm], 1)                              # (N, nb)
        kx = lanczos3_xp(dx[:, None] + taps[None, :], xp); ky = lanczos3_xp(dy[:, None] + taps[None, :], xp); kx /= kx.sum(1, keepdims=True); ky /= ky.sum(1, keepdims=True)
        # shifted model on (S + 2)^2 pixels: the polynomial combination of the basis images, then the 7 taps along x and the 7 along y
        Sp = S + 2; c0 = pad - 1; psfN = xp.einsum('nk,kij->nij', pv, bc); Q = xp.zeros((N, psfN.shape[1], Sp)); P = xp.zeros((N, Sp, Sp))
        for b_ in range(7): Q += kx[:, b_, None, None] * psfN[:, :, c0 + b_ - 3:c0 + b_ - 3 + Sp]
        for a_ in range(7): P += ky[:, a_, None, None] * Q[:, c0 + a_ - 3:c0 + a_ - 3 + Sp, :]
        M = P[:, 1:-1, 1:-1]; Mx = -(P[:, 1:-1, 2:] - P[:, 1:-1, :-2]) / 2.; My = -(P[:, 2:, 1:-1] - P[:, :-2, 1:-1]) / 2.
        A = xp.stack([xp.ones_like(M), M, Mx, My], -1).reshape(N, S * S, 4); w = Wm.reshape(N, S * S); d = D.reshape(N, S * S)
        NN = xp.einsum('npi,np,npj->nij', A, w, A); RR = xp.einsum('npi,np,np->ni', A, w, d)
        good = (w > 0).sum(1) >= 0.5 * S * S; NN[~good] = xp.eye(4); RR[~good] = 0.
        try: sol = xp.linalg.solve(NN, RR[:, :, None])[:, :, 0]
        except Exception: sol = xp.stack([xp.linalg.lstsq(NN[i], RR[i], rcond=None)[0] for i in range(N)])
        F = sol[:, 1]; ok = good & (F > 0); Fs = xp.where(ok, F, 1.); sx = xp.clip(sol[:, 2] / Fs, -1., 1.); sy = xp.clip(sol[:, 3] / Fs, -1., 1.)
        mv = ok & (nit == it); x = xp.where(mv, x + sx, x); y = xp.where(mv, y + sy, y); nit = xp.where(mv & (xp.hypot(sx, sy) > 2e-4), nit + 1, nit)
        if it >= 2 and not bool((mv & (xp.hypot(sx, sy) > 2e-4)).any()): break
    C = xp.linalg.pinv(NN); res = d - xp.einsum('npi,ni->np', A, sol); chi2 = (w * res * res).sum(1); ndf = xp.maximum((w > 0).sum(1) - 4, 1)
    fm = (M * (Wm == 0)).sum((1, 2)) / xp.maximum(M.sum((1, 2)), 1e-12)
    out = dict(x_fit=x, y_fit=y, x_err=xp.sqrt(xp.abs(C[:, 2, 2])) / Fs, y_err=xp.sqrt(xp.abs(C[:, 3, 3])) / Fs, flux=F, flux_err=xp.sqrt(xp.abs(C[:, 1, 1])), sky=sol[:, 0], rchi2=chi2 / ndf, fracmasked=fm, niter=nit, ok=ok)
    return {k: (v.get() if hasattr(v, 'get') else np.asarray(v)) for k, v in out.items()}

def lanczos3_xp(t, xp):
    o = xp.sinc(t) * xp.sinc(t / 3.); return xp.where(xp.abs(t) >= 3., 0., o)

GCACHE = {}
def gaia_pix(p, gmax, maxrows=6000000):                # Gaia stars of one healpix pixel (nside 32), kept in memory up to maxrows rows
    from legacypipe.forward.fp_distort import gaia_read_pix
    if p not in GCACHE:
        while GCACHE and sum(len(v) for v in GCACHE.values()) > maxrows: GCACHE.pop(next(iter(GCACHE)))
        GCACHE[p] = gaia_read_pix(p, ['SOURCE_ID', 'RA', 'DEC', 'PMRA', 'PMDEC', 'PARALLAX', 'REF_EPOCH', 'PHOT_G_MEAN_MAG', 'BP_RP'], gmax)
    return GCACHE[p]

SDT = [('expnum', 'i4'), ('ccdname', 'S3'), ('source_id', 'i8'), ('g', 'f4'), ('bp_rp', 'f4'), ('ra', 'f8'), ('dec', 'f8'), ('x_fit', 'f8'), ('y_fit', 'f8'), ('dx_ref', 'f4'), ('dy_ref', 'f4'),
       ('x_err', 'f4'), ('y_err', 'f4'), ('flux', 'f4'), ('flux_err', 'f4'), ('sky', 'f4'), ('rchi2', 'f4'), ('fracmasked', 'f4'), ('niter', 'i1')]
EDT = [('expnum', 'i4'), ('band', 'S1'), ('mjd_mid', 'f8'), ('exptime', 'f4'), ('airmass', 'f4'), ('nccd', 'i2'), ('nstar', 'i4'), ('nfail', 'i4'), ('seconds', 'f4'), ('t_gaia', 'f4'), ('t_read', 'f4'), ('t_fit', 'f4'), ('error', 'S120')]
unit = lambda ra, dec: np.stack([np.cos(np.deg2rad(dec)) * np.cos(np.deg2rad(ra)), np.cos(np.deg2rad(dec)) * np.sin(np.deg2rad(ra)), np.sin(np.deg2rad(dec))], 1)

def core(a, ooi, psfex):
    """All stars of one exposure.  Returns (STARS rows, EXPOSURES row, the full result arrays, the times of the stages)."""
    T = dict(gaia=0., header=0., image=0., weight=0., dq=0., wcs=0., fit=0., psfex=0.); t00 = time.time(); xp = np
    if a.gpu: import cupy as xp
    import healpy as hp
    from astropy.wcs import WCS
    from astropy.io import fits as afits
    from legacypipe.forward.fp_distort import gaia_epoch
    t0 = time.time(); PS = fitsio.read(psfex); pname = [str(s).strip() for s in PS['ccdname']]; T['psfex'] = time.time() - t0
    # a CCD without a usable PsfEx model (NaN, or a zero scale) is left out, not the whole exposure
    pok = np.isfinite(PS['psf_mask'].reshape(len(PS), -1)).all(1) & np.isfinite(PS['polzero1'] + PS['polzero2'] + PS['polscal1'] + PS['polscal2']) & ((PS['poldeg1'] == 0) | ((PS['polscal1'] != 0) & (PS['polscal2'] != 0)))
    F = fitsio.FITS(ooi)
    with afits.open(ooi) as A0: h0 = {k: A0[0].header.get(k) for k in ('EXPNUM', 'EXPTIME', 'FILTER', 'MJD-OBS', 'AIRMASS')}   # astropy, not fitsio: a comment with bytes that are not ASCII leaves an error in cfitsio that breaks the next write
    expnum = int(h0['EXPNUM']); exptime = float(h0['EXPTIME']); band = str(h0['FILTER']).strip()[0]; mjd = float(h0['MJD-OBS']) + 0.5 * exptime / 86400.
    Fw = fitsio.FITS(ooi.replace('_ooi_', '_oow_')) if a.weights == 'oow' else None; Fd = None if a.nodq else fitsio.FITS(ooi.replace('_ooi_', '_ood_'))
    names = [F[k].get_extname().strip() for k in range(1, len(F))]; want = a.ccds.split(',') if a.ccds else names
    t1 = time.time(); AH = afits.open(ooi); hdrs = {n: AH[n].header for n in names if n in want}; T['header'] = time.time() - t1
    t1 = time.time(); wcs = {n: WCS(hdrs[n]) for n in hdrs}; cen = np.array([wcs[n].all_pix2world(1023., 2047., 0) for n in wcs]); T['wcs'] += time.time() - t1
    t1 = time.time(); v = unit(cen[:, 0], cen[:, 1]); vc = v.mean(0); vc /= np.linalg.norm(vc)
    rad = np.arccos(np.clip(v @ vc, -1, 1)).max() + np.deg2rad(0.25); pix = hp.query_disc(32, vc, rad, inclusive=True, nest=True); G = []
    for p in pix:                                                         # only the stars on the field, before the positions are moved to the epoch
        g_ = gaia_pix(p, a.gmax + 0.1); g_ = g_[(g_['PHOT_G_MEAN_MAG'] > a.gmin) & (g_['PHOT_G_MEAN_MAG'] < a.gmax)]; G.append(g_[unit(g_['RA'], g_['DEC']) @ vc > np.cos(rad + np.deg2rad(0.02))])
    G = np.concatenate(G); ra, dec = gaia_epoch(G['RA'], G['DEC'], G['PMRA'], G['PMDEC'], G['PARALLAX'], G['REF_EPOCH'], mjd + 69.184 / 86400.); gu = unit(ra, dec); T['gaia'] = time.time() - t1
    rows = []; R = a.radius
    for n in names:
        if n not in want or n not in pname or not pok[pname.index(n)]: continue
        t1 = time.time(); near = np.flatnonzero(gu @ v[list(wcs).index(n)] > np.cos(np.deg2rad(0.2))); px, py = wcs[n].all_world2pix(ra[near], dec[near], 0) if len(near) else (np.zeros(0), np.zeros(0)); T['wcs'] += time.time() - t1
        t1 = time.time(); img = F[n].read(); T['image'] += time.time() - t1; H, W = img.shape
        m = (px > R + 1) & (px < W - R - 2) & (py > R + 1) & (py < H - R - 2); near = near[m]; px = px[m]; py = py[m]
        if len(near) == 0: continue
        wt = None; dq = None
        if Fw is not None: t1 = time.time(); wt = Fw[n].read(); T['weight'] += time.time() - t1
        if Fd is not None: t1 = time.time(); dq = Fd[n].read(); T['dq'] += time.time() - t1
        k = pname.index(n); t1 = time.time()
        r = fit_ccd(img, wt, dq, px, py, PS['psf_mask'][k], (int(PS['poldeg1'][k]), float(PS['polzero1'][k]), float(PS['polscal1'][k]), float(PS['polzero2'][k]), float(PS['polscal2'][k])), R=R, xp=xp); T['fit'] += time.time() - t1
        rows.append(dict(ccdname=np.array([n] * len(near)), source_id=G['SOURCE_ID'][near], g=G['PHOT_G_MEAN_MAG'][near].astype('f4'), bp_rp=G['BP_RP'][near].astype('f4'), ra=ra[near], dec=dec[near], x_ref=px, y_ref=py, **r))
    F.close(); AH.close()
    if Fw is not None: Fw.close()
    if Fd is not None: Fd.close()
    E = np.zeros(1, EDT); E['expnum'] = expnum; E['band'] = band; E['mjd_mid'] = mjd; E['exptime'] = exptime; E['airmass'] = float(h0.get('AIRMASS', 0.) or 0.); E['nccd'] = len(rows)
    if not rows: E['seconds'] = time.time() - t00; return np.zeros(0, SDT), E, None, T
    O = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}; ok = O['ok'].astype(bool) & (O['fracmasked'] < 0.5) & np.isfinite(O['x_fit']) & np.isfinite(O['x_err']); S = np.zeros(int(ok.sum()), SDT); S['expnum'] = expnum
    for k in ('ccdname', 'source_id', 'g', 'bp_rp', 'ra', 'dec', 'x_fit', 'y_fit', 'x_err', 'y_err', 'flux', 'flux_err', 'sky', 'rchi2', 'fracmasked', 'niter'): S[k] = O[k][ok]
    S['dx_ref'] = (O['x_fit'] - O['x_ref'])[ok]; S['dy_ref'] = (O['y_fit'] - O['y_ref'])[ok]; T['total'] = time.time() - t00
    E['nstar'] = len(S); E['nfail'] = int((~ok).sum()); E['seconds'] = T['total']; E['t_gaia'] = T['gaia']; E['t_read'] = T['image'] + T['weight'] + T['dq'] + T['header']; E['t_fit'] = T['fit']
    return S, E, O, T

def run_one(a):
    S, E, O, T = core(a, a.ooi, a.psfex); expnum = int(E['expnum'][0])
    fitsio.write(a.out, S, extname='STARS', header=[dict(name='WEIGHTS', value=a.weights), dict(name='RADIUS', value=a.radius), dict(name='GMAX', value=a.gmax)], clobber=True); fitsio.write(a.out, E, extname='EXPOSURES')
    from legacypipe.forward import provenance; provenance.stamp(a.out)
    print('exposure %d %s: %d CCDs, %d stars written, %d not (masked or no flux); seconds: %s' % (expnum, E['band'][0].decode(), E['nccd'][0], len(S), E['nfail'][0], ' '.join('%s %.1f' % kv for kv in T.items())), flush=True)
    mad = lambda q: 1.4826 * np.median(np.abs(q - np.median(q)))
    if a.photom:
        Pm = fitsio.read(a.photom, columns=['ccdname', 'gaia_sourceid', 'x_fit', 'y_fit', 'x_ref', 'y_ref', 'dpsfmag', 'fracmasked', 'phot_g_mean_mag']); key = lambda cn, sid: np.array(['%s_%d' % ((c_.decode() if isinstance(c_, bytes) else str(c_)).strip(), s_) for c_, s_ in zip(cn, sid)])
        ko = key(S['ccdname'], S['source_id']); kp = key(Pm['ccdname'], Pm['gaia_sourceid']); _, io, ip = np.intersect1d(ko, kp, return_indices=True)
        gd = (S['fracmasked'][io] < 0.05) & (Pm['fracmasked'][ip] < 0.05) & (Pm['dpsfmag'][ip] > 0) & (Pm['dpsfmag'][ip] < 0.05)
        dxm = 263. * (S['x_fit'][io] - Pm['x_fit'][ip])[gd]; dym = 263. * (S['y_fit'][io] - Pm['y_fit'][ip])[gd]; gg = S['g'][io][gd]
        print('  against the photom file: %d stars in common (%d good); ours minus theirs, median %+.1f / %+.1f mas, robust scatter %.1f / %.1f mas (x / y)' % (len(io), gd.sum(), np.median(dxm), np.median(dym), mad(dxm), mad(dym)))
        for lo, hi in ((13, 15), (15, 16), (16, 17), (17, 18)):
            s = (gg >= lo) & (gg < hi)
            if s.sum() > 20: print('     G %d-%d: %6d stars, scatter of the difference %.1f / %.1f mas' % (lo, hi, s.sum(), mad(dxm[s]), mad(dym[s])))
    for lo, hi in ((13, 16), (16, 17), (17, 18), (18, 19), (19, 19.5)):
        s = (S['g'] >= lo) & (S['g'] < hi)
        if s.sum() > 20: print('     G %g-%g: %6d stars, formal error (median) %.1f mas, reduced chi2 (median) %.2f' % (lo, hi, s.sum(), 263. * np.median(S['x_err'][s]), np.median(S['rchi2'][s])))

def _clear_cfitsio(fn):
    '''After a damaged file cfitsio keeps old messages, which end the next calls of the same process: read them out.'''
    for k in range(20):
        try: fitsio.write(fn, np.zeros(1, [('a', 'i4')]), clobber=True); os.remove(fn); return
        except UnicodeDecodeError: pass

def _chunk(arg):
    a, ck, L = arg; fn = '%s/centroid-%05d.fits' % (a.out, ck); t0 = time.time()
    if os.path.exists(fn): return dict(chunk=ck, skipped=True)
    if a.steal:                                                          # helper: one helper per chunk, by a claim file
        try: os.close(os.open('%s/claims/%05d' % (a.out, ck), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError: return dict(chunk=ck, skipped=True)
    from legacypipe.forward import provenance; provenance.item(); SS = []; EE = []
    for expnum, ooi, psfex in L:
        try: S, E, O, T = core(a, ooi, psfex); SS.append(S); EE.append(E)
        except Exception as ex:
            E = np.zeros(1, EDT); E['expnum'] = expnum; E['error'] = ('%s: %s' % (type(ex).__name__, str(ex)))[:120]; EE.append(E)
            _clear_cfitsio(fn + '.clear%d' % os.getpid())
    S = np.concatenate(SS) if SS else np.zeros(0, SDT); E = np.concatenate(EE); tmp = fn + ('.part%d' % os.getpid() if a.steal else '.part')
    fitsio.write(tmp, S, extname='STARS', header=[dict(name='CHUNK', value=ck), dict(name='WEIGHTS', value=a.weights), dict(name='RADIUS', value=a.radius), dict(name='GMIN', value=a.gmin), dict(name='GMAX', value=a.gmax)], clobber=True)
    fitsio.write(tmp, E, extname='EXPOSURES'); provenance.stamp(tmp, final=fn); os.rename(tmp, fn)
    return dict(chunk=ck, skipped=False, nexp=len(E), nerr=int((E['error'] != b'').sum()), nstar=len(S), seconds=float(E['seconds'].sum()), t_gaia=float(E['t_gaia'].sum()), t_read=float(E['t_read'].sum()), t_fit=float(E['t_fit'].sum()), wall=time.time() - t0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('ooi'); ap.add_argument('psfex'); ap.add_argument('out'); ap.add_argument('--weights', default='oow'); ap.add_argument('--radius', type=int, default=10)
    ap.add_argument('--gmin', type=float, default=13.); ap.add_argument('--gmax', type=float, default=19.5); ap.add_argument('--ccds', default=''); ap.add_argument('--photom', default=''); ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--nodq', type=int, default=0)
    ap.add_argument('--nproc', type=int, default=0, help='production: OOI is the table of exposures, OUT a directory, PSFEX is ignored'); ap.add_argument('--part', default='0/1'); ap.add_argument('--maxchunks', type=int, default=0)
    ap.add_argument('--steal', type=int, default=0, help='helper: take the chunks still missing of ALL parts, each part from its end (the run of that part works from its start), one helper per chunk by claim files in OUT/claims')
    a = ap.parse_args()
    from legacypipe.forward import provenance; provenance.begin(a)
    if not a.nproc: run_one(a); print('CENTROIDDONE'); return
    import multiprocessing as mp
    L = fitsio.read(a.ooi); os.makedirs(a.out, exist_ok=True); t0 = time.time(); cks = np.unique(L['chunk']); order = np.random.default_rng(20261221).permutation(cks); k, m = [int(v) for v in a.part.split('/')]; mine = order[k::m]
    todo = [int(c) for c in mine if not os.path.exists('%s/centroid-%05d.fits' % (a.out, c))]
    if a.steal:
        os.makedirs(a.out + '/claims', exist_ok=True); rem = [[int(c) for c in order[p::m] if not os.path.exists('%s/centroid-%05d.fits' % (a.out, c))][::-1] for p in range(m)]; todo = []; rot = [(k + 1 + j) % m for j in range(m)]
        while any(rem):
            for p in rot:
                if rem[p]: todo.append(rem[p].pop(0))
    if a.maxchunks: todo = todo[:a.maxchunks]
    if os.environ.get('CENTROID_DRY'): print('dry run: part %s, steal %d: %d chunks to do; first %s; parts of the first 16: %s' % (a.part, a.steal, len(todo), todo[:8], [int(np.flatnonzero(order == c)[0]) % m for c in todo[:16]])); return
    o = np.argsort(L['chunk'], kind='stable'); L = L[o]; b = np.searchsorted(L['chunk'], cks); e = np.searchsorted(L['chunk'], cks, side='right'); pos = {int(c): (b[i], e[i]) for i, c in enumerate(cks)}
    dec = lambda s: (s.decode() if isinstance(s, bytes) else str(s)).strip()
    args = [(a, c, [(int(r['expnum']), dec(r['ooi']), dec(r['psfex'])) for r in L[pos[c][0]:pos[c][1]]]) for c in todo]
    print('part %s: %d chunks of %d are mine, %d still to do, %d processes' % (a.part, len(mine), len(cks), len(todo), a.nproc), flush=True); R = []
    with mp.get_context('fork').Pool(a.nproc, maxtasksperchild=8) as pool:
        for r in pool.imap_unordered(_chunk, args):
            R.append(r)
            if len(R) % 50 == 0: print('  %d chunks done after %.0f s' % (len(R), time.time() - t0), flush=True)
    dt = time.time() - t0; ok = [r for r in R if not r['skipped']]; ne = sum(r['nexp'] for r in ok)
    print('%d chunks, %d exposures (%d with an error), %d stars in %.0f s with %d processes: %.2f exposures per second; process seconds per exposure: %.1f (Gaia %.1f, reading %.1f, fits %.1f)'
          % (len(ok), ne, sum(r['nerr'] for r in ok), sum(r['nstar'] for r in ok), dt, a.nproc, ne / max(dt, 1e-9), *(sum(r[k_] for r in ok) / max(ne, 1) for k_ in ('seconds', 't_gaia', 't_read', 't_fit'))), flush=True)
    print('CENTROIDDONE')

if __name__ == '__main__':
    main()
