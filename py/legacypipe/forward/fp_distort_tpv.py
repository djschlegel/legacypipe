"""Static astrometric model of a camera in its final form, from a solution of fp_distort.py (one polynomial per CCD):
  focal position [arcsec]   q = CD (p - CRPIX) 3600           per CCD: reference pixel and 2x2 matrix (HDU CCDS)
  distorted position        P = q + G(q) + DPOLY_c(u, v) + MAP    G: one polynomial of degree 7 per filter (HDU FUNCTION);
                                                               DPOLY_c: what q + G misses of the solution of the CCD, a polynomial of the
                                                               degree of the fit in u = (x - XC) / XS, v = (y - YC) / YS (columns DPOLYX, DPOLYY
                                                               of CCDS, exponents in HDU CCDTERMS; 2.3 to 3 mas rms for LSSTCam);
                                                               MAP: mean star residual about the solution, binned per CCD (HDU MAP), bilinear
q + G + DPOLY_c is the fitted solution itself (checked below).  Until 2026-12-23 DPOLY_c was part of MAP, which the readers leave out.
This is the structure of the FITS TPV convention: one set of PV coefficients for every CCD of a filter (columns PV1, PV2 of
FUNCTION, for coordinates in degrees), a CRPIX and CD matrix per CCD.  The per-interval and per-night terms of each CCD and
the color terms (HDU COLOR) are copied from the fit.  usage: python -m legacypipe.forward.fp_distort_tpv FIT.fits OUT.fits [DEGREE]"""
import sys, os, numpy as np
from astropy.io import fits
from legacypipe.forward import provenance
TPV = [(0, 0), (1, 0), (0, 1), None, (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), None, (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (5, 0), (4, 1), (3, 2), (2, 3), (1, 4), (0, 5), None,
       (6, 0), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6), (7, 0), (6, 1), (5, 2), (4, 3), (3, 4), (2, 5), (1, 6), (0, 7), None]        # powers of (x, y) of PV1_k; None: the radial terms r, r^3, r^5, r^7 (not used)

def main():
    provenance.begin(); fn, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 7; F = fits.open(fn); h = F[0].header; T = F['POLY'].data; pu, pv = F['TERMS'].data['PU'], F['TERMS'].data['PV']
    nc = len(T); nb = h['BINNING']; RN = F['RESN'].data; RM = F['RESMAP'].data.astype(float); nby, nbx = RN.shape[1:]; XC, XS, YC, YS = h['XC'], h['XS'], h['YC'], h['YS']
    ev = lambda x, y: (np.stack([((x - XC) / XS) ** i * ((y - YC) / YS) ** j for i, j in zip(pu, pv)], 1))
    xb = (np.arange(nbx) + 0.5) * nb; yb = (np.arange(nby) + 0.5) * nb; XB, YB = np.meshgrid(xb, yb); XB, YB = XB.ravel(), YB.ravel(); Bb = ev(XB, YB)
    Pb = np.stack([np.stack([Bb @ T['COEFX'][c], Bb @ T['COEFY'][c]], 1) for c in range(nc)]); cov = (RN.reshape(nc, -1) >= 20) & T['USED'][:, None]            # the solution at the bin centers
    L = np.stack([(XB - XC) / XS, (YB - YC) / YS, np.ones(len(XB))], 1); ci, pi = np.nonzero(cov); N = len(ci); RS = 1.1 * np.hypot(Pb[cov][:, 0], Pb[cov][:, 1]).max()
    tm = [(i, j) for i in range(n + 1) for j in range(n + 1 - i) if i + j >= 2]; nt = len(tm); q = Pb.copy()
    for it in range(6):                                   # joint linear fit of the affines and of G, the argument of G from the last pass
        a_, b_ = q[ci, pi, 0] / RS, q[ci, pi, 1] / RS; A = np.zeros((N, 3 * nc + nt)); A[np.arange(N)[:, None], 3 * ci[:, None] + np.arange(3)] = L[pi]
        for k, (i, j) in enumerate(tm): A[:, 3 * nc + k] = a_ ** i * b_ ** j
        us = np.abs(A).sum(0) > 0; sol = np.zeros((A.shape[1], 2)); sol[us] = np.linalg.lstsq(A[:, us], Pb[ci, pi], rcond=None)[0]
        aff = sol[:3 * nc].reshape(nc, 3, 2); g = sol[3 * nc:]; q = np.einsum('pk,cka->cpa', L, aff)
    Gq = np.stack([sum(g[k, ax] * (q[:, :, 0] / RS) ** i * (q[:, :, 1] / RS) ** j for k, (i, j) in enumerate(tm)) for ax in (0, 1)], 2)
    smooth = 1e3 * (Pb - q - Gq); MAP = np.where(cov[:, :, None], np.moveaxis(RM.reshape(nc, 2, -1), 1, 2), 0.)                       # [mas]
    deg = int(max(np.asarray(pu) + np.asarray(pv))); assert deg >= n, 'the degree of the CCD polynomials must reach that of G'
    ug, vg = [v_.ravel() for v_ in np.meshgrid(np.cos(np.pi * (np.arange(14) + 0.5) / 14), np.cos(np.pi * (np.arange(14) + 0.5) / 14))]; Bg = np.stack([ug ** i * vg ** j for i, j in zip(pu, pv)], 1); DP = np.zeros((nc, 2, len(pu))); worst = 0.
    for c in np.flatnonzero(T['USED']):                    # P_c and q + G(q) are both polynomials of degree 7 in u, v: their difference is one exactly
        qg = np.stack([ug, vg, np.ones(len(ug))], 1) @ aff[c]; gg = np.stack([sum(g[k, ax] * (qg[:, 0] / RS) ** i * (qg[:, 1] / RS) ** j for k, (i, j) in enumerate(tm)) for ax in (0, 1)], 1); pg = np.stack([Bg @ T['COEFX'][c], Bg @ T['COEFY'][c]], 1)
        cf = np.linalg.lstsq(Bg, pg - qg - gg, rcond=None)[0]; DP[c] = cf.T; worst = max(worst, 1e3 * np.abs(Bg @ cf - (pg - qg - gg)).max())
    print('   polynomial per CCD of degree %d (%d terms): q + G + DPOLY reproduces the solution to %.1e mas' % (deg, len(pu), worst), flush=True)
    rms = lambda a: np.sqrt(np.mean(a ** 2)); print('%s %s: G of degree %d (%d terms per axis) + affine per CCD leaves %.2f / %.2f mas of the fitted solution; with the star residuals the map holds %.2f / %.2f mas rms'
          % (h['CAMERA'], h['BAND'], n, nt, rms(smooth[cov][:, 0]), rms(smooth[cov][:, 1]), rms(MAP[cov][:, 0]), rms(MAP[cov][:, 1])), flush=True)
    # per CCD: CD [deg/pixel] and CRPIX (0-indexed pixel at which q = 0)
    CD = np.zeros((nc, 2, 2)); CRP = np.zeros((nc, 2))
    for c in range(nc):
        if not T['USED'][c]: continue
        CD[c] = np.array([[aff[c, 0, 0] / XS, aff[c, 1, 0] / YS], [aff[c, 0, 1] / XS, aff[c, 1, 1] / YS]]) / 3600.; q0 = aff[c, 0] * (-XC / XS) + aff[c, 1] * (-YC / YS) + aff[c, 2]     # q at pixel (0, 0)
        CRP[c] = -np.linalg.solve(CD[c] * 3600., q0)
    # TPV coefficients for coordinates in degrees: xi = x + sum g_ij / 3600 (3600 x / RS)^i (3600 y / RS)^j
    pv1 = np.zeros(40); pv2 = np.zeros(40); pv1[1] = 1.; pv2[1] = 1.
    for k, (i, j) in enumerate(tm):
        f_ = (3600. / RS) ** (i + j) / 3600.; pv1[TPV.index((i, j))] += g[k, 0] * f_; pv2[TPV.index((j, i))] += g[k, 1] * f_           # PV2_k: the roles of x and y exchanged
    # check with astropy on one CCD: the TPV header must reproduce q + G(q)
    try:
        from astropy.wcs import WCS
        c = int(np.flatnonzero(T['USED'])[len(np.flatnonzero(T['USED'])) // 3]); hw = fits.Header(); hw['CTYPE1'] = 'RA---TPV'; hw['CTYPE2'] = 'DEC--TPV'; hw['CRVAL1'] = 0.; hw['CRVAL2'] = 0.
        hw['CRPIX1'] = CRP[c, 0] + 1; hw['CRPIX2'] = CRP[c, 1] + 1
        for a1 in (0, 1):
            for a2 in (0, 1): hw['CD%d_%d' % (a1 + 1, a2 + 1)] = CD[c, a1, a2]
        for k in range(40):
            if pv1[k]: hw['PV1_%d' % k] = pv1[k]
            if pv2[k]: hw['PV2_%d' % k] = pv2[k]
        ra, dec = WCS(hw).all_pix2world(XB, YB, 0); ra = np.deg2rad(((ra + 180) % 360) - 180); dec = np.deg2rad(dec); cc = np.cos(dec) * np.cos(ra)
        xi = 206264.806 * np.cos(dec) * np.sin(ra) / cc; eta = 206264.806 * np.sin(dec) / cc; d = 1e3 * np.stack([xi - (q + Gq)[c, :, 0], eta - (q + Gq)[c, :, 1]], 1)
        print('   TPV header of %s read with astropy against q + G(q): rms %.4f mas, max %.4f mas' % (T['CCDNAME'][c].strip(), rms(d), np.abs(d).max()), flush=True)
    except Exception as ex: print('   TPV check not run:', repr(ex)[:120])
    ho = fits.Header()
    for k in ('CAMERA', 'BAND', 'XC', 'XS', 'YC', 'YS', 'SCALE', 'STRETCH1', 'STRETCH2', 'STRETCH3', 'KDCR', 'KTAN3', 'KLAT1', 'KLAT3', 'COLREF', 'LAMBDA', 'PRESSURE', 'TEMPER', 'NWEATHER', 'NEXP', 'GAIADR', 'NSTAR', 'GMAX', 'EXPDEG', 'RFIELD', 'RMSX', 'RMSY', 'ORIGINX', 'ORIGINY', 'ORIGCCD', 'ORIGPX', 'ORIGPY', 'PTSOURCE', 'NPASS', 'CONVERGD', 'CONVLEFT'):
        if k in h: ho[k] = (h[k], h.comments[k])
    ho['FDEGREE'] = (n, 'degree of the distortion function G'); ho['RSCALE'] = (RS, '[arcsec] G: terms (qx/RSCALE)^I (qy/RSCALE)^J'); ho['BINNING'] = (nb, '[pixel] bins of MAP')
    ho['PIXZERO'] = (0, 'pixel coordinates count from 0 (tractor convention)'); ho['SOURCE'] = os.path.basename(fn)
    for s_ in __doc__.split('\n')[1:9]: ho['COMMENT'] = s_[:72]
    ho['COMMENT'] = 'Order: q from CCDS; f = q + G(q) + DPOLY(u, v) + MAP/1000 (bin centers'; ho['COMMENT'] = '(k + 0.5) BINNING); then color, interval and night terms as in the fit.'
    hd = [fits.PrimaryHDU(header=ho),
          fits.BinTableHDU.from_columns([fits.Column('I', 'J', array=np.array([t[0] for t in tm])), fits.Column('J', 'J', array=np.array([t[1] for t in tm])),
                                         fits.Column('GX', 'D', unit='arcsec', array=g[:, 0]), fits.Column('GY', 'D', unit='arcsec', array=g[:, 1])], name='FUNCTION'),
          fits.BinTableHDU.from_columns([fits.Column('K', 'J', array=np.arange(40)), fits.Column('PV1', 'D', array=pv1), fits.Column('PV2', 'D', array=pv2)], name='TPV'),
          fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '12A', array=T['CCDNAME']), fits.Column('USED', 'L', array=T['USED']), fits.Column('CRPIX1', 'D', unit='pixel', array=CRP[:, 0]),
                                         fits.Column('CRPIX2', 'D', unit='pixel', array=CRP[:, 1]), fits.Column('CD', '4D', unit='deg/pixel', array=CD.reshape(nc, 4)),
                                         fits.Column('DPOLYX', '%dD' % len(pu), unit='arcsec', array=DP[:, 0]), fits.Column('DPOLYY', '%dD' % len(pu), unit='arcsec', array=DP[:, 1])], name='CCDS'),
          fits.ImageHDU(MAP.reshape(nc, nby, nbx, 2).transpose(0, 3, 1, 2).astype('f4'), name='MAP'), fits.ImageHDU(RN, name='MAPN')]
    hd[2].header['COMMENT'] = 'TPV coefficients PV1_K, PV2_K for coordinates in degrees (same for every CCD)'; hd[3].header['COMMENT'] = 'CD: CD1_1, CD1_2, CD2_1, CD2_2; CRPIX counted from 0 (add 1 for a FITS header)'
    hd[4].header['BUNIT'] = 'mas'; hd[4].header['COMMENT'] = '(CCD, axis, ybin, xbin): mean star residual, added last; zero where MAPN < 20'
    hd.append(fits.BinTableHDU.from_columns([fits.Column('I', 'J', array=np.asarray(pu)), fits.Column('J', 'J', array=np.asarray(pv))], name='CCDTERMS')); hd[-1].header['COMMENT'] = 'DPOLYX, DPOLYY of CCDS: coefficients of u^I v^J, u = (x - XC)/XS, v = (y - YC)/YS'
    for nm in ('INTERVALS', 'CCDINTERVAL', 'NIGHTS', 'CCDNIGHT', 'COLOR', 'MASKED'):
        if nm in F: hd.append(F[nm].copy())
    fits.HDUList(hd).writeto(out, overwrite=True); provenance.stamp(out); os.chmod(out, 0o640); print('   wrote', os.path.basename(out))

if __name__ == '__main__': main()
