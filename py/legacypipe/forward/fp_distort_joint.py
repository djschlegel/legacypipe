"""Static astrometric model of a camera in its final form, from a solution of fp_distort.py --form joint:
  focal position [arcsec]   q = 3600 CD (p - CRPIX)                per CCD: reference pixel and 2x2 matrix (HDU CCDS)
  position                  f = q + DPOLY_c + G(q) + RADIAL + EDGE + MAP
  DPOLY_c: polynomial of the CCD, terms 1, u, v, u^2, u v, v^2 (columns DPOLYX, DPOLYY of CCDS, u = (x - XC)/XS, v = (y - YC)/YS)
  G: one polynomial in q / RSCALE for all CCDs (HDU FUNCTION); RADIAL: one table of the displacement along the radius
  from (RCENX, RCENY) (HDU RADIAL); EDGE: one value per bin of columns and one per bin of rows, the same for all CCDs
  (HDUs EDGECOL, EDGEROW); MAP: mean star residual per CCD in bins of BINNING pixels, bilinear (HDU MAP).
The per-interval and per-night terms of each CCD and the color terms (HDU COLOR) are copied from the fit.
Reader: legacypipe.forward.fp_static.StaticModel.      usage: python -m legacypipe.forward.fp_distort_joint FIT.fits OUT.fits [MAPBIN]
MAPBIN: bins of MAP in pixels (default 64); a fit with finer bins (fp_distort --bin 16, for the detector maps) is averaged to it."""
import sys, os, numpy as np
from astropy.io import fits
from legacypipe.forward.fp_distort import check_converged
from legacypipe.forward import provenance

def main():
    provenance.begin(); fn, out = sys.argv[1], sys.argv[2]; F = fits.open(fn); h = F[0].header; assert h.get('FORM') == 'joint', 'not a joint fit'; check_converged(h, fn); T = F['POLY'].data; tm = list(zip(F['TERMS'].data['PU'], F['TERMS'].data['PV']))
    assert h['DEGREE'] == 2, 'the final file holds a quadratic per CCD'; nc = len(T); XC, XS, YC, YS = h['XC'], h['XS'], h['YC'], h['YS']; k = lambda i, j: tm.index((i, j)); PX, PY = T['COEFX'], T['COEFY']; AX, AY = T['QAFFX'], T['QAFFY']; od = [k(0, 0), k(1, 0), k(0, 1), k(2, 0), k(1, 1), k(0, 2)]
    CD = np.zeros((nc, 2, 2)); CRP = np.zeros((nc, 2))
    for c in range(nc):
        if not T['USED'][c]: continue
        CD[c] = np.array([[AX[c, 1] / XS, AX[c, 2] / YS], [AY[c, 1] / XS, AY[c, 2] / YS]]) / 3600.
        q0 = np.array([AX[c, 0] - AX[c, 1] * XC / XS - AX[c, 2] * YC / YS, AY[c, 0] - AY[c, 1] * XC / XS - AY[c, 2] * YC / YS]); CRP[c] = -np.linalg.solve(CD[c] * 3600., q0)
    QX = PX[:, od].copy(); QY = PY[:, od].copy(); QX[:, :3] -= AX; QY[:, :3] -= AY; RN = F['RESN'].data; MAP = np.where(RN[:, None] >= 20, F['RESMAP'].data, 0.).astype('f4'); G = F['FPOLY'].data
    k_ = max(1, (int(sys.argv[3]) if len(sys.argv) > 3 else 64) // h['BINNING'])
    if k_ > 1:      # average of the fine bins, weighted by their numbers of stars
        n_ = F['RESN'].data.astype('f8'); m_ = np.where(n_[:, None] > 0, F['RESMAP'].data, 0.) * n_[:, None]; c_, ny, nx = n_.shape; ny //= k_; nx //= k_
        RN = n_[:, :ny * k_, :nx * k_].reshape(c_, ny, k_, nx, k_).sum((2, 4)); MAP = m_[:, :, :ny * k_, :nx * k_].reshape(c_, 2, ny, k_, nx, k_).sum((3, 5)) / np.maximum(RN, 1)[:, None]
        MAP = np.where(RN[:, None] >= 20, MAP, 0.).astype('f4'); RN = RN.astype(F['RESN'].data.dtype)
    ho = fits.Header()
    for kk in ('CAMERA', 'BAND', 'FORM', 'XC', 'XS', 'YC', 'YS', 'SCALE', 'STRETCH1', 'STRETCH2', 'STRETCH3', 'KDCR', 'KTAN3', 'KLAT1', 'KLAT3', 'COLREF', 'LAMBDA', 'PRESSURE', 'TEMPER', 'NWEATHER', 'NEXP', 'GAIADR', 'NSTAR', 'GMAX', 'EXPDEG', 'RFIELD',
               'RMSX', 'RMSY', 'ORIGINX', 'ORIGINY', 'ORIGCCD', 'ORIGPX', 'ORIGPY', 'PTSOURCE', 'RSCALE', 'RCENX', 'RCENY', 'EDGEBIN', 'NPASS', 'CONVERGD', 'CONVLEFT'):
        if kk in h: ho[kk] = (h[kk], h.comments[kk])
    ho['FDEGREE'] = (h['FPDEG'], 'degree of the function G'); ho['BINNING'] = (h['BINNING'] * k_, '[pixel] bins of MAP'); ho['PIXZERO'] = (0, 'pixel coordinates count from 0 (tractor convention)'); ho['SOURCE'] = os.path.basename(fn)
    for s_ in __doc__.split('\n')[1:9]: ho['COMMENT'] = s_[:72]
    ho['COMMENT'] = 'Order: q from CCDS; f = q + DPOLY + G(q) + RADIAL + EDGE + MAP; then color,'; ho['COMMENT'] = 'interval and night terms as in the fit.'
    hd = [fits.PrimaryHDU(header=ho),
          fits.BinTableHDU.from_columns([fits.Column('I', 'J', array=G['FU']), fits.Column('J', 'J', array=G['FV']), fits.Column('GX', 'D', unit='arcsec', array=G['COEFX']), fits.Column('GY', 'D', unit='arcsec', array=G['COEFY'])], name='FUNCTION'),
          fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '12A', array=T['CCDNAME']), fits.Column('USED', 'L', array=T['USED']), fits.Column('CRPIX1', 'D', unit='pixel', array=CRP[:, 0]), fits.Column('CRPIX2', 'D', unit='pixel', array=CRP[:, 1]),
                                         fits.Column('CD', '4D', unit='deg/pixel', array=CD.reshape(nc, 4)), fits.Column('DPOLYX', '6D', unit='arcsec', array=QX), fits.Column('DPOLYY', '6D', unit='arcsec', array=QY)], name='CCDS'),
          F['RADIAL'].copy(), F['EDGECOL'].copy(), F['EDGEROW'].copy(), fits.ImageHDU(MAP, name='MAP'), fits.ImageHDU(RN, name='MAPN')]
    hd[1].header['COMMENT'] = 'G = sum_k (GX, GY)[k] (qx/RSCALE)^I[k] (qy/RSCALE)^J[k], the same for every CCD'
    hd[2].header['COMMENT'] = 'CD: CD1_1, CD1_2, CD2_1, CD2_2; CRPIX counted from 0 (add 1 for a FITS header)'; hd[2].header['COMMENT'] = 'DPOLYX, DPOLYY: coefficients of 1, u, v, u^2, u v, v^2 [arcsec]'
    hd[6].header['BUNIT'] = 'mas'; hd[6].header['COMMENT'] = '(CCD, axis, ybin, xbin): mean star residual, added last; zero where MAPN < 20'
    for nm in ('INTERVALS', 'CCDINTERVAL', 'NIGHTS', 'CCDNIGHT', 'COLOR', 'MASKED'):
        if nm in F: hd.append(F[nm].copy())
    fits.HDUList(hd).writeto(out, overwrite=True); provenance.stamp(out); os.chmod(out, 0o640)
    # check: the reader on the bin centers against the fit
    from legacypipe.forward.fp_static import StaticModel
    S = StaticModel(out); c = int(np.flatnonzero(T['USED'])[len(np.flatnonzero(T['USED'])) // 3]); x, y = np.meshgrid(np.arange(8, 2040, 97.), np.arange(8, 4090, 131.)); x, y = x.ravel(), y.ravel(); u = (x - XC) / XS; v = (y - YC) / YS
    B = np.stack([u ** i * v ** j for i, j in tm], 1); Q = np.stack([B @ PX[c], B @ PY[c]], 1); f = S.focal(c, x, y, usemap=False); q = S.q(c, x, y)
    print('%s %s: wrote %s; %d CCDs; reader check on %s: q + DPOLY against POLY %.2e mas, common terms rms %.2f mas' % (h['CAMERA'], h['BAND'], os.path.basename(out), int(T['USED'].sum()), T['CCDNAME'][c].strip(),
          1e3 * np.abs(q + np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1) @ np.stack([QX[c], QY[c]], 1) - Q).max(), 1e3 * (f - Q).std()), flush=True)

if __name__ == '__main__': main()
