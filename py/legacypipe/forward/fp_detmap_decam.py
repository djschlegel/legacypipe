"""Fine pattern of star positions fixed to the DECam detectors (tree rings, edges, tape bumps), a stopgap until the raw images are modeled: the companion
of our own static model (fp_distort, fp_wcs), as treerings/ringmaps-dr10.fits was the companion of the Community Pipeline WCS.

The static model is fitted again with its residual map in 16-pixel bins (fp_distort --bin 16).  For every CCD and filter this program makes
     shift(x, y) = - CD^-1 [ E(x, y) + M(x, y) ]          [pixel], to be ADDED to the pixel position that the WCS (fp_wcs.CcdWcs) gives for a star
E = the part of the static model that the WCS does not hold: the edge profiles, which it leaves out (fp_wcs.ExposureSolution.ccd_wcs), and what its smooth
polynomial per CCD cannot follow of the radial table (up to 5 mas; polynomial fitted here on the grid and with the degree of fp_wcs.CcdWcs),
M = mean star residual of the bin.  The noise of M is lowered in two steps: A = mean of the maps of the filters weighted by stars, and
M_band = A + q_band (map_band - A), then multiplied by the share s of A that is real (both from the variances and the star counts; printed).
Output: OUTDIR/detmap-<band>.fits, HDU '<CCDNAME>-<band>' per CCD, read like the DR10 ring maps (fprender.Calib.static_shift): FITS order (2, NX, NY),
bin i covers pixels BINNING i ... BINNING (i + 1) - 1, bilinear between bin centers, held outside.
usage: python -m legacypipe.forward.fp_detmap_decam FITDIR OUTDIR [BANDS]     FITDIR: distortion-<b>.fits of fp_distort --form joint --bin 16"""
import os, sys, numpy as np, fitsio
from astropy.io import fits
from legacypipe.forward import fppaths, fp_wcs, provenance
from legacypipe.forward.fp_static import StaticModel
NMIN = 10; W, H = 2046, 4094

def rest(S, c, X, Y):
    """[arcsec] the static model of CCD c (without its residual map) minus the polynomial the WCS puts in its place"""
    ng = 28; k = 0.5 - 0.5 * np.cos(np.pi * (np.arange(ng) + 0.5) / ng); gx, gy = [v.ravel() for v in np.meshgrid(-40. + k * (W + 79.), -40. + k * (H + 79.))]; xc, yc, s = 0.5 * (W - 1), 0.5 * (H - 1), 0.5 * max(W, H); B = lambda x, y: fp_wcs._basis((x - xc) / s, (y - yc) / s, fp_wcs.DEG)
    return S.focal(c, X, Y, usemap=False) - B(X, Y) @ np.linalg.lstsq(B(gx, gy), S.focal(c, gx, gy, usemap=False, useedge=False), rcond=None)[0]

def main():
    provenance.begin(); fitdir, outdir = sys.argv[1:3]; bands = sys.argv[3] if len(sys.argv) > 3 else 'griz'; D = {}
    for b in bands:
        F = fits.open('%s/distortion-%s.fits' % (fitdir, b)); D[b] = (F['RESMAP'].data.astype(float), F['RESN'].data.astype(float), [str(n).strip() for n in F['POLY'].data['CCDNAME']], np.asarray(F['POLY'].data['USED'], bool), int(F[0].header['BINNING']), F[0].header['RMSX'], F[0].header['RMSY'])
    names = D[bands[0]][2]; nb = D[bands[0]][4]; assert all(d[2] == names and d[4] == nb for d in D.values()); U = np.any([d[3] for d in D.values()], 0)
    w = {b: np.where(d[1] >= NMIN, d[1], 0.)[:, None] for b, d in D.items()}; Wt = sum(w.values()); A = sum(w[b] * D[b][0] for b in bands) / np.maximum(Wt, 1.); P = {}
    nby, nbx = A.shape[2:]; X, Y = np.meshgrid((np.arange(nbx) + 0.5) * nb - 0.5, (np.arange(nby) + 0.5) * nb - 0.5)
    inner = np.zeros((nby, nbx), bool); inner[8:-8, 8:-8] = True
    os.umask(0o027); os.makedirs(outdir, exist_ok=True); s = np.ones(2); g = U[:, None, None] & inner[None]
    for a in (0, 1):                                          # share of A that is real: variance minus noise, inner part of the CCDs
        sig = [D[bands[0]][5 + a]]; v = A[:, a][g & (Wt[:, 0] > 0)]; n = np.mean(np.mean([D[b][5 + a] for b in bands]) ** 2 / Wt[:, 0][g & (Wt[:, 0] > 0)]); s[a] = np.clip(1. - n / v.var(), 0., 1.)
        print('mean map, %s: rms %.2f mas inside the CCDs, noise %.2f, share that is real %.2f' % ('xy'[a], v.std(), np.sqrt(n), s[a]))
    for b in bands:
        R, N, _, used, _, *sg = D[b]; M = np.zeros_like(A)
        for a in (0, 1):
            k = g & (N >= NMIN); d = (R[:, a] - A[:, a])[k]; no = np.mean(sg[a] ** 2 * (1. / N[k] - 1. / Wt[:, 0][k])); q = float(np.clip(1. - no / d.var(), 0., 1.)); M[:, a] = s[a] * A[:, a] + q * np.where(N >= NMIN, R[:, a] - A[:, a], 0.)
            print('%s %s: rms %.2f mas, difference from the mean map %.2f (noise %.2f): share used %.2f; map as written, inside %.2f, all %.2f mas' % (b, 'xy'[a], R[:, a][k].std(), d.std(), np.sqrt(no), q, M[:, a][g].std(), M[:, a][U].std()))
        S = StaticModel(fppaths.static('decam', 'distortion', 'distortion-%s.fits' % b)); fn = '%s/detmap-%s.fits' % (outdir, b); hd = [fits.PrimaryHDU()]; h = hd[0].header; nw = 0
        h['CAMERA'] = 'decam'; h['BAND'] = b; h['BINNING'] = (nb, '[pixel] bin of the maps'); h['BUNIT'] = 'pixel'
        for c_ in ('Shift [pixel] to add to the pixel position that our own WCS (fp_wcs) gives for a star:', 'tree rings, edges and tape bumps, from the mean residuals of Gaia stars about our', 'static model.  One HDU per CCD, <CCDNAME>-<band>: axis 1 = x, y; axis 2 = x bin;',
                   'axis 3 = y bin.  Bilinear between bin centers, constant beyond them.', 'Made by legacypipe.forward.fp_detmap_decam.'): h['COMMENT'] = c_
        for i, n in enumerate(names):
            if not used[i]: continue
            f = rest(S, n, X.ravel(), Y.ravel()).reshape(nby, nbx, 2) + 1e-3 * np.moveaxis(M[i], 0, -1); J = np.linalg.inv(S.cd[S.ix[n]] * 3600.); hd.append(fits.ImageHDU((-(f @ J.T)).astype('f4'), name='%s-%s' % (n, b))); hd[-1].header['BINNING'] = nb; hd[-1].header['BUNIT'] = 'pixel'; nw += 1
        fits.HDUList(hd).writeto(fn + '.tmp', overwrite=True); provenance.stamp(fn + '.tmp', final=fn); os.replace(fn + '.tmp', fn); os.chmod(fn, 0o640); print(fn, nw, 'CCDs')
if __name__ == '__main__': main()
