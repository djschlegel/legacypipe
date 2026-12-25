"""Fine pattern of star positions fixed to the LSSTCam sensors (a stopgap until the raw images are modeled), in the form of the DECam tree-ring maps.

The static solution of the camera (fp_distort) leaves mean star residuals that repeat between CCDs of the same vendor (ITL up to 1 mas, e2v a step of
0.4 mas in y at the middle row), alike in all filters and present in the pixels (Rubin's catalog centroids are plain measurements): probably fields
printed through from the mounting side of the sensors.  This program makes from them, for every CCD,
     shift(x, y) = - CD^-1 [ V(x, y) + q (C(x, y) - V(x, y)) ]          [pixel], to be ADDED to the pixel position the WCS gives for a star
V = mean residual map of all CCDs of the vendor, C = that of this CCD, both over the six filters weighted by the number of stars, q = share of C - V that is
real, from the two halves of the visits (q = S / (S + noise) for the full sample; per vendor and axis).  The same map serves the six filters.

Output, one file per filter: OUTDIR/sensormap-<band>.fits, HDU '<CCDNAME>-<band>' per CCD, read like the DECam ring maps (fprender.Calib.static_shift):
FITS/IDL order (2, NX, NY): (0: shift in x, 1: shift in y), bin i covers pixels BINNING i ... BINNING (i+1) - 1, bilinear between bin centers, held outside.
usage: python -m legacypipe.forward.fp_sensormap FITDIR STATICDIR OUTDIR      FITDIR: distortion-<b>-sparse-{fit,half0,half1}.fits; STATICDIR: distortion-<b>.fits"""
import os, sys, numpy as np, fitsio
BANDS = 'ugrizy'; ITL = ('R01', 'R02', 'R03', 'R10', 'R20', 'R41', 'R42', 'R43')
def load(fn):
    F = fitsio.FITS(fn); return [str(s).strip() for s in F['POLY'].read(columns='CCDNAME')], F['RESMAP'].read().astype(float), F['RESN'].read().astype(float), int(F[0].read_header()['BINNING'])
def mean_map(D, names):
    """per-CCD residual map [mas] (ccd, axis, ybin, xbin) over the filters, weighted by stars, and the weight"""
    S = 0.; W = 0.
    for nm, R, N, nb in D: i = [nm.index(n) for n in names]; w = np.where(N[i] >= 20, N[i], 0.)[:, None]; S = S + w * R[i]; W = W + w
    return S / np.maximum(W, 1.), W
def main(fitdir, staticdir, outdir):
    from legacypipe.forward import provenance; provenance.begin()
    G = {k: [load('%s/distortion-%s-sparse-%s.fits' % (fitdir, b, k)) for b in BANDS] for k in ('fit', 'half0', 'half1')}; nb = G['fit'][0][3]
    names = sorted(set.intersection(*[set(d[0]) for v in G.values() for d in v])); M = {k: mean_map(v, names) for k, v in G.items()}; itl = np.array([n[:3] in ITL for n in names]); P = np.zeros_like(M['fit'][0]); Q = {}
    for ven, s in (('ITL', itl), ('E2V', ~itl)):
        V = {k: (M[k][0][s] * M[k][1][s]).sum(0) / np.maximum(M[k][1][s].sum(0), 1.) for k in M}; D = {k: M[k][0][s] - V[k] for k in M}
        for a in (0, 1):
            ok = (M['half0'][1][s][:, 0] > 0) & (M['half1'][1][s][:, 0] > 0); w = M['fit'][1][s][:, 0] * ok; sig = (w * D['half0'][:, a] * D['half1'][:, a]).sum() / w.sum(); noi = (w * (D['half0'][:, a] - D['half1'][:, a]) ** 2).sum() / w.sum() / 4.; q = float(np.clip(sig / (sig + noi), 0., 1.)); Q[ven, a] = q
            P[s, a] = V['fit'][a] + q * np.where(M['fit'][1][s][:, 0] > 0, D['fit'][:, a], 0.); print('%s %s: vendor map rms %.2f mas, share q of the CCD map %.2f, final map rms %.2f mas, largest %.2f' % (ven, 'xy'[a], V['fit'][a].std(), q, P[s, a].std(), abs(P[s, a]).max()))
    os.umask(0o027); os.makedirs(outdir, exist_ok=True)
    for b in BANDS:
        T = fitsio.read('%s/distortion-%s.fits' % (staticdir, b), ext='CCDS'); cd = {str(n).strip(): np.asarray(c, float).reshape(2, 2) for n, c in zip(T['CCDNAME'], T['CD'])}; used = {str(n).strip(): bool(u) for n, u in zip(T['CCDNAME'], T['USED'])}; fn = '%s/sensormap-%s.fits' % (outdir, b); n_ = 0
        with fitsio.FITS(fn + '.tmp', 'rw', clobber=True) as F:
            F.write(None, header=[dict(name='CAMERA', value='lsstcam'), dict(name='BAND', value=b), dict(name='BINNING', value=nb, comment='[pixel] bin of the maps'), dict(name='BUNIT', value='pixel')] + [dict(name='Q%s%s' % (v, 'XY'[a]), value=round(q, 3), comment='share of the CCD map used') for (v, a), q in Q.items()] +
                    [dict(name='COMMENT', value=c) for c in ('Shift [pixel] to add to the pixel position that the WCS gives for a star.', 'One HDU per CCD, <CCDNAME>-<band>; (axis 1: 0 = x, 1 = y; axis 2: x bin; axis 3: y bin).', 'Bilinear between bin centers, constant beyond them.  Made by legacypipe.forward.fp_sensormap.')])
            for i, n in enumerate(names):
                if not used.get(n, False): continue
                J = np.linalg.inv(cd[n]) / 3.6e6; s = -np.einsum('ij,jyx->yxi', J, P[i]); F.write(s.astype('f4'), extname='%s-%s' % (n, b), header=[dict(name='BINNING', value=nb), dict(name='BUNIT', value='pixel'), dict(name='VENDOR', value='ITL' if itl[i] else 'E2V')]); n_ += 1
        provenance.stamp(fn + '.tmp', final=fn); os.replace(fn + '.tmp', fn); os.chmod(fn, 0o640); print(fn, n_, 'CCDs')
if __name__ == '__main__': main(*sys.argv[1:4])
