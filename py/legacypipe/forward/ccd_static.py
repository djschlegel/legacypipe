"""Static per-CCD core term from the per-CCD maps of several exposures (fp_psf6.py --ccd-map, HDU with DEG 1).

Model: on each CCD the PSF is the focal-plane PSF P convolved with a small extra kernel of second moments
(sxx, syy, sxy) [arcsec^2, E and N; negative = sharper than the focal-plane model], which may change linearly
across the CCD.  To first order the map of the CCD is  M = (sxx Pxx + syy Pyy) / 2 + sxy Pxy,  with Pxx, Pyy, Pxy
the second derivatives of that exposure's PSF.  If the term is static, the moments are the same in every exposure
whatever the seeing, although the maps are not.

For each exposure and CCD the three moments are fitted to map term 0 (center of the CCD) and to terms 1, 2 (change
per unit (x-1023.5)/1024, (y-2047.5)/2048).  Printed: how much of the maps the form explains, and the agreement of
the moments between exposures.  Written (--out DIR): for each exposure, DIR/ccdstatic-loo-EXPNUM.fits = the moments
averaged over the OTHER exposures (for an honest test), and DIR/ccdstatic-all.fits from all of them.

usage: python -m legacypipe.forward.ccd_static [--hdu CCDMAP2] [--out DIR] PREFIX [PREFIX ...]"""
import sys, argparse, numpy as np, fitsio
p = argparse.ArgumentParser(); p.add_argument('--hdu', default='CCDMAP2'); p.add_argument('--out', default=None)
p.add_argument('--rmax', type=float, default=1.8); p.add_argument('prefix', nargs='+'); a = p.parse_args()
from legacypipe.forward import provenance; provenance.begin(a)
E = {}
for pre in a.prefix:
    M = fitsio.read(pre + '-ccdmap.fits', ext=a.hdu); names = [str(c).strip() for c in fitsio.read(pre + '-ccdmap.fits', ext='CCDS')['CCDNAME']]
    gs = float(fitsio.read_header(pre + '-ccdmap.fits')['GRIDSTEP']); Pm = fitsio.read(pre + '-psf.fits', ext='PSF_AFFMAP')[0].astype(float); hp = fitsio.read_header(pre + '-psf.fits')
    ng = M.shape[-1]; ax = (np.arange(ng) - ng // 2) * gs; X, Y = np.meshgrid(ax, ax); R2 = X ** 2 + Y ** 2
    fw, be, fwg, aw, bw, nrm, ce, cn = [float(hp[k]) for k in ('ANA_FWHM', 'ANA_BETA', 'ANA_FW', 'ANA_AW', 'ANA_BW', 'ANA_NORM', 'ANA_CE', 'ANA_CN')]
    a_ = fw / (2 * np.sqrt(2 ** (1 / be) - 1)); r2 = (X - ce) ** 2 + (Y - cn) ** 2
    P = nrm * 0.262 ** 2 * ((1 - fwg) * (be - 1) / (np.pi * a_ ** 2) * (1 + r2 / a_ ** 2) ** (-be) + fwg * (bw - 1) / (np.pi * aw ** 2) * (1 + r2 / aw ** 2) ** (-bw)) + Pm
    Py, Px = np.gradient(P, gs); Pyy, Pyx = np.gradient(Py, gs); Pxy, Pxx = np.gradient(Px, gs)
    q = (R2 < a.rmax ** 2).ravel(); B = np.c_[Pxx.ravel() / 2, Pyy.ravel() / 2, Pxy.ravel()][q]
    co = np.zeros((len(names), M.shape[1], 3)); ex = np.zeros(len(names))
    for i in range(len(names)):
        for k in range(M.shape[1]):
            y = M[i, k].ravel()[q].astype(float); c, *_ = np.linalg.lstsq(B, y, rcond=None); co[i, k] = c
            if k == 0: ex[i] = 1 - np.sum((y - B @ c) ** 2) / max(np.sum(y ** 2), 1e-30)
    sig2 = float(np.sum(P * R2) / np.sum(P) / 2) if False else (fw / 2.3548) ** 2
    E[pre] = dict(names=names, co=co, fw=fw, band=str(hp['BAND']).strip(), exp=int(hp['EXPNUM']), ex=ex, nfit=int(hp.get('NFIT', 0)))
    iso = 0.5 * (co[:, 0, 0] + co[:, 0, 1])
    print('%s-%s FWHM %.2f: the form explains %.0f%% of the variance of a CCD map (median; quartiles %.0f %.0f); isotropic moment rms over CCDs %.4f arcsec^2 '
          '(%.1f%% of the PSF variance); anisotropic rms %.4f, %.4f; gradients across the CCD rms %.4f (x), %.4f (y)' %
          (E[pre]['exp'], E[pre]['band'], fw, 100 * np.median(ex), 100 * np.percentile(ex, 25), 100 * np.percentile(ex, 75), iso.std(), 100 * iso.std() / (fw / 2.3548) ** 2,
           (0.5 * (co[:, 0, 0] - co[:, 0, 1])).std(), co[:, 0, 2].std(), (0.5 * (co[:, 1, 0] + co[:, 1, 1])).std(), (0.5 * (co[:, 2, 0] + co[:, 2, 1])).std()))
ks = list(E); allc = sorted(set.intersection(*[set(E[k]['names']) for k in ks])) if len(ks) > 1 else E[ks[0]]['names']
def vec(k, f):
    e = E[k]; idx = [e['names'].index(c) for c in allc]; return f(e['co'][idx])
quant = [('isotropic, CCD center', lambda c: 0.5 * (c[:, 0, 0] + c[:, 0, 1])), ('E-N anisotropy', lambda c: 0.5 * (c[:, 0, 0] - c[:, 0, 1])), ('cross term', lambda c: c[:, 0, 2]),
         ('isotropic, x gradient', lambda c: 0.5 * (c[:, 1, 0] + c[:, 1, 1])), ('isotropic, y gradient', lambda c: 0.5 * (c[:, 2, 0] + c[:, 2, 1]))]
if len(ks) > 1:
    print('\nagreement between exposures over %i CCDs (correlation; slope of the second on the first, 1 if static):' % len(allc))
    for lab, f in quant:
        rr, ss = [], []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                x, y = vec(ks[i], f), vec(ks[j], f); x = x - x.mean(); y = y - y.mean()
                rr.append(np.corrcoef(x, y)[0, 1]); ss.append(np.sqrt(np.var(y) / np.var(x)) * np.sign(rr[-1]))
        print('  %-24s %i pairs: correlation median %.2f (quartiles %.2f %.2f, min %.2f); ratio of rms (later/earlier in the list) median %.2f' %
              (lab, len(rr), np.median(rr), np.percentile(rr, 25), np.percentile(rr, 75), np.min(rr), np.median(np.abs(ss))))
    f = quant[0][1]
    print('  isotropic, CCD center, pair by pair:')
    for i in range(len(ks)):
        print('    %8i-%s ' % (E[ks[i]]['exp'], E[ks[i]]['band']) + ' '.join(('%5.2f' % np.corrcoef(vec(ks[i], f), vec(ks[j], f))[0, 1]) if j != i else '   - ' for j in range(len(ks))))
if a.out:
    import os; os.makedirs(a.out, exist_ok=True)
    def write(fn, use, note):
        w = np.array([1. / E[k]['fw'] ** 2 for k in use]); w /= w.sum()
        cn = sorted(set.union(*[set(E[k]['names']) for k in use])); C = np.zeros((len(cn), 3, 3)); W = np.zeros(len(cn))
        for k, wk in zip(use, w):
            # remove each exposure's mean over CCDs: the focal-plane model owns it
            c0 = E[k]['co'] - E[k]['co'].mean(axis=0)
            for i, c in enumerate(E[k]['names']): C[cn.index(c)] += wk * c0[i]; W[cn.index(c)] += wk
        C /= np.maximum(W, 1e-9)[:, None, None]
        cols = [np.array(cn)] + [C[:, k, m].astype('f8') for k in range(3) for m in range(3)]
        nm = ['CCDNAME'] + ['%s_%s' % (m, k) for k in ('C', 'DX', 'DY') for m in ('SXX', 'SYY', 'SXY')]
        hdr = [dict(name='NEXP', value=len(use), comment='exposures averaged'), dict(name='EXPS', value=','.join(str(E[k]['exp']) for k in use)[:60], comment='exposures'),
               dict(name='SRCHDU', value=a.hdu, comment='per-CCD map HDU the moments were fitted to')] + [dict(name='COMMENT', value=t) for t in (
               'Static per-CCD core term (ccd_static.py): second moments [arcsec^2] of the small kernel by which the PSF of',
               'each CCD differs from the focal-plane model; E and N axes; negative = sharper.  *_C at the CCD center, *_DX and',
               '*_DY the change per unit (x-1023.5)/1024 and (y-2047.5)/2048.  The addition to the PSF is',
               '(SXX Pxx + SYY Pyy)/2 + SXY Pxy, with Pxx.. the second derivatives of the PSF.  ' + note)]
        fitsio.write(fn, cols, names=nm, units=[''] + ['arcsec2'] * 9, header=hdr, extname='CCDSTATIC', clobber=True); provenance.stamp(fn)
    write(os.path.join(a.out, 'ccdstatic-all.fits'), ks, 'Mean over all exposures listed, weights 1/FWHM^2.')
    for k in ks:
        write(os.path.join(a.out, 'ccdstatic-loo-%i.fits' % E[k]['exp']), [j for j in ks if j != k], 'Mean over the listed exposures, which exclude %i.' % E[k]['exp'])
    print('wrote', a.out)
