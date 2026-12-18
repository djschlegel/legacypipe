"""Do two runs of fp_psf6.py on one exposure give the same fit?  (Used to check --accel against the default path.)
usage: python -m legacypipe.forward.cmp_accel A B     (prefixes of -stars.fits and -psf.fits)
Prints, for the stars in both: the largest and rms difference of the reduced chi2 of the final focal-plane model
(positions fixed and refitted) and of the fitted flux; and the difference of the small-scale PSF maps."""
import sys, numpy as np, fitsio
A, B = sys.argv[1:3]
a = fitsio.read(A + '-stars.fits'); b = fitsio.read(B + '-stars.fits')
ia = {(int(s), int(c), round(float(x), 1)): i for i, (s, c, x) in enumerate(zip(a['sid'], a['ccd'] if a['ccd'].dtype.kind in 'iu' else np.arange(len(a)), a['xpix']))}
jb, ja = [], []
for j, (s, c, x) in enumerate(zip(b['sid'], b['ccd'] if b['ccd'].dtype.kind in 'iu' else np.arange(len(b)), b['xpix'])):
    k = (int(s), int(c), round(float(x), 1))
    if k in ia: jb.append(j); ja.append(ia[k])
ja = np.array(ja); jb = np.array(jb)
print('%s (%i stars) against %s (%i stars): %i in common; flagged bad %i / %i; clipped %i / %i' % (A, len(a), B, len(b), len(ja), a['bad'].sum(), b['bad'].sum(), a['clipped'].sum(), b['clipped'].sum()))
ok = (a['dof'][ja] > 0) & ~a['bad'][ja] & ~b['bad'][jb]
for col in ('chi2_affmap', 'chi2free_affmap', 'chi2_psfex'):
    d = (b[col][jb] / b['dof'][jb] - a[col][ja] / a['dof'][ja])[ok]; r = (a[col][ja] / a['dof'][ja])[ok]
    print('  reduced %-16s: median %.4f; difference B - A: median %+.1e, rms %.1e, largest %.1e; stars differing by more than 0.01: %i' %
          (col, np.median(r), np.median(d), np.sqrt(np.mean(d ** 2)), np.abs(d).max(), (np.abs(d) > 0.01).sum()))
d = (b['flux'][jb] / a['flux'][ja] - 1)[ok]
print('  flux ratio B / A - 1: median %+.1e, rms %.1e, largest %.1e' % (np.median(d), np.sqrt(np.mean(d ** 2)), np.abs(d).max()))
for ext in ('PSF_CHROM', 'PSF_AFFMAP'):
    pa = fitsio.read(A + '-psf.fits', ext=ext).astype(float); pb = fitsio.read(B + '-psf.fits', ext=ext).astype(float)
    if pa.shape != pb.shape: print('  %s: shapes differ' % ext); continue
    print('  %s %s: largest difference %.1e, rms %.1e, in units of the largest node of the mean map (%.2e)' %
          (ext, pa.shape, np.abs(pb - pa).max() / np.abs(pa[0]).max(), np.sqrt(np.mean((pb - pa) ** 2)) / np.abs(pa[0]).max(), np.abs(pa[0]).max()))
ha = fitsio.read_header(A + '-psf.fits'); hb = fitsio.read_header(B + '-psf.fits')
print('  analytic profile: ' + '; '.join('%s %.5f / %.5f' % (k, float(ha[k]), float(hb[k])) for k in ('ANA_FWHM', 'ANA_BETA', 'ANA_FW', 'ANA_BW') if k in ha and k in hb))
