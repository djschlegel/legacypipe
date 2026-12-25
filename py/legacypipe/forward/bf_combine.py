"""Combine per-CCD brighter-fatter amplitudes fitted on several exposures (fp_psf6 --bf-mode ccd) into the library
file lib/bf-amplitudes.fits used by the default fixed mode.

Model: amplitude(CCD, band) = scale(band) x pattern(CCD), separately for the serial and parallel directions.
The band scale is the median amplitude over the CCDs of the exposures in that band (the effect is weaker in z,
where photons convert deeper in the silicon).  The CCD pattern is the inverse-variance weighted mean over all
exposures of amplitude / band scale, shrunk toward 1 with a Gaussian prior of width PRIOR (chip-to-chip
variation of about 20% is expected, Gruen et al. 2015).  Formal errors are scaled up by the scatter between
exposures.  usage: python -m legacypipe.forward.bf_combine OUT.fits PSF1.fits PSF2.fits ..."""
import sys, numpy as np, fitsio
from legacypipe.forward import fpio, provenance
provenance.begin()
PRIOR = 0.2
for x in sys.argv[1:]:
    if x.startswith('--prior='): PRIOR = float(x.split('=')[1])   # prior width of the CCD pattern about 1 (large = no shrinkage)
args = [x for x in sys.argv[1:] if not x.startswith('--')]
BAND_ONLY = '--band-only' in sys.argv       # one pair of amplitudes per filter, the same for every CCD (pattern = 1)
out, fns = args[0], args[1:]
E = []
for fn in fns:
    B = fitsio.read(fn, ext='BF_AMP'); h = fitsio.read_header(fn, ext=0)
    assert str(h['BFMODE']).strip() == 'ccd', fn
    E.append(dict(fn=fn.split('/')[-1], band=str(h['BAND']).strip(), fwhm=h['ANA_FWHM'], names=[str(c).strip() for c in B['CCDNAME']],
                  amp=np.vstack([B['A_SER'], B['A_PAR']]).T, err=np.vstack([B['ERR_SER'], B['ERR_PAR']]).T))
    print('%s band %s FWHM %.2f: median serial %.2e parallel %.2e; median error %.1e %.1e' % (E[-1]['fn'], E[-1]['band'], h['ANA_FWHM'],
          *np.median(E[-1]['amp'], axis=0), *np.median(E[-1]['err'], axis=0)))
bands = sorted(set(e['band'] for e in E)); names = sorted(set(c for e in E for c in e['names']))
scale = {b: np.median(np.vstack([e['amp'] for e in E if e['band'] == b]), axis=0) for b in bands}
# CCD pattern from all exposures, each divided by its own median (so exposure-to-exposure changes of the overall level drop out)
P = {c: [] for c in names}
for e in E:
    m = np.median(e['amp'], axis=0)
    for c, a_, s_ in zip(e['names'], e['amp'], e['err']): P[c].append((a_ / m, s_ / m))
raw = np.ones((len(names), 2)); err = np.full((len(names), 2), 9.); nexp = np.zeros(len(names), int); chi = []
for i, c in enumerate(names):
    v = np.array([p[0] for p in P[c]]); s = np.array([p[1] for p in P[c]]); nexp[i] = len(v)
    w = 1. / s ** 2; raw[i] = (w * v).sum(axis=0) / w.sum(axis=0); err[i] = 1. / np.sqrt(w.sum(axis=0))
    if len(v) > 1: chi.append(np.sum(((v - raw[i]) / s) ** 2, axis=0) / (len(v) - 1))
esc = max(1., float(np.sqrt(np.median(chi)))) if chi else 1.
err *= esc
pat = (raw / err ** 2 + 1. / PRIOR ** 2) / (1. / err ** 2 + 1. / PRIOR ** 2); epat = 1. / np.sqrt(1. / err ** 2 + 1. / PRIOR ** 2)
if BAND_ONLY:
    pat = np.ones_like(pat); epat = np.zeros_like(pat)
    print('--band-only: the CCD pattern is set to 1 for every CCD')
print('band scales [pixel/electron] (serial, parallel): ' + '; '.join('%s %.2e %.2e' % (b, *scale[b]) for b in bands))
for b in bands:
    lev = np.array([np.median(e['amp'], axis=0) for e in E if e['band'] == b])
    if len(lev) > 1: print('  band %s: exposure-to-exposure rms of the level: serial %.0f%% parallel %.0f%%' % (b, *(100 * lev.std(axis=0) / lev.mean(axis=0))))
print('CCD pattern: scatter between exposures / formal error %.2f (errors scaled by this if > 1); rms of the pattern between CCDs: raw %.0f%% %.0f%% (median error %.0f%% %.0f%%), after shrinkage %.0f%% %.0f%%' %
      (esc, *(100 * np.std(raw, axis=0)), *(100 * np.median(err, axis=0)), *(100 * np.std(pat, axis=0))))
rows = [(b, c, i) for b in bands for i, c in enumerate(names)]
cols = dict(BAND=np.array([r[0] for r in rows]), CCDNAME=np.array([r[1] for r in rows]),
            A_SER=np.array([scale[r[0]][0] * pat[r[2], 0] for r in rows]), A_PAR=np.array([scale[r[0]][1] * pat[r[2], 1] for r in rows]),
            ERR_SER=np.array([scale[r[0]][0] * epat[r[2], 0] for r in rows]), ERR_PAR=np.array([scale[r[0]][1] * epat[r[2], 1] for r in rows]),
            PAT_SER=np.array([pat[r[2], 0] for r in rows]), PAT_PAR=np.array([pat[r[2], 1] for r in rows]),
            RAWPAT_SER=np.array([raw[r[2], 0] for r in rows]), RAWPAT_PAR=np.array([raw[r[2], 1] for r in rows]), NEXP=np.array([nexp[r[2]] for r in rows]))
u = 'pixel/electron'
hdr = dict(BANDONLY=(BAND_ONLY, 'CCD pattern set to 1: one pair of amplitudes per filter'), PRIOR=(PRIOR, 'prior width of the CCD pattern about 1'), NFILES=(len(fns), 'exposures combined'), ERRSCALE=(esc, 'factor applied to the formal errors'))
for b in bands:
    hdr['SER_' + b.upper()] = (float(scale[b][0]), '[pixel/electron] band scale, serial'); hdr['PAR_' + b.upper()] = (float(scale[b][1]), '[pixel/electron] band scale, parallel')
fpio.write_table(out, 'BF_AMP', cols, dict(A_SER=u, A_PAR=u, ERR_SER=u, ERR_PAR=u),
                 dict(BAND='filter', CCDNAME='CCD name', A_SER='amplitude for boundaries between columns (serial), used by the fits',
                      A_PAR='amplitude for boundaries between rows (parallel), used by the fits', ERR_SER='error of A_SER (CCD pattern only)',
                      ERR_PAR='error of A_PAR (CCD pattern only)', PAT_SER='CCD pattern relative to the band scale, serial, after shrinkage',
                      PAT_PAR='the same, parallel', RAWPAT_SER='CCD pattern before shrinkage, serial', RAWPAT_PAR='the same, parallel',
                      NEXP='exposures combined for the CCD pattern'),
                 header=hdr,
                 comments=['Brighter-fatter boundary-shift amplitudes per DECam CCD and filter, fitted on stars in good-seeing exposures '
                           '(fp_psf6.py --bf-mode ccd) and combined by bf_combine.py: amplitude = band scale x CCD pattern. A pixel boundary '
                           'moves toward a source charge q [electron] at distance r [pixel] by A q r_hat / (r^2 + r0^2), r0 = 0.3 pixel.'] +
                          ['input: %s (band %s)' % (e['fn'], e['band']) for e in E], clobber=True)
provenance.stamp(out)
print('wrote', out, len(rows), 'rows')
