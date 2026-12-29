"""Stellar SED library for Rubin LSSTCam bands: as make_starlib.py (DESI dwarf templates, 12 wavelength bins of detected
photons per band; lookup colors are synthetic DECam g-r, r-z, g-z since the star colors come from DR11), through the
LSSTCam standard passbands (total throughput).  In u the templates are corrected below 350 nm with observed spectra, and two more bins hold the red leak (observed_uv.py).  Writes OUTDIR/starlib-lsst-<band>.fits (format: fpio.write_starlib).
usage: python -m legacypipe.forward.make_starlib_lsst OUTDIR PASSBANDS.ecsv TEMPLATES.fits [BANDS [observed-pickles1998.fits]]      (TEMPLATES: DESI star_templates_v3.1.fits)"""
import numpy as np, fitsio, os, sys
from speclite import filters
from astropy.table import Table
from legacypipe.forward import fpio, observed_uv, provenance
provenance.begin(); K = 12
TF = sys.argv[3]
meta = fitsio.read(TF, ext='METADATA')
sel = (meta['LOGG'] >= 4.0) & (meta['TEFF'] > 3000) & (meta['TEFF'] < 12000)
lam, F = observed_uv.templates(TF, np.flatnonzero(sel)); F = F / lam
T = {b: np.interp(lam * 10, filters.load_filter('decam2014-' + b).wavelength, filters.load_filter('decam2014-' + b).response, left=0, right=0) for b in 'grz'}
for b in ['BP', 'RP']:
    f_ = filters.load_filter('gaiadr3-' + b); T[b] = np.interp(lam * 10, f_.wavelength, f_.response, left=0, right=0)
def abmag(b): return -2.5 * np.log10((F * T[b] * lam).sum(axis=1) / (T[b] / lam).sum())
gr = abmag('g') - abmag('r'); rz = abmag('r') - abmag('z'); gz = abmag('g') - abmag('z'); bprp_ab = abmag('BP') - abmag('RP')
P = Table.read(sys.argv[2])
BANDS = sys.argv[4] if len(sys.argv) > 4 else 'ugrizy'; OBS = sys.argv[5] if len(sys.argv) > 5 else os.path.join(sys.argv[1], 'observed-pickles1998.fits')
for band in BANDS:
    Tb = np.interp(lam, np.asarray(P['wavelength'], float), np.asarray(P['throughput_' + band], float), left=0, right=0); good = Tb > 0.01 * Tb.max()      # (until 2026-12-29 the templates were sampled at points 1 nm apart, which gave errors of 1 to 3% of the weights; only the u library is made again)
    edges = np.linspace(np.ceil(lam[good].min() - .05), np.floor(lam[good].max() + 1.05), K + 1)
    G = F * lam
    if band in observed_uv.CORRECTED: G = observed_uv.correct(G, observed_uv.bprp(lam, G), observed_uv.ratio_table(lam, G, meta['LOGG'][sel], meta['FEH'][sel], OBS))
    edges = np.r_[edges, observed_uv.LEAK.get(band, ())]; W, L = observed_uv.bin_sums(lam, G * Tb, edges)
    fn = sys.argv[1] + '/starlib-lsst-%s.fits' % band
    fpio.write_starlib(fn, meta['TEFF'][sel], meta['LOGG'][sel], gr, rz, gz, bprp_ab, W, L, edges, band, TF, meta['TEMPLATEID'][sel], meta['FEH'][sel])
    with fitsio.FITS(fn, 'rw') as Fh:
        Fh['TEMPLATES'].write_key('BAND', band, comment='LSSTCam band of WEIGHT and LAMBDA'); Fh['TEMPLATES'].write_key('INSTRUME', 'LSSTCam', comment='camera of the passband')
        Fh['TEMPLATES'].write_key('PASSBAND', sys.argv[2][-60:], comment='passband table')
    provenance.stamp(fn)
    print(band, len(gr), 'bins %.0f-%.0f nm, mean wavelength of the reference star %.1f nm' % (edges[0], edges[-1], (W * L).sum(axis=1)[np.argmin(np.hypot(gr - 0.79, rz - 0.37))]))
