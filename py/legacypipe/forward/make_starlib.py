"""Binned photon-weighted SED kernels of the DESI stellar library (dwarfs) per DECam band, with
DECam AB g-r, r-z, for chromatic PSF fits.  Small derived product: OUTDIR/starlib-<band>.fits (format: fpio.write_starlib).
usage: python -m legacypipe.forward.make_starlib OUTDIR TEMPLATES.fits      (TEMPLATES: DESI star_templates_v3.1.fits)"""
import numpy as np, fitsio, sys
from speclite import filters
from legacypipe.forward import provenance; provenance.begin()
K = 12
TF = sys.argv[2]
fl = fitsio.read(TF, ext='FLUX'); tw = fitsio.read(TF, ext='WAVE').astype(float); meta = fitsio.read(TF, ext='METADATA')
sel = (meta['LOGG'] >= 4.0) & (meta['TEFF'] > 3000) & (meta['TEFF'] < 12000); fl = fl[sel]
lam = np.arange(330., 1100., 1.0)
F = np.array([np.interp(lam * 10, tw, f) for f in fl])
T = {b: np.interp(lam * 10, filters.load_filter('decam2014-' + b).wavelength, filters.load_filter('decam2014-' + b).response, left=0, right=0) for b in 'grz'}
for b in ['BP', 'RP']:
    f_ = filters.load_filter('gaiadr3-' + b); T[b] = np.interp(lam * 10, f_.wavelength, f_.response, left=0, right=0)
def abmag(b): return -2.5 * np.log10((F * T[b] * lam).sum(axis=1) / (T[b] / lam).sum())
gr = abmag('g') - abmag('r'); rz = abmag('r') - abmag('z'); gz = abmag('g') - abmag('z')
# Gaia BP-RP on the Vega system: offset by the Vega color computed the same way is not available here,
# so store the AB color and calibrate its zero point against real stars when used
bprp_ab = abmag('BP') - abmag('RP')
for band in 'grz':
    Tb = T[band]; good = Tb > 0.01 * Tb.max()
    edges = np.linspace(lam[good].min(), lam[good].max() + 1, K + 1)
    ph = F * Tb * lam; W = np.zeros((len(F), K)); L = np.zeros((len(F), K))
    for k in range(K):
        m = (lam >= edges[k]) & (lam < edges[k + 1])
        W[:, k] = ph[:, m].sum(axis=1); L[:, k] = (ph[:, m] * lam[m]).sum(axis=1) / np.maximum(W[:, k], 1e-30)
    W /= W.sum(axis=1, keepdims=True)
    from legacypipe.forward import fpio
    fpio.write_starlib(sys.argv[1] + '/starlib-%s.fits' % band, meta['TEFF'][sel], meta['LOGG'][sel], gr, rz, gz, bprp_ab, W, L, edges, band, TF, meta['TEMPLATEID'][sel], meta['FEH'][sel]); provenance.stamp(sys.argv[1] + '/starlib-%s.fits' % band)
    print(band, len(gr))
