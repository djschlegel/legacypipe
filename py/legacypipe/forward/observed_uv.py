"""Shape of the DESI star templates within the LSSTCam u band, corrected with observed spectra, and the wavelength bins outside a filter's band (red leak).

The model templates do not have the observed shape in u: for K dwarfs (BP-RP 1.4) they have half of the observed light at 335 to 342 nm, where the NH band and many metal lines
lie, and too much at 378 nm and longward of 385 nm.  The correction is the ratio of observed to model spectra at the same BP-RP, both smoothed (2 nm rms), up to WMAX, for all templates.
Observed: the 23 dwarfs (B0 to M4) with normal abundances of the Pickles (1998, PASP 110, 863) atlas (static/starlib/observed-pickles1998.fits).  Model: templates with log g >= 4
and [Fe/H] -1 to 0.3.  Tested 2026-12-29 on our own centroids of 2,767 stars in 26 u visits (studies/u_bandpass): the shift along the zenith by color is then within 1.5 mas per tan z for BP-RP 0.7 to
1.6, -2 below and -4 to -7 above; a correction below 350 nm only, a ratio of its own for giants, or one that scales with metallicity leaves more.
The templates are averaged over steps of 0.1 nm before the bins are summed (templates()).

LEAK: upper edges [nm] of wavelength bins beyond the 12 bins of the band.  The u filter passes up to 1.3e-4 of its peak between 550 and 1050 nm: 0.2% of the photons of a G8 star,
1% of a K5, 2% of an M2, 7% of an M4, displaced by refraction by about 1.5 arcsec x tan z.  The PSF model takes the refraction of these bins as it is and everything else at the
reference wavelength of the band (sed.psf_lam).

usage: python -m legacypipe.forward.observed_uv table OUTFILE SEDDIR       makes the table of the observed spectra from the files *v.sed (wavelength [Angstrom], f_lambda) of the atlas
       python -m legacypipe.forward.observed_uv xplib OUTDIR INDIR TEMPLATES.fits PASSBANDS.ecsv BANDS
                                                                   from OUTDIR/starlib-lsst-<band>.fits and INDIR/{xpbins,specbins}-lsst-<band>.fits: the
                                                                   same files with the bins of the star library, and in xpbins the library with giants (HDU XPLIB)"""
import os, sys, glob, numpy as np
LEAK = {'u': (800., 1100.)}
SMOOTH = 2.                                                       # [nm] rms smoothing of the ratio
C0 = np.array([.62, .71, .80, .90, 1.02, 1.19, 1.44, 1.77, 2.15]); WMAX = 411.; ZP = 0.34    # BP-RP nodes; the correction ends at WMAX [nm], beyond the band; BP-RP (Vega) minus AB
CORRECTED = ('u',)

STEP = .1                                                         # [nm]
def templates(fn, sel):
    """(lam, F): photons per nm (f_lambda x lam) of the templates sel of the DESI file, averaged over steps of STEP; lam 320 to 1100 nm"""
    import fitsio
    tw = fitsio.read(fn, ext='WAVE').astype(float) / 10.; n = int(round((1100. - 320.) / STEP)); lam = 320. + STEP * (np.arange(n) + .5); e = 320. + STEP * np.arange(n + 1); I = fitsio.FITS(fn)['FLUX']; F = np.zeros((len(sel), n), 'f4'); N = I.get_dims()[0]
    for a in range(0, N, 400):
        q = np.flatnonzero((sel >= a) & (sel < a + 400))
        if not len(q): continue
        f = I[a:min(a + 400, N), :].astype(float)[sel[q] - a]; C = np.c_[np.zeros(len(f)), np.cumsum(.5 * (f[:, 1:] + f[:, :-1]) * np.diff(tw), 1)]; F[q] = np.array([np.diff(np.interp(e, tw, c)) / STEP for c in C]) * lam
    return lam, F

def bprp(lam, F):
    """BP-RP (Vega) of spectra F (photons per nm at lam [nm])"""
    from speclite import filters
    m = {}
    for b in ('BP', 'RP'): f = filters.load_filter('gaiadr3-' + b); t = np.interp(lam * 10., f.wavelength, f.response, left=0, right=0); m[b] = -2.5 * np.log10((F * t).sum(1) / (t / lam).sum())
    return m['BP'] - m['RP'] + ZP

def ratio_table(lam, F, logg, feh, fn):
    """(len(C0), len(lam)): observed / model light, 1 from WMAX on; lam: uniform grid [nm]; F: templates (photons per nm)"""
    import fitsio
    w = fitsio.read(fn, ext='WAVELENGTH').astype(float); O = fitsio.read(fn, ext='FLUX').astype(float); G = np.array([np.interp(lam, w, o) for o in O]) * lam; sel = (logg >= 4.) & (feh >= -1.) & (feh <= .3)
    def mean(H, c): H = H / H[:, lam < 410.].sum(1)[:, None]; k = np.exp(-.5 * ((C0[:, None] - c[None]) / .07) ** 2) + 1e-12; return (k @ H) / k.sum(1)[:, None]
    P, T = mean(G, bprp(lam, G)), mean(F[sel], bprp(lam, F[sel])); g = lam < 430.; x = lam[g]; K = np.exp(-.5 * ((x[:, None] - x[None]) / SMOOTH) ** 2); K /= K.sum(1)[:, None]; R = np.ones((len(C0), len(lam)))
    p, t = P[:, g] @ K.T, T[:, g] @ K.T; q = p / t; n = (x > 330.) & (x < 404.); q /= (p[:, n].sum(1) / t[:, n].sum(1))[:, None]; R[:, g] = np.where(x < WMAX, np.clip(q, .2, 5.), 1.); return R

def correct(F, c, R):
    """Templates F with BP-RP c, times the ratio R interpolated in color (ends held)"""
    x = np.clip(np.interp(c, C0, np.arange(len(C0), dtype=float)), 0, len(C0) - 1); i = np.minimum(x.astype(int), len(C0) - 2); t = (x - i)[:, None]; return F * ((1 - t) * R[i] + t * R[i + 1])

def bin_sums(lam, ph, edges):
    """photon weights (sum 1) and mean wavelengths of the bins; ph: detected photons (spectra x lam)"""
    n = len(edges) - 1; W = np.zeros((len(ph), n)); L = np.zeros((len(ph), n))
    for k in range(n):
        m = (lam >= edges[k]) & (lam < edges[k + 1]); W[:, k] = ph[:, m].sum(1); L[:, k] = np.where(W[:, k] > 0, (ph[:, m] * lam[m]).sum(1) / np.maximum(W[:, k], 1e-30), .5 * (edges[k] + edges[k + 1]))
    return W / W.sum(1)[:, None], L

def make_table(out, d):
    from astropy.io import fits
    fs = [f for f in sorted(glob.glob(os.path.join(d, '*v.sed'))) if os.path.basename(f)[0] not in 'wr']; w = np.arange(300., 1100.1, .5); X = [np.loadtxt(f) for f in fs]; Y = np.array([np.interp(w, t[:, 0] / 10., t[:, 1]) for t in X]); Y /= Y[:, (w > 550) & (w < 560)].mean(1)[:, None]
    H = [fits.PrimaryHDU(), fits.ImageHDU(Y.astype('f4'), name='FLUX'), fits.ImageHDU(w, name='WAVELENGTH'), fits.BinTableHDU.from_columns([fits.Column('TYPE', '8A', array=[os.path.basename(f)[:-4].upper() for f in fs])], name='STARS')]
    H[0].header['REFERENC'] = '1998PASP..110..863P'; H[0].header['COMMENT'] = 'Observed spectra of dwarfs by spectral type (Pickles 1998), used below 350 nm; rows of FLUX as in STARS'; H[1].header['BUNIT'] = 'f_lambda / f_lambda(555 nm)'; H[2].header['BUNIT'] = 'nm'
    fits.HDUList(H).writeto(out, overwrite=True); print(out, Y.shape)

def make_xplib(od, ind, tfn, pfn, bands):
    import fitsio; from astropy.io import fits; from astropy.table import Table; from legacypipe.forward import provenance
    m = fitsio.read(tfn, ext='METADATA'); g, te, fe = m['LOGG'], m['TEFF'], m['FEH']; dw = np.flatnonzero((g >= 4.) & (te > 3000) & (te < 12000)); gi = np.flatnonzero((g < 4.) & (te > 2650) & (te < 12000) & (fe > -3.1) & ~((te > 5800) & (g < 3.))); sel = np.r_[dw, gi]
    lam, F = templates(tfn, sel)
    c = bprp(lam, F); P = Table.read(pfn)
    for b in bands:
        lib = fitsio.read(od + '/starlib-lsst-%s.fits' % b, 'TEMPLATES'); ed = fitsio.read(od + '/starlib-lsst-%s.fits' % b, 'BIN_EDGES')['EDGE'].astype(float); G = F
        if b in CORRECTED: G = correct(F, c, ratio_table(lam, F, g[sel], fe[sel], os.path.join(ind, 'observed-pickles1998.fits')))
        W, L = bin_sums(lam, G * np.interp(lam, np.asarray(P['wavelength'], float), np.asarray(P['throughput_' + b], float), left=0, right=0), ed); d = len(dw); assert len(lib) == d and np.allclose(lib['TEFF'], te[dw]); print(b, len(sel), 'templates; dwarfs against the star library: largest difference of a weight %.5f' % abs(W[:d] - lib['WEIGHT']).max(), flush=True)
        W[:d], L[:d] = lib['WEIGHT'], lib['LAMBDA']; fn = 'xpbins-lsst-%s.fits' % b; H = fits.open(os.path.join(ind, fn)); assert len(H['TEMPLATES'].data) == len(sel); N = [h.copy() for h in H if h.name not in ('XPLIB', 'PROVENANCE', 'INPUTS')]; B = [h for h in N if h.name == 'BINS'][0]; n = len(ed) - 1
        if len(B.data) < n:                                             # rows of the bins of the leak (used only without MODE TEMPLATES)
            wl = H['WAVELENGTH'].data.astype(float).ravel(); dl = wl[1] - wl[0]; raw = np.zeros((n, len(wl)))
            for j in range(len(wl)): x = wl[j] + dl * ((np.arange(20) + .5) / 20 - .5); y = np.interp(x, np.asarray(P['wavelength'], float), np.asarray(P['throughput_' + b], float), left=0, right=0) * x; np.add.at(raw[:, j], np.clip(np.searchsorted(ed, x, side='right') - 1, 0, n - 1), np.where((x >= ed[0]) & (x < ed[-1]), y, 0.))
            B.data = np.vstack([B.data, (raw / raw.max())[len(B.data):]])
        q = fits.table_to_hdu(Table(dict(WEIGHT=W, LAMBDA=L, TEFF=te[sel], LOGG=g[sel], FEH=fe[sel]))); q.name = 'XPLIB'; q.header['CONTENTS'] = 'library for the fit of Gaia spectra: rows of TEMPLATES, dwarfs (as in the star library) and giants'; N.append(q); fits.HDUList(N).writeto(os.path.join(od, fn), overwrite=True); provenance.stamp(os.path.join(od, fn))
        fn = 'specbins-lsst-%s.fits' % b; H = fits.open(os.path.join(ind, fn)); N = [h.copy() for h in H if h.name not in ('PROVENANCE', 'INPUTS')]; i = [h.name for h in N].index('BIN_EDGES'); N[i] = fits.table_to_hdu(Table(dict(EDGE=ed))); N[i].name = 'BIN_EDGES'; N[i].header['TUNIT1'] = 'nm'; fits.HDUList(N).writeto(os.path.join(od, fn), overwrite=True); provenance.stamp(os.path.join(od, fn))

if __name__ == '__main__':
    from legacypipe.forward import provenance
    provenance.begin(); os.umask(0o027)
    if sys.argv[1] == 'table': make_table(*sys.argv[2:4])
    else: make_xplib(*sys.argv[2:7])
