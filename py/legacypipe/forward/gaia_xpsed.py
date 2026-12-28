"""Gaia DR4 BP/RP (XP) spectra as the SEDs of the PSF and astrometry models, for the PSF fitter and for Tractor.

A source's SED enters the models as photon weights of 12 wavelength bins of the filter.  By default they come from its DR11 colors: the mean of the 5
library templates nearest in (g-r, r-z).  Where a Gaia source has a BP/RP spectrum, the weights W become
      W' = W + w (W_xp - W),   w = SIG0^2 / (SIG0^2 + s^2)
W_xp: photon weights from the spectrum; s: error of its refraction centroid sum_k W_xp n(lambda_k) [mas per tan z] from the errors of the spectrum; SIG0: real
scatter of that centroid between spectrum and color SED, measured on stars.  So a good spectrum replaces the color SED and a noisy one leaves it.

u and y (MODE = TEMPLATES in the file): the spectra end at 336 and 1020 nm and are poor below 400 nm, so there the SED comes from the star library, fitted to the
whole spectrum: W' = sum_i P_i W_i over the templates i, P_i = exp(-chi2_i / 2) / sum, chi2_i that of template i against the spectrum from 350 to 1000 nm in 15 nm
bins, with a free scale and a free slope in 1/lambda (prior SIGSLOPE), errors of the spectrum plus a floor FLOOR.  Where no template fits (chi2 per degree of freedom
above CHIMAX: quasars, white dwarfs, blends) the color SED stays.

Files
  $FORWARD_DATA_DIR/gaia/xpsed/xpsed-<healpix>.fits     spectra (gaia_xp.write_sampled: 336 to 1020 nm in steps of 2 nm) of the Gaia sources brighter
                                                        than GMAX in one pixel of the Gaia catalog (nside 32, nested)
  <camera>/static/starlib/xpbins-<band>.fits            (LSSTCam: xpbins-lsst-<band>.fits) next to the star library of the band:
     BINS        image (12 bins, NWAVE): photons of the spectrum in bin k = sum_j BINS[k, j] FLUX[j], up to a common factor.  It holds passband, wavelength and
                 one factor per bin that makes the mean W_xp equal the mean W for the calibration stars (blurring of the spectra at the filter edges)
     WAVELENGTH  image, nm
     header of BINS: SIG0 [mas per tan z], USE (F: spectrum not used in this filter), MODE (DIRECT or TEMPLATES)
     with MODE = TEMPLATES also: BINMAP image (NWAVE x nbin; the spectrum in the bins, smoothed and calibrated = BINMAP . FLUX), TEMPLATES image (nbin x templates, the
                 rows of the star library of the same band, or of XPLIB where present: the same dwarfs and giants; a color alone does not tell them apart, a spectrum does), SLOPE image (nbin; (1/lambda - mean) / rms); FLOOR, SIGSLOPE, CHIMAX in the header of BINMAP
usage (desiconda and ~/code/piff-venv for `prep`):
  python -m legacypipe.forward.gaia_xpsed prep --cone RA DEC RADIUS [--gmax 18.5]          pixels that touch the circle; existing files are kept
  python -m legacypipe.forward.gaia_xpsed calib CAMERA RUN BAND OUT.fits                   CAMERA lsstcam or decam; stars and their colors from the star files of RUN
  python -m legacypipe.forward.gaia_xpsed templates CAMERA RUN BAND OUT.fits TEMPLATES     adds the template fit to OUT.fits and turns it on; TEMPLATES: DESI star_templates_v3.1.fits"""
import os, sys, glob, numpy as np
from legacypipe.forward import provenance
NOT_USED = {"lsstcam": "uy", "decam": "uY"}         # for the spectrum taken directly; `templates` turns them on
def n_air(l): s = 1e3 / np.asarray(l, float); return (8342.13 + 2406030. / (130. - s * s) + 15997. / (38.9 - s * s)) * 1e-8
MAS = np.degrees(1.) * 3.6e6
def xpsed_dir(write=False):
    return os.path.join(os.environ.get('FORWARD_DATA_WRITE_DIR' if write else 'FORWARD_DATA_DIR') or os.environ['FORWARD_DATA_DIR'], 'gaia', 'xpsed')

class XpBins(object):
    """The file xpbins-<band>.fits; use: False where the spectra are not used."""
    def __init__(self, fn):
        import fitsio
        h = fitsio.read_header(fn, ext='BINS'); self.B = fitsio.read(fn, ext='BINS').astype(float); self.sig0 = float(h['SIG0']); self.use = bool(h['USE']); self.sc = float(h['REFSCALE']); self.mode = str(h.get('MODE', 'DIRECT')).strip(); self.lib = None
        if self.mode == 'TEMPLATES':
            from legacypipe.forward import fpio
            hb = fitsio.read_header(fn, ext='BINMAP'); self.A = fitsio.read(fn, ext='BINMAP').astype(float); self.t = fitsio.read(fn, ext='TEMPLATES').astype(float); self.lx = fitsio.read(fn, ext='SLOPE').astype(float)
            self.floor, self.sigslope, self.chimax = float(hb['FLOOR']), float(hb['SIGSLOPE']), float(hb['CHIMAX']); d, b = os.path.split(fn); names = [e.get_extname() for e in fitsio.FITS(fn)]
            if 'XPLIB' in names: q = fitsio.read(fn, ext='XPLIB'); self.lib = dict(W=q['WEIGHT'].astype(float), L=q['LAMBDA'].astype(float), teff=q['TEFF'], logg=q['LOGG'])
            else: self.lib = fpio.read_starlib(os.path.join(d, b.replace('xpbins', 'starlib')))
    def template_weights(self, flux, err):
        """(P, chi2 of the best template per degree of freedom): weights of the library templates from their fit to the whole spectrum"""
        P, c = template_fit(self.A, self.t, self.lx, self.floor, self.sigslope, np.asarray(flux, float)[None], np.asarray(err, float)[None]); return P[0], float(c[0])
    def weights(self, flux, err, lam):
        """(W_xp, s): normalized weights of the bins and the error of the refraction centroid [mas per tan z]; lam: mean wavelength of each bin [nm]"""
        f = np.nan_to_num(np.asarray(flux, float)); p = self.B @ f; t = p.sum()
        if not (np.isfinite(flux).all() and t > 0): return None, np.inf
        W = p / t; n = n_air(np.where(lam > 100., lam, 600.)) * self.sc * MAS; c = W @ n; s = np.sqrt(np.sum((((n - c) @ self.B) * np.asarray(err, float)) ** 2)) / t; return W, s
    def blend(self, sed, flux, err):
        if self.use and self.mode == 'TEMPLATES':
            if not (np.isfinite(flux).all() and np.isfinite(err).all()): return sed, 0.
            P, c = self.template_weights(flux, err)
            if not c < self.chimax: return sed, 0.
            W = P @ self.lib['W']; return (W * sed[0].sum(), P @ (self.lib['W'] * self.lib['L']) / np.maximum(W, 1e-30)), 1.
        W, L = sed; T = W.sum(); Wx, s = self.weights(flux, err, L)
        if Wx is None or not np.isfinite(s) or not self.use: return sed, 0.
        w = self.sig0 ** 2 / (self.sig0 ** 2 + s ** 2); return (np.maximum(W + w * (Wx * T - W), 0.), L), w

def template_fit(A, t, lx, floor, sigslope, F, E):
    """Fit of templates t (templates x bins) to spectra F with errors E (stars x NWAVE): weights P (stars x templates) and the best chi2 per degree of freedom."""
    d = F @ A.T; m = d.mean(1); m = np.where(m > 0, m, np.nan)[:, None]; d = d / m; iv = 1. / ((E ** 2) @ (A.T ** 2) / m ** 2 + (floor * d) ** 2); tl = t * lx
    tt = iv @ (t * t).T; ts = iv @ (t * tl).T; ss = iv @ (tl * tl).T + 1. / sigslope ** 2; dt = (iv * d) @ t.T; ds = (iv * d) @ tl.T; det = tt * ss - ts ** 2; a = (dt * ss - ds * ts) / det; b = (ds * tt - dt * ts) / det
    chi = (iv * d * d).sum(1)[:, None] - a * dt - b * ds; best = chi.min(1); P = np.exp(-.5 * (chi - best[:, None])); return P / P.sum(1)[:, None], best / (d.shape[1] - 2)

def bins_file(starlib_fn):
    d, b = os.path.split(starlib_fn); d = os.environ.get('FORWARD_XPBINS_DIR') or d; fn = os.path.join(d, b.replace('starlib', 'xpbins')); return fn if os.path.exists(fn) else None

class XpTable(object):
    """Spectra of the Gaia sources in a box of the sky: get(source_id) -> (flux, error) or None"""
    def __init__(self, ra, dec):
        """ra, dec: positions [deg] whose healpix pixels are read"""
        import fitsio
        try: from astrometry.util.util import radecdegtohealpix, healpix_xy_to_nested; pix = lambda r, d: healpix_xy_to_nested(radecdegtohealpix(r, d, 32), 32)
        except ImportError: import healpy; pix = lambda r, d: int(healpy.ang2pix(32, r, d, nest=True, lonlat=True))
        q = np.unique(np.round(np.c_[np.asarray(ra, float) % 360., np.asarray(dec, float)], 1), axis=0) if len(ra) > 5000 else np.c_[np.asarray(ra, float) % 360., np.asarray(dec, float)]
        P = sorted(set(pix(float(r), float(np.clip(d, -90., 90.))) for r, d in q)); self.ix = {}; self.F = []; self.E = []; self.missing = []; n = 0; self.pixels = P; self.release = ''
        for p in P:
            fn = os.path.join(xpsed_dir(), 'xpsed-%05d.fits' % p)
            if not os.path.exists(fn): self.missing.append(p); continue
            d, h = fitsio.read(fn, ext='SPECTRA', header=True); self.release = str(h.get('GAIADR', '')).strip() or self.release; d = d[d['HAS_BP'] & d['HAS_RP']]; self.F.append(d['FLUX']); self.E.append(d['FLUX_ERROR'])
            for i, s in enumerate(d['SOURCE_ID']): self.ix[int(s)] = n + i
            n += len(d)
        self.F = np.concatenate(self.F) if n else np.zeros((0, 1)); self.E = np.concatenate(self.E) if n else np.zeros((0, 1)); self.n = n
    def get(self, sid):
        i = self.ix.get(int(sid)); return None if i is None else (self.F[i], self.E[i])

def prep(ra, dec, radius, gmax, threads=8):
    import healpy as hp, fitsio; from legacypipe.forward import fppaths; from legacypipe.forward.gaia_xp import XpStore, write_sampled
    v = hp.ang2vec(ra, dec, lonlat=True); P = hp.query_disc(32, v, np.deg2rad(radius), inclusive=True, nest=True, fact=16); out = xpsed_dir(True); os.umask(0o027); os.makedirs(out, exist_ok=True); X = XpStore()
    for p in P:
        fn = os.path.join(out, 'xpsed-%05d.fits' % p)
        if os.path.exists(fn): print(fn, 'exists'); continue
        g = fitsio.FITS(os.path.join(os.environ['FORWARD_GAIA_DIR'], 'healpix', 'healpix-%05d.fits' % p))[1]; c = {n.lower(): n for n in g.get_colnames()}; T = g.read(columns=[c['source_id'], c['phot_g_mean_mag']]); m = T[c['phot_g_mean_mag']]; s = np.sort(T[c['source_id']][(m > 0) & (m < gmax)].astype(np.int64))
        S = X.sampled(s, threads=threads); write_sampled(fn, S)
        with fitsio.FITS(fn, 'rw') as F: F['SPECTRA'].write_key('GMAX', gmax, comment='[mag] faintest source'); F['SPECTRA'].write_key('HEALPIX', int(p), comment='nside 32, nested')
        print(fn, len(s), 'sources, with BP and RP:', int((S['has_bp'] & S['has_rp']).sum()), flush=True)

def passband(camera, band, wl):
    from legacypipe.forward import fppaths
    if camera == 'lsstcam':
        from astropy.table import Table
        T = Table.read(fppaths.static('lsst', 'passbands', 'lsstcam_standard_passbands.ecsv')); return np.interp(wl, np.asarray(T['wavelength'], float), np.asarray(T['throughput_' + band], float), left=0, right=0)
    from speclite import filters
    f = filters.load_filter('decam2014-' + band); return np.interp(wl * 10., f.wavelength, f.response, left=0, right=0)

def calib(camera, run, band, outfn):
    import fitsio; from scipy.spatial import cKDTree; from legacypipe.forward import fppaths, fpio
    root = os.path.join(os.environ['FORWARD_CALIB_DIR'], camera); lib = fpio.read_starlib(os.path.join(root, 'static', 'starlib', 'starlib-%s%s.fits' % ('lsst-' if camera == 'lsstcam' else '', band)))
    ST = []; sc = []
    for f in sorted(glob.glob(os.path.join(root, run, 'stars', '*', 'stars-*.fits'))):
        a = glob.glob(os.path.join(root, run, 'astrom', '*', 'astrom-' + f.split('stars-')[-1]))
        if not a: continue
        h = fitsio.read_header(a[0])
        if str(h['BAND']).strip() != band: continue
        T = fitsio.read(f, ext='STARS'); ST.append(T[(T['sedsrc'] % 10 == 3) & (T['g'] < 17.6)][['sid', 'gr', 'rz', 'ra', 'dec', 'g']]); sc.append(float(h['REFSCALE']))
    T = np.concatenate(ST); T = T[np.unique(T['sid'], return_index=True)[1]]; sc = float(np.mean(sc)); X = XpTable(T['ra'], T['dec']); k = np.array([X.get(s) is not None for s in T['sid']]); T = T[k]; F = np.array([X.get(s)[0] for s in T['sid']], float); E = np.array([X.get(s)[1] for s in T['sid']], float)
    wl = fitsio.read(glob.glob(os.path.join(xpsed_dir(), 'xpsed-*.fits'))[0], ext='WAVELENGTH').astype(float); fine = 20; dl = wl[1] - wl[0]; B = np.zeros((len(lib['edges']) - 1, len(wl)))
    for j in range(len(wl)):                       # each sample stands for dl nm around it; passband and bin edges on a grid 20 times finer
        x = wl[j] + dl * ((np.arange(fine) + .5) / fine - .5); y = passband(camera, band, x) * x
        for i in range(B.shape[0]): m = (x >= lib['edges'][i]) & (x < lib['edges'][i + 1]); B[i, j] = y[m].sum()
    B /= B.max(); idx = cKDTree(np.c_[lib['gr'], lib['rz']]).query(np.c_[T['gr'], T['rz']], k=5)[1]; W = lib['W'][idx].mean(1); L = (lib['W'][idx] * lib['L'][idx]).sum(1) / np.maximum(lib['W'][idx].sum(1), 1e-30); q = F @ B.T; q /= q.sum(1)[:, None]
    o = np.isfinite(q).all(1); c = np.ones(B.shape[0])
    for _ in range(5): qc = q * c; qc /= qc.sum(1)[:, None]; r = np.median(W[o], 0) / np.maximum(np.median(qc[o], 0), 1e-6); c *= np.where(np.median(W[o], 0) > 2e-3, np.clip(r, .2, 5.), 1.)
    # a last small tilt over the bins, so that the median refraction centroid of the calibration stars is the same with both SEDs
    n0 = n_air(np.where(np.median(L, 0) > 100, np.median(L, 0), 600.)) * sc * MAS; n0 = n0 - np.median(W, 0) @ n0; nL = n_air(np.where(L > 100, L, 600.)) * sc * MAS
    for _ in range(6):
        qc = q * c; qc /= qc.sum(1)[:, None]; md = np.median(((qc - W) * nL).sum(1)[o]); v = np.median((qc * (nL - (qc * nL).sum(1)[:, None]) ** 2).sum(1)[o]); c = c * np.clip(1. - n0 * md / v, .5, 2.)
    B = B * c[:, None]; n = n_air(np.where(L > 100, L, 600.)) * sc * MAS; qc = F @ B.T; t = qc.sum(1); qc /= t[:, None]; cx = (qc * n).sum(1); d = cx - (W * n).sum(1); s = np.array([np.sqrt(np.sum((((n[i] - cx[i]) @ B) * E[i]) ** 2)) / t[i] for i in range(len(T))])
    med = np.median(d[o]); sd = 1.4826 * np.median(np.abs(d[o] - med)); ns = np.median(s[o]); sig0 = float(np.sqrt(max(sd ** 2 - ns ** 2, 0.))); use = band not in NOT_USED[camera]
    os.umask(0o027)
    with fitsio.FITS(outfn, 'rw', clobber=True) as G:
        G.write(None); G.write(B.astype('f8'), extname='BINS', header=[dict(name='CAMERA', value=camera), dict(name='BAND', value=band), dict(name='SIG0', value=sig0, comment='[mas per tan z] real scatter spectrum - color SED'), dict(name='USE', value=bool(use), comment='spectra used in this filter'), dict(name='REFSCALE', value=sc, comment='refraction scale of SIG0'), dict(name='NSTAR', value=int(o.sum()), comment='calibration stars, G < 17.6'),
              dict(name='COMMENT', value='photons in bin k = sum_j BINS[k, j] FLUX[j], up to a common factor (legacypipe.forward.gaia_xpsed)')] + [dict(name='CAL%02d' % i, value=float(v), comment='factor of bin %d, included in BINS' % i) for i, v in enumerate(c)]); G.write(wl.astype('f4'), extname='WAVELENGTH', header=[dict(name='BUNIT', value='nm')])
    provenance.stamp(outfn)
    print('%s %s: %d stars, spectrum minus color SED [mas per tan z]: median %.2f, scatter %.2f, noise of the spectra %.2f -> SIG0 %.2f, used: %s; factors %s' % (camera, band, o.sum(), med, sd, ns, sig0, use, np.round(c, 2)))

def templates(camera, run, band, outfn, tfn, step=15., floor=.02, sigslope=.03, chimax=12.):
    """Adds to the file of `calib` what the fit of the library templates to the whole spectrum needs.  The spectra and the templates disagree by a smooth factor (0.86 at 358 nm, within
    2% elsewhere): it is measured on the stars brighter than g = 17.5 as the median of spectrum over best template and divided out."""
    import fitsio; from legacypipe.forward import fpio
    root = os.path.join(os.environ['FORWARD_CALIB_DIR'], camera); lib = fpio.read_starlib(os.path.join(root, 'static', 'starlib', 'starlib-%s%s.fits' % ('lsst-' if camera == 'lsstcam' else '', band))); m = fitsio.read(tfn, ext='METADATA')
    sel = np.flatnonzero((m['LOGG'] >= 4.) & (m['TEFF'] > 3000) & (m['TEFF'] < 12000)); assert len(sel) == len(lib['W']) and np.allclose(m['TEFF'][sel], lib['teff']), 'templates are not those of the star library'
    tw = fitsio.read(tfn, ext='WAVE').astype(float) / 10.; x = np.arange(320., 1101., 2.); e = np.r_[x - 1., x[-1] + 1.]; I = fitsio.FITS(tfn)['FLUX']; F0 = []
    for k in range(0, len(sel), 400):
        q = sel[k:k + 400]; f = I[int(q[0]):int(q[-1]) + 1, :][q - q[0]].astype(float); C = np.c_[np.zeros(len(f)), np.cumsum(.5 * (f[:, 1:] + f[:, :-1]) * np.diff(tw), 1)]; F0.append(np.array([np.diff(np.interp(e, tw, c)) / 2. for c in C]))
    F0 = np.concatenate(F0); wl = fitsio.read(outfn, ext='WAVELENGTH').astype(float); xe = np.arange(350., 1000.1, step); xc = .5 * (xe[1:] + xe[:-1])
    def sm(w, s): K = np.exp(-.5 * ((w[:, None] - w[None]) / s) ** 2); return K / K.sum(1)[:, None]
    bn = lambda w: np.array([((w >= p) & (w < q)) / float(((w >= p) & (w < q)).sum()) for p, q in zip(xe[:-1], xe[1:])])
    A = bn(wl) @ sm(wl, 6.); t = F0 @ (bn(x) @ sm(x, 7.)).T; t /= t.mean(1)[:, None]; lx = 1. / xc - np.mean(1. / xc); lx /= lx.std()       # smoothing of 6 nm (spectra) and 7 nm (templates) rms: more than the resolution of the spectra
    ST = [T[(T['g'] > 14) & (T['g'] < 17.5)][['sid', 'ra', 'dec']] for T in (fitsio.read(f, ext='STARS') for f in sorted(glob.glob(os.path.join(root, run, 'stars', '*', 'stars-*.fits'))))]; T = np.concatenate(ST); T = T[np.unique(T['sid'], return_index=True)[1]]
    X = XpTable(T['ra'], T['dec']); T = T[[X.get(s) is not None for s in T['sid']]]; F = np.array([X.get(s)[0] for s in T['sid']], float); E = np.array([X.get(s)[1] for s in T['sid']], float); o = np.isfinite(F).all(1) & np.isfinite(E).all(1); F, E = F[o], E[o]; cal = np.ones(len(xc))
    for _ in range(5):
        Ac = A / cal[:, None]; P, c = template_fit(Ac, t, lx, floor, sigslope, F, E); mod = t[P.argmax(1)]; d = F @ A.T; q = d / mod; q /= np.median(q, 1)[:, None]; cal = np.median(q[c < chimax], 0); cal /= cal.mean()
    P, c = template_fit(A / cal[:, None], t, lx, floor, sigslope, F, E); print('%s %s: %d stars, chi2 per degree of freedom of the best template: median %.2f, 90%% %.2f, 99%% %.2f, above %.0f: %.2f%%; spectrum over template %s' % (camera, band, len(F), np.median(c), np.percentile(c, 90), np.percentile(c, 99), chimax, 100 * np.mean(c > chimax), ' '.join('%.0f:%.2f' % z for z in zip(xc[::4], cal[::4]))))
    with fitsio.FITS(outfn, 'rw') as G:
        G['BINS'].write_key('USE', True, comment='spectra used in this filter'); G['BINS'].write_key('MODE', 'TEMPLATES', comment='SED from library templates fitted to the spectrum')
        G.write((A / cal[:, None]).astype('f8'), extname='BINMAP', header=[dict(name='FLOOR', value=floor, comment='relative error added per bin'), dict(name='SIGSLOPE', value=sigslope, comment='prior of the slope term'), dict(name='CHIMAX', value=chimax, comment='chi2 per dof above which the color SED is used'), dict(name='BIN0', value=float(xe[0]), comment='[nm] lower edge of the first bin'), dict(name='BINSTEP', value=step, comment='[nm]')])
        G.write(t.astype('f4'), extname='TEMPLATES', header=[dict(name='LIBFILE', value=os.path.basename(tfn), comment='templates')]); G.write(lx.astype('f8'), extname='SLOPE')
    provenance.stamp(outfn)

if __name__ == '__main__':
    provenance.begin(); a = sys.argv
    if a[1] == 'prep': i = a.index('--cone'); prep(float(a[i + 1]), float(a[i + 2]), float(a[i + 3]), float(a[a.index('--gmax') + 1]) if '--gmax' in a else 18.5)
    elif a[1] == 'templates': templates(*a[2:7])
    else: calib(*a[2:6])
