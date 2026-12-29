"""Spectral energy distributions (SEDs) of sources, for everything that depends on wavelength: the PSF of a source and its shift by refraction and lateral color.

An SED is an input, never fitted.  Every source starts with the SED that the star library gives for its colors: the mean of the NNEAR templates nearest in
them (nearest_templates; without colors those of the reference color REFCOL).  Measured spectra can be attached to it (SourceColor.add_sed), each an object with

    key                  hashable and unique: PSF images are cached by it
    bins(cal, base)      -> ((W, L), w)      the SED in the 12 wavelength bins of the filter of the fprender.Calib `cal`: W, detected photons per bin (sum as
                         in base), L, their mean wavelength [nm]; base: the same from the colors; w: 0 (not usable here: base returned) to 1 (spectrum alone)

    ref, ident           what the catalog says about it: release of the spectra (DESI-DR1, GAIA-DR4) and the name of the source there

A source keeps at most one spectrum of each kind, and each filter uses one of them.  choose() keeps of several of one kind the spectrum with the smallest
expected error of the refraction centroid, squared and summed over the filters of the run; that error squared is SIG0^2 (1 - w) in a filter, so it is the
one with the largest sum of SIG0^2 w (SIG0: below).  In each filter the spectrum with the largest w is then used: for a star with both, that is mostly DESI in g,
r, i, z and Gaia in u and y, which DESI does not cover.  This is done once, when the spectra are attached (astrom_colors.attach_astrom_colors), and written to the
catalog (sed_* columns, see there).  Two kinds of spectra exist:

  GaiaXpSED     Gaia BP/RP spectrum, with its own calibration files (gaia_xpsed.py)
  SpectrumSED   any flux-calibrated spectrum: wavelengths, f_lambda in any unit, errors.  desi_spectra.py makes them from DESI spectra.
                A new source of spectra needs only a reader that returns SpectrumSED objects.

SpectrumSED.bins:  photons per bin W' = sum f_lambda lambda T(lambda) d lambda, T the throughput of the filter.
  - Bins of which the spectrum covers less than half (DESI ends at 360 nm, inside u, and at 982 nm, inside z and y) are filled: for a star with the photons
    of base, scaled to the nearest covered bins; for a galaxy or quasar with the flux f_lambda of the nearest covered bins (the library holds stars only).
    If the filled bins hold more than MAXFILL of the light, the spectrum is not used in that filter.
  - The errors of the spectrum give an error s of its refraction centroid sum_k W'_k n(lambda_k) [mas per tan z].  The result is base + w (spectrum - base),
        w = SIG0^2 / (SIG0^2 + SYST^2 + (SCALE s)^2),
    SIG0: real scatter of that centroid between color SEDs and spectra of sources of this class; SYST, SCALE: real error of the spectra beyond the formal one
    (flux calibration, sky subtraction), by group of spectra, measured on sources with several spectra.
    A good spectrum so replaces the color SED and a noisy one leaves it.

File  <camera>/static/starlib/specbins-<band>.fits (LSSTCam: specbins-lsst-<band>.fits), next to the star library, written by sed_calib.py:
  PASSBAND   WAVE [nm], THROUGHPUT (relative)
  BIN_EDGES  EDGE [nm]: those of the star library
  ERRORS     CLASS (STAR, GALAXY, QSO), SIG0 [mas per tan z, for 1013.25 hPa and 15 C], OFFSET (median of spectrum minus color SED, information), NSRC
  SPECERR    GROUP of spectra (DESI: main/dark, main/bright, main/backup, sv/dark, sv/bright, sv/backup), SYST [mas per tan z], SCALE, NPAIR
             header: KIND (the spectra it was made with), TILT [1/mas]: the flux of spectra of this kind is multiplied by exp(TILT (N(lambda) - NREF)), N = (n - 1) in
             mas, so that stars have on average the refraction centroid of their color SEDs, with which the astrometric solutions were made
"""
import os
import numpy as np

MAXFILL = 0.6
NNEAR = 5
REFCOL = (0.79, 0.37)          # g-r, r-z of the reference star (REFGR, REFRZ of the PSF files)
# values of the catalog column sed_ref besides the releases of spectra
REF_TEMPLATE, REF_REFCOLOR = 'TEMPLATE', 'REFCOLOR'
MAS = np.degrees(1.) * 3.6e6
def n_air(l):
    s = 1e3 / np.asarray(l, float); return (8342.13 + 2406030. / (130. - s * s) + 15997. / (38.9 - s * s)) * 1e-8

def psf_lam(l, lref):
    """Wavelength [nm] at which the width of the PSF and the lateral color are taken: l inside the band, lref for light far outside it (the red leak of u), where those
    laws, fitted within the band, do not hold.  Refraction always takes l itself."""
    l = np.asarray(l, float); return np.where(np.abs(l / lref - 1.) < .35, l, lref)

def nearest_templates(lib, kd, refcol, gr=np.nan, rz=np.nan, gz=np.nan, bprp=np.nan):
    """Rows of the star library for a source with these colors (NaN: unknown), nearest first: NNEAR templates nearest in (g-r, r-z), or in the first
    known of g-r, r-z, g-z, Gaia BP-RP, or in the reference color."""
    near = lambda arr, v: np.argsort(np.abs(arr - v))[:NNEAR]
    if np.isfinite(gr) and np.isfinite(rz): return kd.query([gr, rz], k=NNEAR)[1]
    if np.isfinite(gr): return near(lib['gr'], gr)
    if np.isfinite(rz): return near(lib['rz'], rz)
    if np.isfinite(gz): return near(lib['gz'], gz)
    if np.isfinite(bprp): return near(lib['bprp'], bprp)
    return kd.query(list(refcol), k=NNEAR)[1]

def template_sed(lib, idx):
    """(W, L): mean of the library templates idx"""
    W = lib['W'][idx]; Lm = lib['L'][idx]; return W.mean(axis=0), (W * Lm).sum(axis=0) / np.maximum(W.sum(axis=0), 1e-30)

class SED(object):
    key = None; ref = ''; ident = ''; targetid = 0; program = ''
    def bins(self, cal, base):
        return base, 0.
    def __repr__(self):
        return '%s%s' % (type(self).__name__, self.key)

class GaiaXpSED(SED):
    """Gaia BP/RP spectrum: flux, error [W m-2 nm-1] on the wavelengths of the xpsed files."""
    kind = 'gaia'
    def __init__(self, source_id, flux, err, release='DR4'):
        self.key = ('gaia', int(source_id)); self.flux, self.err = flux, err; self.ref = 'GAIA-' + release; self.ident = str(int(source_id))
    def bins(self, cal, base):
        return (base, 0.) if cal.xpbins is None else cal.xpbins.blend(base, self.flux, self.err)

class SpectrumSED(SED):
    """A flux-calibrated spectrum on a uniform wavelength grid.
    key: hashable, unique; kind: name of the source of the spectra; cls: STAR, GALAXY or QSO (sets SIG0); wave0, dwave [nm]: center of the first sample
    and step (vacuum); flux: f_lambda, any unit; err: 1 sigma, not finite or <= 0 where there is no data; info: dict of anything worth keeping; group: spectra of like
    quality (row of SPECERR); ref, ident, targetid, program: for the catalog."""
    def __init__(self, key, kind, cls, wave0, dwave, flux, err, info=None, group='', ref='', ident='', targetid=0, program=''):
        self.ref, self.ident, self.targetid, self.program = ref, ident, int(targetid), program
        self.key, self.kind, self.cls, self.wave0, self.dwave = key, kind, cls, float(wave0), float(dwave); self.info = info or {}; self.group = group
        err = np.asarray(err, np.float32); flux = np.asarray(flux, np.float32); bad = ~(np.isfinite(err) & np.isfinite(flux) & (err > 0))
        self.flux = np.where(bad, 0., flux).astype(np.float32); self.err = np.where(bad, 0., err).astype(np.float32); self._bins = {}
    @property
    def wave(self): return self.wave0 + self.dwave * np.arange(len(self.flux))
    def bins(self, cal, base):
        sb = spec_bins(cal._libkey[0])
        if sb is None: return base, 0.
        r = self._bins.get(sb.fn)
        if r is None: r = self._bins[sb.fn] = sb.integrate(self)
        return sb.blend(base, r, self.cls, self.group)
    def __getstate__(self):
        d = dict(self.__dict__); d['_bins'] = {}; return d

class SpecBins(object):
    """The file specbins-<band>.fits"""
    def __init__(self, fn):
        import fitsio
        self.fn = fn; P = fitsio.read(fn, ext='PASSBAND'); self.pw, self.pt = P['WAVE'].astype(float), P['THROUGHPUT'].astype(float); self.edges = fitsio.read(fn, ext='BIN_EDGES')['EDGE'].astype(float)
        T = fitsio.read(fn, ext='ERRORS'); s = lambda k: (k.decode() if isinstance(k, bytes) else str(k)).strip(); self.err = dict((s(r['CLASS']), float(r['SIG0'])) for r in T); self.specerr = dict((s(r['GROUP']), (float(r['SYST']), float(r['SCALE']))) for r in fitsio.read(fn, ext='SPECERR')); h = fitsio.read_header(fn, ext='ERRORS'); self.kind = str(h.get('KIND', '')).strip(); self.tilt = float(h.get('TILT', 0.)); self.nref = float(h.get('NREF', 0.)); self._setup()
    def _setup(self):
        self._grid = {}; x = np.arange(self.edges[0], self.edges[-1], 0.05) + 0.025; y = self.T(x) * x; k = self._ix(x)
        self.full = np.bincount(k, y, minlength=len(self.edges) - 1) * 0.05
    def T(self, x): return np.interp(x, self.pw, self.pt, left=0., right=0.)
    def _ix(self, x): return np.clip(np.searchsorted(self.edges, x, side='right') - 1, 0, len(self.edges) - 2)
    def matrices(self, wave0, dwave, n, fine=10):
        """M0[k, j], M1[k, j]: photons, and photons times wavelength, that sample j (flux 1) puts into bin k"""
        q = (wave0, dwave, n)
        if q not in self._grid:
            nb = len(self.edges) - 1; M0 = np.zeros((nb, n)); M1 = np.zeros((nb, n)); x = wave0 + dwave * (np.arange(n)[:, None] + (np.arange(fine) + .5) / fine - .5); y = self.T(x) * x * dwave / fine
            ok = (x >= self.edges[0]) & (x < self.edges[-1]) & (y > 0); j = np.broadcast_to(np.arange(n)[:, None], x.shape)[ok]; k = self._ix(x[ok]); np.add.at(M0, (k, j), y[ok]); np.add.at(M1, (k, j), y[ok] * x[ok]); self._grid[q] = (M0, M1)
        return self._grid[q]
    def integrate(self, S):
        """What a spectrum gives by itself: photons per bin, first moment, share of each bin that it covers, variance of the photons and of their moment
        with n(lambda)"""
        M0, M1 = self.matrices(S.wave0, S.dwave, len(S.flux)); f = S.flux.astype(float); v = S.err.astype(float) ** 2; n = n_air(S.wave) * MAS
        if self.tilt and S.kind == self.kind: k = np.exp(self.tilt * (n - self.nref)); f = f * k; v = v * k * k
        good = v > 0; cover = M0[:, good].sum(1) / np.maximum(self.full, 1e-30)
        c = np.where(cover >= 0.5, 1. / np.maximum(cover, 0.5), 0.); R = (M0 * c[:, None])
        return dict(W=(M0 @ f) * c, M=(M1 @ f) * c, cover=cover, r=R.sum(0), n=n, v=v)
    def blend(self, base, r, cls, group=''):
        W0, L0 = base; T = W0.sum(); sig0 = self.err.get(cls, self.err.get('GALAXY')); syst, scale = self.specerr.get(group) or max(self.specerr.values()); ok = r['cover'] >= 0.5; W, M = r['W'].copy(), r['M'].copy()
        if not ok.any() or not W[ok].sum() > 0: return base, 0.
        g = np.flatnonzero(ok)
        shape = W0 if cls == 'STAR' else self.full
        for k in np.flatnonzero(~ok):                                     # not covered: continued from the three nearest covered bins
            q = g[np.argsort(np.abs(g - k))[:3]]; W[k] = shape[k] * max(W[q].sum(), 0.) / max(shape[q].sum(), 1e-30); M[k] = W[k] * (L0[k] if L0[k] > 100. else .5 * (self.edges[k] + self.edges[k + 1]))
        t = W.sum()
        if not t > 0: return base, 0.
        fill = W[~ok].sum() / t
        if fill > MAXFILL: return base, 0.
        lam = np.where(L0 > 100., L0, 600.); c = (W @ (n_air(lam) * MAS)) / t; s2 = float(np.sum((r['r'] * (r['n'] - c)) ** 2 * r['v'])) / t ** 2 * scale ** 2 + (fill * sig0) ** 2; w = sig0 ** 2 / (sig0 ** 2 + s2 + syst ** 2)
        lo, hi = self.edges[:-1], self.edges[1:]; Wb = np.maximum((1. - w) * W0 + w * W * T / t, 0.); Mb = (1. - w) * W0 * L0 + w * M * T / t
        with np.errstate(all='ignore'): L = np.where(Wb > 1e-4 * T, Mb / np.maximum(Wb, 1e-30), L0)
        L = np.where((L > lo) & (L < hi), L, L0); return (Wb * T / Wb.sum(), L), float(w)

def bins_file(starlib_fn):
    d, b = os.path.split(starlib_fn); fn = os.path.join(d, b.replace('starlib', 'specbins')); return fn if os.path.exists(fn) else None
_files = {}
def spec_bins(starlib_fn):
    """The SpecBins that goes with a star library file, or None; one per process"""
    if starlib_fn not in _files:
        fn = bins_file(starlib_fn); _files[starlib_fn] = None if fn is None else SpecBins(fn)
    return _files[starlib_fn]

class Library(object):
    """The star library of one filter of a camera and the files next to it, without the calibration of an exposure: what choose() needs"""
    refcol = REFCOL
    def __init__(self, camera, band):
        import fitsio
        from legacypipe.forward import fppaths, fprender
        fn = library_file(camera, band); self.camera, self.band = camera, band; self._libkey = (fn, fprender.BPRP_ZP); self.lib, self.kd, self.xpbins = fprender.star_library(*self._libkey)
        F = fitsio.FITS(fn)['TEMPLATES']; self.template_id = F.read_column('TEMPLATEID') if 'TEMPLATEID' in F.get_colnames() else np.full(len(self.lib['gr']), -1)
    def nearest(self, inputs): return nearest_templates(self.lib, self.kd, self.refcol, *inputs)
    def sed(self, *inputs): return template_sed(self.lib, self.nearest(inputs))

def library_file(camera, band):
    from legacypipe.forward import fppaths
    lsst = camera in ('lsst', 'lsstcam'); return fppaths.static('lsst' if lsst else camera, 'starlib', 'starlib-%s%s.fits' % ('lsst-' if lsst else '', band))

def libraries(bands):
    """[Library] of the filters `bands` for the cameras of $LEGACYPIPE_FORWARD_RUN; empty without our calibrations"""
    out = []
    for r in os.environ.get('LEGACYPIPE_FORWARD_RUN', '').split(','):
        cam = r.partition('=')[0].strip()
        out += [Library(cam, b) for b in bands if cam and os.path.exists(library_file(cam, b))]
    return out

def choose(color, inputs, libs):
    """Keeps, of the spectra attached to `color` (astrom_corr.SourceColor), one of each kind (largest sum of SIG0^2 w over `libs`), and only if it is the one used in
    some filter.  Notes on `color`: weights {band: w}, refs {band: ref of the spectrum used there} and template (TEMPLATEID of the library template
    nearest in the colors).  inputs: (g-r, r-z, g-z, BP-RP)"""
    color.weights, color.refs = {}, {}; color.template = int(libs[0].template_id[libs[0].nearest(inputs)[0]])
    if not len(color.seds): return
    base = [l.sed(*inputs) for l in libs]; cls = ([s.cls for s in color.seds if hasattr(s, 'cls')] + ['STAR'])[0]; sb = [spec_bins(l._libkey[0]) for l in libs]
    g = np.array([np.nan if b is None else b.err.get(cls, b.err.get('GALAXY', np.nan)) ** 2 for b in sb]); g = np.ones(len(libs)) if not np.isfinite(g).any() else np.where(np.isfinite(g), g, np.nanmedian(g))
    best = {}
    for s in color.seds:
        w = np.array([s.bins(l, b)[1] for l, b in zip(libs, base)]); m = float(np.sum(g * w))
        if m > 0. and m > best.get(s.kind, (0.,))[0]: best[s.kind] = (m, s, w)
    used = []
    for k, l in enumerate(libs):
        v = [(b[2][k], b[1]) for b in best.values()]
        if not len(v): break
        w, s = max(v, key=lambda x: x[0])
        if w > 0.:
            if w > color.weights.get(l.band, 0.): color.weights[l.band], color.refs[l.band] = float(w), s.ref
            if s not in used: used.append(s)
    color.seds = tuple(used); color._key = None

def source_sed(cal, base, seds=()):
    """(W, L) of a source in the filter of `cal`: base, or the attached spectrum with the largest weight blended into it"""
    best, wbest = base, 0.
    for s in seds or ():
        r, w = s.bins(cal, base)
        if w > wbest: best, wbest = r, w
    return best
