"""Render model stars from the calibration files of the focal-plane PSF fit (fp_psf6.py), with numpy, scipy and fitsio only.

    cal = Calib('<prefix>-psf.fits', '<prefix>-astrom.fits')
    x, y = cal.radec2pix('S10', ra, dec)                   # pixel position (0-indexed) of the model star, all corrections applied
    r = cal.render('S10', ra, dec, flux, gr=0.6, rz=0.2)   # r['image'] [nanomaggy], stamp centered on pixel (r['ix'], r['iy'])

Inputs per star: RA, Dec at the epoch of the exposure (for Gaia stars with proper motion and parallax applied), the flux,
and what is known of its SED: g-r and r-z if both exist, else one DECam color, else Gaia BP-RP, else nothing (the
reference star).  The files say what each number means (header comments of the two files); this module is those formulas.

The model of a star:
  position   sky -> tangent plane (xi, eta) about the boresight -> per-CCD polynomial -> pixel, plus the static astrometric
             map (pixels) and the smooth correction of the exposure (zero point, polynomial, turbulence map; mas).
  SED        12 wavelength bins with photon weights from the star library, looked up by color.
  PSF        sum over the bins of [analytic profile + small-scale map], each bin displaced by refraction and lateral color
             relative to a star of the reference color.  The map at the star = field polynomial of the tabulated maps plus
             second-moment terms (static per CCD, smooth map of the exposure, width versus wavelength).
  pixels     the PSF is defined on the sky (East, North, arcsec) and already includes the pixel; it is evaluated at
             J (pixel - star), J = d(East, North)/d(x, y) of the CCD at the star.
  brighter-fatter   charge moved between pixels, from the model itself, its flux and the sky level.
"""
import os
import numpy as np, fitsio
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve

from legacypipe.forward.sed import psf_lam
RAD2MAS = 180. / np.pi * 3600e3
BPRP_ZP = 0.357          # observed Gaia BP-RP (Vega) minus library synthetic BP-RP (AB), as in the fitter

def n1_std(lam_nm):
    """Refractivity n - 1 of standard air at wavelength lam_nm [nm]."""
    s2 = (1000. / np.asarray(lam_nm, float)) ** 2
    return (8342.13 + 2406030 / (130 - s2) + 15997 / (38.9 - s2)) * 1e-8

def keys(t):
    """Keys cubic interpolation kernel (a = -0.5)."""
    aa = -0.5; t = np.abs(t)
    return np.where(t < 1, (aa + 2) * t ** 3 - (aa + 3) * t ** 2 + 1, np.where(t < 2, aa * t ** 3 - 5 * aa * t ** 2 + 8 * aa * t - 4 * aa, 0.))

def dkeys(t):
    """Derivative of the Keys kernel."""
    aa = -0.5; at = np.abs(t); sg = np.sign(t)
    return sg * np.where(at < 1, 3 * (aa + 2) * at ** 2 - 2 * (aa + 3) * at, np.where(at < 2, 3 * aa * at ** 2 - 10 * aa * at + 8 * aa, 0.))

def gnomonic(ra, dec, rb, db):
    """Tangent-plane offsets (xi East, eta North) [deg] of (ra, dec) [deg] from the tangent point (rb, db)."""
    r_, de_ = np.deg2rad(ra), np.deg2rad(dec); rb_, db_ = np.deg2rad(rb), np.deg2rad(db)
    cosc = np.sin(db_) * np.sin(de_) + np.cos(db_) * np.cos(de_) * np.cos(r_ - rb_)
    return (np.rad2deg(np.cos(de_) * np.sin(r_ - rb_) / cosc),
            np.rad2deg((np.cos(db_) * np.sin(de_) - np.sin(db_) * np.cos(de_) * np.cos(r_ - rb_)) / cosc))

_CLIB = []
def _clib():
    """The compiled loops of fp_render.c (library of cpu_one_source.py), or None"""
    if not _CLIB:
        L = None
        try:
            from legacypipe.forward import cpu_one_source; L = cpu_one_source.LIB
        except ImportError: pass                    # the renderer also works alone, without tractor
        _CLIB.append(L if L is not None and hasattr(L, 'render_map') else None)
    return _CLIB[0]

def _grid_interp(img, x, y, step, first=0.):
    """Bilinear interpolation of img[..., ny, nx] whose node k is on pixel first + k step (constant beyond the outer nodes).
    x, y scalars or arrays; returns img.shape[:-2] + x.shape."""
    co = [(np.atleast_1d(np.asarray(y, float)) - first) / step, (np.atleast_1d(np.asarray(x, float)) - first) / step]
    lead = img.shape[:-2]; flat = img.reshape((-1,) + img.shape[-2:])
    out = np.array([map_coordinates(p.astype(float), co, order=1, mode='nearest') for p in flat])
    return out.reshape(lead + np.shape(x))

_libs = {}

def star_library(fn, bprp_zp):
    """(templates, tree in their colors, XpBins for sources with a Gaia BP/RP spectrum or None) of a star library file; one copy per process, its arrays one copy per runbrick job (shared.py)"""
    key = (fn, bprp_zp)
    if key not in _libs:
        from legacypipe.forward import gaia_xpsed, shared
        def build():
            L = fitsio.read(fn, ext='TEMPLATES')
            lib = dict(gr=L['GR'].astype(float), rz=L['RZ'].astype(float), gz=L['GZ'].astype(float), bprp=L['BPRP_AB'].astype(float) + bprp_zp, W=L['WEIGHT'].astype(float), L=L['LAMBDA'].astype(float))
            xb = gaia_xpsed.bins_file(fn); return lib, None if xb is None else gaia_xpsed.XpBins(xb)
        lib, xp = shared.pickled('starlib-%s-%.6f' % (fn, bprp_zp), build); _libs[key] = (lib, cKDTree(np.vstack([lib['gr'], lib['rz']]).T), xp)
    return _libs[key]

class Calib(object):
    def __init__(self, psf_fn, astrom_fn=None, starlib_fn=None, static_fn=None, stage='AFFMAP', calib_dir=None):
        # calib_dir: a calibration directory whose static/ and starlib/ hold the shared files (by the base names the
        # astrometry file gives); used when starlib_fn / static_fn are not given and the files exist there
        h = self.h = fitsio.read_header(psf_fn)
        self.band = str(h['BAND']).strip(); self.ferr = float(h['FERR']) if 'FERR' in h else float(h.get('C_MOD', 0.)) / 0.77; self.ccderr = {str(r['CCDNAME']).strip(): (float(r['FERR']), float(r['EFERR']), bool(r['FAIL'])) for r in fitsio.read(psf_fn, ext='CCDERR')} if 'CCDERR' in [e_.get_extname() for e_ in fitsio.FITS(psf_fn)] else {}; self.lref = float(h['LREF']); self.pix = float(h['PIXSCALE']) if 'PIXSCALE' in h else 0.262
        # ---- PSF: analytic profile and tabulated small-scale maps
        self.wing = None                                                    # wing table (HDU WING), read below
        self.prm = tuple(float(h[k]) for k in ('ANA_FWHM', 'ANA_BETA', 'ANA_FW', 'ANA_AW', 'ANA_BW', 'ANA_NORM', 'ANA_CE', 'ANA_CN'))
        ext = [str(x.get_extname()) for x in fitsio.FITS(psf_fn)[1:]]
        self.wadd = None; self.cadd = None; self.wnorm = 1.
        if 'WING_ADD' in ext and not os.environ.get('LEGACYPIPE_NO_WING_ADD'):           # wing of the exposure from its bright stars (fp_wingadd.py); wnorm: factor on the whole PSF
            t = fitsio.read(psf_fn, ext='WING_ADD'); self.wadd = (t['R'].astype(float), t['D'].astype(float) * self.pix ** 2); self.wnorm = float(fitsio.read_header(psf_fn, ext='WING_ADD')['WADDNORM'])
        if 'CORE_ADD' in ext and not os.environ.get('LEGACYPIPE_NO_CORE_ADD'):           # radial curve where the small-scale map ends (fp_coreadd.py)
            t = fitsio.read(psf_fn, ext='CORE_ADD'); self.cadd = (t['R'].astype(float), t['D'].astype(float) * self.pix ** 2); self.wnorm *= float(fitsio.read_header(psf_fn, ext='CORE_ADD')['CADDNORM'])
        if self.wnorm != 1.: self.prm = self.prm[:5] + (self.prm[5] * self.wnorm,) + self.prm[6:]
        G = self.wnorm * fitsio.read(psf_fn, ext='PSF_' + stage).astype(float); gh = fitsio.read_header(psf_fn, ext='PSF_' + stage)
        self.ng = G.shape[-1]; self.gs = float(gh['CDELT1']); self.rga = (self.ng // 2) * self.gs
        self.G = G.reshape(G.shape[0], -1)                                  # (terms, NG*NG), already tapered
        T = fitsio.read(psf_fn, ext='TERMS'); self.ti = T['I'].astype(int); self.tj = T['J'].astype(int)
        gax = (np.arange(self.ng) - self.ng // 2) * self.gs; gE = np.tile(gax, self.ng); gN = np.repeat(gax, self.ng); GR = np.hypot(gE, gN)
        rc, tw = float(h['RCORE']), float(h['TAPERW'])
        self.rcore, self.taperw = rc, tw
        self.taper = np.where(GR <= rc - tw, 1., np.where(GR >= rc, 0., 0.5 * (1 + np.cos(np.pi * (GR - (rc - tw)) / tw))))
        # second derivatives of the field-center PSF on the map grid: the basis of every second-moment term
        P = (self.ana(gE ** 2 + gN ** 2) + self.G[0]).reshape(self.ng, self.ng)
        Py, Px = np.gradient(P, self.gs); Pyy, _ = np.gradient(Py, self.gs); Pxy, Pxx = np.gradient(Px, self.gs)
        self.sbasis = np.array([Pxx.ravel() / 2., Pyy.ravel() / 2., Pxy.ravel()])
        Ly, Lx = np.gradient(Pxx / 2. + Pyy / 2., self.gs); self.tbasis = np.array([Lx.ravel(), Ly.ravel()])
        if 'WING' in ext and h.get('WINGTAB', False):
            # radial table added to the analytic profile; not part of the second-derivative bases above, which stay as the fitter had them
            self.wing = (fitsio.read(psf_fn, ext='WING')['DPROF'].astype(float), float(fitsio.read_header(psf_fn, ext='WING')['RSTEP']))
        self.wingq = None
        if 'WINGQ' in ext and h.get('WINGQ', False):
            # quadrupole of the wing, qc(r) cos 2 phi + qs(r) sin 2 phi, phi the position angle from East towards North, each a
            # table in radius with a linear term in xi and eta [per deg]; integrates to zero around every radius
            Q = fitsio.read(psf_fn, ext='WINGQ')
            self.wingq = (np.array([Q[k].astype(float) for k in ('QC0', 'QCXI', 'QCETA', 'QS0', 'QSXI', 'QSETA')]), float(fitsio.read_header(psf_fn, ext='WINGQ')['RSTEP']))
        self.outer = None
        if 'OUTERMAP' in ext and h.get('OUTERMAP', False):
            # TEST (not a default): a pixelized outer PSF to about 8 arcsec, M0 + MXI xi + META eta on a grid of sky offsets,
            # coming in with the complement of the small-scale map's taper; it replaces the wing table and the quadrupole
            O = fitsio.read(psf_fn, ext='OUTERMAP').astype(float); oh = fitsio.read_header(psf_fn, ext='OUTERMAP')
            self.outer = (O, float(oh['CDELT1']), float(oh['CRPIX1']) - 1.)
            self.wing = None; self.wingq = None
        self.pca = None; self.mappa = 0.
        if 'WINGPCA' in ext and h.get('WINGPCA', False):
            # the DECam default since 2026-12-22 (fp_wingmaps.py): the light beyond the core as sum_k c_k (core * U_k): U_k seeing-free maps of the band (file
            # BASISFN, HDU U), c_k = C0 + CXI xi + CETA eta per exposure, the core this PSF's own inner profile at the star (its
            # color, its position) out to KHALF nodes; it replaces the wing table, the quadrupole and an outer map, and the analytic
            # profile is tapered out where it comes in
            P = fitsio.read(psf_fn, ext='WINGPCA'); ph = fitsio.read_header(psf_fn, ext='WINGPCA'); self.pca = (str(ph['BASISFN']).strip(), np.array([P['C0'], P['CXI'], P['CETA']], float).T, int(ph.get('KHALF', 9))); self.mappa = float(np.deg2rad(ph.get('MAPPA', 0.)))        # the maps are read below
            self.wing = None; self.wingq = None; self.outer = None
        self.spikes = None; self.spkb = fitsio.read(psf_fn, ext='SPIKEPCA')['B'].astype(float) if 'SPIKEPCA' in ext else None          # diffraction spikes with strengths of their own (fp_spikes.py); the patterns are read with the wing maps
        self.wterms = None
        if 'WINGTERMS' in ext and (self.pca is not None or h.get('OUTER', False)):
            from legacypipe.forward import fp_wingterms
            self.wterms = fp_wingterms.read(psf_fn)          # smooth light at 2-8 arcsec of this exposure (lopsided, elongated, ...), changing over the field
        self.outstat = None; self._outfn = str(h.get('OUTERF', 'none')).strip() if h.get('OUTER', False) else None          # fixed outer light (fp_outer.py): file, resolved below
        self.mom = None; self.shp = None
        if 'SHAPE_MAP' in ext:                      # further patterns of the shape of the PSF (fp_shape.py), the taper included
            sh = fitsio.read_header(psf_fn, ext='SHAPE_MAP'); self.shp = (self.wnorm * fitsio.read(psf_fn, ext='SHAPE_MAP').astype(float), float(sh['CDELT1']), float(sh['CRPIX1']) - 1.); self.shb = fitsio.read(psf_fn, ext='SHAPE_BASIS').astype(float); self.shb = self.shb.reshape(len(self.shb), -1)
        if 'MOMENT_MAP' in ext and h.get('MOMMAP', False):
            mh = fitsio.read_header(psf_fn, ext='MOMENT_MAP')
            self.mom = (fitsio.read(psf_fn, ext='MOMENT_MAP').astype(float), float(mh['CDELT1']), float(mh['CRPIX1']) - 1.)
        self.cstat = {}
        if 'CCD_STATIC' in ext:
            for r in fitsio.read(psf_fn, ext='CCD_STATIC'):
                self.cstat[str(r['CCDNAME']).strip()] = np.array([[r['%s_%s' % (m, k)] for m in ('SXX', 'SYY', 'SXY')] for k in ('C', 'DX', 'DY')])
        self.betaw = float(h['BETAW']) if str(h.get('CHROMW', 'off')).strip() != 'off' else 0.
        self.sig2 = max((self.prm[0] / 2.3548) ** 2 - self.pix ** 2 / 12., 1e-4)
        self.cw0 = np.array([float(h[k]) if k in h else 0. for k in ('CW_Q0', 'CW_CE0', 'CW_CN0')])
        # ---- brighter-fatter
        self.ccds = {}
        if 'CCDS' in ext:
            for r in fitsio.read(psf_fn, ext='CCDS'): self.ccds[str(r['CCDNAME']).strip()] = (float(r['EPER']), float(r['GAIN']), float(r['SKY_E']))
        self.bfamp = {}
        if 'BF_AMP' in ext and h.get('BF', False):
            for r in fitsio.read(psf_fn, ext='BF_AMP'): self.bfamp[str(r['CCDNAME']).strip()] = (float(r['A_SER']), float(r['A_PAR']))
            k = int(h['BF_HALF']) if 'BF_HALF' in h else 8; r0 = float(h['BF_R0']); by, bx = np.mgrid[-k:k + 1, -k:k + 1].astype(float)
            dxr = bx + 0.5; dyt = by + 0.5
            self.bfk = (-dxr / (dxr ** 2 + by ** 2 + r0 ** 2) ** 1.5, -dyt / (dyt ** 2 + bx ** 2 + r0 ** 2) ** 1.5, k)
        # ---- astrometry
        self.ah = None; files = {}
        if astrom_fn is not None:
            ah = self.ah = fitsio.read_header(astrom_fn)
            W = fitsio.read(astrom_fn, ext='WCS'); self.names = [str(c).strip() for c in W['CCDNAME']]; self.ic = {c: i for i, c in enumerate(self.names)}
            self.wcs = W; Tw = fitsio.read(astrom_fn, ext='WCS_TERMS'); self.wi = Tw['I'].astype(int); self.wj = Tw['J'].astype(int)
            self.smooth = fitsio.read(astrom_fn, ext='SMOOTH').astype(float); self.refract = fitsio.read(astrom_fn, ext='REFRACT').astype(float)
            self.step = float(ah['NODESTEP']); self.wscale = float(ah['WCSSCALE'])
            self.node0 = float(fitsio.read_header(astrom_fn, ext='SMOOTH')['CRVAL1'])       # pixel of the first node
            self.rb, self.db = float(ah['RA_BORE']), float(ah['DEC_BORE']); self.sc = float(ah['REFSCALE'])
            self.lat = (float(ah['LATL1']), float(ah['LATL3']), float(ah['LATL5'])); self.statamp = float(ah['STATAMP'])
            files = {str(r['ROLE']).strip(): str(r['PATH']).strip() for r in fitsio.read(astrom_fn, ext='FILES')}
            self.bprp_zp = float(ah['BPRP_ZP']) if 'BPRP_ZP' in ah else BPRP_ZP
        def _resolve(path):
            # a path stored in the astrometry file: absolute, or relative to the calibration root ($FORWARD_CALIB_DIR, or the
            # root that holds the astrometry file itself: ROOT/<camera>/<run>/astrom/<night>/astrom-<expnum>.fits)
            if not path or path == 'none' or os.path.isabs(path): return path
            roots = [os.environ.get('FORWARD_CALIB_DIR')]; r = os.path.abspath(astrom_fn) if astrom_fn else None
            for _ in range(5): r = os.path.dirname(r) if r else None
            for rt in roots + [r]:
                if rt and os.path.exists(os.path.join(rt, path)): return os.path.join(rt, path)
            return path
        def _local(sub, path):
            p = None if (calib_dir is None or not path or path == 'none') else os.path.join(calib_dir, sub, os.path.basename(path))
            return p if (p and os.path.exists(p)) else _resolve(path)
        if self.pca is not None:
            bfn = _resolve(self.pca[0]); Ub = fitsio.read(bfn, ext='U').astype(float); uh = fitsio.read_header(bfn, ext='U'); c_ = self.pca[1]
            self.pca = (c_, Ub[:len(c_)], float(uh['CDELT1']), int(round(float(uh['CRPIX1']))) - 1, self.pca[2])
            if self.spkb is not None:
                from legacypipe.forward import fp_spikes
                self.spikes = fp_spikes.Spikes(bfn)
        if self._outfn:
            from legacypipe.forward import fp_outer
            self.outstat = fp_outer.Outer(psf_fn if 'HALO' in ext else _resolve(self._outfn));          # in the PSF file itself, or (files before 2026-12-27) the file it names
            self.outstat.fn = os.path.abspath(self.outstat.fn); self.outstat.spk = (float(h.get('SPKAMP', 1.)), float(h.get('SPKSLOPE', 0.))); self.outstat.kern = (float(h['OUTFWHM']), float(h['OUTBETA'])) if float(h.get('OUTFWHM', 0.)) > 0 else None; self.outq0 = float(h['OUTQ0']); self.outedge = float(h.get('OUTEDGE', 0.)); self.outbore = (float(h['OUTRA']), float(h['OUTDEC']))
            self.outstat.exp = fp_outer.exposure_light_of(self.outstat, psf_fn, self.band, h)
        self.static_fn = static_fn or (_local('static', files.get('static_map')) if files.get('static_map', 'none') != 'none' else None)
        self._static = {}
        # ---- star library: 12 wavelength bins, photon weights and mean wavelengths per template
        starlib_fn = starlib_fn or _local('starlib', files.get('star_library'))
        self._libkey = (starlib_fn, float(getattr(self, 'bprp_zp', BPRP_ZP))); self.lib, self.kd, self.xpbins = star_library(*self._libkey)
        self.refcol = (float(h['REFGR']), float(h['REFRZ'])); self.refsed = self.sed()

    # the star library is the same for all exposures of a band: it is held once, not once per exposure, and is not part of a pickle
    def __getstate__(self):
        d = dict(self.__dict__)
        if '_libkey' in d:
            for k in ('lib', 'kd', 'xpbins'): d.pop(k, None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if '_libkey' in d: self.lib, self.kd, self.xpbins = star_library(*self._libkey)

    # ------------------------------------------------------------------ SED
    def sed(self, gr=np.nan, rz=np.nan, gz=np.nan, bprp=np.nan):
        """(weights, wavelengths [nm]) of the 12 bins: mean of the 5 library templates nearest in the colors given."""
        from legacypipe.forward.sed import nearest_templates, template_sed
        return template_sed(self.lib, nearest_templates(self.lib, self.kd, self.refcol, gr, rz, gz, bprp))

    def sed_xp(self, sed, xp):
        """The SED (weights, wavelengths) blended with a Gaia BP/RP spectrum xp = (flux, error), see gaia_xpsed.py."""
        return sed if (self.xpbins is None or xp is None) else self.xpbins.blend(sed, *xp)[0]

    # ------------------------------------------------------------------ positions
    def _wterms(self, ccd, xi, eta):
        w = self.wcs[self.ic[ccd]]; u = (np.asarray(xi, float) - w['XI0']) / self.wscale; v = (np.asarray(eta, float) - w['ETA0']) / self.wscale
        return w, u, v
    def xieta2pix0(self, ccd, xi, eta):
        """Pixel position (0-indexed) from the polynomial alone (the calibrated WCS of the image)."""
        w, u, v = self._wterms(ccd, xi, eta); T = np.array([u ** i * v ** j for i, j in zip(self.wi, self.wj)])
        return np.tensordot(w['CX'], T, axes=1), np.tensordot(w['CY'], T, axes=1)
    def _dpix_dxieta(self, ccd, xi, eta):
        """d(x, y)/d(xi, eta) [pixel/deg] of the polynomial at one position."""
        w, u, v = self._wterms(ccd, xi, eta); i, j = self.wi, self.wj
        Tu = np.where(i > 0, i * u ** np.maximum(i - 1, 0) * v ** j, 0.) / self.wscale; Tv = np.where(j > 0, j * u ** i * v ** np.maximum(j - 1, 0), 0.) / self.wscale
        return np.array([[w['CX'] @ Tu, w['CX'] @ Tv], [w['CY'] @ Tu, w['CY'] @ Tv]])
    def inverse_jacobians(self, ccd, x, y):
        """The inverse of J of pixel_geometry() [pixel/arcsec] at many CCD pixels (x, y): array (2, 2) + x.shape."""
        x = np.asarray(x, float); y = np.asarray(y, float); sh = x.shape; x = x.ravel(); y = y.ravel(); w = self.wcs[self.ic[ccd]]; i, j = self.wi, self.wj; mi = max(i.max(), j.max())
        def dpix(xi, eta):
            u = (xi - w['XI0']) / self.wscale; v = (eta - w['ETA0']) / self.wscale; U = u ** np.arange(mi + 1)[:, None]; V = v ** np.arange(mi + 1)[:, None]
            T = U[i] * V[j]; Tu = i[:, None] * U[np.maximum(i - 1, 0)] * V[j] / self.wscale; Tv = j[:, None] * U[i] * V[np.maximum(j - 1, 0)] / self.wscale
            return w['CX'] @ T, w['CY'] @ T, w['CX'] @ Tu, w['CX'] @ Tv, w['CY'] @ Tu, w['CY'] @ Tv
        xi = np.full(len(x), float(w['XI0'])); eta = np.full(len(x), float(w['ETA0']))
        for _ in range(5):
            px, py, a, b, c, d = dpix(xi, eta); dt = a * d - b * c; ex, ey = x - px, y - py; xi = xi + (d * ex - b * ey) / dt; eta = eta + (a * ey - c * ex) / dt
        _, _, a, b, c, d = dpix(xi, eta); X, Y = np.deg2rad(xi), np.deg2rad(eta); rb, db = np.deg2rad(self.rb), np.deg2rad(self.db); den = np.cos(db) - Y * np.sin(db)
        ra = rb + np.arctan2(X, den); dec = np.rad2deg(np.arctan(np.cos(ra - rb) * (np.sin(db) + Y * np.cos(db)) / den)); ra = np.rad2deg(ra); h = 2e-4; cd = np.cos(np.deg2rad(dec))
        g = lambda r, q: np.array(gnomonic(r, q, self.rb, self.db)); E = (g(ra + h / cd, dec) - g(ra - h / cd, dec)) / (2. * h); N = (g(ra, dec + h) - g(ra, dec - h)) / (2. * h)
        return np.array([[a * E[0] + b * E[1], a * N[0] + b * N[1]], [c * E[0] + d * E[1], c * N[0] + d * N[1]]]).reshape((2, 2) + sh) / 3600.
    def jacobian(self, ccd, ra, dec, dpix=(0., 0.)):
        """J [arcsec/pixel]: (East, North) = J (dx, dy) at a sky position on the CCD; East = d(RA) cos(Dec).  dpix: evaluate
        the polynomial dpix pixels away from that position (the fitter takes J at the pixel where the star lands, which the
        static astrometric map has moved by a fraction of a pixel)."""
        xi, eta = gnomonic(ra, dec, self.rb, self.db); d = 2e-4
        if dpix[0] or dpix[1]:
            sh = np.linalg.solve(self._dpix_dxieta(ccd, xi, eta), np.asarray(dpix, float)); xa, ea = xi + sh[0], eta + sh[1]
        else: xa, ea = xi, eta
        c = np.cos(np.deg2rad(dec))                                                         # central differences
        e1 = gnomonic(ra + d / c, dec, self.rb, self.db); e0 = gnomonic(ra - d / c, dec, self.rb, self.db)
        n1 = gnomonic(ra, dec + d, self.rb, self.db); n0 = gnomonic(ra, dec - d, self.rb, self.db)
        B = np.array([[e1[0] - e0[0], n1[0] - n0[0]], [e1[1] - e0[1], n1[1] - n0[1]]]) / (2. * d)     # d(xi, eta)/d(East, North)
        return np.linalg.inv(self._dpix_dxieta(ccd, xa, ea) @ B) * 3600.
    def static_shift(self, ccd, x, y):
        """Static astrometric map [pixel] (dx, dy) at CCD pixel (x, y), times STATAMP."""
        if self.static_fn is None or not self.statamp: return 0., 0.
        if ccd not in self._static:
            try:
                with fitsio.FITS(self.static_fn) as F:
                    hd = F['%s-%s' % (ccd, self.band)]; M = hd.read().astype(float); b = float(hd.read_header().get('BINNING', 16))
                self._static[ccd] = (M, b)
            except Exception:
                self._static[ccd] = None
        if self._static[ccd] is None: return 0., 0.
        M, b = self._static[ccd]; co = [(np.atleast_1d(y) - (b - 1) / 2.) / b, (np.atleast_1d(x) - (b - 1) / 2.) / b]
        return (self.statamp * map_coordinates(M[..., 0], co, order=1, mode='nearest')[0], self.statamp * map_coordinates(M[..., 1], co, order=1, mode='nearest')[0])
    def pixel_geometry(self, ccd, x, y):
        """Sky and focal-plane position and Jacobian of CCD pixel (x, y) (0-indexed) by the polynomial alone:
        (xi, eta [deg], ra, dec [deg], J [arcsec/pixel])."""
        w = self.wcs[self.ic[ccd]]; xi, eta = float(w['XI0']), float(w['ETA0'])
        for _ in range(5):
            px, py = self.xieta2pix0(ccd, xi, eta); d = np.linalg.solve(self._dpix_dxieta(ccd, xi, eta), [x - px, y - py]); xi += d[0]; eta += d[1]
            if abs(d[0]) + abs(d[1]) < 1e-13: break
        X, Y = np.deg2rad(xi), np.deg2rad(eta); rb_, db_ = np.deg2rad(self.rb), np.deg2rad(self.db)
        den = np.cos(db_) - Y * np.sin(db_); ra_ = rb_ + np.arctan2(X, den); dec_ = np.arctan(np.cos(ra_ - rb_) * (np.sin(db_) + Y * np.cos(db_)) / den)
        ra, dec = float(np.rad2deg(ra_)), float(np.rad2deg(dec_))
        return xi, eta, ra, dec, self.jacobian(ccd, ra, dec)
    def outer_static(self, ccd, ra, dec, qE, qN, px, py, window=True, bprp=None, own=True, sed=None):
        """The fixed outer light [flux fraction per pixel] at sky offsets (qE, qN) [arcsec] and pixel offsets (px, py) from a star, coming in
        where the small-scale map goes out (window); 0 without one."""
        if self.outstat is None: return 0.
        from legacypipe.forward.fp_outer_stamps import up_pa
        from legacypipe.forward.fp_outer import field_tel
        tt = field_tel(*gnomonic(ra, dec, *self.outbore), self.outq0); var = self.outstat.fldr is not None or self.outstat.colr is not None
        if not own and self.outstat.other is not None: var, fac = False, 1.
        else: fac = self.outstat.factor(np.hypot(qE, qN), np.hypot(*tt), ccd, bprp) if var else self.outstat.field_factor(np.hypot(*tt), ccd)
        v = self.outstat.density(qE, qN, up_pa(ra, dec, self.outbore, self.outq0), self.prm[0], self.prm[1], px, py, ccd, tt, fac, own, sed, bprp) * self.pix ** 2
        r2 = np.asarray(qE) ** 2 + np.asarray(qN) ** 2
        if self.outedge: v = v + self.outedge * (np.maximum(r2, 4.) / 16.) ** -3.5                         # edge of the core
        if self.wadd is not None: v = v + np.interp(np.sqrt(r2), *self.wadd, right=0.)
        v = self.wnorm * v
        if self.wterms is not None: q_ = gnomonic(ra, dec, self.rb, self.db); v = v + self.wterms.light(*q_, qE, qN, self.field_north(*q_)) * self.pix ** 2          # smooth light of this visit at 2-12 arcsec (fp_wingterms.py)
        if (var or fac != 1.) and window: v = v + (fac - 1.) * self.ana(r2)          # the wing of the exposure too
        cadd = 0. if self.cadd is None else self.wnorm * np.interp(np.sqrt(r2), *self.cadd, left=0., right=0.)          # no window: it starts inside the small-scale map
        if not window: return v + cadd
        t = np.clip((np.hypot(qE, qN) - (self.rcore - self.taperw)) / self.taperw, 0., 1.); return v * 0.5 * (1. - np.cos(np.pi * t)) + cadd
    def wings(self, ccd, x, y, dx, dy, core=True, bprp=None, own=True, rho=None):
        """The model beyond the small-scale map [flux fraction per pixel] at pixel offsets (dx, dy) (arrays) from a star at CCD pixel (x, y):
        analytic profile plus fixed outer light, for the halo subtraction.  own: the star lies on this CCD (if not, (x, y) is the closest pixel of the CCD);
        rho: its true distance from the boresight [deg], for stars outside the field."""
        xi, eta, ra, dec, J = self.pixel_geometry(ccd, x, y); E = J[0, 0] * dx + J[0, 1] * dy; N = J[1, 0] * dx + J[1, 1] * dy
        v = self.ana(E ** 2 + N ** 2) + self.outer_static(ccd, ra, dec, E, N, dx, dy, bprp=bprp, own=own); return v if rho is None or self.outstat is None else v * self.outstat.edge(rho)
    def psf_image(self, ccd, x, y, half=31, sed=None, recenter=True):
        """Unit PSF image (2 half + 1)^2 for a star centered on the central pixel, with the PSF of CCD pixel (x, y): what a
        pixelized-PSF model of that position needs.  sed: (weights, wavelengths) from sed(); default the reference star.
        recenter: the wavelength bins are displaced about their own photon-weighted mean, so the image holds the shape that
        the SED gives the PSF and not its centroid shift (centroid_scalars() gives that)."""
        xi, eta, ra, dec, J = self.pixel_geometry(ccd, x, y); sed = self.refsed if sed is None else sed
        dE, dN = self.displacements(ccd, x, y, xi, eta, sed); m3, lop = self.moments(ccd, x, y, xi, eta, sed, dE, dN)
        if recenter:
            w = sed[0] / sed[0].sum(); dE = dE - w @ dE; dN = dN - w @ dN
        g = self.grid_at(xi, eta, m3, lop)
        if self.pca is not None:
            return self.unit_model(0., 0., J, sed[0], dE, dN, g, 0, 0, half, outer=self.pca_outer(xi, eta, sed[0], dE, dN, g), base_taper=True)
        u = self.unit_model(0., 0., J, sed[0], dE, dN, g, 0, 0, half, quad=self.quad_tables(xi, eta), outer=self.outer_map(xi, eta))
        if self.outstat is not None:
            qy, qx = np.mgrid[-half:half + 1, -half:half + 1].astype(float); u = u + sed[0].sum() * self.outer_static(ccd, ra, dec, J[0, 0] * qx + J[0, 1] * qy, J[1, 0] * qx + J[1, 1] * qy, qx, qy, sed=sed)
        return u
    def centroid_scalars(self, sed=None):
        """Two numbers that give the centroid of a star of this SED relative to the reference star: (A [mas], B [nm]).
        Its shift is A times the refraction vector (HDU REFRACT) plus B (LATL1 + LATL3 rho^2 + LATL5 rho^4) (xi, eta) [mas]."""
        def ab(s):
            w = s[0] / s[0].sum(); return float(w @ (self.sc * (n1_std(s[1]) - n1_std(self.lref)) * RAD2MAS)), float(w @ (psf_lam(s[1], self.lref) - self.lref))
        a, b = ab(self.refsed if sed is None else sed); a0, b0 = ab(self.refsed)
        return a - a0, b - b0
    def locate(self, ccd, ra, dec):
        """Everything about the position of one star: dict x, y (model star, 0-indexed pixel), xi, eta [deg], J [arcsec/pixel]."""
        xi, eta = gnomonic(ra, dec, self.rb, self.db); xw, yw = self.xieta2pix0(ccd, xi, eta)
        sx, sy = self.static_shift(ccd, xw, yw); x = xw + sx; y = yw + sy
        J = self.jacobian(ccd, ra, dec, (sx, sy))
        sm = _grid_interp(self.smooth[self.ic[ccd]], x, y, self.step, self.node0)                 # [mas] East, North
        dp = np.linalg.solve(J, sm / 1000.)
        return dict(x=float(x + dp[0]), y=float(y + dp[1]), xi=float(xi), eta=float(eta), J=J, smooth=sm, static=(sx, sy), xp=float(x), yp=float(y), xw=float(xw), yw=float(yw))
    RCONT = 0.175                                                                           # [deg]: a little more than half the diagonal of a CCD
    def radec2pix(self, ccd, ra, dec):
        """Pixel position (0-indexed) of one star.  The polynomial of a CCD holds on the CCD only; two CCDs away it can turn back and
        place a star where there is none.  Farther than RCONT from the center of the CCD the position continues in a straight line."""
        w = self.wcs[self.ic[ccd]]; xi, eta = gnomonic(ra, dec, self.rb, self.db); x0, y0 = float(w['XI0']), float(w['ETA0']); t = float(np.hypot(xi - x0, eta - y0)) / self.RCONT
        if not t > 1.:
            p = self.locate(ccd, ra, dec); return p['x'], p['y']
        def at(xi, eta):
            x, y = self.xieta2pix0(ccd, xi, eta); return np.array([float(x), float(y)])
        c = at(x0, y0); return tuple(float(v) for v in c + (at(x0 + (xi - x0) / t, y0 + (eta - y0) / t) - c) * t)

    # ------------------------------------------------------------------ PSF
    def ana(self, r2, deriv=False):
        """Analytic profile (core plus wing Moffat) at squared radius r2 [arcsec^2], flux fraction per pixel; deriv: also d/d(r2)."""
        fwhm, beta, fw, aw, bw, norm = self.prm[:6]
        a2 = (fwhm / (2. * np.sqrt(2. ** (1. / beta) - 1.))) ** 2; w2 = aw ** 2
        c1 = norm * self.pix ** 2 * (1. - fw) * (beta - 1.) / (np.pi * a2); c2 = norm * self.pix ** 2 * fw * (bw - 1.) / (np.pi * w2)
        u = 1. + r2 / a2; v = 1. + r2 / w2; val = c1 * u ** (-beta) + c2 * v ** (-bw)
        dv = (-c1 * beta / a2 * u ** (-beta - 1.) - c2 * bw / w2 * v ** (-bw - 1.)) if deriv else None
        if self.wing is not None:
            wv, wd = self.wing_at(r2, deriv); val = val + wv
            if deriv: dv = dv + wd
        return (val, dv) if deriv else val
    def wing_at(self, r2, deriv=False):
        """Wing table at squared radius r2 [arcsec^2]: cubic (Keys) interpolation in radius; beyond the last row it falls as
        radius^-2.  deriv: also d/d(r2)."""
        tab, step = self.wing; n = len(tab); r2 = np.asarray(r2, float); r = np.sqrt(r2); rend = (n - 1) * step
        t = np.minimum(r, rend) / step; j = np.floor(t).astype(int)[..., None] + np.arange(-1, 3); tx = t[..., None] - j
        tv = tab[np.clip(j, 0, n - 1)]; val = np.sum(tv * keys(tx), axis=-1); out = r > rend
        val = np.where(out, tab[-1] * rend ** 2 / np.maximum(r2, 1e-30), val)
        if not deriv: return val, None
        dr = np.sum(tv * dkeys(tx), axis=-1) / step
        return val, np.where(out, -tab[-1] * rend ** 2 / np.maximum(r2, 1e-30) ** 2, np.where(r > 1e-9, dr / (2. * np.maximum(r, 1e-9)), 0.))
    def quad_tables(self, xi, eta):
        """The two quadrupole tables (cos 2 phi, sin 2 phi) at a focal-plane position, or None without a WINGQ HDU."""
        if self.wingq is None: return None
        T, step = self.wingq; return (T[0] + T[1] * xi + T[2] * eta, T[3] + T[4] * xi + T[5] * eta, step)
    @staticmethod
    def _tab_at(tab, step, r2, deriv):
        """A radial table at squared radius r2: Keys interpolation in radius, radius^-2 beyond the last row; also d/d(r2)."""
        n = len(tab); r = np.sqrt(r2); rend = (n - 1) * step
        t = np.minimum(r, rend) / step; j = np.floor(t).astype(int)[..., None] + np.arange(-1, 3); tx = t[..., None] - j
        tv = tab[np.clip(j, 0, n - 1)]; out = r > rend
        val = np.where(out, tab[-1] * rend ** 2 / np.maximum(r2, 1e-30), np.sum(tv * keys(tx), axis=-1))
        if not deriv: return val, None
        dr = np.sum(tv * dkeys(tx), axis=-1) / step
        return val, np.where(out, -tab[-1] * rend ** 2 / np.maximum(r2, 1e-30) ** 2, np.where(r > 1e-9, dr / (2. * np.maximum(r, 1e-9)), 0.))
    def quad_term(self, quad, aE, aN, deriv=False):
        """Wing quadrupole [flux fraction per pixel] at sky offsets (aE, aN) [arcsec]; deriv: also d/d(aE) and d/d(aN)."""
        qct, qst, step = quad; r2 = np.maximum(aE ** 2 + aN ** 2, 1e-12)
        qc, dqc = self._tab_at(qct, step, r2, deriv); qs, dqs = self._tab_at(qst, step, r2, deriv)
        c = (aE ** 2 - aN ** 2) / r2; s = 2. * aE * aN / r2; f = qc * c + qs * s
        if not deriv: return f
        fE = 2. * aE * (dqc * c + dqs * s) + qc * 4. * aE * aN ** 2 / r2 ** 2 + qs * 2. * aN * (aN ** 2 - aE ** 2) / r2 ** 2
        fN = 2. * aN * (dqc * c + dqs * s) - qc * 4. * aN * aE ** 2 / r2 ** 2 + qs * 2. * aE * (aE ** 2 - aN ** 2) / r2 ** 2
        return f, fE, fN
    def outer_map(self, xi, eta):
        """The outer map at a focal-plane position, or None without an OUTERMAP HDU (test)."""
        if self.outer is None: return None
        O, st, c0 = self.outer; return (O[0] + O[1] * xi + O[2] * eta, st, c0)
    def outer_basis(self, qE, qN, step, c0, n, deriv=False):
        """Bilinear weights of the outer-map nodes at sky offsets (qE, qN) [arcsec], times the complement of the small-scale
        map's taper: flat node indices (..., 4) and weights (..., 4); deriv: also d(weights)/d(qE), d/d(qN)."""
        gx = qE / step + c0; gy = qN / step + c0; ix = np.floor(gx).astype(int); iy = np.floor(gy).astype(int)
        fx = gx - ix; fy = gy - iy; ok = (ix >= 0) & (iy >= 0) & (ix < n - 1) & (iy < n - 1)
        ix = np.clip(ix, 0, n - 2); iy = np.clip(iy, 0, n - 2)
        r = np.sqrt(qE ** 2 + qN ** 2); r0 = self.rcore - self.taperw; t = np.clip((r - r0) / self.taperw, 0., 1.)
        c = 0.5 * (1. - np.cos(np.pi * t)) * ok
        idx = np.stack([iy * n + ix, iy * n + ix + 1, (iy + 1) * n + ix, (iy + 1) * n + ix + 1], axis=-1)
        bw = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], axis=-1)
        if not deriv: return idx, bw * c[..., None]
        dc = np.where((t > 0) & (t < 1), 0.5 * np.pi / self.taperw * np.sin(np.pi * t), 0.) * ok / np.maximum(r, 1e-9)
        dbx = np.stack([-(1 - fy), (1 - fy), -fy, fy], axis=-1) / step; dby = np.stack([-(1 - fx), -fx, (1 - fx), fx], axis=-1) / step
        return idx, bw * c[..., None], bw * (dc * qE)[..., None] + dbx * c[..., None], bw * (dc * qN)[..., None] + dby * c[..., None]
    def outer_term(self, om, qE, qN, deriv=False):
        """Outer map [flux fraction per pixel] at sky offsets (qE, qN); deriv: also d/d(qE), d/d(qN)."""
        M, st, c0 = om[:3]; Mf = M.ravel()
        # om[3]: position angle at the star of the map's second axis (field_north): the map is fixed to the telescope, not to the local North
        c, s = (np.cos(om[3]), np.sin(om[3])) if len(om) > 3 else (1., 0.); qE, qN = qE * c - qN * s, qE * s + qN * c
        if not deriv:
            idx, w = self.outer_basis(qE, qN, st, c0, M.shape[0]); return np.sum(Mf[idx] * w, axis=-1)
        idx, w, wE, wN = self.outer_basis(qE, qN, st, c0, M.shape[0], deriv=True); v = Mf[idx]; fE = np.sum(v * wE, axis=-1); fN = np.sum(v * wN, axis=-1)
        return np.sum(v * w, axis=-1), fE * c + fN * s, -fE * s + fN * c
    def field_north(self, xi, eta):
        """Position angle [rad, North through East] at the field position (xi, eta) [deg] of the direction of increasing eta in the tangent plane, that
        is, of the North at the boresight carried over the field in a straight line.  An equatorially mounted telescope, its diffraction spikes
        included, keeps a fixed angle to it; local North turns away from it by about xi tan(Dec).  The telescope follows the pole of date, not that of
        J2000: MAPPA [deg] (HDU WINGPCA), the position angle of the pole of date at the boresight, is added."""
        x, y = np.deg2rad(xi), np.deg2rad(eta); s0, c0 = np.sin(np.deg2rad(self.db)), np.cos(np.deg2rad(self.db)); d = c0 - y * s0
        # derivatives of (alpha, delta) with respect to eta at fixed xi, from tan(alpha - alpha0) = xi / d and tan(delta) = cos(alpha - alpha0) (s0 + eta c0) / d
        h = np.hypot(x, d); dal = x * s0 / h ** 2; u = s0 + y * c0; ddl = (c0 * h ** 2 + u * s0 * d) / h / (h ** 2 + u ** 2); return float(np.arctan2(dal * h / np.hypot(h, u), ddl)) + self.mappa
    def pca_outer(self, xi, eta, wk, dE, dN, grid, coefs=None, spkb=None):
        """The 3-component outer light at a star, as an outer map (63 x 63 on the basis grid) for outer_term: sum_k c_k (core * U_k),
        the core this PSF's inner profile (analytic + small-scale map, the star's SED) on a sky-aligned grid at the basis spacing,
        normalized to sum 1; with the diffraction spikes of the star's place in the field if the PSF file has their strengths
        (HDU SPIKEPCA), and the smooth terms of the exposure (HDU WINGTERMS, fp_wingterms.py), which are added after the convolution.
        coefs: (K, 3), spkb: strengths of the spikes, in place of the file's (for fitting)."""
        C, U, st, c0, kh = self.pca; C = C if coefs is None else coefs
        c = C[:, 0] + C[:, 1] * xi + C[:, 2] * eta; Uc = np.tensordot(c, U, axes=1)
        if self.spikes is not None:
            b_ = self.spkb if spkb is None else spkb
            if np.any(b_): Uc = Uc + self.spikes.image(b_, xi, eta)
        ker = self.unit_model(0., 0., np.array([[st, 0.], [0., st]]), wk, dE, dN, grid, 0, 0, kh); ker = ker / ker.sum()
        h = 31; M = fftconvolve(Uc, ker, mode='same')[c0 - h:c0 + h + 1, c0 - h:c0 + h + 1]
        if self.wterms is not None: M = M + self.wterms.image(xi, eta)
        return (M, st, float(h), self.field_north(xi, eta))
    def star_offsets(self, x, y, J, wk, dE, dN, ix, iy, half):
        """Sky offsets [arcsec] (East, North) of the stamp pixels from the star's SED-weighted mean position, as unit_model uses
        them for the wing quadrupole and the outer map; arrays (2 half + 1, 2 half + 1)."""
        py, px = np.mgrid[-half:half + 1, -half:half + 1]; ox = px - (x - ix); oy = py - (y - iy)
        keep = wk > 0; w = wk[keep]; ws = w.sum()
        return (J[0, 0] * ox + J[0, 1] * oy - (w @ dE[keep]) / ws - self.prm[6], J[1, 0] * ox + J[1, 1] * oy - (w @ dN[keep]) / ws - self.prm[7])
    def displacements(self, ccd, x, y, xi, eta, sed):
        """Displacement [arcsec] (East, North) of each wavelength bin of the star from the position of the reference star."""
        tE, tN = _grid_interp(self.refract[self.ic[ccd]], x, y, self.step, self.node0); L1, L3, L5 = self.lat; rho2 = xi ** 2 + eta ** 2
        def disp(lk):
            dr = self.sc * (n1_std(lk) - n1_std(self.lref)) * RAD2MAS; lat = (L1 + L3 * rho2 + L5 * rho2 ** 2) * (psf_lam(lk, self.lref) - self.lref)
            return dr * tE + lat * xi, dr * tN + lat * eta
        wk, lk = sed; wr, lr = self.refsed; dE, dN = disp(lk); rE, rN = disp(lr)
        return (dE - np.sum(wr * rE) / wr.sum()) / 1000., (dN - np.sum(wr * rN) / wr.sum()) / 1000.
    def moments(self, ccd, x, y, xi, eta, sed, dE, dN):
        """Second moments (SXX, SYY, SXY) [arcsec^2] of the star's extra kernel and the two lopsided coefficients [arcsec^3]."""
        m3 = np.zeros(3)
        if ccd in self.cstat:
            c = self.cstat[ccd]; m3 = m3 + c[0] + (x - 1023.5) / 1024. * c[1] + (y - 2047.5) / 2048. * c[2]
        if self.mom is not None:
            img, stp, c0 = self.mom; co = [[eta * 60. / stp + c0], [xi * 60. / stp + c0]]
            m3 = m3 + np.array([map_coordinates(p, co, order=1, mode='constant')[0] for p in img])
        lop = np.zeros(2)
        if self.betaw:
            wk, lk = sed; w = wk / wk.sum(); q = -2. * np.log(psf_lam(lk, self.lref) / self.lref); Q = w @ q
            b = np.array([Q, w @ ((q - Q) * (dE - w @ dE)), w @ ((q - Q) * (dN - w @ dN))]) - self.cw0
            m3 = m3 + self.betaw * self.sig2 * b[0] * np.array([1., 1., 0.]); lop = -self.betaw * self.sig2 * b[1:]
        return m3, lop
    def grid_at(self, xi, eta, m3, lop):
        """Small-scale map at a star (tapered), on the map grid."""
        ft = (xi / 1.1) ** self.ti * (eta / 1.1) ** self.tj
        g = ft @ self.G + self.taper * (m3 @ self.sbasis + lop @ self.tbasis)
        if self.shp is None: return g
        img, stp, c0 = self.shp; co = [[eta * 60. / stp + c0], [xi * 60. / stp + c0]]; return g + np.array([map_coordinates(p, co, order=1, mode='nearest')[0] for p in img]) @ self.shb
    def unit_model(self, x, y, J, wk, dE, dN, grid, ix, iy, half, grad=False, quad=None, outer=None, base_taper=False):
        """Unit-flux star on the (2 half + 1)^2 stamp centered on pixel (ix, iy): analytic profile plus map, summed over the bins.
        grad: also the analytic derivatives with respect to the star position x and y [per pixel], at fixed PSF (the change
        of the PSF itself over a fraction of a pixel is not included).  quad: the wing quadrupole tables (quad_tables)."""
        py, px = np.mgrid[-half:half + 1, -half:half + 1]; ox = (px - (x - ix)).ravel().astype(float); oy = (py - (y - iy)).ravel().astype(float)
        keep = wk > 0; w = wk[keep]; dE = dE[keep]; dN = dN[keep]
        sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy
        L = None if grad or self.wing is not None else _clib()
        if L is not None:
            import ctypes
            ci, cd, cp = ctypes.c_int, ctypes.c_double, lambda v: v.ctypes.data_as(ctypes.c_void_p); n_ = len(sE); w, dE, dN = [np.ascontiguousarray(v, float) for v in (w, dE, dN)]
            fwhm, beta, fw, aw, bw, norm = [float(v) for v in self.prm[:6]]; a2 = np.full(len(w), (fwhm / (2. * np.sqrt(2. ** (1. / beta) - 1.))) ** 2); c1 = norm * self.pix ** 2 * (1. - fw) * (beta - 1.) / (np.pi * a2); c2 = norm * self.pix ** 2 * fw * (bw - 1.) / (np.pi * aw ** 2)
            m = np.empty(n_); eE = dE + self.prm[6]; eN = dN + self.prm[7]; z = np.empty(1)
            L.render_ana(ci(n_), cp(sE), cp(sN), ci(len(w)), cp(w), cp(eE), cp(eN), cp(c1), cp(a2), cd(beta), cd(c2), cd(aw ** 2), cd(bw), ci(0), cp(m), cp(z), cp(z))
        else:
            uE = sE[None, :] - dE[:, None]; uN = sN[None, :] - dN[:, None]
            aE = uE - self.prm[6]; aN = uN - self.prm[7]
        if L is not None: pass
        elif grad:
            av, dv = self.ana(aE ** 2 + aN ** 2, deriv=True); m = (w[:, None] * av).sum(axis=0); wd = w[:, None] * dv * (-2.)
            mx = (wd * (aE * J[0, 0] + aN * J[1, 0])).sum(axis=0); my = (wd * (aE * J[0, 1] + aN * J[1, 1])).sum(axis=0)
        else:
            m = (w[:, None] * self.ana(aE ** 2 + aN ** 2)).sum(axis=0)
        if quad is not None or outer is not None:
            # wing features: evaluated once, at the SED-weighted mean displacement (the bins differ by milliarcseconds)
            ws = w.sum(); qE = sE - (w @ dE) / ws - self.prm[6]; qN = sN - (w @ dN) / ws - self.prm[7]
        if base_taper and outer is not None:
            # the analytic profile goes out with the small-scale map's taper where the outer light comes in
            rq = np.sqrt(qE ** 2 + qN ** 2); tq = np.clip((rq - (self.rcore - self.taperw)) / self.taperw, 0., 1.); Tq = 0.5 * (1. + np.cos(np.pi * tq))
            if grad:
                dT = np.where((tq > 0) & (tq < 1), -0.5 * np.pi / self.taperw * np.sin(np.pi * tq), 0.) / np.maximum(rq, 1e-9)
                mx = mx * Tq + m * dT * (-qE * J[0, 0] - qN * J[1, 0]); my = my * Tq + m * dT * (-qE * J[0, 1] - qN * J[1, 1])
            m = m * Tq
        if outer is not None:
            if grad:
                f, fE, fN = self.outer_term(outer, qE, qN, deriv=True); m = m + ws * f
                mx = mx - ws * (fE * J[0, 0] + fN * J[1, 0]); my = my - ws * (fE * J[0, 1] + fN * J[1, 1])
            else:
                m = m + ws * self.outer_term(outer, qE, qN)
        if quad is not None:
            if grad:
                f, fE, fN = self.quad_term(quad, qE, qN, deriv=True); m = m + ws * f
                mx = mx - ws * (fE * J[0, 0] + fN * J[1, 0]); my = my - ws * (fE * J[0, 1] + fN * J[1, 1])
            else:
                m = m + ws * self.quad_term(quad, qE, qN)
        if L is not None:
            v = np.empty(n_); g_ = np.ascontiguousarray(grid, float)
            L.render_map(ci(n_), cp(sE), cp(sN), ci(len(w)), cp(w), cp(dE), cp(dN), cd(self.gs), cd(self.rga), ci(self.ng), cp(g_), ci(0), cp(v), cp(z), cp(z))
            return (m + v).reshape(2 * half + 1, 2 * half + 1)
        ng = self.ng; P2 = grid.reshape(ng, ng); gx = (uE + self.rga) / self.gs; gy = (uN + self.rga) / self.gs; q = np.arange(-1, 3)
        inn = None
        if not grad:
            # only the pixels the grid reaches (it is zero outside its nodes)
            inn = np.flatnonzero(np.any((gx > -2) & (gx < ng + 1) & (gy > -2) & (gy < ng + 1), axis=0)); gx = gx[:, inn]; gy = gy[:, inn]
        jx = np.floor(gx).astype(int)[..., None] + q; jy = np.floor(gy).astype(int)[..., None] + q
        okx = (jx >= 0) & (jx < ng); oky = (jy >= 0) & (jy < ng)
        Pv = P2[np.clip(jy, 0, ng - 1)[..., :, None], np.clip(jx, 0, ng - 1)[..., None, :]] * (oky[..., :, None] & okx[..., None, :]) * w[:, None, None, None]
        ty = gy[..., None] - jy; tx = gx[..., None] - jx; wy = keys(ty); wx = keys(tx); sh = (2 * half + 1, 2 * half + 1)
        v = np.einsum('kpyx,kpy,kpx->p', Pv, wy, wx)
        if not grad:
            m[inn] += v; return m.reshape(sh)
        m = m + v
        gX = np.einsum('kpyx,kpy,kpx->p', Pv, wy, dkeys(tx)); gY = np.einsum('kpyx,kpy,kpx->p', Pv, dkeys(ty), wx)
        mx = mx - (gX * J[0, 0] + gY * J[1, 0]) / self.gs; my = my - (gX * J[0, 1] + gY * J[1, 1]) / self.gs
        return m.reshape(sh), mx.reshape(sh), my.reshape(sh)
    def bf(self, ccd, unit, flux, sky=0.):
        """Brighter-fatter term [nanomaggy] to add to flux x unit: charge moved across pixel boundaries toward the star."""
        amp = self.bfamp.get(ccd, self.bfamp.get('ALL'))
        if amp is None or ccd not in self.ccds: return np.zeros_like(unit)
        eper, gain, skye = self.ccds[ccd]; cv = eper * gain; KR, KT, k = self.bfk; n = unit.shape[0]; P = k + 1
        se = np.maximum(unit * flux, 0) * cv; Q = np.pad(se, P); E = np.pad(se + skye + max(sky, 0) * cv, P, mode='edge')
        dR = fftconvolve(Q, KR, mode='same'); dT = fftconvolve(Q, KT, mode='same')
        tR = dR * 0.5 * (E + np.roll(E, -1, axis=1)); tT = dT * 0.5 * (E + np.roll(E, -1, axis=0))
        Is = (tR - np.roll(tR, 1, axis=1))[P:P + n, P:P + n]; Ip = (tT - np.roll(tT, 1, axis=0))[P:P + n, P:P + n]
        return (amp[0] * Is + amp[1] * Ip) / cv
    def render_at(self, ccd, x, y, xi, eta, J, flux, sed=None, half=15, center=None, sky=0., bf=True, xp=None, yp=None, xw=None, yw=None, pca_coefs=None, spkb=None):
        """Model star at a given pixel position (x, y) with its focal-plane position and Jacobian already known.  xp, yp: the
        position before the smooth correction (WCS plus static map), where the per-CCD tables are read; xw, yw: the position
        from the WCS alone, where the refraction vector is read.  Defaults: x, y."""
        xp = x if xp is None else xp; yp = y if yp is None else yp; xw = xp if xw is None else xw; yw = yp if yw is None else yw
        sed = self.refsed if sed is None else sed
        ix, iy = (int(round(x)), int(round(y))) if center is None else center
        dE, dN = self.displacements(ccd, xw, yw, xi, eta, sed); m3, lop = self.moments(ccd, xp, yp, xi, eta, sed, dE, dN)
        g = self.grid_at(xi, eta, m3, lop)
        if self.pca is not None:
            unit = self.unit_model(x, y, J, sed[0], dE, dN, g, ix, iy, half, outer=self.pca_outer(xi, eta, sed[0], dE, dN, g, coefs=pca_coefs, spkb=spkb), base_taper=True)
        else:
            unit = self.unit_model(x, y, J, sed[0], dE, dN, g, ix, iy, half, quad=self.quad_tables(xi, eta), outer=self.outer_map(xi, eta))
        if self.outstat is not None:
            qy, qx = np.mgrid[-half:half + 1, -half:half + 1].astype(float); qx = qx - (x - ix); qy = qy - (y - iy); X_, Y_ = np.deg2rad(xi), np.deg2rad(eta); r0_, d0_ = np.deg2rad(self.rb), np.deg2rad(self.db); den_ = np.cos(d0_) - Y_ * np.sin(d0_)
            a_ = r0_ + np.arctan2(X_, den_); b_ = np.arctan(np.cos(a_ - r0_) * (np.sin(d0_) + Y_ * np.cos(d0_)) / den_)
            unit = unit + sed[0].sum() * self.outer_static(ccd, float(np.rad2deg(a_)), float(np.rad2deg(b_)), J[0, 0] * qx + J[0, 1] * qy, J[1, 0] * qx + J[1, 1] * qy, qx, qy, sed=sed)
        img = flux * unit + sky
        b = self.bf(ccd, unit, flux, sky) if (bf and self.bfamp) else 0.
        qE, qN = self.star_offsets(x, y, J, sed[0], dE, dN, ix, iy, half)
        return dict(image=img + b, unit=unit, bf=b, ix=ix, iy=iy, x=x, y=y, moments=m3, qE=qE, qN=qN)
    def render(self, ccd, ra, dec, flux, gr=np.nan, rz=np.nan, gz=np.nan, bprp=np.nan, half=15, center=None, sky=0., bf=True, pca_coefs=None, xp=None, spkb=None):
        """Model star [nanomaggy] from its sky position, flux and colors.  flux multiplies the PSF of the file, which is
        defined on the sky (column flux_sky of the star table).  xp: (flux, error) of its Gaia BP/RP spectrum (gaia_xpsed.py)."""
        p = self.locate(ccd, ra, dec)
        r = self.render_at(ccd, p['x'], p['y'], p['xi'], p['eta'], p['J'], flux, self.sed_xp(self.sed(gr, rz, gz, bprp), xp), half, center, sky, bf, p['xp'], p['yp'], p['xw'], p['yw'], pca_coefs=pca_coefs, spkb=spkb)
        r.update(xi=p['xi'], eta=p['eta'], J=p['J']); return r
