'''
Per-exposure PSF and astrometry calibrations from the focal-plane forward
model (legacypipe.forward.fp_psf6 writes them; legacypipe.forward.fprender reads
and renders them), for use in place of the PsfEx models and on top of the
calibrated WCS, which is the one of our own static model (get_fp_wcs) unless the
file was fitted on top of the WCS of the image header (DECam before 2026-12-23).

Which calibrations are used is set by one of

    $LEGACYPIPE_FORWARD_RUN        camera=run pairs, e.g. "decam=dr11-v1" or
                                   "decam=dr11-v1,lsstcam=dp2-v4": the run directories
                                   $FORWARD_CALIB_DIR/<camera>/<run> (layout: fppaths.py)
    $LEGACYPIPE_FORWARD_CALIB_DIR  one run directory given outright (test sets;
                                   takes precedence)

A run directory holds

    psf/<night>/psf-<expnum>.fits        PSF model of the exposure
    astrom/<night>/astrom-<expnum>.fits  astrometry of the exposure
    imcal/<night>/imcal-<expnum>.fits    image calibration (ImCal below)

(or the same files without the night directories), and the astrometry files
name the shared files they need (static astrometric map, star library) by
paths relative to $FORWARD_CALIB_DIR.  With neither variable set nothing here
is used.  An exposure number is looked for in every listed run directory, so
two cameras whose exposure numbers could coincide must not be listed together.

A CCD whose exposure has both files gets

  - its PSF from the PSF file (FpPixelizedPsf, a pixelized PSF evaluated at
    any CCD position), or with $LEGACYPIPE_FORWARD_COLOR_PSF set the PSF of
    the SED of each source (hook getPsfForSource in tractor's PointSource and
    ProfileGalaxy; in the blob fits through fp_optimizer), and
  - a correction to its WCS (FpAstromCorr: static astrometric map, smooth
    correction of the exposure, and the centroid shift of a source of known
    color through LegacySurveyWcs.positionToPixel).

By default the PSF also gives point sources the charge moved by the
brighter-fatter effect at their flux (tractor PointSource hook chargeTerm;
$LEGACYPIPE_FORWARD_BF=0 turns it off): a stopgap, one source at a time on its
own stamp.  The proper
place for brighter-fatter is the detector model applied to the total charge
of all sources and sky, in the forward model to raw pixels.

A CCD without them keeps the PsfEx model and the plain WCS (or the
legacypipe.astrom_corr correction, if that is enabled).  Sky models and all
other calibrations are untouched.

Colors are inputs (legacypipe.astrom_colors attaches them to the source
positions from $LEGACYPIPE_ASTROM_COLOR_CAT); nothing here is fitted.
'''
import os
import math
import numpy as np

import logging
logger = logging.getLogger('legacypipe.forward.fpcalib')
def info(*args):
    from legacypipe.utils import log_info
    log_info(logger, args)
def debug(*args):
    from legacypipe.utils import log_debug
    log_debug(logger, args)

ENV = 'LEGACYPIPE_FORWARD_CALIB_DIR'
RUN_ENV = 'LEGACYPIPE_FORWARD_RUN'
def run_dirs():
    '''Run directories searched for the files of an exposure (see the module
    docstring); empty when the focal-plane calibrations are not enabled.'''
    d = os.environ.get(ENV)
    if d:
        return [d]
    runs = [r.strip() for r in os.environ.get(RUN_ENV, '').split(',') if r.strip()]
    if not runs:
        return []
    root = os.environ.get('FORWARD_CALIB_DIR')
    if not root:
        raise RuntimeError('$%s is set but $FORWARD_CALIB_DIR is not' % RUN_ENV)
    out = []
    for r in runs:
        cam, eq, run = r.partition('=')
        if not eq or not cam.strip() or not run.strip():
            raise RuntimeError('$%s: expected camera=run[,camera=run], got "%s"' % (RUN_ENV, r))
        out.append(os.path.join(root, cam.strip(), run.strip()))
    return out
def _find_in_runs(kind, expnum):
    '''(run directory, file) of one kind of file of an exposure, or (None, None).'''
    import glob
    for d in run_dirs():
        p = os.path.join(d, kind, '%s-%i.fits' % (kind, expnum))
        if os.path.exists(p):
            return d, p
        g = sorted(glob.glob(os.path.join(d, kind, '[0-9]*', '%s-%i.fits' % (kind, expnum))))
        if g:
            return d, g[0]
    return None, None
# Use the PSF of each source's own SED (else the PSF of the reference color
# for every source): see source_color().  Needs the tractor hooks.
COLOR_PSF_ENV = 'LEGACYPIPE_FORWARD_COLOR_PSF'
# Brighter-fatter term for point sources (stopgap; see above), with the fixed
# amplitudes of the PSF file; on unless $LEGACYPIPE_FORWARD_BF is 0, off, no or
# false; skipped when the brightest pixel of the source holds fewer than
# BF_MIN_E electrons.
BF_ENV = 'LEGACYPIPE_FORWARD_BF'
BF_MIN_E = 300.
PSF_HALF = 31      # pixels: 63 x 63 PSF stamps, as the DR11 PsfEx models
# The PSF stamps go to zero between these radii [arcsec], where the halo model
# of legacypipe.halos comes in (its inner apodization): the two join without
# an edge and without counting that light twice.
HALO_R0, HALO_R1 = 7., 8.

_tapers = {}
def halo_taper(half, pixscale):
    '''(2 half + 1)^2 image: 1 inside HALO_R0, 0 outside HALO_R1, linear between.'''
    key = (int(half), float(pixscale))
    if key not in _tapers:
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        rr = np.hypot(xx, yy) * pixscale
        _tapers[key] = np.clip((HALO_R1 - rr) / (HALO_R1 - HALO_R0), 0., 1.)
    return _tapers[key]

_calibs = {}

def source_color(src):
    '''The color of the PSF of a source: what its position carries, or None for the PSF of the reference color.  $LEGACYPIPE_FORWARD_COLOR_PSF:
    1 all sources, stars only point sources (as before 2026-12-25), not set none.'''
    v = os.environ.get(COLOR_PSF_ENV, '').strip().lower()
    if v in ('', '0', 'off', 'no', 'false'):
        return None
    if v == 'stars':
        from tractor import PointSource
        if not isinstance(src, PointSource):
            return None
    pos = src.getPosition() if hasattr(src, 'getPosition') else None
    return getattr(pos, 'color', None)

MODERR_ENV = 'LEGACYPIPE_FORWARD_MODEL_ERROR'

def model_error(expnum, ccdname=None):
    '''Error of the PSF model of an exposure (or of one of its CCDs, if that is clearly worse) per pixel, as a fraction of the model light in the pixel (header FERR of its PSF file: measured on
    stars that the PSF fit did not use; C_MOD / 0.77 in files older than FERR).  0 without a PSF file or with $LEGACYPIPE_FORWARD_MODEL_ERROR = 0.'''
    v = os.environ.get(MODERR_ENV, MODERR_DEFAULT).strip().lower()
    if v in ('0', 'off', 'no', 'false') or not (os.environ.get(RUN_ENV) or os.environ.get(ENV)):
        return 0.
    cal = get_fp_calib(expnum)
    if cal is None:
        return 0.
    f, efs = cal.ferr, cal.ccderr.get(ccdname.strip()) if ccdname is not None else None
    # a CCD that the model describes clearly worse than the rest of the exposure (HDU CCDERR) gets its own number
    return efs[0] if efs is not None and efs[0] > 1.3 * f and efs[0] - f > 3. * efs[1] else f

def ccd_failed(expnum, ccdnames):
    '''The CCDs, of those named, for which our calibrations of the exposure fail (FAIL in HDU CCDERR of its PSF file, fp_moderr.py): {name: error}.
    They must not be used.  Empty without a PSF file or without the table.'''
    import fitsio
    d, pf = _find_in_runs('psf', expnum)
    if pf is None:
        return {}
    F = fitsio.FITS(pf)
    if 'CCDERR' not in [e.get_extname() for e in F]:
        return {}
    T = F['CCDERR'].read(columns=['CCDNAME', 'FERR', 'FAIL'])
    bad = {str(r['CCDNAME']).strip(): float(r['FERR']) for r in T if r['FAIL']}
    return {c.strip(): bad[c.strip()] for c in ccdnames if c.strip() in bad}

# the error of the PSF model enters the noise of the images in the fits of the sources (oneblob, forced_photom) unless switched off
MODERR_DEFAULT = '1'

def add_model_error(tim, mod, f=None):
    '''f times the light of the model image `mod` in each pixel, added in quadrature to the noise of the tractor image `tim`.  Returns f.'''
    import numpy as np
    if f is None:
        f = model_error(tim.meta.expnum, tim.meta.ccdname)
    if f > 0:
        ie = tim.getInvError()
        tim.setInvError((ie / np.sqrt(1. + (ie * f * np.maximum(mod, 0.))**2)).astype(ie.dtype))
    return f

def bf_enabled():
    return os.environ.get(BF_ENV, '').strip().lower() not in ('0', 'off', 'no', 'false')

def bf_applies(model, peak, counts):
    '''Does a point source of these counts, whose unit-flux image has this peak, get a brighter-fatter term?'''
    if model is None or not counts > 0 or not bf_enabled():
        return False
    cal = get_fp_calib(model.expnum)
    ccd = model.ccdname
    if cal.bfamp.get(ccd, cal.bfamp.get('ALL')) is None or ccd not in cal.ccds:
        return False
    eper, gain, skye = cal.ccds[ccd]
    return counts * float(peak) * eper * gain >= BF_MIN_E

def bf_charge_term(model, unit, counts):
    '''
    Brighter-fatter term [image units, nanomaggies] to add to counts x unit for
    a point source on the CCD of FpPsfModel model: fprender.Calib.bf on a
    stamp of any shape (the charge is the source's own plus the sky of the
    CCD; other sources are not included).  None when off or negligible.
    '''
    if not bf_applies(model, np.max(unit), counts):
        return None
    cal = get_fp_calib(model.expnum)
    ccd = model.ccdname
    amp = cal.bfamp.get(ccd, cal.bfamp.get('ALL'))
    eper, gain, skye = cal.ccds[ccd]
    cv = eper * gain
    from scipy.signal import fftconvolve
    KR, KT, k = cal.bfk
    P = k + 1
    h, w = unit.shape
    se = np.maximum(unit * counts, 0) * cv
    Q = np.pad(se, P)
    E = np.pad(se + skye, P, mode='edge')
    dR = fftconvolve(Q, KR, mode='same')
    dT = fftconvolve(Q, KT, mode='same')
    tR = dR * 0.5 * (E + np.roll(E, -1, axis=1))
    tT = dT * 0.5 * (E + np.roll(E, -1, axis=0))
    Is = (tR - np.roll(tR, 1, axis=1))[P:P + h, P:P + w]
    Ip = (tT - np.roll(tT, 1, axis=0))[P:P + h, P:P + w]
    return (amp[0] * Is + amp[1] * Ip) / cv

def _shared_calib(pf, af, d):
    '''fprender.Calib of one exposure; its large arrays are held once for all processes of a job (shared.py).'''
    from legacypipe.forward import fprender, shared
    if not os.environ.get(shared.ENV):
        return fprender.Calib(pf, af, calib_dir=d)
    name = os.path.basename(pf); made = []
    def big():
        if not made:
            made.append(fprender.Calib(pf, af, calib_dir=d))
        c = made[0]
        return dict([(k, getattr(c, k)) for k in ('smooth', 'refract')] + ([('mom', c.mom[0])] if c.mom is not None else []))
    A = shared.arrays(name, big)
    def rest():
        c = made[0] if made else fprender.Calib(pf, af, calib_dir=d)
        c.smooth = c.refract = None
        if c.mom is not None:
            c.mom = (None,) + tuple(c.mom[1:])
        return c
    c = shared.pickled(name, rest)
    c.smooth, c.refract = A['smooth'], A['refract']
    if c.mom is not None:
        c.mom = (A['mom'],) + tuple(c.mom[1:])
    return c

def get_fp_calib(expnum):
    '''The fprender.Calib of an exposure, or None (not enabled, or no files).'''
    dirs = run_dirs()
    if not dirs:
        return None
    key = (tuple(dirs), int(expnum))
    if key not in _calibs:
        d, pf = _find_in_runs('psf', expnum)
        af = None
        if d is not None:
            # the astrometry file of the same run directory
            import glob
            af = os.path.join(d, 'astrom', 'astrom-%i.fits' % expnum)
            if not os.path.exists(af):
                g = sorted(glob.glob(os.path.join(d, 'astrom', '[0-9]*', 'astrom-%i.fits' % expnum)))
                af = g[0] if g else None
        if pf is not None and af is not None:
            _calibs[key] = _shared_calib(pf, af, d)
            debug('Read focal-plane calibrations for expnum', expnum, 'from', d)
        else:
            _calibs[key] = None
            debug('No focal-plane calibrations for expnum', expnum, 'in', dirs)
    return _calibs[key]

def have_fp_calib(expnum, ccdname):
    cal = get_fp_calib(expnum)
    return (cal is not None) and (ccdname.strip() in cal.ic)

def sed_inputs(color):
    '''
    (g-r, r-z, g-z, BP-RP), NaN where unknown, from what a source position
    carries: a legacypipe.astrom_corr.SourceColor (broad-band fluxes), a number
    (Gaia BP-RP), or None.
    '''
    nan = float('nan')
    if color is None:
        return (nan, nan, nan, nan)
    if hasattr(color, 'fluxes'):
        def c(a, b):
            v = color.color(a, b)
            return nan if v is None else float(v)
        b = getattr(color, 'bprp', None)
        return (c('g', 'r'), c('r', 'z'), c('g', 'z'), nan if b is None else float(b))
    try:
        v = float(color)
    except (TypeError, ValueError):
        return (nan, nan, nan, nan)
    return (nan, nan, nan, v if np.isfinite(v) else nan)

def color_key(color):
    '''Hashable key of a source color, for caches; a source with a measured spectrum has its own key.'''
    d = getattr(color, '__dict__', None)
    if d is None:
        return _color_key(color)
    # kept with the color; spectra and BP-RP are attached after it is made
    k = d.get('_key')
    if k is None or k[0] is not d.get('seds') or k[1] is not d.get('bprp'):
        k = color._key = (d.get('seds'), d.get('bprp'), _color_key(color))
    return k[2]

def _color_key(color):
    return tuple(None if not np.isfinite(v) else round(v, 3) for v in sed_inputs(color)) + tuple(s.key for s in getattr(color, 'seds', ()))

def source_sed(cal, color):
    '''The SED of a source for fprender: library templates nearest in its colors, and its measured spectrum if it has one (sed.py).'''
    from legacypipe.forward.sed import source_sed as best_sed
    return best_sed(cal, cal.sed(*sed_inputs(color)), getattr(color, 'seds', ()))

# ---------------------------------------------------------------------------
# Astrometry

class FpAstromCorr(object):
    '''
    Correction for one CCD of one exposure, with the interface of
    legacypipe.astrom_corr.CCDAstromCorr: delta_pix() returns the pixel shift
    to add to the WCS-predicted (full-CCD, 0-indexed) pixel coordinates.

    Achromatic part, tabulated once per CCD on the nodes of the static map:
    static map [pixel] + inverse Jacobian x smooth correction [mas].
    Chromatic part, for a source with a color: the centroid of its SED relative
    to the reference star, A x refraction vector + B x lateral color.
    '''
    def __init__(self, expnum, ccdname):
        self.expnum = int(expnum)
        self.ccdname = ccdname.strip()
        cal = get_fp_calib(self.expnum)
        ccd = self.ccdname
        ic = cal.ic[ccd]
        w = cal.wcs[ic]
        names = w.dtype.names
        W = int(w['NAXIS1']) + (int(w['X0']) if 'X0' in names else 0)
        H = int(w['NAXIS2']) + (int(w['Y0']) if 'Y0' in names else 0)
        # coarse nodes (those of the file): smooth correction, refraction vector, inverse Jacobian
        sm = cal.smooth[ic]
        ny, nx = sm.shape[-2:]
        self.cstep = float(cal.step)
        self.c0 = float(cal.node0)
        XX, YY = np.meshgrid(np.clip(self.c0 + np.arange(nx) * self.cstep, 0., W - 1.), np.clip(self.c0 + np.arange(ny) * self.cstep, 0., H - 1.))
        jinv = cal.inverse_jacobians(ccd, XX, YY).reshape(4, ny, nx) / 1000.      # pixel per mas
        self.jinv = jinv
        self.refr = np.array(cal.refract[ic], float)
        dxs = jinv[0] * sm[0] + jinv[1] * sm[1]
        dys = jinv[2] * sm[0] + jinv[3] * sm[1]
        # fine nodes: those of the static map (bins of 16 pixels); without a static map, the coarse nodes
        cal.static_shift(ccd, 0., 0.)
        st = cal._static.get(ccd)
        if st is not None and cal.statamp:
            M, b = st
            fy, fx = M.shape[:2]
            self.fstep = float(b)
            self.f0 = (b - 1) / 2.
            xs = self.f0 + np.arange(fx) * b
            ys = self.f0 + np.arange(fy) * b
            XX, YY = np.meshgrid(xs, ys)
            from legacypipe.forward.fprender import _grid_interp
            cs = _grid_interp(np.array([dxs, dys]), XX, YY, self.cstep, self.c0)
            self.tot = np.array([cal.statamp * M[..., 0] + cs[0], cal.statamp * M[..., 1] + cs[1]], np.float32)
        else:
            self.fstep, self.f0 = self.cstep, self.c0
            self.tot = np.array([dxs, dys], np.float32)
        self.rb, self.db = math.radians(cal.rb), math.radians(cal.db)
        self.lat = cal.lat
        self._ccache = {}
        self.rms_mas = float(np.sqrt(np.mean(sm ** 2)))

    @staticmethod
    def _interp(m, x, y, x0, step):
        # bilinear, constant beyond the outer nodes; m is (ny, nx)
        ny, nx = m.shape
        fx = min(max((x - x0) / step, 0.), nx - 1.000001)
        fy = min(max((y - x0) / step, 0.), ny - 1.000001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        return ((1 - tx) * (1 - ty) * m[iy, ix] + tx * (1 - ty) * m[iy, ix + 1] +
                (1 - tx) * ty * m[iy + 1, ix] + tx * ty * m[iy + 1, ix + 1])

    def _scalars(self, color):
        k = color_key(color)
        v = self._ccache.get(k)
        if v is None:
            cal = get_fp_calib(self.expnum)
            v = cal.centroid_scalars(source_sed(cal, color))
            self._ccache[k] = v
        return v

    def chromatic_mas(self, x, y, color, ra, dec):
        '''Centroid shift [mas East, North] of a source of this color relative to the reference star.'''
        A, B = self._scalars(color)
        I = self._interp
        de = A * I(self.refr[0], x, y, self.c0, self.cstep)
        dn = A * I(self.refr[1], x, y, self.c0, self.cstep)
        if B and ra is not None:
            r, d = math.radians(ra), math.radians(dec)
            cosc = math.sin(self.db) * math.sin(d) + math.cos(self.db) * math.cos(d) * math.cos(r - self.rb)
            xi = math.degrees(math.cos(d) * math.sin(r - self.rb) / cosc)
            eta = math.degrees((math.cos(self.db) * math.sin(d) - math.sin(self.db) * math.cos(d) * math.cos(r - self.rb)) / cosc)
            rho2 = xi * xi + eta * eta
            L = B * (self.lat[0] + self.lat[1] * rho2 + self.lat[2] * rho2 * rho2)
            de += L * xi
            dn += L * eta
        return de, dn

    def _tables(self):
        # arguments of astrom_delta (one_source.c), or False without the library
        from legacypipe.forward import cpu_one_source as c1
        import ctypes
        L = c1.LIB
        if L is None or not hasattr(L, 'astrom_delta'):
            self._ct = False
            return False
        i, d = ctypes.c_int, ctypes.c_double
        T = [np.ascontiguousarray(a, t) for a, t in ((self.tot, np.float32), (self.refr, float), (self.jinv, float), (self.lat, float))]
        out = np.zeros(2)
        self._ct = (L.astrom_delta, T, d, (c1._p(T[0]), i(self.tot.shape[1]), i(self.tot.shape[2]), d(self.f0), d(self.fstep)),
                    (c1._p(T[1]), c1._p(T[2]), i(self.refr.shape[1]), i(self.refr.shape[2]), d(self.c0), d(self.cstep)), c1._p(T[3]), (d(self.rb), d(self.db)), out, c1._p(out), [i(0), i(1), i(2)])
        return self._ct

    def delta_pix(self, x, y, color=None, ra=None, dec=None):
        t = self.__dict__.get('_ct')
        if t is None:
            t = self._tables()
        if t:
            f, _, d, a, b, lat, bore, out, po, n = t
            A, B = (0., 0.) if color is None else self._scalars(color)
            f(d(x), d(y), *a, n[0 if color is None else 1 if ra is None else 2], *b, d(A), d(B), lat, d(0. if ra is None else math.radians(ra)), d(0. if dec is None else math.radians(dec)), *bore, po)
            return float(out[0]), float(out[1])
        I = self._interp
        dx = float(I(self.tot[0], x, y, self.f0, self.fstep))
        dy = float(I(self.tot[1], x, y, self.f0, self.fstep))
        if color is not None:
            de, dn = self.chromatic_mas(x, y, color, ra, dec)
            j = [I(self.jinv[k], x, y, self.c0, self.cstep) for k in range(4)]
            dx += j[0] * de + j[1] * dn
            dy += j[2] * de + j[3] * dn
        return dx, dy

    def __getstate__(self):
        # by name only: the tables are the same in every process (_get_corr)
        return dict(expnum=self.expnum, ccdname=self.ccdname)

    def __setstate__(self, d):
        self.__dict__ = _get_corr(d['expnum'], d['ccdname']).__dict__

_corrs = {}
def _get_corr(expnum, ccdname):
    '''The FpAstromCorr of a CCD, one per process; its tables are held once for all processes of a job (shared.py).'''
    key = (os.environ.get('LEGACYPIPE_FORWARD_RUN'), os.environ.get('LEGACYPIPE_FORWARD_CALIB_DIR'), int(expnum), ccdname.strip())
    if key not in _corrs:
        from legacypipe.forward import shared
        made = []
        TAB = ('jinv', 'refr', 'tot')
        def big():
            made.append(FpAstromCorr(expnum, ccdname))
            return dict((k, getattr(made[0], k)) for k in TAB)
        name = 'corr-%i-%s' % (expnum, ccdname.strip())
        A = shared.arrays(name, big)
        def rest():
            c = made[0] if made else FpAstromCorr(expnum, ccdname)
            return dict((k, v) for k, v in c.__dict__.items() if k not in TAB)
        c = FpAstromCorr.__new__(FpAstromCorr)
        c.__dict__ = dict(shared.pickled(name, rest), **A)
        c._ccache = {}
        _corrs[key] = c
    return _corrs[key]

def get_fp_wcs(expnum, ccdname, W, H):
    '''
    The WCS of a CCD of W x H pixels from our astrometry file (HDU WCS: static
    model and solution of the exposure), as a TAN-SIP object, on top of which
    FpAstromCorr adds the smooth and color corrections.  None if there is no
    file for this CCD, or if the file was fitted on top of the WCS of the image
    header (no key WCSFROM = 'static model'): then that WCS has to be used.
    '''
    from astrometry.util.util import Sip
    from astropy.io import fits
    from legacypipe.survey import create_temp
    from legacypipe.forward.fp_wcs import sip_from_poly, calib_pix2sky
    if not have_fp_calib(expnum, ccdname):
        return None
    cal = get_fp_calib(expnum)
    if str(cal.ah.get('WCSFROM', '')).strip() != 'static model':
        return None
    ccd = ccdname.strip()
    W, H = int(W), int(H)
    cards, rf, ri = sip_from_poly(lambda x, y: calib_pix2sky(cal, ccd, x, y), W, H)
    if max(rf, ri) > 1e-3:
        raise RuntimeError('TAN-SIP form of our WCS of %i %s: residual %.1e pixel, inverse %.1e' % (expnum, ccd, rf, ri))
    out = fits.Header()
    for k, v in cards.items():
        out[k] = v
    out['IMAGEW'] = W
    out['IMAGEH'] = H
    fn = create_temp(suffix='.fits')
    fits.PrimaryHDU(header=out).writeto(fn, overwrite=True)
    wcs = Sip(fn, 0)
    os.remove(fn)
    wcs.version = ''
    wcs.plver = ''
    return wcs

def get_fp_astrom_corr(expnum, ccdname):
    '''FpAstromCorr for this CCD, or None.'''
    if not have_fp_calib(expnum, ccdname):
        return None
    corr = _get_corr(expnum, ccdname)
    info('Focal-plane astrometric correction for expnum %i %s: smooth part rms %.1f mas' %
         (expnum, ccdname.strip(), corr.rms_mas))
    return corr

# ---------------------------------------------------------------------------
# PSF

class FpPsfModel(object):
    '''
    Stands where tractor's PsfExModel stands inside a PixelizedPsfEx: at(x, y)
    returns the PSF image for a star at pixel (x, y) of the (sub)image.  Holds
    only names and offsets; the calibration tables are read once per process.
    '''
    sampling = 1.
    def __init__(self, expnum=0, ccdname='', half=PSF_HALF, fwhm=4., cx=1023., cy=2047.):
        self.expnum = int(expnum)
        self.ccdname = ccdname.strip()
        self.half = int(half)
        self.fwhm = float(fwhm)
        # offset of the (sub)image origin in the CCD
        self.offx = 0.
        self.offy = 0.
        # CCD position of the PSF that bases() returns
        self.cx, self.cy = float(cx), float(cy)
        # color of the source that at() is for (None: the reference color)
        self.color = None
        self._base = None

    def copy(self):
        return self.shifted(0., 0.)

    def shifted(self, dx, dy):
        c = FpPsfModel(self.expnum, self.ccdname, self.half, self.fwhm, self.cx, self.cy)
        c.offx, c.offy = self.offx, self.offy
        c.color = self.color
        c._base = self.bases()          # rendered once for the CCD and shared by all its subimages
        c.shift(dx, dy)
        return c

    def shift(self, dx, dy):
        self.offx += dx
        self.offy += dy

    def at_ccd(self, x, y, color=None):
        cal = get_fp_calib(self.expnum)
        sed = None if color is None else source_sed(cal, color)
        img = cal.psf_image(self.ccdname, float(x), float(y), half=self.half, sed=sed)
        return img * halo_taper(self.half, cal.pix)

    def for_color(self, color):
        c = self.shifted(0., 0.)
        c.color = color
        return c

    def at(self, x, y):
        return self.at_ccd(x + self.offx, y + self.offy, color=self.color)

    def bases(self):
        if self._base is None:
            self._base = self.at_ccd(self.cx, self.cy)[np.newaxis, :, :]
        return self._base

    @property
    def shape(self):
        n = 2 * self.half + 1
        return (n, n)

    def __getstate__(self):
        d = self.__dict__.copy()
        d['_base'] = None
        return d

class _FpPsfMixin(object):
    def getFourierTransform(self, px, py, radius):
        # The PsfEx code path sums the Fourier transforms of the basis images;
        # here the PSF image at this position is transformed directly.
        sz = self.getFourierTransformSize(radius)
        img = self.getPixelCenteredImage(px, py)
        pad, cx, cy = self._padInImage(sz, sz, img=img)
        P = np.fft.rfft2(pad).astype(np.complex64)
        pH, pW = pad.shape
        return P, (cx, cy), (pH, pW), (np.fft.rfftfreq(pW), np.fft.fftfreq(pH))

    def hashkey(self):
        m = self.psfex
        return ('FpPixelizedPsf', m.expnum, m.ccdname, m.offx, m.offy, None if m.color is None else color_key(m.color))

    def chargeTerm(self, unit, counts):
        return bf_charge_term(self.psfex, unit, counts)

    def hasChargeTerm(self, counts):
        return bf_applies(self.psfex, self.psfex.bases().max(), counts)

    def getPsfForSource(self, src):
        '''The same PSF model for the SED the source's position carries (hook of tractor's point sources and galaxies).'''
        color = source_color(src)
        if color is None:
            return self
        m = self.psfex.for_color(color)
        m.fwhm = self.psfex.fwhm
        return self.__class__(None, psfex=m)

from tractor.psfex import PixelizedPsfEx
from tractor.psf import PixelizedPSF, NormalizedPsf

class FpConstantPsf(PixelizedPSF):
    '''
    The PSF at one CCD position, as a pixelized image (reference color).
    getPsfForSource(src) returns the same for the color the source's
    position carries (hook of tractor's point sources and galaxies); images
    are cached by color.
    '''
    normalize = False
    def __init__(self, img, model=None, x=0., y=0., **kwargs):
        super().__init__(img, **kwargs)
        self.model = model
        self.x, self.y = x, y
        self._bycolor = {}
    def __str__(self):
        return 'FpConstantPsf'
    def chargeTerm(self, unit, counts):
        return bf_charge_term(self.model, unit, counts)
    def hasChargeTerm(self, counts):
        return bf_applies(self.model, self.img.max(), counts)
    def copy(self):
        return self.__class__(self.img.copy(), model=self.model, x=self.x, y=self.y)
    def getPsfForSource(self, src):
        if self.model is None:
            return self
        color = source_color(src)
        if color is None:
            return self
        k = color_key(color)
        p = self._bycolor.get(k)
        if p is None:
            img = self.model.at_ccd(self.x, self.y, color=color)
            if self.normalize:
                img = img / img.sum()
            p = self.__class__(img, model=None)
            self._bycolor[k] = p
        return p
    def __getstate__(self):
        d = self.__dict__.copy()
        d['_bycolor'] = {}
        return d

class NormalizedFpConstantPsf(NormalizedPsf, FpConstantPsf):
    normalize = True
    def __str__(self):
        return 'NormalizedFpConstantPsf'

class FpPixelizedPsf(_FpPsfMixin, PixelizedPsfEx):
    def __str__(self):
        return 'FpPixelizedPsf'
    def constantPsfAt(self, x, y):
        m = self.psfex
        return FpConstantPsf(m.at(x, y), model=m, x=x + m.offx, y=y + m.offy, sampling=self.sampling)

class NormalizedFpPixelizedPsf(_FpPsfMixin, NormalizedPsf, PixelizedPsfEx):
    def __str__(self):
        return 'NormalizedFpPixelizedPsf'
    def constantPsfAt(self, x, y):
        m = self.psfex
        pix = m.at(x, y)
        n = pix.sum()
        if n != 0:
            pix = pix / n
        return NormalizedFpConstantPsf(pix, model=m, x=x + m.offx, y=y + m.offy, sampling=self.sampling)

def get_fp_psf(expnum, ccdname, normalizePsf=False, w=2046, h=4094):
    '''
    The PSF model of this CCD from the focal-plane calibrations (a tractor
    PixelizedPSF subclass, still to be shifted to the subimage), or None.
    '''
    if not have_fp_calib(expnum, ccdname):
        return None
    cal = get_fp_calib(expnum)
    fw = float(cal.h['QFWHM']) if 'QFWHM' in cal.h else float(cal.h['ANA_FWHM'])
    # with the fixed outer light the stamp reaches the outer edge of the taper (8 arcsec) for any pixel size; else 63 x 63 pixels, as PsfEx
    half = PSF_HALF if cal.outstat is None else int(np.ceil((HALO_R1 + 0.1) / cal.pix))
    model = FpPsfModel(expnum, ccdname, half=half, fwhm=fw / cal.pix)
    cls = NormalizedFpPixelizedPsf if normalizePsf else FpPixelizedPsf
    psf = cls(None, psfex=model)
    info('Focal-plane PSF model for expnum %i %s: FWHM %.2f arcsec' % (expnum, ccdname.strip(), fw))
    return psf

# ---------------------------------------------------------------------------
# Image-calibration file (imcal): where the pixels of each CCD are, flux scale, electrons per image unit, sky, mask bits

_imcals = {}

class ImCal(object):
    '''
    imcal-<expnum>.fits of one exposure (HDUs by name: CCDS, AMPS, FLUXMAP, ELECMAP, SKYMAP, MASKBITS, PROCESSING, FILES).
    Maps are cubes (CCD, y, x), plane i for row i of CCDS, with BINNING = B pixels: bin j of an axis of n pixels is
    centered on pixel min(B j + (B-1)/2, n-1); bilinear between bin centers, constant beyond the outer ones.
    '''
    def __init__(self, fn):
        import fitsio
        F = fitsio.FITS(fn)
        self.fn = fn
        self.h = F[0].read_header()
        self.ccds = F['CCDS'].read()
        self.ic = dict((str(n).strip(), i) for i, n in enumerate(self.ccds['CCDNAME']))
        self.maps = {}
        for k in ['FLUXMAP', 'ELECMAP', 'SKYMAP']:
            self.maps[k] = (F[k].read(), int(F[k].read_header()['BINNING']))
        self.maskbits = F['MASKBITS'].read()

    def row(self, ccdname):
        return self.ccds[self.ic[ccdname.strip()]]

    def reject_bits(self):
        return [(int(r['BIT']), str(r['NAME']).strip()) for r in self.maskbits if r['REJECT']]

    @staticmethod
    def _weights(n, b, p0, npix, nb):
        '''(npix, nb) bilinear weights of the bins of one axis for pixels p0 .. p0 + npix - 1.'''
        c = np.minimum(b * np.arange(int(np.ceil(n / float(b)))) + (b - 1) / 2., n - 1.)
        p = np.arange(p0, p0 + npix, dtype=float)
        W = np.zeros((npix, nb))
        if len(c) == 1:
            W[:, 0] = 1.
            return W
        j = np.clip(np.searchsorted(c, p) - 1, 0, len(c) - 2)
        t = np.clip((p - c[j]) / (c[j + 1] - c[j]), 0., 1.)
        W[np.arange(npix), j] = 1. - t
        W[np.arange(npix), j + 1] += t
        return W

    def map_on_grid(self, name, ccdname, x0, w, y0, h):
        '''The map on the pixels x0 .. x0 + w - 1, y0 .. y0 + h - 1 of a CCD: (h, w) array.'''
        M, b = self.maps[name]
        i = self.ic[ccdname.strip()]
        r = self.ccds[i]
        P = M[i].astype(float)
        Wy = self._weights(int(r['NY']), b, y0, h, P.shape[0])
        Wx = self._weights(int(r['NX']), b, x0, w, P.shape[1])
        return Wy.dot(P).dot(Wx.T)

_skies = {}
def get_fp_sky(expnum):
    '''The sky file of an LSSTCam exposure (fp_sky.Sky; sky/<night>/sky-<expnum>.fits of a run directory), or None: Rubin's own sky subtraction is kept then.'''
    dirs = run_dirs()
    if not dirs:
        return None
    key = (tuple(dirs), int(expnum))
    if key not in _skies:
        from legacypipe.forward.fp_sky import Sky
        d, p = _find_in_runs('sky', expnum)
        # the sky file of a DECam exposure has the brightness of its stars only
        _skies[key] = Sky(p) if p and Sky.complete(p) else None
    return _skies[key]

_stars = {}
def get_fp_stars(expnum):
    '''The brightness of the bright and the variable stars in an exposure (fp_starflux.Stars: HDU STARS of its sky file), or None.'''
    dirs = run_dirs()
    if not dirs:
        return None
    key = (tuple(dirs), int(expnum))
    if key not in _stars:
        from legacypipe.forward import fp_starflux
        d, p = _find_in_runs('sky', expnum)
        _stars[key] = fp_starflux.read(p) if p else None
    return _stars[key]

def get_imcal(expnum):
    '''The ImCal of an exposure (imcal/<night>/imcal-<expnum>.fits of a run directory, see run_dirs), or None.'''
    dirs = run_dirs()
    if not dirs:
        return None
    key = (tuple(dirs), int(expnum))
    if key not in _imcals:
        d, p = _find_in_runs('imcal', expnum)
        _imcals[key] = ImCal(p) if p else None
    return _imcals[key]
