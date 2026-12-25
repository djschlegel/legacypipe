"""DESI spectra as SEDs of sources (sed.SpectrumSED), read in place from a DESI spectroscopic reduction.

$FORWARD_DESI_DIR: the directory of one reduction, for now the public Data Release 1 (/global/cfs/cdirs/desi/public/dr1/spectro/redux/iron).  Below it, for
each survey (main, sv1, sv2, sv3, special, cmx), program (dark, bright, backup, other) and HEALPix pixel (nside 64, nested):
    healpix/<survey>/<program>/<pixel // 100>/<pixel>/coadd-<survey>-<program>-<pixel>.fits      positions (HDU FIBERMAP), spectra, S/N (HDU SCORES)
                                                      redrock-<survey>-<program>-<pixel>.fits    redshifts and classes (HDU REDSHIFTS)
Nothing is copied: the positions of the pixels that touch the area are read, then the rows of the matched targets.

A target counts if it is an object (not sky), its fiber had no fault (COADD_FIBERSTATUS = 0) and it lies within `radius` of a source; targets with a Gaia
proper motion are moved to `epoch` first.  Each target goes to the nearest source only.  Of several spectra of one source in one group (group(): main survey or not; dark, bright or backup program) the one
with the largest S/N is taken; the groups differ in their real errors, and sed.choose() keeps the best one.  The three arms are averaged in samples of
1 nm from 360 to 982 nm (where two arms overlap, weighted by their inverse variances); a sample needs half of its pixels good.
The flux is f_lambda [1e-17 erg/s/cm2/A] of the light in the fiber (1.5 arcsec diameter), as observed (not corrected for Galactic dust): for a galaxy with a color
gradient the SED is that of its center.

For the catalog a spectrum carries ref, the release (DESI-DR1; RELEASES gives it for the name of the reduction), ident, the DESI name of the target
(DESI J033.1234+04.5678: its RA and Dec cut to four decimals; about 1% of the names are not unique), targetid, and program, <survey>-<program>.  TARGETID,
survey and program find the spectrum again.

  T = DesiSpectra(ra, dec)      match to positions [deg]
  T.sed(i)                      list of SpectrumSED of position i, by S/N; empty if there is none"""
import os
import numpy as np
from legacypipe.forward.sed import SpectrumSED
SURVEYS = ('main', 'sv3', 'sv1', 'sv2', 'special', 'cmx'); PROGRAMS = ('dark', 'bright', 'backup', 'other'); NSIDE = 64
WAVE0, DWAVE, NWAVE = 360.5, 1., 622

RELEASES = dict(fuji='EDR', iron='DR1', loa='DR2')
def release(d):
    """DESI-DR1 for .../redux/iron; DESI-<name of the reduction> if it is not in RELEASES"""
    n = os.path.basename(os.path.realpath(d) if os.path.islink(d) else d); return 'DESI-' + RELEASES.get(n, n)

def desi_name(ra, dec):
    """The DESINAME of a target, as desiutil.names.radec_to_desiname makes it (which the container does not have)"""
    r, d = int(np.trunc(1e4 * ra)), int(np.trunc(1e4 * abs(dec))); return 'DESI J%03d.%04d%s%02d.%04d' % (r // 10000, r % 10000, '-' if np.trunc(1e4 * dec) < 0 else '+', d // 10000, d % 10000)

def group(survey, program):
    """Group of spectra of like quality: main or sv (all other surveys, with longer exposures) / dark (with 'other'), bright, backup"""
    return '%s/%s' % ('main' if survey == 'main' else 'sv', 'dark' if program == 'other' else program)
def root(): return (os.environ.get('FORWARD_DESI_DIR') or '').strip().rstrip('/')
def file_name(d, kind, survey, program, pix): return '%s/healpix/%s/%s/%d/%d/%s-%s-%s-%d.fits' % (d, survey, program, pix // 100, pix, kind, survey, program, pix)

def pixels(ra, dec):
    """HEALPix pixels (nested) of positions, with their neighbors within an arcsecond or so"""
    try:
        from astrometry.util.util import radecdegtohealpix, healpix_xy_to_nested; f = lambda r, d: healpix_xy_to_nested(radecdegtohealpix(float(r) % 360., float(np.clip(d, -90, 90)), NSIDE), NSIDE)
    except ImportError:
        import healpy; f = lambda r, d: int(healpy.ang2pix(NSIDE, r, d, nest=True, lonlat=True))
    q = np.unique(np.round(np.c_[ra, dec], 2 if len(ra) > 2000 else 6), axis=0); e = 0.012 if len(ra) > 2000 else 3e-4; out = set()
    for r, d in q:
        for a, b in ((0, 0), (e, e), (e, -e), (-e, e), (-e, -e)): out.add(int(f(r + a / np.cos(np.radians(d)), d + b)))
    return sorted(out)

def targets(d, pix, survey, program):
    """Positions and quality of the objects of one file, or None"""
    import fitsio
    fn = file_name(d, 'coadd', survey, program, pix)
    if not os.path.exists(fn): return None
    with fitsio.FITS(fn) as F:
        T = F['FIBERMAP'].read(columns=['TARGETID', 'COADD_FIBERSTATUS', 'TARGET_RA', 'TARGET_DEC', 'PMRA', 'PMDEC', 'REF_EPOCH', 'OBJTYPE', 'FLUX_G', 'FLUX_R', 'FLUX_Z', 'REF_ID', 'FIBERFLUX_R'])
        S = F['SCORES'].read(columns=['TARGETID', 'MEDIAN_COADD_SNR_B', 'MEDIAN_COADD_SNR_R', 'MEDIAN_COADD_SNR_Z'])
    assert (S['TARGETID'] == T['TARGETID']).all(), fn
    snr = np.sqrt(sum(np.nan_to_num(np.maximum(S['MEDIAN_COADD_SNR_' + b], 0.)) ** 2 for b in 'BRZ')); ot = np.array([(x.decode() if isinstance(x, bytes) else x).strip() for x in T['OBJTYPE']])
    k = np.flatnonzero((ot == 'TGT') & (T['COADD_FIBERSTATUS'] == 0) & (T['TARGETID'] > 0) & np.isfinite(T['TARGET_RA']) & (snr > 0)); return dict(fn=fn, row=k, T=T[k], snr=snr[k], survey=survey, program=program, pix=pix)

def fiber_fraction(t):
    """Share of the light of a target in the fiber, relative to that of a point source (0.78 of its flux in the Legacy Surveys' FIBERFLUX), at most 1; NaN if unknown"""
    f, g = float(t['FLUX_R']), float(t['FIBERFLUX_R']); return min(g / f / 0.78, 1.) if f > 0 and g > 0 else np.nan

def read_spectra(fn, rows):
    """(flux, err) (spectra, NWAVE) on the 1 nm grid; err 0 where there is no data"""
    import fitsio
    rows = np.asarray(rows); num = np.zeros((len(rows), NWAVE)); den = np.zeros((len(rows), NWAVE))
    with fitsio.FITS(fn) as F:
        for b in 'BRZ':
            w = F[b + '_WAVELENGTH'].read() / 10.; f = np.empty((len(rows), len(w))); iv = np.empty_like(f); mk = np.empty(f.shape, int); g = np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) != 1) + 1)
            for q in g:
                sl = slice(int(rows[q[0]]), int(rows[q[-1]]) + 1)
                f[q] = F[b + '_FLUX'][sl, :]; iv[q] = F[b + '_IVAR'][sl, :]; mk[q] = F[b + '_MASK'][sl, :]
            j = np.round(w - WAVE0).astype(int); k = (j >= 0) & (j < NWAVE); j = j[k]; st = np.flatnonzero(np.r_[True, np.diff(j) > 0]); jj = j[st]; ok = (iv[:, k] > 0) & (mk[:, k] == 0) & np.isfinite(f[:, k])
            r = lambda a: np.add.reduceat(a, st, axis=1); n = r(ok.astype(float)); nt = np.diff(np.r_[st, len(j)]); s = r(np.where(ok, f[:, k], 0.)); v = r(np.where(ok, 1. / np.maximum(iv[:, k], 1e-30), 0.))
            gd = n >= 0.5 * np.maximum(nt, 10); n = np.maximum(n, 1.); wt = np.where(gd & (v > 0), n ** 2 / np.maximum(v, 1e-30), 0.); num[:, jj] += wt * s / n; den[:, jj] += wt
    return np.where(den > 0, num / np.maximum(den, 1e-30), 0.).astype(np.float32), np.where(den > 0, 1. / np.sqrt(np.maximum(den, 1e-30)), 0.).astype(np.float32)

def read_classes(fn, tid):
    """(SPECTYPE, Z, ZWARN) of the rows of a coadd file with these TARGETIDs"""
    import fitsio
    R = fitsio.read(fn, ext='REDSHIFTS', columns=['TARGETID', 'Z', 'ZWARN', 'SPECTYPE']); ix = {int(t): i for i, t in enumerate(R['TARGETID'])}; k = [ix[int(t)] for t in tid]
    return np.array([(x.decode() if isinstance(x, bytes) else x).strip() for x in R['SPECTYPE'][k]]), R['Z'][k], R['ZWARN'][k]

class DesiSpectra(object):
    def __init__(self, ra, dec, radius=0.5, epoch=2016., directory=None):
        """radius [arcsec]: of the match"""
        from scipy.spatial import cKDTree
        self.dir = directory or root(); ra = np.asarray(ra, float); dec = np.asarray(dec, float); self.seds = {}; self.pixels = pixels(ra, dec) if len(ra) else []; self.files = []; best = {}
        if not os.path.isdir(self.dir + '/healpix'): raise RuntimeError('FORWARD_DESI_DIR (%s) holds no directory healpix' % self.dir)
        unit = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
        if not len(ra): return
        tree = cKDTree(unit(ra, dec))
        for p in self.pixels:
            for sv in SURVEYS:
                for pr in PROGRAMS:
                    A = targets(self.dir, p, sv, pr)
                    if A is None: continue
                    self.files.append(A['fn']); T = A['T']
                    if not len(T): continue
                    dt = np.where((T['REF_EPOCH'] > 1950) & np.isfinite(T['PMRA']) & np.isfinite(T['PMDEC']), epoch - T['REF_EPOCH'], 0.); dd = T['TARGET_DEC'] + np.nan_to_num(dt * T['PMDEC']) / 3.6e6; rr = T['TARGET_RA'] + np.nan_to_num(dt * T['PMRA']) / 3.6e6 / np.cos(np.radians(dd))
                    d, i = tree.query(unit(rr, dd)); m = np.flatnonzero(d < np.radians(radius / 3600.))
                    for j in m:
                        k = (int(i[j]), group(sv, pr))
                        if k not in best or A['snr'][j] > best[k][0]: best[k] = (float(A['snr'][j]), A, int(j))
        by = {}
        for (i, _), (s, A, j) in best.items(): by.setdefault(A['fn'], (A, []))[1].append((A['row'][j], i, j))
        for fn, (A, L) in by.items():
            L.sort(); f, e = read_spectra(fn, [x[0] for x in L]); tid = [int(A['T']['TARGETID'][x[2]]) for x in L]; cl, z, zw = read_classes(fn.replace('/coadd-', '/redrock-'), tid)
            for q, (row, i, j) in enumerate(L):
                self.seds.setdefault(i, []).append(SpectrumSED(('desi', tid[q], A['survey'], A['program']), 'desi', cl[q] if zw[q] == 0 else 'GALAXY', WAVE0, DWAVE, f[q], e[q],
                                           dict(targetid=tid[q], survey=A['survey'], program=A['program'], spectype=cl[q], z=float(z[q]), zwarn=int(zw[q]), snr=float(A['snr'][j]), fiberfrac=fiber_fraction(A['T'][j])), group(A['survey'], A['program']),
                                           ref=release(self.dir), ident=desi_name(float(A['T']['TARGET_RA'][j]), float(A['T']['TARGET_DEC'][j])), targetid=tid[q], program='%s-%s' % (A['survey'], A['program'])))
        for v in self.seds.values(): v.sort(key=lambda s: -s.info['snr'])
    def sed(self, i): return self.seds.get(int(i), [])
