"""Streaks of stray light in LSSTCam visits: find them, mask them.

Until a baffle was extended (February to April 2026), light of bright stars and planets about 20 to 26 deg from the field center reached the CCDs by way of the primary
mirror alone and made groups of narrow bars up to several degrees long (the "scratched tape" of Rubin's stray-light papers, arXiv 2606.31939).  In the y visits of
2025-05-19 (Mars at 20 deg) the bars are 10 to 26 nJy per pixel above the sky.  Rubin's sky subtraction leaves them in the images.

Sky map of a visit: 32 x 32 cells per CCD (cells of about 128 x 125 pixels = 26 x 25 arcsec), the median of 4 rows of each cell in IMAGE + the subtracted BACKGROUNDS.
It is divided by a reference map of the band (median of many visits: flat field, vignetting), smoothed structure is taken out, and lines are looked for: the
mean along 24 cells (10 arcmin) at 45 angles, in units of its scatter over the field.  A streak is a long, thin group of cells whose lines agree in direction.
Reference and noise maps: $FORWARD_CALIB_DIR/lsstcam/static/stray_light/sky-<band>.fits (made by --reference).

Mask files: $FORWARD_DATA_DIR/lsstcam/dp2/stray_light/<night>/stray-<visit>.fits, one for each visit with a streak.
  table CCDS: ccdname, mask (32 x 32, 1 = not to be used); mask[j, i] covers the pixels y from j H / 32 to (j + 1) H / 32, x from i W / 32 to (i + 1) W / 32 of the
  CCD image (H rows, W columns).  Only CCDs with masked cells are listed.
  image FOCALPLANE: the same cells for the whole focal plane, for looking at (1 = masked, 0 = not, -1 = no CCD).
The brick reader (legacypipe/lsstcam.py) gives these pixels zero weight.  The PSF fitter uses them: a gradient this faint does not matter for its stars.
FORWARD_STRAY_MASK=0 in the environment: no mask is used.

usage: python -m legacypipe.forward.stray_light VISIT [VISIT ...] [--write [--accept]] [--nproc 8]     look for streaks; --write makes the mask files, --accept also
                                                                                             for lines along the CCD rows or columns
       python -m legacypipe.forward.stray_light --reference NPZ                              reference maps from the sky maps of many visits"""
import os, sys, io, argparse, numpy as np
from legacypipe.forward import fppaths
NC = 32; LMIN, LMAX = 19., 27.          # cells per CCD and side; distances of a source [deg] at which streaks are possible (19.8 to 26 in the ray trace of the paper)
RAFT = ['R01', 'R02', 'R03', 'R10', 'R11', 'R12', 'R13', 'R14', 'R20', 'R21', 'R22', 'R23', 'R24', 'R30', 'R31', 'R32', 'R33', 'R34', 'R41', 'R42', 'R43']
NAMES = ['%s_S%d%d' % (r, a, b) for r in RAFT for a in range(3) for b in range(3)]; NUM = {n: i for i, n in enumerate(NAMES)}
SIZE = 15 * (NC + 1) + 12
# stars brighter than magnitude 2.05 (V): RA, Dec [deg], V
STARS = dict(Sirius=(101.287, -16.716, -1.46), Canopus=(95.988, -52.696, -.74), alphaCen=(219.90, -60.834, -.27), Arcturus=(213.915, 19.182, -.05), Vega=(279.235, 38.784, .03), Capella=(79.172, 45.998, .08), Rigel=(78.634, -8.202, .13),
    Procyon=(114.825, 5.225, .34), Betelgeuse=(88.793, 7.407, .5), Achernar=(24.429, -57.237, .46), Hadar=(210.956, -60.373, .61), Altair=(297.696, 8.868, .76), Acrux=(186.650, -63.099, .76), Aldebaran=(68.980, 16.509, .86), Spica=(201.298, -11.161, .97),
    Antares=(247.352, -26.432, 1.06), Pollux=(116.329, 28.026, 1.14), Fomalhaut=(344.413, -29.622, 1.16), Mimosa=(191.930, -59.689, 1.25), Regulus=(152.093, 11.967, 1.35), Adhara=(104.656, -28.972, 1.5), Shaula=(263.402, -37.104, 1.62),
    Gacrux=(187.791, -57.113, 1.64), Castor=(113.650, 31.888, 1.58), Bellatrix=(81.283, 6.350, 1.64), Elnath=(81.573, 28.608, 1.65), Miaplacidus=(138.300, -69.717, 1.68), Alnilam=(84.053, -1.202, 1.69), Alnair=(332.058, -46.961, 1.74), Alnitak=(85.190, -1.943, 1.77),
    gammaVel=(122.383, -47.337, 1.8), Wezen=(107.098, -26.393, 1.83), KausAustralis=(276.043, -34.385, 1.85), Sargas=(264.330, -42.998, 1.87), Avior=(125.628, -59.510, 1.86), Alhena=(99.428, 16.399, 1.93), Peacock=(306.412, -56.735, 1.94), Atria=(252.166, -69.028, 1.92),
    deltaVel=(131.176, -54.709, 1.96), Mirzam=(95.675, -17.956, 1.98), Alphard=(141.897, -8.659, 1.98), Hamal=(31.793, 23.462, 2.0), Diphda=(10.897, -17.987, 2.04), Nunki=(283.816, -26.297, 2.05))
PLANETS = ('moon', 'venus', 'jupiter', 'mars', 'saturn', 'mercury')

# ---------------------------------------------------------------- mask files (read by the brick reader)
_C = {}
def directory(write=False): return os.path.join(fppaths.data_dir(write=write), 'lsstcam', 'dp2', 'stray_light')
def mask_file(visit, write=False): return '%s/%d/stray-%d.fits' % (directory(write), int(visit) // 100000, int(visit))
def cells(visit):
    """{CCD name: 32 x 32 bool} of the visit; {} without a mask file"""
    visit = int(visit)
    if os.environ.get('FORWARD_STRAY_MASK', '1') == '0': return {}
    if visit not in _C:
        fn = mask_file(visit); d = {}
        if os.path.exists(fn):
            from astropy.io import fits
            with fits.open(fn) as F: d = {str(n).strip(): np.array(m, bool) for n, m in zip(F['CCDS'].data['ccdname'], F['CCDS'].data['mask'])}
        _C[visit] = d
    return _C[visit]
def pixel_mask(visit, ccdname, height, width, slc=None):
    """Masked pixels of a CCD image (bool, or of its part slc = (rows, columns)); None if there are none"""
    m = cells(visit).get(str(ccdname).strip())
    if m is None or not m.any(): return None
    iy, ix = np.arange(height) * NC // height, np.arange(width) * NC // width
    if slc is not None: iy, ix = iy[slc[0]], ix[slc[1]]
    return m[np.ix_(iy, ix)]

# ---------------------------------------------------------------- sky map of a visit
class _Part(io.RawIOBase):
    """a part of an open file (a member of a stored zip) as a file"""
    def __init__(s, f, o, n): s.f, s.o, s.n, s.p = f, int(o), int(n), 0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, p, w=0): p = int(p); s.p = p if w == 0 else (s.p + p if w == 1 else s.n + p); return s.p
    def read(s, n=-1): n = int(n); n = s.n - s.p if n < 0 or s.p + n > s.n else n; s.f.seek(s.o + s.p); d = s.f.read(n); s.p += len(d); return d
def _ccd(a):
    from astropy.io import fits; from scipy.ndimage import map_coordinates
    zfn, name, off, size = a; im = np.full((NC, NC), np.nan, np.float32)
    try:
        import warnings; warnings.simplefilter('ignore')
        with open(zfn, 'rb') as f:
            F = fits.open(_Part(f, off, size), lazy_load_hdus=True, memmap=False); S = F['IMAGE'].section; H, W = F['IMAGE'].shape; e = np.arange(NC + 1) * W // NC
            for r in range(NC): y = int((r + .5) * H / NC) - 2; v = S[y:y + 4, :]; im[r] = [np.nanmedian(v[:, e[k]:e[k + 1]]) for k in range(NC)]
            t = np.zeros((NC, NC))
            for h in F:
                if h.name.startswith('BACKGROUNDS'): q = np.asarray(h.data, float); q = np.where(np.isfinite(q), q, np.nanmedian(q)); g = [(np.arange(NC) + .5) / NC * n - .5 for n in q.shape]; t += map_coordinates(q, np.meshgrid(*g, indexing='ij'), order=1, mode='nearest')
        return name, im + t
    except Exception as ex: print('stray_light: %s not read (%r)' % (name, ex), flush=True); return name, im
def sky_map(visit, nproc=8):
    """dict(band, ra, dec [deg], mjd, sky: 189 x 32 x 32 [nJy per pixel])"""
    from legacypipe.forward import rubin_svi; import multiprocessing as mp
    z = fppaths.rubin_visit_zip(visit); M = [m for m in fppaths.rubin_members(z) if m[1] in NUM]
    with open(z, 'rb') as f: h0, h, meta = rubin_svi.read_meta(f, M[0][2])
    ra, dec, mjd = _pointing(meta); S = np.full((189, NC, NC), np.nan, np.float32)
    with mp.get_context('fork').Pool(nproc) as p:
        for name, a in p.imap_unordered(_ccd, [(z, d, o, n) for _, d, o, n in M], chunksize=4): S[NUM[name]] = a
    return dict(visit=int(visit), band=str(meta['band']), ra=ra, dec=dec, mjd=mjd, sky=S)
def _pointing(meta):
    o = meta['obs_info']; r = o['tracking_radec']; b = o['datetime_begin']
    from astropy.time import Time; import re
    v = [float(x) for x in re.findall(r'-?\d+\.\d+(?:[eE][-+]?\d+)?', str(r))]; t = b if not isinstance(b, (list, tuple)) else b[0]
    try: mjd = float(Time(float(t) + (float(b[1]) if isinstance(b, (list, tuple)) else 0.), format='jd').mjd) if not isinstance(t, str) else float(Time(t).mjd)
    except Exception: mjd = float('nan')
    return v[0], v[1], mjd
def sources(ra, dec, mjd, lo=LMIN, hi=LMAX):
    """[(name, distance [deg], V)] of the planets, the Moon and stars brighter than V = 2.05 between lo and hi deg from the field center, nearest to 21 deg first"""
    from astropy.coordinates import SkyCoord, EarthLocation, get_body; from astropy.time import Time; from astropy.utils import iers; import astropy.units as u, warnings
    c = SkyCoord(ra * u.deg, dec * u.deg); out = [(k, float(c.separation(SkyCoord(a * u.deg, d * u.deg)).deg), m) for k, (a, d, m) in STARS.items()]
    if np.isfinite(mjd):
        with iers.conf.set_temp('auto_download', False), warnings.catch_warnings():
            warnings.simplefilter('ignore'); loc = EarthLocation.from_geodetic(-70.7494 * u.deg, -30.2446 * u.deg, 2663 * u.m); t = Time(mjd, format='mjd')
            for b in PLANETS: q = get_body(b, t, loc); out.append((b, float(c.separation(SkyCoord(q.ra, q.dec)).deg), dict(moon=-12., venus=-4., jupiter=-2.2, mars=1., saturn=.8, mercury=0.)[b]))
    return sorted([o for o in out if lo <= o[1] <= hi], key=lambda o: abs(o[1] - 21.))

# ---------------------------------------------------------------- lines
def mosaic(z):
    """189 x 32 x 32 -> focal plane (gaps between CCDs 1 cell, between rafts 4)"""
    o = np.full((SIZE, SIZE), np.nan, np.float32)
    for n, i in NUM.items(): y, x = _corner(n); o[y:y + NC, x:x + NC] = z[i]
    return o
def _corner(n): ry, rx, sy, sx = int(n[1]), int(n[2]), int(n[5]), int(n[6]); return ry * (3 * (NC + 1) + 3) + sy * (NC + 1), rx * (3 * (NC + 1) + 3) + sx * (NC + 1)
_yy, _xx = np.mgrid[:SIZE, :SIZE]; RAD = np.hypot(_yy - (SIZE - 1) / 2., _xx - (SIZE - 1) / 2.) / ((SIZE - 1) / 2.)
def _mad(v): return 1.483 * np.median(np.abs(v - np.median(v)))
def structure(sky, ref):
    """(sky / reference - 1 without stars and without structure wider than about 6 cells, valid cells)"""
    from scipy.ndimage import median_filter, gaussian_filter
    r = sky / np.nanmedian(sky) / ref - 1.; q = np.stack([median_filter(np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 0), 3, mode='nearest') for a in r]); q[~np.isfinite(r).any((1, 2))] = np.nan
    z = mosaic(q); ok = np.isfinite(z); z = np.where(ok, z - np.median(z[ok]), 0); s = _mad(z[ok]); z = np.clip(z, -6 * s, 6 * s); w = gaussian_filter(ok.astype(np.float32), 6); return np.where(ok, z - gaussian_filter(z, 6) / np.maximum(w, .05), 0).astype(np.float32), ok
def _angle(a):
    from scipy.ndimage import rotate, uniform_filter1d
    z, w0, t = a; r = rotate(z, t, reshape=False, order=1); w = rotate(w0, t, reshape=False, order=1); f_ = lambda q: uniform_filter1d(uniform_filter1d(q, 24, axis=0), 2, axis=1); n = f_(w); f = np.where(n > .6, f_(r) / np.maximum(n, .6), 0); return rotate(f / _mad(f[n > .6]), -t, reshape=False, order=1), t
def ridges(h, ok, noise, nproc=8):
    """(signal of the best line through each cell in units of its scatter, its angle [deg]: 0 along the columns, 90 along the rows)"""
    import multiprocessing as mp
    noise = np.where(ok, mosaic(noise), 1.); z = np.clip(h / (noise * _mad(h[ok])), -4, 4).astype(np.float32); T = np.zeros(h.shape, np.float32); A = T.copy(); J = [(z, ok.astype(np.float32), a) for a in np.arange(0., 180., 4.)]
    if nproc > 1:
        with mp.get_context('fork').Pool(nproc) as p: R = p.map(_angle, J, chunksize=2)
    else: R = [_angle(j) for j in J]
    for b, a in R: g = b > T; T[g] = b[g]; A[g] = a
    return T * ok, A
def lines(T, A, limit=5., nmin=30, length=25, coherence=.9, elongation=40., radius=.92, region=None):
    """Long thin groups of cells with a signal above limit whose lines agree in direction: list of dict(signal, length [cells], angle [deg], x, y [deg from the center of the field, along the CCD rows and columns], cells), strongest first"""
    from scipy.ndimage import label
    t = np.where(region, T, 0) if region is not None else T; l, n = label(t > limit, np.ones((3, 3))); out = []
    if n == 0: return out
    from scipy.ndimage import find_objects
    for j, s in enumerate(find_objects(l), 1):
        m = l[s] == j
        if m.sum() < nmin: continue
        w = T[s][m]; q = (w * np.exp(2j * np.radians(A[s][m]))).sum() / w.sum(); y, x = _yy[s][m], _xx[s][m]; e = np.linalg.eigvalsh(np.cov(np.stack([x, y]))); L = float(np.hypot(np.ptp(x), np.ptp(y)))
        if L < length or abs(q) < coherence or e[1] < elongation * max(e[0], 1e-6) or (region is None and np.median(RAD[s][m]) > radius): continue
        c = (SIZE - 1) / 2.; out.append(dict(signal=float(w.max()), length=L, angle=float(np.degrees(.5 * np.angle(q)) % 180.), x=float((x.mean() - c) * .00705), y=float((y.mean() - c) * .00705), cells=(y, x)))
    return sorted(out, key=lambda o: -o['signal'])
def build_mask(T, A, L, spread=22., low=3.2, near=26, grow=4, close=9, region=None):
    """Cells around the streak that contains the lines L: also its fainter bars (signal above low, direction within spread deg of one of the lines, no farther than near cells from it), the space between bars, and a margin of grow cells"""
    from scipy.ndimage import label, binary_dilation, distance_transform_edt, find_objects
    d = lambda a, b: np.abs((a - b + 90.) % 180. - 90.); m = np.zeros(T.shape, bool)
    for o in L: m[o['cells']] = True
    k = np.min([d(A, o['angle']) for o in L], 0) < spread; l, n = label((T > low) & k & (region if region is not None else RAD < 1.01), np.ones((3, 3))); G = []
    for j, s in enumerate(find_objects(l), 1):
        q = l[s] == j
        if q.sum() < 16: continue
        y, x = _yy[s][q], _xx[s][q]; e = np.linalg.eigvalsh(np.cov(np.stack([x, y])))
        if np.hypot(np.ptp(x), np.ptp(y)) >= 14 and e[1] > 8 * max(e[0], 1e-6): G.append((y, x))
    for _ in range(6):               # bar by bar outwards
        D = distance_transform_edt(~m); add = [g for g in G if D[g].min() < near and not m[g].all()]
        if not add: break
        for g in add: m[g] = True
    disc = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r + .3
    P = np.pad(m, close); P = binary_dilation(P, disc(close)); P = distance_transform_edt(P) > close; m = binary_dilation(m | P[close:-close, close:-close], disc(grow)); l, n = label(m, np.ones((3, 3)))
    for j, s in enumerate(find_objects(l), 1):               # small patches apart from the streak are noise
        q = l[s] == j
        if np.hypot(*q.shape) < 45 and not any((l[o['cells']] == j).any() for o in L): m[s] &= ~q
    return m
def reference(band, sky=None):
    """(reference map, noise map, name): of the two periods of the reference file the one closer to the sky map"""
    from astropy.io import fits
    fn = fppaths.static('lsst', 'stray_light', 'sky-%s.fits' % band)
    with fits.open(fn) as F: R = {k: (np.array(F['REF_' + k].data, np.float32), np.array(F['NOISE_' + k].data, np.float32)) for k in ('EARLY', 'LATE') if 'REF_' + k in F}
    if sky is None: return R
    n = sky / np.nanmedian(sky); q = {}
    for k, (r, _) in R.items(): v = n / r - 1.; q[k] = np.nanmedian(np.abs(v - np.nanmedian(v, (1, 2))[:, None, None]))
    k = min(q, key=q.get); return R[k][0], R[k][1], k
def look(visit, nproc=8, region=None, M=None):
    """dict: band, sources (at 19 to 27 deg), lines, T, A, ok, h of a visit"""
    M = sky_map(visit, nproc) if M is None else M; r, n, k = reference(M['band'], M['sky']); h, ok = structure(M['sky'], r); T, A = ridges(h, ok, n, nproc); return dict(M, sources=sources(M['ra'], M['dec'], M['mjd']), lines=lines(T, A, region=region), T=T, A=A, ok=ok, h=h * np.nanmedian(M['sky']), period=k)
def verdict(R):
    """(what, text): what = streak: a line with a source at the right distance; look: the same, but only lines within 4.5 deg of the CCD rows or columns, where the background model leaves
    lines too, so a person has to look; line: no such source, probably a satellite; possible: such a source, no line; - nothing"""
    s = ', '.join('%s %.1f' % (o[0], o[1]) for o in R['sources'][:3]); L = R['lines']; F = [o for o in L if min(o['angle'] % 90., 90. - o['angle'] % 90.) > 4.5]; n = '%d line%s' % (len(L), 's' if len(L) > 1 else '')
    if F and s: return 'streak', 'streak of stray light: signal %.0f, %s, source %s deg' % (L[0]['signal'], n, s)
    if L and s: return 'look', 'perhaps a streak of stray light, look at it (along the CCDs): signal %.0f, %s, source %s deg' % (L[0]['signal'], n, s)
    if F: return 'line', 'line (satellite?): signal %.0f at %.1f %.1f deg' % (F[0]['signal'], F[0]['x'], F[0]['y'])
    return ('possible', 'source %s deg: streaks possible, no line found' % s) if s else ('-', '')
def write_mask(visit, band, m, src, how, overwrite=False):
    """The mask file of a visit from a focal-plane mask m; returns (file, masked share of the CCD area)"""
    from astropy.io import fits; import datetime
    fn = mask_file(visit, True)
    if os.path.exists(fn) and not overwrite: return fn, None
    n = []; a = []; P = np.full((SIZE, SIZE), -1, np.int16)
    for c in NAMES:
        y, x = _corner(c); q = m[y:y + NC, x:x + NC]; P[y:y + NC, x:x + NC] = q
        if q.any(): n.append(c); a.append(q.astype(np.uint8))
    h = fits.Header(); h['VISIT'] = (int(visit), 'LSSTCam visit'); h['BAND'] = band; h['SOURCE'] = (src[:60], 'bright sources, distance [deg]'); h['HOW'] = (how[:60], 'how the mask was made'); h['MASKFRAC'] = (round(float((P == 1).sum() / (189. * NC * NC)), 4), 'masked share of the CCD area'); h['NCELL'] = (NC, 'cells per CCD and side')
    h['CREATED'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'); h['COMMENT'] = 'Streaks of stray light (arXiv 2606.31939).  Table CCDS: mask[j,i] = 1: pixels y from j H/32'; h['COMMENT'] = 'to (j+1) H/32, x from i W/32 to (i+1) W/32 of the CCD image (H rows, W columns) are not to be used.'
    T = fits.BinTableHDU.from_columns([fits.Column('ccdname', '7A', array=np.array(n)), fits.Column('mask', '%dB' % (NC * NC), dim='(%d,%d)' % (NC, NC), array=np.array(a, np.uint8).reshape(len(n), NC, NC))], name='CCDS')
    fppaths.makedirs(os.path.dirname(fn)); fits.HDUList([fits.PrimaryHDU(header=h), T, fits.CompImageHDU(P, name='FOCALPLANE')]).writeto(fn + '.part', overwrite=True, checksum=True); os.chmod(fn + '.part', 0o640); os.replace(fn + '.part', fn); _C.pop(int(visit), None); return fn, h['MASKFRAC']
def make_reference(npz):
    """Reference and noise maps from the sky maps of many visits (npz: visit, band, image, bg)"""
    from astropy.io import fits; from scipy.ndimage import gaussian_filter; from multiprocessing import get_context
    Q = np.load(npz); vis, band = Q['visit'], Q['band']; S = (Q['image'] + Q['bg']).astype(np.float32); late = vis > 2025061500000; d = fppaths.makedirs(os.path.join(fppaths.calib_dir(), 'lsstcam', 'static', 'stray_light'))
    for b in 'ugrizy':
        H = [fits.PrimaryHDU()]; H[0].header['BAND'] = b; H[0].header['COMMENT'] = 'LSSTCam sky maps, 189 CCDs (order of the detector numbers) x 32 x 32 cells: REF = median over the visits of'; H[0].header['COMMENT'] = 'sky / its median (flat field, vignetting); NOISE = scatter of the fine structure per cell over that of the'; H[0].header['COMMENT'] = 'visit.  EARLY: visits before 2025-06-15, LATE: after.  Used by legacypipe.forward.stray_light.'
        for k, g in (('EARLY', ~late), ('LATE', late)):
            i = np.flatnonzero((band == b) & g)
            if len(i) < 5: continue
            r = np.nanmedian(np.stack([S[j] / np.nanmedian(S[j]) for j in i]), 0)
            with get_context('fork').Pool(8) as p: h = p.starmap(structure, [(S[j], r) for j in i])
            c = 1.483 * np.median(np.abs(np.stack([q / _mad(q[o]) for q, o in h])), 0); c = np.maximum(gaussian_filter(c, 1.5), .8); c3 = np.stack([c[y:y + NC, x:x + NC] for y, x in map(_corner, NAMES)])
            for n, a in (('REF_', r), ('NOISE_', c3)): e = fits.ImageHDU(np.asarray(a, np.float32), name=n + k); e.header['NVISIT'] = (len(i), 'number of visits'); H.append(e)
        fn = '%s/sky-%s.fits' % (d, b); fits.HDUList(H).writeto(fn + '.part', overwrite=True); os.chmod(fn + '.part', 0o640); os.replace(fn + '.part', fn); print(fn, [e.name + ' %d' % e.header['NVISIT'] for e in H[1::2]], flush=True)
def main():
    p = argparse.ArgumentParser(); p.add_argument('visits', nargs='*', type=int); p.add_argument('--write', action='store_true'); p.add_argument('--overwrite', action='store_true'); p.add_argument('--accept', action='store_true', help='masks also for lines along the CCDs, after looking at them'); p.add_argument('--nproc', type=int, default=8); p.add_argument('--reference'); a = p.parse_args(); os.umask(0o027)
    if a.reference: return make_reference(a.reference)
    for v in a.visits:
        R = look(v, a.nproc); w, t = verdict(R); print('%d %s %s' % (v, R['band'], t or 'nothing found'), end='')
        if (w == 'streak' or (w == 'look' and a.accept)) and a.write: fn, f = write_mask(v, R['band'], build_mask(R['T'], R['A'], R['lines']) & R['ok'], ', '.join('%s %.1f' % (o[0], o[1]) for o in R['sources'][:3]), 'automatic', a.overwrite); print(' -> %s%s' % (fn, '' if f is None else ', %.1f%% of the area' % (100 * f)), end='')
        print(flush=True)
if __name__ == '__main__': main()
