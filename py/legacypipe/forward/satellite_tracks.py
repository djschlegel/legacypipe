"""Tracks of satellites (and other moving objects) in LSSTCam visits: find them over the whole focal plane, fit them, mask them.

1. Cells of 8 x 8 pixels on every CCD, in units of the pixel noise.  Two versions: without the pixels of detected sources (for faint tracks), and with all pixels
   but each cell limited to +-3 sigma (for tracks bright enough to be detected themselves).
2. Sums along all lines of every CCD (720 angles), without the mean of the neighboring lines.
3. The CCD sums are added along the lines of the whole focal plane (positions of the CCDs from our static astrometric solution); a CCD counts with at most
   +-5 sigma, so that no single CCD makes a track.  Tracks too short for that are looked for CCD by CCD.
4. A track found is fitted on the pixels: center of the light in pieces along the track, a smooth curve through them, the profile across it, where it begins and ends.
   It is taken out and the search goes on until nothing is left above the limits.
5. Mask: every pixel closer to the curve than the distance at which the light of the track falls below a tenth of the noise of a pixel, on every CCD
   that the curve touches, a corner included.  Bit SATELLITE_TRACK of pixel_masks.py.
A great circle is a straight line in the coordinates used (tangent plane)."""
import os, sys, ctypes, time, argparse, numpy as np
from legacypipe.forward import fppaths
from legacypipe.forward.stray_light import _Part, NAMES, NUM
B = 8; CH, CW = 501, 512; NT = 720; NR = 740; DT = np.pi / NT; CORE, FAR = 9, 40; WID = np.array([1, 2, 4, 8], np.int32)
DTG = np.radians(.02); NTG = 9000; DR = 1.6; NRG = 8600; R0 = -DR * (NRG // 2)
CLIP = ((3., 7.), (6., 10.)); LIM_CCD = 11.; AXIS = .75; SC = .2      # limits: (largest signal of one CCD, least signal of the sum); least signal on a single CCD;
# faint lines within AXIS deg of the CCD rows or columns are steps at the borders of CCDs and amplifiers (in 251 visits there were 15 times more of them than in other directions)
_p = lambda a: ctypes.c_void_p(a.__array_interface__['data'][0]); _i, _f, _d = ctypes.c_int, ctypes.c_float, ctypes.c_double
LIB = ctypes.CDLL(os.environ.get('ST_LIB', os.path.join(os.path.dirname(os.path.abspath(__file__)), '_st.so')))

# ------------------------------------------------------------------ images and geometry
INJECT = None
def own_flags(im, sg):
    """(pixels to leave out, pixels of sources) found on the image itself; Rubin's mask is not used.  Left out: no value, the edge (10 pixels), columns and rows that
    differ from their neighbors over half a CCD, and bright compact sources (stars with their halos and spikes; a bright track is long and thin and stays)."""
    from scipy.ndimage import gaussian_filter, label, find_objects, binary_dilation, median_filter
    H, W = im.shape; bad = ~np.isfinite(im); bad[:10] = bad[-10:] = True; bad[:, :10] = bad[:, -10:] = True; z = np.where(np.isfinite(im), im, 0)
    for r in (slice(10, H // 2), slice(H // 2, H - 10)):                    # columns, for each half of the CCD
        c = np.median(z[r][::3], 0); d = c - median_filter(c, 41, mode='nearest'); q = np.abs(d) > max(5 * 1.4826 * np.median(np.abs(d)), .12 * sg); q = q | np.roll(q, 1) | np.roll(q, -1); bad[r] |= q[None]
    c = np.median(z[:, ::3], 1); d = c - median_filter(c, 41, mode='nearest'); q = np.abs(d) > max(5 * 1.4826 * np.median(np.abs(d)), .12 * sg); bad |= (q | np.roll(q, 1) | np.roll(q, -1))[:, None]
    z = np.where(bad, 0, z)
    h, w = H // 4, W // 4; b = np.clip(z[:h * 4, :w * 4], -20 * sg, 1e4 * sg).reshape(h, 4, w, 4).mean((1, 3)); g = gaussian_filter(np.clip(b, -5 * sg, 400 * sg), 1.); s1 = 1.4826 * np.median(np.abs(g[::3, ::3])); l, n = label(g > 3.5 * s1); det = l > 0; star = np.zeros((h, w), bool)
    for j, o in enumerate(find_objects(l), 1):
        m = l[o] == j; k = m.sum()
        if k < 60 or b[o][m].max() < 40 * sg: continue
        y, x = np.where(m & (b[o] > .5 * sg)); 
        if len(y) < 20: continue
        e = np.linalg.eigvalsh(np.cov(np.stack([x, y])) + .1 * np.eye(2))
        if np.sqrt(e[1] / e[0]) > 5 and np.sqrt(e[1]) > 40: continue        # long and thin: may be a track
        R = int(1.3 * np.sqrt(k / np.pi)) + 6; f = b[o] * m; cy, cx = [int(v) for v in np.array(np.unravel_index(np.argmax(f), f.shape)) + (o[0].start, o[1].start)]; y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, h), max(cx - R, 0), min(cx + R + 1, w); yy, xx = np.ogrid[y0:y1, x0:x1]; star[y0:y1, x0:x1] |= (yy - cy) ** 2 + (xx - cx) ** 2 <= R * R; star[o] |= m
    det = binary_dilation(det, iterations=2); up = lambda q: np.pad(np.repeat(np.repeat(q, 4, 0), 4, 1), ((0, H - 4 * h), (0, W - 4 * w)), mode='edge'); bad |= up(star); return bad, up(det)
def read_ccd(z, m):
    """(image minus sky [nJy], pixels to leave out, pixels of sources, noise of a pixel), from the image alone"""
    from astropy.io import fits; import warnings
    with warnings.catch_warnings(), open(z, 'rb') as f: warnings.simplefilter('ignore'); im = np.asarray(fits.open(_Part(f, m[2], m[3]), memmap=False)['IMAGE'].data, np.float32)
    g = im[::5, ::5]; g = g[np.isfinite(g)]; s = np.median(g); d = 1.4826 * np.median(np.abs(g - s)); g = g[np.abs(g - s) < 3 * d]; s = np.median(g); sg = float(1.4826 * np.median(np.abs(g - s))); im = im - s
    if INJECT is not None: im = im + INJECT(m[1], im.shape)          # artificial tracks, for tests
    bad, det = own_flags(im, sg); return np.where(bad, 0, np.nan_to_num(im)), bad, det, sg
class Geometry(object):
    """focal-plane coordinates [arcsec] of the pixels of a visit's CCDs"""
    def __init__(s, band):
        from legacypipe.forward.fp_static import StaticModel
        s.m = StaticModel(fppaths.static('lsst', 'distortion', 'distortion-%s.fits' % band)); s.c = {}; s.shape = {}; s.grid = {}
    def add(s, name, H, W):
        x, y = .5 * (W - 1), .5 * (H - 1); s.shape[name] = (H, W); k = s.m.ix[name]
        if not s.m.used[k]: s.c[name] = None; return
        f = lambda a, b: s.m.focal(k, a, b, usemap=False); e = 800.; s.c[name] = (f(x, y), np.stack([(f(x + e, y) - f(x - e, y)) / (2 * e), (f(x, y + e) - f(x, y - e)) / (2 * e)], 1))
    def focal(s, name, x, y): return s.m.focal(s.m.ix[name], x, y, usemap=False)
    def pixel(s, name, f):
        (c, M), (H, W) = s.c[name], s.shape[name]; I = np.linalg.inv(M); p0 = np.array([.5 * (W - 1), .5 * (H - 1)]); p = p0 + (f - c) @ I.T
        for _ in range(3): p = p + (f - s.focal(name, p[..., 0], p[..., 1])) @ I.T
        return p
    def tables(s, nT=NTG):
        """for st_global: row, sign, offset and scale of every angle and CCD (order NAMES)"""
        T = np.arange(nT) * DTG; it = np.zeros((nT, 189), np.int32); sg = np.ones((nT, 189), np.float32); off = np.zeros((nT, 189), np.float32); sc = np.ones((nT, 189), np.float32); n = np.stack([np.cos(T), np.sin(T)], 1)
        for i, a in enumerate(NAMES):
            if s.c.get(a) is None: continue
            c, M = s.c[a]; H, W = s.shape[a]; cc = c - M @ np.array([.5 * (W - 1) - .5 * (B * CW - 1), .5 * (H - 1) - .5 * (B * CH - 1)])      # the center of the array of cells
            v = n @ M; k = np.hypot(v[:, 0], v[:, 1]); t = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi); g = t >= np.pi; t = np.where(g, t - np.pi, t); j = np.rint(t / DT).astype(int); g ^= j >= NT; j %= NT
            it[:, i] = j; sg[:, i] = np.where(g, -1, 1); off[:, i] = n @ cc; sc[:, i] = 1. / (k * B)
        return it, sg, off, sc
def _flat(a, n, clip):
    """the cells without their local sky (Gaussian of 14 cells), limited to +-clip noise"""
    from scipy.ndimage import gaussian_filter
    q = np.sqrt(np.maximum(n, 1)); a = np.clip(a / q, -clip, clip) * q
    for _ in range(2): b = gaussian_filter(a, 14) / np.maximum(gaussian_filter(n, 14), 2.); a = np.clip((a - b * n) / q, -clip, clip) * q
    return a
def cells(im, use, sg):
    H, W = im.shape; h, w = min(H // B, CH), min(W // B, CW); a = np.zeros((CH, CW), np.float32); n = a.copy(); r = lambda q: q[:h * B, :w * B].reshape(h, B, w, B).sum((1, 3), dtype=np.float32)
    a[:h, :w] = r(np.where(use, im, 0)) / sg; n[:h, :w] = r(use); return a, n

# ------------------------------------------------------------------ search
S = {}                       # shared arrays: a, n [2, 189, CH, CW]; d, v [189, NT, NR]
def _shared(shape):
    import multiprocessing as mp; b = mp.RawArray(ctypes.c_float, int(np.prod(shape))); return np.frombuffer(b, np.float32).reshape(shape)
def _load(m):
    try: im, bad, det, sg = read_ccd(S['zip'], m)
    except Exception as e: return m[1], None, repr(e)
    i = NUM[m[1]]; a, n = cells(im, ~bad & ~det, sg); a[n < 16] = 0; n[n < 16] = 0; S['r'][0, i] = a; S['n'][0, i] = n; S['a'][0, i] = _flat(a, n, 5)
    a, n = cells(im, ~bad, sg); a[n < 16] = 0; n[n < 16] = 0; S['r'][1, i] = a; S['n'][1, i] = n; S['a'][1, i] = _flat(a, n, 3); return m[1], im.shape, sg
def _lines(j):
    e, i, sign, again = j; n = S['n'][e, i]
    if again: S['a'][e, i] = _flat(S['r'][e, i], n, 3 if e else 5)          # the sky without what was taken out
    a = S['a'][e, i] * np.float32(sign); d, v = S['d'][i], S['v'][i]
    if not n.any(): d[:] = 0; v[:] = 0; return i, 0., None
    a = np.ascontiguousarray(a); LIB.st_radon(_p(a), _p(n), _i(CH), _i(CW), _i(NT), _d(DT), _i(NR), _i(CORE), _i(FAR), _p(d), _p(v))
    g = v > 64 * 100; k = 1.4826 * np.median(np.abs(d[g][::5] / np.sqrt(v[g][::5]))); o = np.zeros(4, np.float32); LIB.st_best(_p(d), _p(v), _f(k), _i(NT), _i(NR), _p(WID), _i(len(WID)), _i(6), _f(64 * 60.), _p(o)); return i, float(k), o.copy()
def _all(j):
    LIB.st_global(_p(S['d']), _p(S['v']), _p(S['k']), _i(189), _i(NT), _i(NR), _i(j[0]), _i(j[1]), _p(S['it']), _p(S['sg']), _p(S['off']), _p(S['sc']), _d(R0), _d(DR), _i(NRG), _p(WID), _i(len(WID)), _f(j[2]), _f(64 * 25.), _p(S['out'])); return 0
class Visit(object):
    """The cells of a visit in shared memory, and the search"""
    def __init__(s, visit, nproc=8, members=None):
        import multiprocessing as mp; from legacypipe.forward import rubin_svi
        s.visit = int(visit); s.zip = fppaths.rubin_visit_zip(visit); s.M = {m[1]: m for m in fppaths.rubin_members(s.zip) if m[1] in NUM}; s.nproc = nproc
        with open(s.zip, 'rb') as f: s.meta = rubin_svi.read_meta(f, next(iter(s.M.values()))[2])[2]
        s.band = str(s.meta['band']); s.geo = Geometry(s.band); S.update(zip=s.zip, a=_shared((2, 189, CH, CW)), r=_shared((2, 189, CH, CW)), n=_shared((2, 189, CH, CW)), d=_shared((189, NT, NR)), v=_shared((189, NT, NR)), k=_shared((189,)), out=_shared((NTG, 4))); s.noise = {}; s.k = np.zeros((2, 189)); s.best = {}
        with mp.get_context('fork').Pool(nproc) as p:
            for n, sh, g in p.imap_unordered(_load, list(s.M.values()), chunksize=2):
                if sh is None: print('satellite_tracks: %s not read (%s)' % (n, g), flush=True); continue
                s.noise[n] = g; s.geo.add(n, *sh)
        for k, a in zip(('it', 'sg', 'off', 'sc'), s.geo.tables()): S[k] = a
        s.have = [NUM[n] for n in s.noise if s.geo.c.get(n) is not None]
    def pool(s): import multiprocessing as mp; return mp.get_context('fork').Pool(s.nproc)
    def lines(s, e, which=None, sign=1):
        k = S['k']
        if which is None: k[:] = 0; s.best = {}
        with s.pool() as p:
            for i, q, o in p.imap_unordered(_lines, [(e, i, sign, which is not None or getattr(s, 'again', False)) for i in (s.have if which is None else which)], chunksize=2): k[i] = q; s.best[i] = o
    def top(s):
        """(signal, angle [rad], distance [arcsec], width) of the best line of the focal plane, signal 0 if none is above the limits; the signals reached are in s.reached"""
        s.reached = []; best = (0., 0., 0., 0, 0.)
        with s.pool() as p:
            for clip, lim in CLIP:
                p.map(_all, [(i, min(i + 300, NTG), clip) for i in range(0, NTG, 300)], chunksize=1); o = S['out']; i = int(np.argmax(o[:, 0])); s.reached.append(float(o[i, 0]))
                if o[i, 0] / lim > max(best[4], 1.): best = (float(o[i, 0]), i * DTG, R0 + DR * float(o[i, 1]), int(o[i, 2]), float(o[i, 0]) / lim)
        return best[:4]
    def single(s):
        """the best line of a single CCD: (signal, angle, distance, width, CCD)"""
        q = [(float(o[0]), i) for i, o in s.best.items() if o is not None]
        if not q: return 0., 0., 0., 0, ''
        z, i = max(q); o = s.best[i]; name = NAMES[i]; c, M = s.geo.c[name]; H, W = s.geo.shape[name]; t = o[1] * DT; I = np.linalg.inv(M); n = np.array([np.cos(t), np.sin(t)]) @ I; L = np.hypot(*n); n /= L
        p = np.array([.5 * (B * CW - 1), .5 * (B * CH - 1)]) + (o[2] - NR // 2) * B * np.array([np.cos(t), np.sin(t)]); f = c + M @ (p - np.array([.5 * (W - 1), .5 * (H - 1)])); T = np.arctan2(n[1], n[0]); r = f @ n
        if T < 0: T += np.pi; r = -r
        if T >= np.pi: T -= np.pi; r = -r
        return z, T, r, int(o[3]), name
    def crossed(s, T, r, hw=0., s0=-1e9, s1=1e9, curve=None):
        """{CCD: pixels of the line on it} of the CCDs with an image that the line touches (within hw arcsec)"""
        a = np.arange(-6800., 6800., 1.); a = a[(a >= s0) & (a <= s1)]; n = np.array([np.cos(T), np.sin(T)]); u = np.array([-n[1], n[0]]); out = {}
        q = r + (curve(a) if curve is not None else 0.); pts = q[:, None] * n + a[:, None] * u if np.ndim(q) else q * n + a[:, None] * u
        for i in s.have:
            nm = NAMES[i]; c, M = s.geo.c[nm]; H, W = s.geo.shape[nm]; g = np.abs((pts - c) @ np.linalg.inv(M).T); e = hw / SC + 12; k = (g[:, 0] < W / 2. + e) & (g[:, 1] < H / 2. + e)
            if k.any(): out[nm] = (float(a[k].min()), float(a[k].max()))
        return out

# ------------------------------------------------------------------ fit of one track on the pixels
LB = 64; HU = 150; UU = np.arange(-HU, HU + 1)      # pieces along the track [pixels]; pixels across
def _strip(j):
    """pieces of 64 pixels along the curve on a CCD: (CCD, middle of the piece [arcsec], mean [noise of a pixel] and number of pixels for every distance from the curve: all pixels; without detected sources)"""
    zf, m, geo, T, r, co, s0, s1 = j; nm = m[1]; im, bad, det, sg = read_ccd(zf, m); H, W = im.shape; n = np.array([np.cos(T), np.sin(T)]); t = np.array([-n[1], n[0]]); st = LB * SC; a0 = np.arange(np.floor(s0 / st), np.ceil(s1 / st)) * st + .5 * st; O = []
    if len(a0) < 1: return nm, sg, []
    ag = np.arange(a0[0] - st, a0[-1] + 1.01 * st, st); ug = np.array([-HU, 0, HU]) * SC; f = (r + np.polyval(co, ag / 3600.))[:, None, None] * n + ag[:, None, None] * t + ug[None, :, None] * n; p = geo.pixel(nm, f)
    al = ((np.arange(LB) + .5) / LB - .5) * st
    for a in a0:
        q = np.empty((LB, 2 * HU + 1, 2)); x = a + al
        for k in (0, 1):
            e = np.stack([np.interp(x, ag, p[:, i, k]) for i in range(3)], 1); w = UU / HU; q[..., k] = e[:, [1]] + .5 * (e[:, [2]] - e[:, [0]]) * w + .5 * (e[:, [2]] + e[:, [0]] - 2 * e[:, [1]]) * w * w
        X, Y = np.rint(q[..., 0]).astype(int), np.rint(q[..., 1]).astype(int); g = (X >= 0) & (X < W) & (Y >= 0) & (Y < H); X = np.clip(X, 0, W - 1); Y = np.clip(Y, 0, H - 1); g &= ~bad[Y, X]
        if g.sum() < 500: continue
        v = np.where(g, im[Y, X], np.nan) / sg; dt = det[Y, X]; R = []
        for ok in (g, g & ~dt):
            z = np.where(ok, v, np.nan); c = np.nanmedian(z, 0); d = np.nanmedian(np.abs(z - c), 0) * 1.4826; z = np.where(np.abs(z - c) < 3.5 * np.maximum(d, 1.), z, np.nan); N = np.isfinite(z).sum(0); R += [np.where(N > 3, np.nanmean(z, 0), 0), np.where(N > 3, N, 0)]
        O.append((a, *R))
    return nm, sg, O
def _gauss(fw): return np.exp(-.5 * (UU * 2.3548 / fw) ** 2)
def _move(p, n, d):
    """profiles moved by d pixels (towards smaller distance), and their weights"""
    x = UU + d; return np.interp(x, UU, p, 0, 0), np.interp(x, UU, n, 0, 0)
class Track(object):
    """angle T [rad], distance r [arcsec] of the line; co: polynomial in a / 3600 (a [arcsec]: along the line) of the distance from it [arcsec]"""
    def __init__(s, T, r): s.T, s.r, s.co = T, r, np.zeros(1)
    def curve(s, a): return np.polyval(s.co, np.asarray(a) / 3600.)
def _pieces(V, t, s0, s1):
    C = V.crossed(t.T, t.r, HU * SC * .5, s0, s1, t.curve); J = [(V.zip, V.M[c], V.geo, t.T, t.r, t.co, max(s0, a - 5), min(s1, b + 5)) for c, (a, b) in C.items()]; P = []
    with V.pool() as p:
        for nm, sg, O in p.imap_unordered(_strip, J, chunksize=1): P += [(nm, sg) + o for o in O]
    return sorted(P, key=lambda o: o[2])
def fit(V, t, s0=-1e9, s1=1e9, fw=8., verbose=False, final=True, tries=0):
    P = _pieces(V, t, s0, s1)
    if len(P) < 4: return None
    ccd = np.array([p[0] for p in P]); a = np.array([p[2] for p in P]); f = np.stack([p[3] for p in P]); n = np.stack([p[4] for p in P]).astype(float); f1 = np.stack([p[5] for p in P]); n1 = np.stack([p[6] for p in P]).astype(float); sg = np.array([p[1] for p in P])
    co = np.abs(UU) < 5; wi = np.abs(UU) > 60; det = np.zeros(len(P), bool)
    for c in np.unique(ccd):                 # is the track itself among the detected sources of Rubin?
        k = ccd == c; x = n1[k][:, co].sum() / max(n[k][:, co].sum(), 1); y = n1[k][:, wi].sum() / max(n[k][:, wi].sum(), 1); det[k] = x < .6 * y
        r_ = np.convolve(n1[k].sum(0), np.ones(5), 'same') / np.maximum(np.convolve(n[k].sum(0), np.ones(5), 'same'), 1); m_ = np.abs(UU) < 90; det[k] |= r_[m_].min() < .45 * np.median(r_[m_])          # or a bright track beside the line
    f = np.where(det[:, None], f, f1); n = np.where(det[:, None], n, n1); cu = np.zeros(1); tem = _gauss(fw); used = np.ones(len(P), bool)
    def sky(f, n, lo):
        w = n * (np.abs(UU) > lo); q = np.stack([w.sum(1), (w * UU).sum(1), (w * UU ** 2).sum(1)], 1); b0, b1 = (w * f).sum(1), (w * UU * f).sum(1); D = q[:, 0] * q[:, 2] - q[:, 1] ** 2; D = np.where(D > 0, D, np.inf); A = (q[:, 2] * b0 - q[:, 1] * b1) / D; G = (q[:, 0] * b1 - q[:, 1] * b0) / D; return f - A[:, None] - G[:, None] * UU
    f0 = f; f = sky(f0, n, 45.); x = a / 3600.
    # start from the brightest line close by, not from the wing of a bright track
    q_ = np.convolve((np.clip(f, -30, 30) * n).sum(0), np.ones(7), 'same') / np.maximum(np.convolve(n.sum(0), np.ones(7), 'same'), 1); e_ = np.maximum(np.convolve(n.sum(0), np.ones(7), 'same'), 1) ** -.5; m_ = np.abs(UU) < 90; i_ = int(np.argmax(np.where(m_, q_, -9)))
    if abs(UU[i_]) > 8 and q_[i_] > max(1.5 * q_[HU - 5:HU + 6].max(), 12 * e_[i_]):
        if tries < 3: t.co = np.polyadd(t.co, [float(UU[i_]) * SC]); return fit(V, t, s0, s1, fw, verbose, final, tries + 1)          # the pixels again, around that line
    def amp(tm, d=0.):
        """amplitude and error of each piece for the profile tm at d pixels from the curve"""
        o = np.polyval(cu, x) + d; A = np.zeros(len(P)); E = np.full(len(P), np.inf)
        for i in range(len(P)): g, w = _move(f[i], n[i], o[i]); q = (w * tm * tm).sum(); A[i], E[i] = ((w * tm * g).sum() / q, q ** -.5) if q > .35 * LB * (tm * tm).sum() * .5 else (0, np.inf)
        return A, E
    for it in range(5):
        A, E = amp(tem); G = []; i = 0; o = np.polyval(cu, x)        # groups of pieces on one CCD with enough signal for a position
        rate = np.median((A / E)[np.isfinite(E)]) if np.isfinite(E).any() else 0; need = int(np.clip((10. / max(rate, .1)) ** 2, 1, 24))
        while i < len(P):
            j = i
            while j < len(P) and ccd[j] == ccd[i] and j - i < need: j += 1
            G.append(np.arange(i, j)); i = j
        X, D, W = [], [], []
        for g in G:
            g = g[np.isfinite(E[g])]
            if len(g) < max(1, need // 3): continue
            q = [_move(f[k], n[k], o[k]) for k in g]; w = sum(b for _, b in q); y = sum(a_ * b for a_, b in q) / np.maximum(w, 1e-9); sh = np.arange(-14, 15.) if it < 2 else np.arange(-7, 7.5, .5); c = np.array([(w * np.interp(UU - h, UU, tem) * y).sum() / np.sqrt((w * np.interp(UU - h, UU, tem) ** 2).sum() + 1e-9) for h in sh]); m = int(np.argmax(c))
            if c[m] < 5 or m in (0, len(sh) - 1): continue
            den = c[m - 1] - 2 * c[m] + c[m + 1]; X.append(x[g].mean()); D.append(sh[m] + (.5 * (c[m - 1] - c[m + 1]) / den * (sh[1] - sh[0]) if den < 0 else 0)); W.append(np.hypot(fw / 2.35 / c[m] * 1.5, .15))
        X, D, W = map(np.array, (X, D, W))
        if len(X) >= 3:
            span = np.ptp(X); deg = 1 if it < 2 or len(X) < 7 or span < .4 else (2 if len(X) < 14 or span < 1.2 else 3); ok = np.ones(len(X), bool)
            for _ in range(5): p = np.polyfit(X[ok], D[ok], min(deg, ok.sum() - 1), w=1 / W[ok]); e = (D - np.polyval(p, X)) / W; ok = np.abs(e) < max(4., 3 * 1.48 * np.median(np.abs(e[ok])))
            cu = np.polyadd(cu, p); res = (D - np.polyval(p, X))[ok]; npt = int(ok.sum())
        elif len(X): cu = np.polyadd(cu, [np.average(D, weights=W ** -2)]); res = np.zeros(1); npt = len(X)
        else: res = np.zeros(1); npt = 0
        A, E = amp(tem); g = np.isfinite(E); w = np.where(g, np.clip(A, 0, None) / np.where(g, E, 1) ** 2, 0); o = np.polyval(cu, x)      # profile across the track
        if w.sum() > 0:
            q = [_move(f[k], n[k], o[k]) for k in range(len(P))]; am = np.clip(A, 0, 50 * max(np.median(A[g]), 1e-3)); num = sum(am[k] * b * y for k, (y, b) in enumerate(q)); den = sum(am[k] ** 2 * b for k, (y, b) in enumerate(q)); prof = num / np.maximum(den, 1e-9); epr = np.maximum(den, 1e-9) ** -.5; pk = prof[HU - 3:HU + 4].max()
            if pk > 8 * epr[HU]:
                s3 = np.convolve(prof, np.ones(3) / 3, 'same') if pk > 40 * epr[HU] else np.convolve(prof, np.ones(9) / 9, 'same'); h = np.where(s3 > .5 * s3[HU - 6:HU + 7].max())[0]; i = HU
                l = HU + int(np.argmax(s3[HU - 6:HU + 7])) - 6; i0 = i1 = l
                while i0 > 0 and s3[max(i0 - 8, 0):i0].max() > .4 * s3[l]: i0 -= 1          # over a dip: an object out of focus is a ring
                while i1 < 2 * HU and s3[i1 + 1:i1 + 9].max() > .4 * s3[l]: i1 += 1
                fw = float(np.clip(i1 - i0 + 1, 4, 160)); tem = np.where(np.abs(UU - (i0 + i1) / 2. + HU) < 2.2 * fw, np.clip(s3 / s3[l], 0, None), 0) if s3[l] > 15 * epr[HU] else _gauss(fw)
        if it == 2 and w.sum() > 0 and np.median(A[g]) > 10.: f = sky(f0, n, 105.)          # the wings of a bright track
    A, E = amp(tem); side = [n[:, (UU * k > max(.5 * fw, 5)) & (UU * k < max(.5 * fw, 5) + 40)].mean(1) for k in (-1, 1)]; E = np.where((np.minimum(*side) < .25 * LB) & (A < 3.), np.inf, E); g = np.isfinite(E); off = []
    for d in (-120, -100, -80, -60, 60, 80, 100, 120):
        if abs(d) > 1.6 * fw + 10: A_, E_ = amp(tem * (np.abs(UU) < 20), d); off.append(np.where(np.isfinite(E_), A_, np.nan))
    sc = float(np.clip(1.4826 * np.nanmedian(np.abs(np.array(off) / np.where(g, E, np.nan))), 1., 5.)) if off else 1.
    t.pic = (np.stack([_move(f[k], n[k], np.polyval(cu, x[k]))[0] for k in range(len(P))]).astype(np.float32), n.astype(np.float32))
    t.co = np.polyadd(t.co, cu * SC); t.x, t.a, t.ccd, t.A, t.E, t.sg, t.det = x, a, ccd, A, E * sc, sg, det; t.fw = fw * SC; t.prof, t.eprof, t.tem = prof if w.sum() > 0 else tem * 0, epr if w.sum() > 0 else tem * 0, tem; t.rms, t.npt, t.nsc = float(1.4826 * np.median(np.abs(res)) * SC), npt, sc; t.lim = (max(s0, a.min()), min(s1, a.max()))
    return t
def ends(t):
    """where the track is seen: s0, s1 [arcsec]; the signal there; does it leave the field at either end"""
    g = np.isfinite(t.E); a, A, E = t.a[g], t.A[g], t.E[g]; w = E ** -2.
    if len(a) < 3: return None
    c = np.concatenate([[0], np.cumsum(np.clip(A / E, -6, 6))]); i = int(np.argmin(c - 1e9 * 0)); best = (-1, 0, 0); lo = 0       # stretch with the largest signal
    q = A / E; m = 1.2; x = np.clip(q, -6, 6) - .0
    # strongest stretch: signal = sum(A/E^2)/sqrt(sum 1/E^2), A/E limited to +-6
    cw = np.concatenate([[0], np.cumsum(w)]); cs = np.concatenate([[0], np.cumsum(np.clip(A / E, -6, 6) / E)]); n = len(a); I, J = np.triu_indices(n + 1, 3); z = (cs[J] - cs[I]) / np.sqrt(np.maximum(cw[J] - cw[I], 1e-30)); k = int(np.argmax(z)); i, j = int(I[k]), int(J[k]); zz = float(z[k]); m = float((cs[j] - cs[i]) / (cw[j] - cw[i]))
    def rest(i0, i1):      # is the track missing on the pieces i0 to i1, where it should be seen?
        W = cw[i1] - cw[i0]; return W > 0 and m * np.sqrt(W) > 7. and (cs[i1] - cs[i0]) / W < .25 * m
    left, right = rest(0, i), rest(j, n); st = .5 * LB * SC
    s0 = a[i] - st if left else -1e9; s1 = a[j - 1] + st if right else 1e9; return s0, s1, zz, m
WING = None
def halfwidth(t, frac=.1):
    """half width of the mask [arcsec] on every CCD: where the light falls below frac of the noise of a pixel (profile of this track; its measured wings, or those of a bright track where noise hides them)"""
    s3 = np.convolve(np.where(np.arange(2 * HU + 1) >= 0, t.prof, 0), np.ones(5) / 5, 'same'); sy = np.maximum(s3[HU:], s3[HU::-1]); dark = np.maximum(-s3[HU:], -s3[HU::-1]); pk = max(sy[:4].max(), 1e-9); W = sy / pk; u = np.arange(HU + 1.); fw = t.fw / SC
    e = np.convolve(t.eprof, np.ones(5) / 5, 'same')[HU:] / np.sqrt(5) / pk; mod = np.where(u < .75 * fw, 1., np.minimum(1., .5 * (np.maximum(u, .5) / (.75 * fw)) ** -4.0)); w = np.where(W > 3 * e, W, np.minimum(np.maximum(W, 0) + 2 * e, mod)); w = np.minimum(w, np.minimum(1., .0172 * (np.maximum(u * SC - .5 * t.fw + 1., .01) / 4.) ** -3.))          # no more light than 4 times the wings of a bright track
    dark = np.convolve(dark, np.ones(9) / 9, 'same') / pk; w = np.maximum(w, np.where((dark > 3 * e) & (u > .75 * fw), dark, 0.))          # the trough that the sky subtraction leaves beside a bright track
    w = np.maximum.accumulate(w[::-1])[::-1]; o = {}
    g = np.isfinite(t.E); Am = float(np.median(np.clip(t.A[g], 0, None))) if g.any() else 0.
    for c in list(np.unique(t.ccd)) + ['']:                 # '': a CCD without a measurement
        k = (t.ccd == c) & g; A = float(np.average(np.clip(t.A[k], 0, None), weights=t.E[k] ** -2.)) if k.any() else Am; A = max(A, .7 * Am) * float(t.tem.max()); h = np.where(A * w > frac)[0]; o[c] = SC * (max(1.1 * (h.max() + 1) if len(h) else 0., .9 * fw) + 2.)
    return o

# ------------------------------------------------------------------ all tracks of a visit
def _grow(V, T, r, name, fw):
    """fit of a track found on one CCD, made longer step by step"""
    t = Track(T, r); a, b = V.crossed(T, r)[name]; L = b - a
    for x in (0., 1., 4., 40.):
        q = fit(V, t, a - x * L, b + x * L, fw=fw)
        if q is None: return None if x == 0 else t
        t = q; fw = min(t.fw / SC, 60.); e = ends(t)
        if e is None or (x < 40 and (e[0] > a - x * L + 40 or e[1] < b + x * L - 40) and e[0] > -1e8 and e[1] < 1e8): break
    return t
def _take_out(V, t, s0, s1, hw):
    """no cells near the track any more; returns the CCDs"""
    C = V.crossed(t.T, t.r, hw + 3., s0, s1, t.curve); n = np.array([np.cos(t.T), np.sin(t.T)]); u = np.array([-n[1], n[0]]); y, x = np.mgrid[:CH, :CW]
    for c in C:
        g = V.geo.focal(c, x * B + 3.5, y * B + 3.5); s_ = g @ u; d = g @ n - t.r - t.curve(np.clip(s_, *t.lim)); k = (np.abs(d) < hw + 1.5) & (s_ > s0) & (s_ < s1); i = NUM[c]
        for e in (0, 1): S['a'][e, i][k] = 0; S['r'][e, i][k] = 0; S['n'][e, i][k] = 0
    return [NUM[c] for c in C]
def judge(t, z0, kind):
    """(accepted, reason, ends)"""
    q = ends(t)
    if q is None: return False, 'no signal', None
    s0, s1, z, m = q; g = np.isfinite(t.E) & (t.a >= s0) & (t.a <= s1); A, E, C = t.A[g], t.E[g], t.ccd[g]; length = g.sum() * LB * SC; ax = abs((np.degrees(t.T) + 45.) % 90. - 45.); full = s0 < -1e8 and s1 > 1e8; peak = float(np.median(A))
    if z < 7.: return False, 'faint: signal %.1f' % z, q
    if t.fw > 7.5 and (t.fw > 30. or z < 20. or t.npt < 5 or length < 1500.): return False, 'wide: %.0f arcsec' % t.fw, q
    if length < 60.: return False, 'short: %.0f arcsec' % length, q
    if ax < AXIS and peak < 1.: return False, 'along the CCD rows or columns', q
    if t.npt < 5 and (z < 15. or length < 3000. or ax < 1.): return False, 'not clear enough: signal %.1f, %d points' % (z, t.npt), q
    if (not full or length < 1500.) and (t.npt < 5 or (peak < .2 and (z < 20. or length < 1500.)) or t.rms > max(.6, .08 * t.fw)): return False, 'part of the field only, and not clear enough (%d points)' % t.npt, q
    w = np.cumsum(E ** -2.); k = np.minimum((w / w[-1] * 4 - 1e-9).astype(int), 3); bq = max(float(np.average(A[k == i], weights=E[k == i] ** -2.)) for i in range(4) if (k == i).any())
    if bq < (.02 if t.fw < 7.5 else .035): return False, 'too faint to matter: %.3f of the noise' % bq, q
    k = np.minimum((w / w[-1] * 4 - 1e-9).astype(int), 3); zq = np.array([(np.clip(A / E, -6, 6) / E)[k == i].sum() / np.sqrt((E[k == i] ** -2.).sum()) for i in range(4) if (k == i).any()]); t.quarters = zq
    if len(zq) == 4 and (np.sum(zq > .4 * z / 2) < 3 or zq.min() < -.2 * z / 2 or (zq > 1.5).sum() < 3): return False, 'not all along the line (%s)' % ' '.join('%.0f' % v for v in zq), q
    return True, '', q
def same(t, q, R):
    """the track found before (entry of R) that the fit of t has come back to, or None: its curve runs along the other one where both are seen"""
    for o in R:
        if not o[1] or abs((np.degrees(o[0].T - t.T) + 90.) % 180. - 90.) > 1.5: continue
        N = np.array([np.cos(t.T), np.sin(t.T)]); x = np.linspace(max(q[0], t.lim[0]), min(q[1], t.lim[1]), 41); p = (t.r + t.curve(x))[:, None] * N + x[:, None] * np.array([-N[1], N[0]]); M = np.array([np.cos(o[0].T), np.sin(o[0].T)]); a = p @ np.array([-M[1], M[0]]); k = (a > o[3] - 20.) & (a < o[4] + 20.)
        if k.sum() >= 4 and k.mean() > .25 and np.median(np.abs(p @ M - o[0].r - o[0].curve(a))[k]) < max(8., .6 * max(t.fw, o[0].fw)): return o
    return None
def other_pieces(V, t, o, fw):
    """further pieces of a track on the same line, on either side of the piece o found before: [(track, ends)]"""
    out = []; M = np.array([np.cos(o[0].T), np.sin(o[0].T)]); g = 40.
    for a, b in ((-1e9, o[3] - g), (o[4] + g, 1e9)):
        if a > 1e8 or b < -1e8: continue
        u = Track(o[0].T, o[0].r); u.co = np.array(o[0].co, float); u.co = u.co if len(u.co) < 3 else np.polyfit(np.linspace(*o[0].lim, 9) / 3600., o[0].curve(np.linspace(*o[0].lim, 9)), 1); u = fit(V, u, a, b, fw=fw)
        if u is None: continue
        ok, why, q = judge(u, 0., 'piece')
        if ok: out.append((u, (max(q[0], a), min(q[1], b)) + tuple(q[2:])))
    return out
def segments(visit, fn):
    """short or straight narrow bars found by the stray-light search: [(T, r, s0, s1)]"""
    import json; o = []
    if not os.path.exists(fn): return o
    for b in json.load(open(fn))['bars']:
        if b['kind'] not in ('track', 'short track'): continue
        x, y = np.array(b['x']), np.array(b['y']); u = np.array([x[-1] - x[0], y[-1] - y[0]]); u /= np.hypot(*u); n = np.array([u[1], -u[0]]); T = np.arctan2(n[1], n[0]); p = np.stack([x, y], 1); r = float(np.median(p @ n)); s = p @ u; s0, s1 = float(s.min()), float(s.max())
        if T < 0: T += np.pi; r = -r; s0, s1 = -s1, -s0
        if T >= np.pi: T -= np.pi; r = -r; s0, s1 = -s1, -s0
        o.append((float(T), r, s0, s1, b['kind']))
    return o
def search(V, sign=1, most=20, verbose=True, extra=()):
    """[(track, accepted, reason, s0, s1, signal of the fit, signal of the search, kind)], strongest first"""
    R = []
    for T, r, s0, s1, kind in extra:                    # found by the stray-light search
        t = fit(V, Track(T, r), s0 - 250., s1 + 250.); q = ends(t) if t is not None else None
        if q is None: continue
        if kind == 'track' and not (q[0] > -1e8 and q[1] < 1e8): t2 = fit(V, t, fw=min(t.fw / SC, 60.)); q2 = ends(t2) if t2 is not None else None; t, q = (t2, q2) if q2 is not None else (t, q)
        if q[0] < -1e8 and t.lim[0] > s0 - 260.: q = (max(q[0], t.lim[0] - 20.) if abs(t.lim[0] - (s0 - 250.)) < 40. else q[0],) + tuple(q[1:])
        g = np.isfinite(t.E) & (t.a >= q[0]) & (t.a <= q[1]); pk = float(np.median(t.A[g])) if g.any() else 0.; ok = q[2] > 12. and (t.npt >= 3 or (q[2] > 18. and t.fw < 4.)) and t.lim[0] - 1. < t.lim[1] and t.fw < 12. and pk > .1 and g.sum() * LB * SC >= 50.; why = '' if ok else 'segment not confirmed'; hw = max(halfwidth(t).values()); R.append((t, ok, why, q[0], q[1], q[2], 0., 'segment'))
        if verbose: print('%d %s segment %s angle %.2f r %.0f -> %s signal %.1f fwhm %.2f rms %.3f points %d peak %.0f nJy half width %.1f from %.0f to %.0f (segment %.0f to %.0f)' % (V.visit, V.band, kind, np.degrees(t.T), t.r, 'TRACK' if ok else 'no', q[2], t.fw, t.rms, t.npt, pk * np.median(t.sg), hw, q[0], q[1], s0, s1), flush=True)
        if ok: _take_out(V, t, q[0], q[1], max(hw, 25.) if pk > 5 else hw + 1.)
    V.again = bool(R)
    for e in (1, 0):
        V.lines(e, sign=sign)
        miss = 0; more = True             # are there lines over the whole focal plane left?
        for _ in range(2 * most):
            z, T, r, w = V.top() if more else (0., 0., 0., 0); kind = 'all'; more = z > 0.
            if z == 0.:
                z, T, r, w, nm = V.single(); kind = nm
                if z < LIM_CCD: break
            if miss >= (8 if e else 6): break
            tm = time.time(); V.sign = sign; t = fit(V, Track(T, r), fw=8. * max(w / 2., 1.) if w > 2 else 8.) if kind == 'all' else _grow(V, T, r, kind, 8. * max(w / 2., 1.) if w > 2 else 8.)
            if t is None: t = Track(T, r); t.lim = (-1e4, 1e4); ok, why, q = False, 'no pixels', None
            else: ok, why, q = judge(t, z, kind)
            for o in R:
                if ok and o[1] and abs((np.degrees(o[0].T - t.T) + 90.) % 180. - 90.) < 1. and np.nanmedian(np.where(np.isfinite(o[0].E), o[0].A, np.nan)) > 5:
                    x = np.linspace(max(t.lim[0], o[0].lim[0]), min(t.lim[1], o[0].lim[1]), 5); N = np.array([np.cos(t.T), np.sin(t.T)]); M_ = np.array([np.cos(o[0].T), np.sin(o[0].T)]); p = (t.r + t.curve(x))[:, None] * N + x[:, None] * np.array([-N[1], N[0]])
                    if np.min(np.abs(p @ M_ - o[0].r)) < 80.: ok, why = False, 'light beside a bright track'
            old = same(t, q, R) if ok else None
            if old is not None:                         # nothing new here: look for other pieces on the same line, and leave the cells of the line out
                ok, why = False, 'a track found before'
                if not old[0].__dict__.get('searched') and (old[3] > -1e8 or old[4] < 1e8):
                    old[0].searched = True
                    for u, p in other_pieces(V, t, old, min(max(old[0].fw / SC, 6.), 60.)):
                        if same(u, p, R) is not None: continue
                        w_ = max(halfwidth(u).values()); R.append((u, True, '', p[0], p[1], p[2], z, 'piece')); miss = 0; _take_out(V, u, p[0], p[1], w_ + 1.)
                        if verbose: print('%d %s other piece of the track at angle %.2f r %.0f -> TRACK signal %.1f fwhm %.2f rms %.3f points %d peak %.2f of the noise half width %.1f from %.0f to %.0f' % (V.visit, V.band, np.degrees(u.T), u.r, p[2], u.fw, u.rms, u.npt, np.nanmedian(np.where(np.isfinite(u.E), u.A, np.nan)), w_, p[0], p[1]), flush=True)
            s0, s1 = (q[0], q[1]) if q is not None else (-1e9, 1e9)
            if ok: hw = max(halfwidth(t).values()); o, c0, c1 = t, s0, s1; med = np.nanmedian(t.A[np.isfinite(t.E)]); cut = max(hw, 45.) if med > 50 else (max(hw, 25.) if med > 5 else hw + 1.)
            else: hw = cut = max(4., .7 * w * B * SC, .7 * getattr(t, 'fw', 0.) if q is not None and old is None else 0.); o, c0, c1 = _plain(T, r), -1e9, 1e9           # a line that is no track: leave its cells out
            if kind != 'all' and not ok: c0, c1 = V.crossed(T, r)[kind]; c0 -= 5; c1 += 5
            miss = 0 if ok else miss + (old is None); R.append((t, ok, why, s0, s1, q[2] if q else 0., z, kind)); 
            if verbose: print('%d %s search %.1f (version %d, %s) angle %.2f r %.0f -> %s signal %.1f fwhm %.2f rms %.3f points %d peak %.0f nJy half width %.1f from %.0f to %.0f' % (V.visit, V.band, z, e, kind, np.degrees(T), r, 'TRACK' if ok else 'no (%s)' % why, q[2] if q else 0, getattr(t, 'fw', 0), getattr(t, 'rms', 0), getattr(t, 'npt', 0), np.nanmedian(np.where(np.isfinite(t.E), t.A * t.sg, np.nan)) if q else 0, hw, s0, s1), flush=True)
            V.lines(e, _take_out(V, o, c0, c1, cut), sign=sign)
        V.left = getattr(V, 'left', []) + [(e, V.reached, max([float(o[0]) for o in V.best.values() if o is not None] or [0.]))]
    W = [i for i, o in enumerate(R) if o[1] and o[0].fw > 7.5 and np.nanmedian(np.where(np.isfinite(o[0].E), o[0].A, np.nan)) < .06]        # faint wide stripes in one direction: a pattern of the sky, no tracks
    for i in W:
        if sum(abs((np.degrees(R[i][0].T - R[j][0].T) + 90.) % 180. - 90.) < .5 for j in W) >= 3: R[i] = (R[i][0], False, 'parallel stripes') + R[i][3:]
    return R
def no_bars(B, band):
    """numbers of the bars of the stray-light search (list of dict with x, y [arcsec, focal plane], kind) that are something else: along CCD rows or columns; arcs in the rim of the field, where the sky is uneven;
    three or more that meet in a point (spikes and reflections around a bright star).  Not in y, where bars are common and were looked at one by one."""
    out = set(); L = []
    if band == 'y': return out
    for i, b in enumerate(B):
        if b['kind'] != 'stray': continue
        x, y = np.array(b['x'], float), np.array(b['y'], float); c = np.array([x.mean(), y.mean()]); u = np.linalg.svd(np.stack([x, y], 1) - c, full_matrices=False)[2][0]; L.append((i, c, u))
        if abs((np.degrees(np.arctan2(u[1], u[0])) + 45.) % 90. - 45.) < AXIS or np.hypot(*c) > 5700.: out.add(i)
    for i, c, u in L:
        for j, d, w in L:
            if j <= i or abs(u[0] * w[1] - u[1] * w[0]) < .1: continue
            s = np.linalg.solve(np.stack([u, -w], 1), d - c)[0]; p = c + s * u; k = [m for m, e, z in L if abs((p - e) @ np.array([-z[1], z[0]])) < 90. and np.hypot(*(p - e)) < 2400.]
            if len(k) >= 3: out.update(k)
    return out
def _plain(T, r): t = Track(T, r); t.lim = (-1e4, 1e4); return t
