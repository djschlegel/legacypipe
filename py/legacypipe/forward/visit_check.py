"""Quality check of LSSTCam visits (Rubin DP2 visit images), run on every visit when it is downloaded (rubin_fetch_job.sh).

What it looks for                                                                  where it is entered (bad_images.py: what these lists mean and who reads them)
  motion     the telescope moved while the shutter was open: a streak or a second   raw manifest of the night: flag = bad
             image next to every star.  Seen as lopsided light: above 20% in a
             ring between 3 and 8 arcsec radius around bright stars
  bad CCD    background noise measured by Rubin more than 1.6 times the noise of    dp2/bad_images.ecsv, with the detector
             the variance plane: failed background, for example from a wrong flat
             (detector 1 from 2025-12-18: one amplifier of the flat 600 times low)
  flat       the variance of one amplifier more than 3 times above, or below 1/3 of,  dp2/bad_images.ecsv, with the detector
             (u: 20) the median of its detector: a flat that is wrong in part of the
             detector (y band of 2025-05-19: R41_S21 and R43_S21, 9 and 11 times)
  flux       stars of one detector brighter or fainter than those of the visit,    dp2/bad_images.ecsv, with the detector
             against Gaia, by more than 0.05 mag (u: 0.2), 6 times the scatter
             between detectors, and 0.2 times the extinction by clouds
  WCS        stars of one detector more than 0.2 arcsec from Gaia with the WCS      dp2/bad_images.ecsv, with the detector
             of the DP2 image
  shape      stars of one detector 1.25 times larger or smaller than the smooth     raw manifest of the night, bad_ccds (it is
             trend over the field, or ellipticity 0.15 from it                      in the raw image)
  stray      streaks of stray light (stray_light.py): lines in the sky map of a      bit STRAY_LIGHT in lsstcam/mask/<night>/
             visit with a planet or a star brighter than V = 2.05 at 19 to 27 deg     (these pixels get zero weight in bricks);
             from the field center; without such a source: probably a satellite      the visit stays in use
  numbers    clouds (extinction from the zero points), seeing, lopsidedness, largest
             distortion of a detector against the static model (turbulence),        dp2/visit_quality.ecsv, one line per visit; no judgment
             number of detectors
Entries that exist already, by hand or from an earlier run, are never changed.

usage: python -m legacypipe.forward.visit_check VISIT [VISIT ...] | --list FILE  [--stamps DIR] [--nproc 16] [--no-mark] [--dry-run]      (desiconda; under forward_env.sh)
  --stamps DIR: use DIR/stamps-<visit>.npz where present (fp_outer_stamps.py) instead of measuring them again
  --no-mark: write the table of numbers, but mark nothing
  --dry-run: print only"""
import os, sys, glob, argparse, tempfile, shutil, numpy as np
from legacypipe.forward import fppaths, bad_images, stray_light
MOTION_BAD, NOISE_BAD = 20., 1.6
FLAT_BAD, FLUX_BAD, SIG_BAD, WCS_BAD, SIZE_BAD, ELL_BAD, NMIN = dict(u=20.), dict(u=.2), 6., 200., 1.25, .15, 8          # limits of the tests per detector: variance ratio (other bands 3), mag (other bands 0.05), sigma, mas, size ratio, ellipticity, stars.
#          Largest values in 239 good visits (2026-12-24): variance ratio 2.1 (u, where the read noise counts: 10, next to a bright star), 0.02 mag in clear visits, 126 mas (short, turbulent), 1.15, 0.12
# zero point of a clear night [mag, AB, for 1 nJy-calibrated unit per second, at the zenith]: 90th percentile of all DP2 visits; extinction per airmass
ZP_CLEAR = dict(u=26.576, g=28.648, r=28.532, i=28.312, z=27.927, y=26.965); KEXT = dict(u=.45, g=.2, r=.1, i=.07, z=.05, y=.09)
RINGS = ((3., 4.), (4., 5.), (5., 6.5), (6.5, 8.))

# ---------------------------------------------------------------- measurements
def summary(visit):
    """from the metadata of every detector: band, number of CCDs, extinction by clouds [mag], names of bad CCDs"""
    from legacypipe.forward import rubin_svi
    z = fppaths.rubin_visit_zip(visit); zp = []; bad = []; n = 0; band = ''
    with open(z, 'rb') as f:
        for name, det, off, size in fppaths.rubin_members(z):
            m = rubin_svi.read_meta(f, off)[2]; s = m['summary_stats']; o = m['obs_info']; band = str(m['band']); n += 1; x = [float(s[k]) if s.get(k) is not None else np.nan for k in ('zeroPoint', 'skyNoise', 'meanVar', 'expTime')]
            zp.append(x[0] - 2.5 * np.log10(x[3])); am = float(o['boresight_airmass'])
            if not (x[1] <= NOISE_BAD * np.sqrt(x[2])): bad.append(str(o['detector_unique_name']))
    return dict(band=band, nccd=n, clouds=float(ZP_CLEAR[band] - (np.nanmedian(zp) + KEXT[band] * (am - 1.))) if band in ZP_CLEAR else np.nan, bad=bad)
def motion(stampfile):
    """(largest lopsidedness [%] in the rings between 3 and 8 arcsec, its direction [deg, from x_t towards the zenith], FWHM [arcsec]) of the median bright star.  Lopsidedness:
    amplitude of the first harmonic of the light around the ring over its mean, off the diffraction spikes."""
    from legacypipe.forward import fp_outer
    D = dict(np.load(stampfile)); f = fp_outer.gaia_poly(D); g = D['g']; b = (np.arange(D['fine'].shape[1]) - D['fine'].shape[1] // 2) * .25; X, Y = np.meshgrid(b, b); r = np.hypot(X, Y); th = np.arctan2(Y, X); off = np.min([np.abs(-X * np.sin(t) + Y * np.cos(t)) for t in np.radians((45, 135))], 0) > 1.5
    k = (g > 11.) & (g < 14.8)
    if k.sum() < 60: return np.nan, np.nan, np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); m = np.nanmedian(D['fine'][k] / f[k][:, None, None], 0); co = np.nanmedian((D['fine'] / f[:, None, None])[(g > 15.9) & (g < 17.3)], 0)
    out = []
    for lo, hi in RINGS: q = (r >= lo) & (r < hi) & off & np.isfinite(m); c, s = 2 * np.mean(m[q] * np.cos(th[q])), 2 * np.mean(m[q] * np.sin(th[q])); out.append((100. * np.hypot(c, s) / np.mean(m[q]), np.degrees(np.arctan2(s, c))))
    j = int(np.argmax([o[0] for o in out])); return out[j][0], out[j][1], fp_outer.core_moffat(co, r)[0]
def stamps_of(visits, stampdir, nproc):
    """{visit: stamp file}; those missing in stampdir are made in a scratch directory"""
    out = {v: '%s/stamps-%d.npz' % (stampdir, v) for v in visits if stampdir and os.path.exists('%s/stamps-%d.npz' % (stampdir, v))}; todo = [v for v in visits if v not in out]; tmp = None
    if todo:
        import subprocess
        d = os.path.join(fppaths.work_dir(), 'stage', 'tmp'); os.makedirs(d, exist_ok=True); tmp = tempfile.mkdtemp(prefix='visitcheck-', dir=d); open(tmp + '/list', 'w').write(''.join('%d\n' % v for v in todo))
        subprocess.run([sys.executable, '-m', 'legacypipe.forward.fp_outer_stamps', tmp + '/list', tmp, str(nproc)], check=False, stdout=subprocess.DEVNULL, env=dict(os.environ, VISIT_CHECK='1'))
        out.update({v: '%s/stamps-%d.npz' % (tmp, v) for v in todo if os.path.exists('%s/stamps-%d.npz' % (tmp, v))})
    return out, tmp

# ---------------------------------------------------------------- tests per detector: flat, flux, position and shape of the stars
_V = {}
def _detector(arg):
    """One detector: largest and smallest variance of an amplifier over the median of the detector, and its Gaia stars: x, y (centroid), flux in 2 arcsec radius [nmgy], size [pixel], e1, e2 (Gaussian-weighted moments)"""
    from legacypipe.forward import rubin_svi
    zfn, det, off, size = arg
    try:
        with open(zfn, 'rb') as f: f.seek(off); s = rubin_svi.SVI(data=f.read(size))
        name = str(s.meta['obs_info']['detector_unique_name']); H, W = s.img.shape; mk = s.mask; mk = (mk[..., 0] if mk.ndim == 3 else mk).astype(np.int64); bits = sum(1 << s.planes.index(p) for p in rubin_svi.REJECT_PLANES if p in s.planes); good = ((mk & bits) == 0) & np.isfinite(s.img) & (s.var > 0)
        V = []
        for j in range(2):
            for i in range(8):
                sl = (slice(j * H // 2 + 40, (j + 1) * H // 2 - 40, 5), slice(i * W // 8 + 15, (i + 1) * W // 8 - 15, 5)); g = good[sl]
                if g.mean() > .2: V.append(float(np.median(s.var[sl][g])))
        V = np.array(V) / np.median(V) if V else np.array([np.nan]); G = _V; c = np.array(s.pix2sky(W / 2., H / 2.)); near = np.flatnonzero(np.hypot((G['ra'] - c[0]) * np.cos(np.deg2rad(c[1])), G['dec'] - c[1]) < .18)
        x, y = s.sky2pix(G['ra'][near], G['dec'][near]); g = G['g'][near]; ins = np.flatnonzero((x > 30) & (x < W - 31) & (y > 30) & (y < H - 31) & (g > 16.) & (g < 19.5)); ins = ins[np.argsort(g[ins])]; R = []; yy, xx = np.mgrid[-24:25, -24:25].astype(float)
        for k in ins:
            if len(R) >= 60: break
            d = np.hypot(x - x[k], y - y[k]); 
            if ((d > 0) & (d < 50) & (g < g[k] + 3.)).any(): continue
            ix, iy = int(round(x[k])), int(round(y[k])); q = s.img[iy - 24:iy + 25, ix - 24:ix + 25].astype(float); m = good[iy - 24:iy + 25, ix - 24:ix + 25]; r = np.hypot(xx, yy); an = m & (r > 17)
            if not m[r < 12].all() or an.sum() < 200: continue
            q = q - np.median(q[an]); cx, cy, S2 = x[k] - ix, y[k] - iy, 5.; ok = True
            for it in range(25):
                X, Y = xx - cx, yy - cy; w = np.exp(-.5 * (X * X + Y * Y) / S2) * q * (np.hypot(X, Y) < 14); t = w.sum()
                if not t > 0: ok = False; break
                dx, dy = 2. * (w * X).sum() / t, 2. * (w * Y).sum() / t; cx += dx; cy += dy; mxx, myy, mxy = (w * X * X).sum() / t, (w * Y * Y).sum() / t, (w * X * Y).sum() / t; S2 = float(np.clip(mxx + myy, 1.5, 40.))
                if np.hypot(cx, cy) > 14: ok = False; break
                if np.hypot(dx, dy) < 1e-3 and it > 5: break
            fl = q[np.hypot(xx - cx, yy - cy) < 10.].sum()
            if ok and fl > 0: R.append((ix + cx, iy + cy, fl, np.sqrt(S2), (mxx - myy) / (mxx + myy), 2 * mxy / (mxx + myy), near[k]))
        R = np.array(R).reshape(-1, 7); w = [np.nan, np.nan]
        if len(R) >= NMIN: r_, d_ = np.array([s.pix2sky(a_, b_) for a_, b_ in R[:, :2]]).T; i = R[:, 6].astype(int); w = [float(np.median((r_ - G['ra'][i]) * np.cos(np.deg2rad(d_))) * 3.6e6), float(np.median(d_ - G['dec'][i]) * 3.6e6)]
        return name, float(np.nanmax(V)), float(np.nanmin(V)), R, w
    except Exception as ex: return str(det), np.nan, np.nan, repr(ex)[:200], None
def _robust(A, z, n=8):
    m = np.isfinite(z)
    for _ in range(n): p = np.linalg.lstsq(A[m], z[m], rcond=None)[0]; r = z - A @ p; m = np.isfinite(z) & (np.abs(r) < 4 * 1.483 * np.nanmedian(np.abs(r[m])) + 1e-9)
    return r
def detectors(visit, nproc=16, clouds=0.):
    """dict detector -> dict(vmax, vmin, n, wcs [mas], dmag, dpos [mas], size, ell, bad = list of (test, text)) of a visit; wcs: stars against Gaia with the WCS of the image; dpos: against the static model and a polynomial of the visit; dmag, size, ell relative to a smooth function over the field"""
    from legacypipe.forward import rubin_svi, fp_outer_stamps as fo; from legacypipe.forward.fp_static import StaticModel; import multiprocessing as mp
    z = fppaths.rubin_visit_zip(visit); M = fppaths.rubin_members(z)
    with open(z, 'rb') as f: s = rubin_svi.SVI(parts=rubin_svi.read_meta(f, M[0][2]))
    G, mjd, bore = fo.visit_gaia(s); band = str(s.meta['band']); _V.clear(); _V.update(G)
    with mp.get_context('fork').Pool(nproc) as P: Q = P.map(_detector, [(z, d, off, size) for _, d, off, size in M], chunksize=1)
    S = StaticModel(os.path.join(fppaths.calib_dir(), 'lsstcam/static/distortion/distortion-%s.fits' % band)); used = {n for n, u in zip(S.names, S.used) if u}; O = {}; T = []; mad = lambda v: 1.483 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    lim = FLAT_BAD.get(band, 3.)
    for name, a, b, R, w in Q:
        O[name] = dict(vmax=a, vmin=b, n=0, wcs=np.nan if w is None else float(np.hypot(*w)), dmag=np.nan, dpos=np.nan, size=np.nan, ell=np.nan, bad=[])
        if isinstance(R, str): O[name]['bad'].append(('read', R)); continue
        if name in used and len(R): f = S.focal(name, R[:, 0], R[:, 1], usemap=False); T.append((np.full(len(R), name), f, R))
        if O[name]['wcs'] > WCS_BAD: O[name]['bad'].append(('WCS', 'its stars are %.0f mas from Gaia with the WCS of the image' % O[name]['wcs']))
        if a > lim or b < 1. / lim: O[name]['bad'].append(('flat', 'wrong flat: the variance of an amplifier is %.4g times the median of the detector' % (a if a > lim else b)))
    if sum(len(t[0]) for t in T) > 500:
        cc = np.concatenate([t[0] for t in T]); f = np.concatenate([t[1] for t in T]); R = np.concatenate([t[2] for t in T]); i = R[:, 6].astype(int); u, v = f[:, 0] / 6300., f[:, 1] / 6300.; po = lambda n: np.stack([u ** a * v ** b for a in range(n + 1) for b in range(n + 1 - a)], 1)
        r_, d_, rb, db = np.deg2rad([G['ra'][i], G['dec'][i], np.full(len(i), bore[0]), np.full(len(i), bore[1])]); c = np.sin(db) * np.sin(d_) + np.cos(db) * np.cos(d_) * np.cos(r_ - rb); xi = np.rad2deg(np.cos(d_) * np.sin(r_ - rb) / c) * 3.6e6; et = np.rad2deg((np.cos(db) * np.sin(d_) - np.sin(db) * np.cos(d_) * np.cos(r_ - rb)) / c) * 3.6e6
        col = np.where(np.isfinite(G['bp_rp'][i]), G['bp_rp'][i], np.nan) - 1.4; dm = _robust(np.concatenate([po(2), np.nan_to_num(np.stack([col, col ** 2, col ** 3], 1))], 1), np.where(np.isfinite(col), -2.5 * np.log10(R[:, 2]) - G['g'][i], np.nan)); dx, dy = _robust(po(4), xi), _robust(po(4), et)
        sz = np.log(R[:, 3]); sz = _robust(po(2), sz); e1, e2 = _robust(po(3), R[:, 4]), _robust(po(3), R[:, 5]); N = sorted(set(cc)); md = lambda q, n: np.nanmedian(q[cc == n]); A = {n: md(dm, n) for n in N}; sA = mad(np.array(list(A.values())))
        for n in N:
            o = O[n]; o.update(n=int((cc == n).sum()), dmag=float(A[n]), dpos=float(np.hypot(md(dx, n), md(dy, n))), size=float(np.exp(md(sz, n))), ell=float(np.hypot(md(e1, n), md(e2, n))))
            if o['n'] < NMIN: continue
            # clouds are uneven over the field: a higher limit
            if abs(o['dmag']) > max(FLUX_BAD.get(band, .05), SIG_BAD * sA, .2 * np.nan_to_num(clouds)): o['bad'].append(('flux', 'its stars are %.2f mag %s than those of the other detectors, against Gaia' % (abs(o['dmag']), 'brighter' if o['dmag'] < 0 else 'fainter')))
            if o['size'] > SIZE_BAD or o['size'] < 1. / SIZE_BAD or o['ell'] > ELL_BAD: o['bad'].append(('shape', 'its stars: size %.2f times, ellipticity %.2f different from the rest' % (o['size'], o['ell'])))
    return O

# ---------------------------------------------------------------- the table of numbers
COLS = [('visit', 'int64', None, 'LSSTCam visit'), ('band', 'string', None, 'filter'), ('nccd', 'int64', None, 'detectors in the visit'), ('fwhm', 'float64', 'arcsec', 'FWHM of the stars, median of the field'), ('clouds', 'float64', 'mag', 'extinction against a clear night, from the Rubin zero points'),
        ('lopsided', 'float64', '%', 'largest first harmonic of the light around bright stars in rings between 3 and 8 arcsec radius, over the mean light of the ring; above 20: telescope motion'), ('direction', 'float64', 'deg', 'direction of the excess light, from x_t towards the zenith'),
        ('distortion', 'float64', 'mas', 'largest distance of the stars of a detector from the static model and a polynomial of degree 4 of the visit: turbulence; above 150 the astrometric solution of the visit needs a look'),
        ('stray', 'string', None, 'stray light: streak, with the bit STRAY_LIGHT in lsstcam/mask/<night>/mask-<visit>.fits; look = perhaps one, along the CCDs, no mask; line = a line without a bright source at 19 to 27 deg, probably a satellite; possible = such a source, no line found; - = nothing; ? = not looked for'),
        ('bad_ccds', 'string', None, 'detectors that failed a test (background, flat, flux, WCS, shape), separated by commas; - if none')]
def write_quality(rows, root):
    from astropy.table import Table
    fn = '%s/lsstcam/dp2/visit_quality.ecsv' % root; old = {}
    if os.path.exists(fn): T = Table.read(fn, format='ascii.ecsv'); old = {int(r['visit']): [r[c[0]] if c[0] in T.colnames else (np.nan if c[1] != 'string' else '?') for c in COLS] for r in T}
    old.update({q['visit']: [q['visit'], q['band'], q['nccd'], round(q['fwhm'], 2), round(q['clouds'], 2), round(q['lopsided'], 1), round(q['direction'], 0), round(q['distortion'], 0), q.get('stray', '?'), ','.join(sorted(set(q['bad']) | set(q['failed']))) or '-'] for q in rows})
    T = Table(rows=[old[v] for v in sorted(old)], names=[c[0] for c in COLS])
    for n, t, u, d in COLS: T[n].description = d; T[n].unit = u
    T.meta['comments'] = ['Measured quality of the Rubin DP2 visit images on disk (legacypipe.forward.visit_check).  Numbers only: what must not be used is in lsstcam/raw/<night>/manifest-<night>.ecsv and dp2/bad_images.ecsv.']
    T.write(fn + '.part', format='ascii.ecsv', overwrite=True); os.chmod(fn + '.part', 0o640); os.replace(fn + '.part', fn)

def main():
    p = argparse.ArgumentParser(); p.add_argument('visits', nargs='*'); p.add_argument('--list'); p.add_argument('--stamps'); p.add_argument('--nproc', type=int, default=16); p.add_argument('--no-mark', action='store_true'); p.add_argument('--dry-run', action='store_true'); a = p.parse_args(); os.umask(0o027)
    V = sorted(set([int(v) for v in a.visits] + ([int(l.split()[0]) for l in open(a.list) if l.strip() and l[0] != '#'] if a.list else []))); S, tmp = stamps_of(V, a.stamps, a.nproc); root = fppaths.data_dir(write=True); R = []
    from multiprocessing.pool import ThreadPool
    with ThreadPool(min(a.nproc, 16)) as P: Q = P.map(summary, V)
    for v, q in zip(V, Q):
        q['visit'] = v; q['lopsided'], q['direction'], q['fwhm'] = motion(S[v]) if v in S else (np.nan,) * 3; R.append(q); say = ''
        if q['lopsided'] > MOTION_BAD: t = 'telescope motion or doubled images: light around bright stars lopsided by %.0f%%' % q['lopsided']; say += '  MOTION -> ' + ('raw manifest (not marked)' if a.dry_run or a.no_mark else bad_images.mark_raw(v, t))
        if q['bad']: say += '  BACKGROUND %s -> ' % ','.join(sorted(q['bad'])) + ('dp2 list (not marked)' if a.dry_run or a.no_mark else bad_images.list_reduced(v, q['band'], q['bad'], 'background failed: its noise is more than %.1f times that of the variance plane' % NOISE_BAD))
        try: O = detectors(v, a.nproc, q['clouds'])
        except Exception as ex: O = {}; say += '  TESTS PER DETECTOR FAILED: ' + repr(ex)[:200]
        dp = [o['dpos'] for o in O.values() if np.isfinite(o['dpos']) and o['n'] >= NMIN]; q['distortion'] = max(dp) if dp else np.nan; q['failed'] = sorted(n for n, o in O.items() if o['bad'])
        rawbad = {}
        for n in q['failed']:
            tests = [t_[0] for t_ in O[n]['bad']]; raw = [t_[1] for t_ in O[n]['bad'] if t_[0] == 'shape']; red = [t_[1] for t_ in O[n]['bad'] if t_[0] in ('flat', 'flux', 'WCS')]; say += '  %s %s' % (n, '; '.join(t_[1] for t_ in O[n]['bad']))
            if a.dry_run or a.no_mark: say += ' (not marked)'; continue
            if red: say += ' -> ' + bad_images.list_reduced(v, q['band'], [n], '; '.join(red))
            if raw: rawbad[n] = '; '.join(raw)
        if rawbad: say += ' -> raw manifest: ' + bad_images.mark_raw(v, '; '.join('%s: %s' % x for x in sorted(rawbad.items())), bad=False, ccds=sorted(rawbad))
        try:
            X = stray_light.look(v, a.nproc); q['stray'], t = stray_light.verdict(X); say += '  STRAY LIGHT: ' * bool(t) + t
            if q['stray'] == 'streak': say += ' (no mask written)' if a.dry_run or a.no_mark else ' -> %s' % (stray_light.write_mask(v, X['band'], stray_light.build_mask(X['T'], X['A'], X['lines']) & X['ok'], ', '.join('%s %.1f' % (o[0], o[1]) for o in X['sources'][:3]), 'automatic (visit_check)')[0] or 'has a mask already')
        except Exception as ex: q['stray'] = '?'; say += '  STRAY LIGHT NOT TESTED: ' + repr(ex)[:200]
        if not np.isfinite(q['lopsided']): say += '  motion not measured'
        print('%d %s %d CCDs FWHM %.2f clouds %.2f mag lopsided %.0f%%%s' % (v, q['band'], q['nccd'], q['fwhm'], q['clouds'], q['lopsided'], say), flush=True)
    if not a.dry_run: write_quality(R, root)
    if tmp: shutil.rmtree(tmp)
    print('VISITCHECKDONE %d visits; motion in %d; failed detectors in %d' % (len(V), sum(q['lopsided'] > MOTION_BAD for q in R), sum(bool(q['bad'] or q['failed']) for q in R)))
if __name__ == '__main__': main()
