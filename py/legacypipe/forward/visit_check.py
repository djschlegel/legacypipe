"""Quality check of LSSTCam visits (Rubin DP2 visit images), run on every visit when it is downloaded (rubin_fetch_job.sh).

What it looks for                                                                  where it is entered (bad_images.py: what these lists mean and who reads them)
  motion     the telescope moved while the shutter was open: a streak or a second   raw manifest of the night: flag = bad
             image next to every star.  Seen as lopsided light: above 20% in a
             ring between 3 and 8 arcsec radius around bright stars
  bad CCD    background noise measured by Rubin more than 1.6 times the noise of    dp2/bad_images.ecsv, with the detector
             the variance plane: failed background, for example from a wrong flat
             (detector 1 from 2025-12-18: one amplifier of the flat 600 times low)
  numbers    clouds (extinction from the zero points), seeing, lopsidedness,        dp2/visit_quality.ecsv, one line per visit; no judgment
             number of detectors
Entries that exist already, by hand or from an earlier run, are never changed.

usage: python -m legacypipe.forward.visit_check VISIT [VISIT ...] | --list FILE  [--stamps DIR] [--nproc 16] [--no-mark] [--dry-run]      (desiconda; under forward_env.sh)
  --stamps DIR: use DIR/stamps-<visit>.npz where present (fp_outer_stamps.py) instead of measuring them again
  --no-mark: write the table of numbers, but mark nothing
  --dry-run: print only"""
import os, sys, glob, argparse, tempfile, shutil, numpy as np
from legacypipe.forward import fppaths, bad_images
MOTION_BAD, NOISE_BAD = 20., 1.6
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

# ---------------------------------------------------------------- the table of numbers
COLS = [('visit', 'int64', None, 'LSSTCam visit'), ('band', 'string', None, 'filter'), ('nccd', 'int64', None, 'detectors in the visit'), ('fwhm', 'float64', 'arcsec', 'FWHM of the stars, median of the field'), ('clouds', 'float64', 'mag', 'extinction against a clear night, from the Rubin zero points'),
        ('lopsided', 'float64', '%', 'largest first harmonic of the light around bright stars in rings between 3 and 8 arcsec radius, over the mean light of the ring; above 20: telescope motion'), ('direction', 'float64', 'deg', 'direction of the excess light, from x_t towards the zenith'),
        ('bad_ccds', 'string', None, 'detectors with a failed background, separated by commas; - if none')]
def write_quality(rows, root):
    from astropy.table import Table
    fn = '%s/lsstcam/dp2/visit_quality.ecsv' % root; old = {}
    if os.path.exists(fn): T = Table.read(fn, format='ascii.ecsv'); old = {int(r['visit']): [r[c[0]] for c in COLS] for r in T}
    old.update({q['visit']: [q['visit'], q['band'], q['nccd'], round(q['fwhm'], 2), round(q['clouds'], 2), round(q['lopsided'], 1), round(q['direction'], 0), ','.join(sorted(q['bad'])) or '-'] for q in rows})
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
        if not np.isfinite(q['lopsided']): say += '  motion not measured'
        print('%d %s %d CCDs FWHM %.2f clouds %.2f mag lopsided %.0f%%%s' % (v, q['band'], q['nccd'], q['fwhm'], q['clouds'], q['lopsided'], say), flush=True)
    if not a.dry_run: write_quality(R, root)
    if tmp: shutil.rmtree(tmp)
    print('VISITCHECKDONE %d visits; motion in %d; failed detectors in %d' % (len(V), sum(q['lopsided'] > MOTION_BAD for q in R), sum(bool(q['bad']) for q in R)))
if __name__ == '__main__': main()
