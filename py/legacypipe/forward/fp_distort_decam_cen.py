"""Star lists for the DECam static distortion solution (fp_distort.py) from the centroids measured on every exposure of the DR11
CCD table (fp_centroid.py: CENDIR/exposures.fits and CENDIR/chunks/centroid-<chunk>.fits).  Same output as fp_distort_decam.py:
OUTROOT/<band>/ for g, r, i, z, Y with e, c, x, y, az, alt, col, g, dxr, dyr (.npy), exposures.ecsv and meta.json; in addition
xerr.npy (formal centroid error, mean of x and y, pixels) and, in exposures.ecsv, the columns used (the exposure has a CCD with
ccd_cuts = 0 in DR11), nfit (stars written by the centroid run) and chunk.
A star is kept if G < GMAX, less than 5% of its stamp is masked, the fitted position is within 2 pixels of the pipeline WCS, and
the formal error is below 0.1 pixel in x and y; an exposure is kept if it has 200 such stars.  The Gaia position at mid-exposure
(proper motion and parallax) is the one the centroid run stored; it is moved here to apparent azimuth and refracted altitude
with the nominal weather (the fit replaces it by the measured weather, fp_distort_weather.py).  x, y: fitted centroids,
(0, 0) = center of the first pixel; dxr, dyr: fit minus pipeline WCS (kept only to compare).
Exposures measured again (CENDIR/redo/chunks/centroid-*.fits, see studies/centroid_redo_list.py) replace their first measurement.
An exposure with more than MAXSTAR such stars (crowded fields: up to 700,000 Gaia stars per exposure toward the LMC) keeps the
MAXSTAR stars with the smallest hash of their Gaia source_id (the same stars in every exposure of a field).
usage: python -m legacypipe.forward.fp_distort_decam_cen CENDIR OUTROOT NPROC [GMAX=18] [MAXSTAR=30000]"""
import sys, os, json, glob, numpy as np, fitsio, multiprocessing as mp
from legacypipe.forward.fp_distort import apparent_altaz, gaia_release
from legacypipe.forward.fp_distort_decam import SITE, LAM, PRES, TEMP, CCDS, CI
KEYS = ('c', 'x', 'y', 'az', 'alt', 'col', 'g', 'dxr', 'dyr', 'xerr')
MAXSTAR = [30000]
REDONE = set()                                          # exposures measured again: taken from the redo files only

def chunk(arg):
    fn, root, gmax, ck, redo = arg; out = '%s/chunks/chunk-%06d.npz' % (root, ck)
    if os.path.exists(out): return ck, 0, 0
    S = fitsio.read(fn, ext='STARS'); E = fitsio.read(fn, ext='EXPOSURES'); R = []; M = []; nerr = 0
    o = np.argsort(S['expnum'], kind='stable'); S = S[o]; b0 = np.searchsorted(S['expnum'], E['expnum']); b1 = np.searchsorted(S['expnum'], E['expnum'], side='right')
    for j, e in enumerate(E):
        band = (e['band'].decode() if isinstance(e['band'], bytes) else str(e['band'])).strip(); err = (e['error'].decode() if isinstance(e['error'], bytes) else str(e['error'])).strip()
        if not redo and int(e['expnum']) in REDONE: continue
        if err: nerr += 1
        if err or band not in LAM: continue
        s = S[b0[j]:b1[j]]; ok = (s['g'] < gmax) & (s['fracmasked'] < 0.05) & (np.abs(s['dx_ref']) < 2.) & (np.abs(s['dy_ref']) < 2.) & (s['x_err'] < 0.1) & (s['y_err'] < 0.1) & np.isfinite(s['x_fit']) & np.isfinite(s['y_fit'])
        cn = np.array([CI.get((c.decode() if isinstance(c, bytes) else str(c)).strip(), -1) for c in s['ccdname']]); ok &= cn >= 0; s = s[ok]; cn = cn[ok]
        if len(s) < 200: continue
        if MAXSTAR[0] and len(s) > MAXSTAR[0]: kk = np.sort(np.argpartition(s['source_id'].astype('u8') * np.uint64(11400714819323198485), MAXSTAR[0])[:MAXSTAR[0]]); s = s[kk]; cn = cn[kk]
        az, alt = apparent_altaz(s['ra'], s['dec'], float(e['mjd_mid']), 'utc', SITE, LAM[band], PRES, TEMP); col = s['bp_rp'].astype('f4'); col[(col == 0) | ~np.isfinite(col)] = np.nan
        R.append(dict(c=cn.astype('i1'), x=s['x_fit'].astype('f4'), y=s['y_fit'].astype('f4'), az=az, alt=alt, col=col, g=s['g'].astype('f4'), dxr=s['dx_ref'].astype('f4'), dyr=s['dy_ref'].astype('f4'), xerr=(0.5 * (s['x_err'] + s['y_err'])).astype('f4')))
        M.append((band, int(e['expnum']), float(e['mjd_mid']), float(e['exptime']), float(e['airmass']), len(s), int(e['nstar'])))
    d = {key: np.concatenate([r[key] for r in R]) if R else np.zeros(0) for key in KEYS}
    for k, key in enumerate(('band', 'expnum', 'mjd', 'exptime', 'airmass', 'nstar', 'nfit')): d[key] = np.array([m[k] for m in M])
    np.savez(out + '.part.npz', **d); os.rename(out + '.part.npz', out); return ck, len(M), nerr

if __name__ == '__main__':
    from legacypipe.forward import provenance; provenance.begin()
    from astropy.table import Table
    cen, root, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3]); gmax = float(sys.argv[4]) if len(sys.argv) > 4 else 18.; MAXSTAR[0] = int(sys.argv[5]) if len(sys.argv) > 5 else 30000
    L = fitsio.read(cen + '/exposures.fits'); dec = lambda v: (v.decode() if isinstance(v, bytes) else str(v)).strip(); info = {int(r['expnum']): (bool(r['used']), int(r['chunk']), dec(r['ooi'])) for r in L}
    fs = sorted(glob.glob(cen + '/chunks/centroid-*.fits')); os.makedirs(root + '/chunks', exist_ok=True); ne = 0; nerr = 0; rf_ = sorted(glob.glob(cen + '/redo/chunks/centroid-*.fits'))
    for f in rf_:
        E_ = fitsio.read(f, ext='EXPOSURES'); REDONE.update(int(x) for x, er in zip(E_['expnum'], E_['error']) if not dec(er))
    print('%d chunk files of %d; %d exposures measured again in %d files; G < %.1f' % (len(fs), L['chunk'].max() + 1, len(REDONE), len(rf_), gmax), flush=True)
    jobs = [(f, root, gmax, int(os.path.basename(f)[9:14]), False) for f in fs] + [(f, root, gmax, 100000 + int(os.path.basename(f)[9:14]), True) for f in rf_]
    with mp.get_context('fork').Pool(nproc) as pool:
        for n, (ck, k, er) in enumerate(pool.imap_unordered(chunk, jobs, chunksize=4)):
            ne += k; nerr += er
            if n % 2000 == 0: print('chunk', n, 'of', len(fs), flush=True)
    print('exposures with an error in the centroid run: %d' % nerr, flush=True); cf = sorted(glob.glob(root + '/chunks/chunk-*.npz'))
    def join(b):
        parts = {key: [] for key in KEYS}; ex = {key: [] for key in ('expnum', 'mjd', 'exptime', 'airmass', 'nstar', 'nfit')}
        for f in cf:
            Ck = np.load(f); sel = np.flatnonzero(Ck['band'] == b)
            if not len(sel): continue
            off = np.concatenate([[0], np.cumsum(Ck['nstar'])]).astype(int); arr = {key: Ck[key] for key in KEYS}
            for j in sel:
                for key in KEYS: parts[key].append(arr[key][off[j]:off[j + 1]])
                for key in ex: ex[key].append(Ck[key][j])
        if not ex['nstar']: return
        d = '%s/%s' % (root, b); os.makedirs(d, exist_ok=True); ns = [int(v) for v in ex['nstar']]; np.save(d + '/e.npy', np.repeat(np.arange(len(ns), dtype='i4'), ns))
        for key in KEYS: np.save('%s/%s.npy' % (d, key), np.concatenate(parts[key])); parts[key] = None
        en = np.array(ex['expnum']); E = Table(dict(expnum=en, mjd=np.array(ex['mjd']), exptime=np.array(ex['exptime']), airmass=np.array(ex['airmass']), nstar=ns, nfit=np.array(ex['nfit']),
                                                    used=np.array([info[int(v)][0] for v in en]), chunk=np.array([info[int(v)][1] for v in en]), file=np.array([info[int(v)][2] for v in en])))
        E['mjd'].unit = 'd'; E['exptime'].unit = 's'; E.meta['comments'] = ['exposures of the DECam star lists (fp_distort_decam_cen.py); mjd: UTC at mid-exposure; e.npy indexes the rows; used: a CCD with ccd_cuts = 0 in DR11; file: the CP image']
        E.write(d + '/exposures.ecsv', format='ascii.ecsv', overwrite=True)
        json.dump(dict(provenance=provenance.meta(), camera='decam', band=b, ccdnames=CCDS, nx=2046, ny=4094, xc=1023.5, xs=1023., yc=2047.5, ys=2047., lam=LAM[b], pressure=PRES, temperature=TEMP, site=SITE, expkey='expnum', gaia=gaia_release(), gmax=gmax, maxstar=MAXSTAR[0],
                       source='fp_centroid.py on the CP images with the DR11 PsfEx models (free positions); Gaia %s at epoch' % gaia_release()), open(d + '/meta.json', 'w'), indent=1)
        print('%s: %d exposures (%d used in DR11), %d stars; %d exposures cut to %d stars' % (b, len(ns), int(np.sum(E['used'])), sum(ns), int(np.sum(np.array(ns) == MAXSTAR[0])), MAXSTAR[0]), flush=True)
    with mp.get_context('fork').Pool(5) as pool: pool.map(join, list(LAM))
    print('EXTRACTDONE')
