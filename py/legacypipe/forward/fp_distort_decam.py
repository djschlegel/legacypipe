"""Star lists for the DECam static distortion solution (fp_distort.py) from the per-star files of the DR11 zero-point fits
(legacyzpts *-photom.fits), read in place: pixel centroids x_fit, y_fit per CCD and the Gaia source identifier.  The Gaia
position is recomputed here from the Gaia catalog ($FORWARD_GAIA_DIR/healpix) with proper motion and parallax at
mid-exposure, then moved to apparent azimuth and refracted altitude.  The files' ra_now, dec_now are used only to find the
catalog files and to find the stars whose identifier differs between Gaia releases (about 2% from DR3 to DR4): those are
matched by position, within 0.1 arcsec at the epoch.  G and BP-RP are taken from the Gaia catalog, not from the files.
x_fit - x_ref (the centroid minus the position predicted by the CP WCS) is kept only to compare the two solutions.
Exposures are processed in chunks of 400, each written to OUTROOT/chunks/ (a rerun skips the chunks already there); the last
step joins them into OUTROOT/<band>/ for g, r, i, z, Y.
usage: python -m legacypipe.forward.fp_distort_decam LIST OUTROOT NPROC [MAXFILES]"""
import sys, os, re, json, numpy as np, fitsio, multiprocessing as mp
import healpy as hp
from scipy.spatial import cKDTree
from legacypipe.forward.fp_distort import apparent_altaz, gaia_epoch, gaia_read_pix, gaia_release
GCOLS = ['SOURCE_ID', 'RA', 'DEC', 'PMRA', 'PMDEC', 'PARALLAX', 'REF_EPOCH', 'PHOT_G_MEAN_MAG', 'BP_RP']
SITE = (-70.806525, -30.169661, 2207.)                # Blanco telescope: East longitude, latitude [deg], height [m]
LAM = dict(g=0.48, r=0.64, i=0.78, z=0.92, Y=0.99); PRES, TEMP = 778., 12.
CCDS = ['N%d' % k for k in range(1, 32)] + ['S%d' % k for k in range(1, 32)]; CI = {n: k for k, n in enumerate(CCDS)}
COLS = ['expnum', 'ccdname', 'filter', 'exptime', 'airmass', 'x_fit', 'y_fit', 'x_ref', 'y_ref', 'ra_now', 'dec_now', 'gaia_sourceid',
        'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag', 'dpsfmag', 'fracmasked']

def mjd_of(base):                                      # c4d_YYMMDD_HHMMSS: UT start of the exposure
    m = re.match(r'c4d_(\d\d)(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)', base); y, mo, d, hh, mi, ss = [int(v) for v in m.groups()]; y += 2000
    a = (14 - mo) // 12; yy = y + 4800 - a; mm = mo + 12 * a - 3
    jdn = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 2400001 + (hh + mi / 60. + ss / 3600.) / 24.

CACHE = {}
def gaia_pix(p):                                       # Gaia stars of one healpix pixel (nside 32), G < 18.1, 48 pixels kept in memory
    if p not in CACHE:
        if len(CACHE) >= 48: CACHE.pop(next(iter(CACHE)))
        CACHE[p] = gaia_read_pix(p, GCOLS, 18.1)
    return CACHE[p]

def unit(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec); return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], 1)

KEYS = ('c', 'x', 'y', 'az', 'alt', 'col', 'g', 'dxr', 'dyr')
def chunk(arg):
    k, files, root = arg; fn = '%s/chunks/chunk-%05d.npz' % (root, k)
    if os.path.exists(fn): return k, 0
    R = [r for r in (one(f) for f in files) if r is not None]; err = [r['error'] for r in R if 'error' in r]; R = [r for r in R if 'error' not in r]
    d = {key: np.concatenate([r[key] for r in R]) if R else np.zeros(0) for key in KEYS}
    for key in ('band', 'expnum', 'mjd', 'exptime', 'airmass'): d[key] = np.array([r[key] for r in R])
    d['fname'] = np.array([r['file'] for r in R])
    d['nstar'] = np.array([len(r['x']) for r in R]); d['errors'] = np.array(err)
    np.savez(fn + '.part.npz', **d); os.rename(fn + '.part.npz', fn); return k, len(err)

def one(fn):
    try:
        T = fitsio.read(fn.replace('/global/cfs/', '/dvs_ro/cfs/'), columns=COLS)
        if len(T) == 0: return None
        band = str(T['filter'][0]).strip()
        if band not in LAM: return None
        ok = (T['gaia_sourceid'] > 0) & np.isfinite(T['ra_now']) & np.isfinite(T['x_fit']) & np.isfinite(T['y_fit']) & (T['dpsfmag'] > 0) & (T['dpsfmag'] < 0.05) \
            & (T['fracmasked'] < 0.05) & (T['phot_g_mean_mag'] > 13.) & (T['phot_g_mean_mag'] < 18.) & (np.abs(T['x_fit'] - T['x_ref']) < 2.) & (np.abs(T['y_fit'] - T['y_ref']) < 2.)
        T = T[ok]; cn = np.array([CI.get(str(s).strip(), -1) for s in T['ccdname']]); T = T[cn >= 0]; cn = cn[cn >= 0]
        if len(T) < 200: return None
        exptime = float(T['exptime'][0]); mjd = mjd_of(os.path.basename(fn)) + 0.5 * exptime / 86400.
        pix = np.unique(hp.ang2pix(32, T['ra_now'].astype(float), T['dec_now'].astype(float), lonlat=True, nest=True))
        G = np.concatenate([gaia_pix(p) for p in pix]); G = G[np.argsort(G['SOURCE_ID'])]
        if len(G) < 200: return None
        k = np.clip(np.searchsorted(G['SOURCE_ID'], T['gaia_sourceid']), 0, len(G) - 1); m = G['SOURCE_ID'][k] == T['gaia_sourceid']
        if not m.all():                                   # identifier of another Gaia release: the catalog star at the same place at this epoch
            un = np.flatnonzero(~m); ut = unit(T['ra_now'].astype(float), T['dec_now'].astype(float)); uc = ut.mean(0); uc /= np.linalg.norm(uc)
            near = np.flatnonzero(np.abs(G['DEC'] - np.rad2deg(np.arcsin(uc[2]))) < 1.5); near = near[unit(G['RA'][near], G['DEC'][near]) @ uc > np.cos(np.deg2rad(1.4))]      # catalog stars on the field of the exposure
            if len(near):
                Gn = G[near]; ra_n, dec_n = gaia_epoch(Gn['RA'], Gn['DEC'], Gn['PMRA'], Gn['PMDEC'], Gn['PARALLAX'], Gn['REF_EPOCH'], mjd + 69.184 / 86400.)
                d, j = cKDTree(unit(ra_n, dec_n)).query(ut[un], distance_upper_bound=0.1 / 206264.8); f = np.isfinite(d); k[un[f]] = near[j[f]]; m[un[f]] = True
        m &= np.bincount(k[m], minlength=len(G))[k] == 1            # one centroid per Gaia star
        T = T[m]; cn = cn[m]; G = G[k[m]]
        if len(T) < 200: return None
        ra, dec = gaia_epoch(G['RA'], G['DEC'], G['PMRA'], G['PMDEC'], G['PARALLAX'], G['REF_EPOCH'], mjd + 69.184 / 86400.)
        if len(T) < 200: return None
        az, alt = apparent_altaz(ra, dec, mjd, 'utc', SITE, LAM[band], PRES, TEMP)
        col = G['BP_RP'].astype('f4'); col[(col == 0) | ~np.isfinite(col)] = np.nan            # a missing color is 0 in the catalog files
        return dict(band=band, expnum=int(T['expnum'][0]), mjd=mjd, exptime=exptime, airmass=float(T['airmass'][0]), file=fn, c=cn.astype('i1'), x=T['x_fit'].astype('f4'),
                    y=T['y_fit'].astype('f4'), az=az, alt=alt, col=col, g=G['PHOT_G_MEAN_MAG'].astype('f4'), dxr=(T['x_fit'] - T['x_ref']).astype('f4'), dyr=(T['y_fit'] - T['y_ref']).astype('f4'))
    except Exception as ex:
        return dict(error='%s: %s' % (os.path.basename(fn), repr(ex)[:120]))

if __name__ == '__main__':
    from legacypipe.forward import provenance; provenance.begin()
    from astropy.table import Table
    files = [s.strip() for s in open(sys.argv[1]) if s.strip()]; root = sys.argv[2]; nproc = int(sys.argv[3])
    pri = lambda f: ('_ls11-' in f) * 4 + ('_ls10-' in f) * 3 + ('_v1-' in f) * 2 + ('DECam_CP-DR11' in f)       # one file per exposure: newest reduction
    best = {}
    for f in files:
        k = os.path.basename(f)[:17]
        if k not in best or pri(f) > pri(best[k]): best[k] = f
    files = sorted(best.values(), key=os.path.basename)
    if len(sys.argv) > 4: files = files[::max(1, len(files) // int(sys.argv[4]))]
    print('%d exposures (one file each)' % len(files), flush=True); os.makedirs(root + '/chunks', exist_ok=True); nerr = 0
    tasks = [(k, files[i:i + 400], root) for k, i in enumerate(range(0, len(files), 400))]
    with mp.get_context('fork').Pool(nproc) as pool:
        for n, (k, ne_) in enumerate(pool.imap_unordered(chunk, tasks)):
            nerr += ne_
            if n % 20 == 0: print('chunk', n, 'of', len(tasks), flush=True)
    print('errors:', nerr, flush=True); parts = {b: {key: [] for key in KEYS} for b in LAM}; ex = {b: {key: [] for key in ('expnum', 'mjd', 'exptime', 'airmass', 'nstar', 'fname')} for b in LAM}
    for k in range(len(tasks)):
        Ck = np.load('%s/chunks/chunk-%05d.npz' % (root, k)); off = np.concatenate([[0], np.cumsum(Ck['nstar'])]).astype(int); arr = {key: Ck[key] for key in KEYS}
        meta = {key: Ck[key] for key in ('band', 'expnum', 'mjd', 'exptime', 'airmass', 'nstar', 'fname')}
        for j in range(len(meta['band'])):
            b = str(meta['band'][j])
            for key in KEYS: parts[b][key].append(arr[key][off[j]:off[j + 1]])
            for key in ex[b]: ex[b][key].append(meta[key][j])
    for b in LAM:
        if not ex[b]['nstar']: continue
        d = '%s/%s' % (root, b); os.makedirs(d, exist_ok=True); ns = [int(v) for v in ex[b]['nstar']]
        np.save(d + '/e.npy', np.repeat(np.arange(len(ns), dtype='i4'), ns))
        for key in KEYS: np.save('%s/%s.npy' % (d, key), np.concatenate(parts[b][key])); parts[b][key] = None
        cat = lambda key: np.array(ex[b][key])
        E = Table(dict(expnum=cat('expnum'), mjd=cat('mjd'), exptime=cat('exptime'), airmass=cat('airmass'), nstar=ns, file=cat('fname')))
        E['mjd'].unit = 'd'; E['exptime'].unit = 's'; E.meta['comments'] = ['exposures of the DECam star lists (fp_distort_decam.py); mjd: UTC at mid-exposure; e.npy indexes the rows']
        E.write(d + '/exposures.ecsv', format='ascii.ecsv', overwrite=True)
        json.dump(dict(provenance=provenance.meta(), camera='decam', band=b, ccdnames=CCDS, nx=2046, ny=4094, xc=1023.5, xs=1023., yc=2047.5, ys=2047., lam=LAM[b], pressure=PRES, temperature=TEMP, site=SITE, expkey='expnum',
                       gaia=gaia_release(), source='legacyzpts *-photom.fits, dr11-attic/zpt/decam; Gaia %s at epoch' % gaia_release()), open(d + '/meta.json', 'w'), indent=1)
        print('%s: %d exposures, %d stars' % (b, len(ns), sum(ns)), flush=True)
    print('EXTRACTDONE')
