"""Star lists for the LSSTCam static distortion solution (fp_distort.py) from Rubin's DP2 source catalog (files of
dp2_fetch_sources.py): pixel centroids x, y per detector.  Rubin's ra, dec are used only to match each source to Gaia ($FORWARD_GAIA_DIR/healpix);
the Gaia position at mid-exposure (proper motion and parallax) is then moved to apparent azimuth and refracted altitude.
usage: python -m legacypipe.forward.fp_distort_lsst SELECTION.ecsv SOURCEROOT OUTROOT NPROC      writes OUTROOT/<band>/"""
import sys, os, json, numpy as np, fitsio, healpy as hp, multiprocessing as mp
from scipy.spatial import cKDTree
from legacypipe.forward.fp_distort import apparent_altaz, gaia_epoch, gaia_read_pix, gaia_release
SITE = (-70.749417, -30.244639, 2663.)                # Rubin Observatory: East longitude, latitude [deg], height [m]
LAM = dict(u=0.37, g=0.48, r=0.62, i=0.754, z=0.869, y=0.971); PRES, TEMP = 742., 10.
GCOLS = ['SOURCE_ID', 'RA', 'DEC', 'PMRA', 'PMDEC', 'PARALLAX', 'REF_EPOCH', 'PHOT_G_MEAN_MAG', 'BP_RP']
RAFTS = ['R01', 'R02', 'R03', 'R10', 'R11', 'R12', 'R13', 'R14', 'R20', 'R21', 'R22', 'R23', 'R24', 'R30', 'R31', 'R32', 'R33', 'R34', 'R41', 'R42', 'R43']
CCDS = ['%s_S%d%d' % (r, i, j) for r in RAFTS for i in range(3) for j in range(3)]          # detector number = index (R22_S11 = 94)
KEYS = ('c', 'x', 'y', 'az', 'alt', 'col', 'g'); CACHE = {}; MINSTAR = 2000        # fewest stars of a visit

def gaia_pix(p):
    if p not in CACHE:
        if len(CACHE) >= 24: CACHE.pop(next(iter(CACHE)))
        CACHE[p] = gaia_read_pix(p, GCOLS, 19., color=True)        # proper motion, parallax and color required
    return CACHE[p]

def unit(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec); return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], 1)

def one(row):
    try:
        v, band, mjd, ra0, dec0, root = row; fn = '%s/%d/source-%d.fits' % (root, v // 100000, v)
        if not os.path.exists(fn): return None
        T = fitsio.read(fn); ok = np.isfinite(T['x']) & np.isfinite(T['y']) & np.isfinite(T['ra']) & (T['extendedness'] < 0.5) & (T['deblend_nChild'] == 0)
        for k in ('pixelFlags_saturated', 'pixelFlags_edge', 'pixelFlags_interpolatedCenter', 'pixelFlags_cr', 'pixelFlags_bad', 'centroid_flag', 'sky_source'): ok &= ~T[k].astype(bool)
        from legacypipe.forward import bad_images
        for b_ in bad_images.bad_ccds('lsst', v): ok &= T['detector'] != CCDS.index(b_)
        T = T[ok]; pix = hp.query_disc(32, hp.ang2vec(ra0, dec0, lonlat=True), np.deg2rad(2.2), inclusive=True, nest=True)
        G = np.concatenate([gaia_pix(p) for p in pix]); ra, dec = gaia_epoch(G['RA'], G['DEC'], G['PMRA'], G['PMDEC'], G['PARALLAX'], G['REF_EPOCH'], mjd + 32.184 / 86400.)
        ug = unit(ra, dec); tr = cKDTree(ug); d, k = tr.query(unit(T['ra'], T['dec']), distance_upper_bound=0.25 / 206264.8); m = np.isfinite(d)
        cnt = np.bincount(k[m], minlength=len(G)); m &= (cnt[np.clip(k, 0, len(G) - 1)] == 1)                       # one source per Gaia star
        close = np.array([len(q) for q in tr.query_ball_point(ug[k[m]], 2.0 / 206264.8)]) > 1; mi = np.flatnonzero(m)[~close]      # no other Gaia star within 2 arcsec
        T = T[mi]; kk = k[mi]
        if len(T) < MINSTAR: return None
        az, alt = apparent_altaz(ra[kk], dec[kk], mjd, 'tai', SITE, LAM[band], PRES, TEMP)
        return dict(band=band, visit=v, mjd=mjd, c=T['detector'].astype('i2'), x=T['x'].astype('f4'), y=T['y'].astype('f4'), az=az, alt=alt, col=G['BP_RP'][kk].astype('f4'), g=G['PHOT_G_MEAN_MAG'][kk].astype('f4'))
    except Exception as ex:
        return dict(error='%s: %s' % (row[0], repr(ex)[:150]))

if __name__ == '__main__':
    from legacypipe.forward import provenance; provenance.begin()
    from astropy.table import Table
    from legacypipe.forward import bad_images
    S = Table.read(sys.argv[1]); n_ = len(S); S = S[[not bad_images.why('lsst', int(v)) for v in S['visit']]]; print('%d of %d visits left out: bad raw exposure or bad DP2 image' % (n_ - len(S), n_), flush=True); src, root, nproc = sys.argv[2], sys.argv[3], int(sys.argv[4])
    rows = [(int(r['visit']), str(r['band']), float(r['expMidptMJD']), float(r['ra_bore']), float(r['dec_bore']), src) for r in S]; info = {int(r['visit']): r for r in S}
    with mp.get_context('fork').Pool(nproc) as pool: R = [r for r in pool.imap(one, rows, chunksize=2) if r is not None]
    for r in R:
        if 'error' in r: print('ERROR', r['error'], flush=True)
    R = [r for r in R if 'error' not in r]
    for b in LAM:
        Rb = [r for r in R if r['band'] == b]
        if not Rb: continue
        d = '%s/%s' % (root, b); os.makedirs(d, exist_ok=True); ns = [len(r['x']) for r in Rb]
        np.save(d + '/e.npy', np.repeat(np.arange(len(Rb), dtype='i4'), ns))
        for key in KEYS: np.save('%s/%s.npy' % (d, key), np.concatenate([r[key] for r in Rb]))
        E = Table(dict(visit=[r['visit'] for r in Rb], mjd=[r['mjd'] for r in Rb], exptime=[float(info[r['visit']]['expTime']) for r in Rb], airmass=[float(info[r['visit']]['airmass']) for r in Rb],
                       skyRotation=[float(info[r['visit']]['skyRotation']) for r in Rb], target=[str(info[r['visit']]['target']) for r in Rb], nstar=ns))
        E['mjd'].unit = 'd'; E['exptime'].unit = 's'; E['skyRotation'].unit = 'deg'; E.meta['comments'] = ['visits of the LSSTCam star lists (fp_distort_lsst.py); mjd: TAI at mid-exposure; e.npy indexes the rows']
        E.write(d + '/exposures.ecsv', format='ascii.ecsv', overwrite=True)
        json.dump(dict(provenance=provenance.meta(), camera='lsstcam', band=b, ccdnames=CCDS, nx=4096, ny=4004, xc=2036., xs=2048., yc=2000., ys=2002., lam=LAM[b], pressure=PRES, temperature=TEMP, site=SITE, expkey='visit',
                       gaia=gaia_release(), source='dp2.Source centroids (S/N > 40) matched to Gaia %s at epoch' % gaia_release()), open(d + '/meta.json', 'w'), indent=1)
        print('%s: %d visits, %d stars (median %d per visit)' % (b, len(Rb), sum(ns), np.median(ns)), flush=True)
    print('EXTRACTDONE')
