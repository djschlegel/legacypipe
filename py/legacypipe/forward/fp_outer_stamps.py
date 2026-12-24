"""Stamps of bright Gaia stars in LSSTCam visit images, turned into the frame of the telescope, for measuring the PSF beyond its core
(wings, diffraction spikes) in every filter.

usage: python -m legacypipe.forward.fp_outer_stamps LIST OUTDIR [NPROC] [PART/NPARTS]      LIST: one visit number per line

Frame: that of the telescope, fixed in the focal plane: y_t is the direction of the zenith at the boresight carried over the field in the
tangent plane, x_t = E cos q - N sin q, y_t = E sin q + N cos q, q its position angle at the star (up_pa).  Pixels are averaged into square bins, saturated and otherwise bad pixels left out
(mask planes of rubin_svi.REJECT_PLANES) and pixels near other Gaia stars too; no sky is subtracted beyond what the visit image has.
OUTDIR/stamps-<visit>.npz: per star source_id, g, bp_rp, ra, dec, ccd, x, y, tx, ty (field position [deg] in the telescope frame), camrot
(angle of the detector's x axis from x_t [deg]), f35 (flux within 3.5 arcsec radius [nmgy], NaN if a pixel is bad), fine (97 x 97 bins of 0.25 arcsec), and for
the stars with wide = True coarse (241 x 241 bins of 0.5 arcsec); fluxes in nmgy per 0.2 x 0.2 arcsec pixel."""
import sys, os, time, numpy as np
from legacypipe.forward import fppaths, rubin_svi
from legacypipe.forward.fp_lsst import NJY_PER_NMGY, SITE_LAT, SITE_LON
NF, DF, NC, DC = 97, 0.25, 241, 0.5
GWIDE, GMAX = 13., 17.5
def unit(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec); return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)
def zenith_angle_pa(ra, dec, mjd_utc):
    """Position angle (North through East) [deg] of the zenith at (ra, dec), and the zenith distance [deg]; good to about 0.2 deg (precession included)."""
    T = (mjd_utc - 51544.5) / 36525.; lst = 280.46061837 + 360.98564736629 * (mjd_utc - 51544.5) + SITE_LON
    ra = np.asarray(ra) + (3.075 + 1.336 * np.sin(np.deg2rad(ra)) * np.tan(np.deg2rad(dec))) * T * 100 / 240.; dec = np.asarray(dec) + 20.04 * np.cos(np.deg2rad(ra)) * T * 100 / 3600.
    h = np.deg2rad(lst - ra); d = np.deg2rad(dec); p = np.deg2rad(SITE_LAT)
    q = np.arctan2(np.sin(h), np.tan(p) * np.cos(d) - np.sin(d) * np.cos(h)); z = np.arccos(np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h))
    return np.rad2deg(q), np.rad2deg(z)
def up_pa(ra, dec, bore, q0):
    """Position angle [deg] at (ra, dec) of the direction that has position angle q0 [deg] at the boresight, straight in the tangent plane:
    the diffraction spikes and everything else fixed to the telescope keep a constant angle to it over the field."""
    def tan(r, d):
        r, d, rb, db = np.deg2rad([r, d, bore[0], bore[1]]); c = np.sin(db) * np.sin(d) + np.cos(db) * np.cos(d) * np.cos(r - rb)
        return np.cos(d) * np.sin(r - rb) / c, (np.cos(db) * np.sin(d) - np.sin(db) * np.cos(d) * np.cos(r - rb)) / c
    e = 1e-3; c = np.cos(np.deg2rad(dec)); a, b = tan(ra, dec); a1, b1 = tan(ra + e / c, dec); a2, b2 = tan(ra, dec + e)
    M = np.array([[a1 - a, a2 - a], [b1 - b, b2 - b]]); v = np.linalg.solve(M, np.array([np.sin(np.deg2rad(q0)), np.cos(np.deg2rad(q0))]) * np.deg2rad(e)); return np.rad2deg(np.arctan2(v[0], v[1]))
_G = {}
def _one(arg):
    zfn, name, det, off, size = arg
    try: return _ccd(zfn, det, off, size)
    except Exception as ex: return ('error', det, repr(ex)[:200])
def _ccd(zfn, det, off, size):
    G = _G['gaia']; mjd = _G['mjd']; bore = _G['bore']
    with open(zfn, 'rb') as f: f.seek(off); s = rubin_svi.SVI(data=f.read(size))
    img = s.img / NJY_PER_NMGY; mk = s.mask; mk = mk[..., 0] if mk.ndim == 3 else mk; H, W = img.shape
    bits = sum(1 << s.planes.index(p) for p in rubin_svi.REJECT_PLANES if p in s.planes); good = ((mk.astype(np.int64) & bits) == 0) & np.isfinite(img) & (s.var > 0)
    img = np.where(good, img, 0.); c = np.array(s.pix2sky(W / 2., H / 2.)); near = np.flatnonzero(_G['u'] @ unit(*c) > np.cos(np.deg2rad(0.2)))
    x, y = s.sky2pix(G['ra'][near], G['dec'][near]); g = G['g'][near]; ok = (x > -400) & (x < W + 400) & (y > -400) & (y < H + 400); near, x, y, g = near[ok], x[ok], y[ok], g[ok]
    # mask around every Gaia star, wider for brighter ones; the target's own disk is given back below
    rm = np.clip(3. * 10 ** (0.14 * (18. - g)), 1.5, 60.) / 0.2
    inside = (x > 20) & (x < W - 20) & (y > 20) & (y < H - 20) & (g < GMAX); rows = []; J = s.jacobian(W / 2., H / 2.); nmid = 0
    for i in np.flatnonzero(inside)[np.argsort(g[inside])]:
        wide = g[i] < GWIDE
        d = np.hypot(x - x[i], y - y[i]) * 0.2; o = np.arange(len(x)) != i; dg = g - g[i]
        if np.any(o & (d < 12.) & (dg < 5.)) or np.any(o & (d < 60.) & (dg < 0.)): continue
        if not wide:
            if np.any(o & (d < 25.) & (dg < 1.)): continue
            if g[i] > 15.5:
                nmid += 1
                if nmid > 6: continue
        half = int((62. if wide else 13.) * 1.45 / 0.2); ix, iy = int(round(x[i])), int(round(y[i])); x0, x1, y0, y1 = max(0, ix - half), min(W, ix + half + 1), max(0, iy - half), min(H, iy + half + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]; ok = good[y0:y1, x0:x1].copy(); px = xx - x[i]; py = yy - y[i]
        for k in np.flatnonzero(o & (d < (90. if wide else 20.)) & (dg < 7.5)):
            r = rm[k] * (0.6 if wide else 0.5); r = min(r, max(d[k] / 0.2 - 10., 8.)); a0, a1, b0, b1 = max(x0, int(x[k] - r)), min(x1, int(x[k] + r) + 2), max(y0, int(y[k] - r)), min(y1, int(y[k] + r) + 2)
            if a0 < a1 and b0 < b1: ok[b0 - y0:b1 - y0, a0 - x0:a1 - x0] &= (xx[b0 - y0:b1 - y0, a0 - x0:a1 - x0] - x[k]) ** 2 + (yy[b0 - y0:b1 - y0, a0 - x0:a1 - x0] - y[k]) ** 2 > r * r
        E = J[0, 0] * px + J[0, 1] * py; N = J[1, 0] * px + J[1, 1] * py; ra, dec = G['ra'][near[i]], G['dec'][near[i]]; zd = zenith_angle_pa(ra, dec, mjd)[1]; q = up_pa(ra, dec, bore, _G['q0']); cq, sq = np.cos(np.deg2rad(q)), np.sin(np.deg2rad(q))
        X = E * cq - N * sq; Y = E * sq + N * cq; v = img[y0:y1, x0:x1]
        def binned(n, st):
            a = np.floor(X / st + n / 2.).astype(int); b = np.floor(Y / st + n / 2.).astype(int); m = ok & (a >= 0) & (a < n) & (b >= 0) & (b < n); j = b[m] * n + a[m]
            c_ = np.bincount(j, minlength=n * n); s_ = np.bincount(j, weights=v[m], minlength=n * n); return np.where(c_ > 0, s_ / np.maximum(c_, 1), np.nan).astype('f4').reshape(n, n)
        rr = np.hypot(E, N); ap = rr < 3.5; full = min(ix, iy, W - 1 - ix, H - 1 - iy) > 20
        dx = (ra - bore[0]) * np.cos(np.deg2rad(dec)); dy = dec - bore[1]; e1 = np.array([J[0, 0] * cq - J[1, 0] * sq, J[0, 0] * sq + J[1, 0] * cq])
        rows.append(dict(source_id=G['source_id'][near[i]], g=g[i], bp_rp=G['bp_rp'][near[i]], ra=ra, dec=dec, ccd=det, x=x[i], y=y[i], tx=dx * cq - dy * sq, ty=dx * sq + dy * cq, camrot=np.rad2deg(np.arctan2(e1[1], e1[0])), q=q, zd=zd,
                         f35=float(v[ap].sum()) if full and ok[ap].all() else np.nan, wide=wide, fine=binned(NF, DF), coarse=binned(NC, DC) if wide else None))
    return rows
def visit_gaia(s):
    """(Gaia stars G < 20 within 1.95 deg of the boresight at the epoch of the visit: dict source_id, g, bp_rp, ra, dec; mid-exposure MJD (UTC); boresight) of a visit, s: SVI of one of its detectors"""
    import healpy as hp
    from legacypipe.forward.fp_centroid import gaia_pix
    from legacypipe.forward.fp_distort import gaia_epoch
    o = s.meta['obs_info']; jb = sum(o['datetime_begin']) - 2400000.5; je = sum(o['datetime_end']) - 2400000.5; mjd = 0.5 * (jb + je) - 37. / 86400.; bore = [float(t) for t in o['tracking_radec']]
    vc = unit(*bore); G = []
    for p in hp.query_disc(32, vc, np.deg2rad(1.95), inclusive=True, nest=True):
        g_ = gaia_pix(p, 20.1); G.append(g_[(g_['PHOT_G_MEAN_MAG'] < 20.) & (unit(g_['RA'], g_['DEC']) @ vc > np.cos(np.deg2rad(1.95)))])
    G = np.concatenate(G); ra, dec = gaia_epoch(G['RA'], G['DEC'], G['PMRA'], G['PMDEC'], G['PARALLAX'], G['REF_EPOCH'], mjd + 69.184 / 86400.)
    return dict(source_id=np.array(G['SOURCE_ID']), g=np.array(G['PHOT_G_MEAN_MAG'], float), bp_rp=np.array(G['BP_RP'], float), ra=ra, dec=dec), mjd, bore
def main():
    import multiprocessing as mp
    lst, out = sys.argv[1:3]; nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 100; k, n = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0/1').split('/')]
    os.makedirs(out, exist_ok=True); vis = [int(l.split()[0]) for l in open(lst) if l.strip() and l[0] != '#'][k::n]
    from legacypipe.forward import bad_images
    if os.environ.get('VISIT_CHECK', '0') != '1': vis = bad_images.usable('lsst', vis)          # visit_check itself measures every visit
    for v in vis:
        fn = '%s/stamps-%d.npz' % (out, v); t0 = time.time()
        if os.path.exists(fn): continue
        zfn = fppaths.rubin_visit_zip(v); M = fppaths.rubin_members(zfn); b_ = bad_images.bad_ccds('lsst', v); M = [m for m in M if not ({str(m[0]), str(m[1])} & b_)]
        with open(zfn, 'rb') as f: s = rubin_svi.SVI(parts=rubin_svi.read_meta(f, M[0][2]))
        o = s.meta['obs_info']; G, mjd, bore = visit_gaia(s); ra, dec = G['ra'], G['dec']
        _G.update(gaia=G, u=unit(ra, dec), mjd=mjd, bore=bore, q0=float(zenith_angle_pa(bore[0], bore[1], mjd)[0]))
        with mp.get_context('fork').Pool(nproc) as pool: R = pool.map(_one, [(zfn, a, b, c, d) for a, b, c, d in M], chunksize=1)
        err = [r for r in R if isinstance(r, tuple)]; R = [q for r in R if not isinstance(r, tuple) for q in r]
        if not R: print(v, 'no stars', err[:2], flush=True); continue
        D = {q: np.array([r[q] for r in R]) for q in R[0] if q not in ('coarse',)}; D['coarse'] = np.array([r['coarse'] for r in R if r['wide']], 'f4').reshape(-1, NC, NC)
        np.savez(fn + '.tmp.npz', visit=v, q0=_G['q0'], band=str(s.meta['band']), mjd=mjd, bore=bore, airmass=float(o['boresight_airmass']), **D); os.rename(fn + '.tmp.npz', fn)
        print('%d %s: %d CCDs, %d with an error %s, %d stars, %d wide, %.0f s' % (v, s.meta['band'], len(M), len(err), err[:1], len(R), D['wide'].sum(), time.time() - t0), flush=True)
    print('STAMPSDONE')
if __name__ == '__main__': main()
