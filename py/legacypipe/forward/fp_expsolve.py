"""Astrometric solution of single DECam exposures with the static model held fixed, for the exposures the static fit (fp_distort.py)
does not solve: those it rejects (few stars, or a scatter above 2.5 times the median), and those not in its star lists.  Same model and
conventions as fp_distort.py:   t = A [ f + H(f) + d + C ] + b,   f: static position of the star (fp_static.StaticModel, without the
residual map), d: terms of its CCD for the interval and the night, C: color terms, H: polynomial of degree 2 to 4 of the exposure.
Stars: fp_centroid.py (our PSF fits; Gaia position at mid-exposure), G < 18 (G < 19.5 if there are fewer than 1500), less than 5% masked,
formal error below 0.5 pixel, not in a masked region; weight 1 / (formal error^2 + s^2), s the scatter beyond the formal errors
(found in the fit, at least 10 mas); 5-sigma clip, repeated.  A crowded exposure keeps 5,000 stars (hash of the Gaia source_id).
Degree of H by the number of stars and of filled cells of 1024 pixels: 4 (as in the static fit), 3, 2, or none (affine only).
No solution: fewer than 60 stars or 5 CCDs left, or a scatter above 300 mas per coordinate.
Output: OUTDIR/distortion-<band>-solve.fits and OUTDIR/<band>/{exposures.ecsv, meta.json}, the input of fp_distort_export.py
(USED = F for these exposures), and OUTDIR/solve-<band>.ecsv, one row per exposure with its status.
usage: python -m legacypipe.forward.fp_expsolve CENDIR LIST.fits OUTDIR STARDIRROOT NPROC      LIST: column expnum
  STARDIRROOT: the star lists of the static fit (meta.json per band); CENDIR: exposures.fits and chunks/ of fp_centroid.py"""
import sys, os, json, numpy as np, fitsio, multiprocessing as mp
from astropy.io import fits
from astropy.table import Table
from legacypipe.forward import fppaths, provenance
from legacypipe.forward.fp_static import StaticModel
from legacypipe.forward.fp_distort import apparent_altaz, tangent, tangent_inv, n1_air, mad, gaia_release
from legacypipe.forward.fp_distort_decam import SITE, LAM, PRES, TEMP
from legacypipe.forward.fp_distort_weather import decam_image
HT = [(i, j) for i in range(5) for j in range(5 - i) if i + j >= 2]; ST = {}; S_ = lambda v: (v.decode() if isinstance(v, bytes) else str(v)).strip()

def static(band):
    if band not in ST:
        fn = fppaths.static('decam', 'distortion', 'distortion-%s.fits' % band); F = fits.open(fn); h = F[0].header; C = F['COLOR'].data
        R = [r for r in Table.read(os.path.join(os.path.dirname(fn), 'mask-regions.ecsv'))]
        ST[band] = dict(M=StaticModel(fn), h=h, ie=np.asarray(F['INTERVALS'].data['NIGHT_END'][:-1]), EA=F['CCDINTERVAL'].data.astype(float), nights=np.asarray(F['NIGHTS'].data['NIGHT']), DN=F['CCDNIGHT'].data.astype(float),
                        c=[np.asarray(C[k], float) for k in ('C', 'DCR', 'LAT1', 'LAT3')], mask=[r for r in R if S_(r['band']) in ('', '*', band)] if len(R) and 'band' in R[0].colnames else R)
    return ST[band]

def weather(fn):
    v = [np.nan, np.nan]
    try:
        h = fitsio.read_header(decam_image(fn), ext=0)
        for j, k in enumerate(('PRESSURE', 'OUTTEMP')):
            try: v[j] = float(h[k])
            except Exception: pass
    except Exception: pass
    okt = np.isfinite(v[1]) and -20 < v[1] < 40; okp = okt and np.isfinite(v[0]) and 700 < v[0] < 850
    return (v[0] if okp else PRES), (v[1] if okt else TEMP), okt

def solve(T, e, band, fn):
    """dict of the solution, or a string: why there is none.  T: the STARS rows of the exposure, e: its EXPOSURES row"""
    s = static(band); h = s['h']; M = s['M']; mjd = float(e['mjd_mid']); nt = int(np.floor(mjd - 0.7)); iv = int(np.searchsorted(s['ie'], nt, side='right')); inn = np.flatnonzero(s['nights'] == nt)
    col = T['bp_rp'] - h['COLREF']; kn = s['c'][0]; err = 0.5 * (T['x_err'] + T['y_err']); name = np.array([S_(c) for c in T['ccdname']]); ci = np.array([M.ix.get(c, -1) for c in name]) if len(T) else np.zeros(0, int)
    ok = (T['fracmasked'] < 0.05) & (err < 0.5) & np.isfinite(T['x_fit'] + T['y_fit'] + err) & np.isfinite(col) & (T['bp_rp'] != 0) & (col >= kn[0]) & (col <= kn[-1]) & (ci >= 0)
    if len(T): ok &= np.where(ci >= 0, M.used[ci], False)
    for r in s['mask']:
        if mjd >= (float(r['mjd_min']) if 'mjd_min' in r.colnames else 0.): ok &= ~((name == S_(r['ccdname'])) & (T['x_fit'] >= r['x0']) & (T['x_fit'] <= r['x1']) & (T['y_fit'] >= r['y0']) & (T['y_fit'] <= r['y1']))
    q = ok & (T['g'] < 18.)
    if q.sum() < 1500: q = ok & (T['g'] < 19.5)
    k = np.flatnonzero(q)
    if len(k) < 60: return 'fewer than 60 stars'
    if len(k) > 5000: k = k[np.argpartition(T['source_id'][k].astype('u8') * np.uint64(11400714819323198485), 5000)[:5000]]
    # offsets from the pipeline WCS serve only to drop mismatches: far from the median offset of the exposure
    dx, dy = T['dx_ref'][k].astype(float), T['dy_ref'][k].astype(float); near = np.hypot(dx - np.median(dx), dy - np.median(dy)) < max(3., 6. * np.hypot(mad(dx), mad(dy))); k = k[near]
    T = T[k]; ci = ci[k]; col = col[k]; err = 1e3 * h['SCALE'] * err[k]; x, y = T['x_fit'].astype(float), T['y_fit'].astype(float); P, Tc, meas = weather(fn)
    az, alt = apparent_altaz(T['ra'], T['dec'], mjd, 'utc', SITE, LAM[band], P, Tc); f = np.zeros((len(k), 2)); d = np.zeros((len(k), 2))
    for c in np.unique(ci):
        m = ci == c; f[m] = M.focal(int(c), x[m], y[m], usemap=False); u = (x[m] - h['XC']) / h['XS']; v = (y[m] - h['YC']) / h['YS']; E = s['EA'][iv, c]; D = s['DN'][inn[0], c] if len(inn) else np.zeros(3)
        d[m, 0] = 1e-3 * (E[0] + E[1] * u + E[2] * v + D[0]); d[m, 1] = 1e-3 * (E[3] + E[4] * u + E[5] * v + D[1])
    tz = np.cos(alt) / np.sin(alt); se = (P / PRES) * (TEMP + 273.15) / (Tc + 273.15); rho2 = (f ** 2).sum(1) / 3600. ** 2; dcr = 1e-3 * np.interp(col, kn, s['c'][1]) * tz * (1. + h['KTAN3'] * tz ** 2) * se
    lat = 1e-3 * (np.interp(col, kn, s['c'][2]) + np.interp(col, kn, s['c'][3]) * rho2) / 3600.; Rf = h['RFIELD']; a, b = f[:, 0] / Rf, f[:, 1] / Rf
    vx, vy, vz = np.mean(np.cos(alt) * np.cos(az)), np.mean(np.cos(alt) * np.sin(az)), np.mean(np.sin(alt)); az0 = np.arctan2(vy, vx); alt0 = np.arctan2(vz, np.hypot(vx, vy)); A = None; gd = np.ones(len(k), bool); s0 = 60.
    cell = ci * 100 + (y // 1024).astype(int).clip(0, 3) * 2 + (x // 1024).astype(int).clip(0, 1)
    for it in range(14):
        if gd.sum() < 60 or len(np.unique(ci[gd])) < 5: return 'fewer than 60 stars or 5 CCDs after clipping'
        nc = (np.bincount(cell[gd]) >= 5).sum(); n = gd.sum(); deg = 1 if it < 3 else 4 if (n >= 400 and nc >= 36) else 3 if (n >= 250 and nc >= 21) else 2 if (n >= 120 and nc >= 9) else 1
        t = np.stack(tangent(az, alt, az0, alt0), 1); C = lat[:, None] * f
        if A is not None: C = C + dcr[:, None] * np.linalg.inv(A)[:, 1]
        g = f + d + C; tm = [p for p in HT if sum(p) <= deg]; B = np.stack([g[:, 0], g[:, 1], np.ones(len(k))] + [a ** i * b ** j for i, j in tm], 1); w = 1. / (err ** 2 + s0 ** 2); sw = np.sqrt(w[gd])[:, None]
        sol = np.linalg.lstsq(B[gd] * sw, t[gd] * sw, rcond=None)[0]; A = sol[:2].T.copy(); bb = sol[2].copy(); r = 1e3 * (t - B @ sol); z = r / np.sqrt(err ** 2 + s0 ** 2)[:, None]
        gd = np.all(np.abs(z - np.median(z[gd], 0)) < 5., axis=1) if it < 2 else np.all(np.abs(z) < 5., axis=1)
        if gd.sum() < 60: return 'fewer than 60 stars after clipping'
        sc = np.array([mad(r[gd, 0]), mad(r[gd, 1])]); s0 = max(10., np.sqrt(max(np.mean(sc ** 2) - np.median(err[gd]) ** 2, 0.)))
        if it in (3, 6): az0, alt0 = tangent_inv(bb[0], bb[1], az0, alt0)
    if sc.max() > 300.: return 'scatter above 300 mas'
    H = np.zeros((len(HT), 2))
    if tm: H[[HT.index(p) for p in tm]] = np.linalg.solve(A, sol[3:].T).T
    rf = np.linalg.solve(A, r.T).T; nccd = len(M.names); CE = np.zeros((nccd, 3), 'f4'); cn = np.bincount(ci[gd], minlength=nccd); CE[:, 2] = cn
    for j in (0, 1): CE[:, j] = np.bincount(ci[gd], weights=rf[gd, j], minlength=nccd) / np.maximum(cn, 1)
    from astropy.coordinates import SkyCoord, AltAz, EarthLocation
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as au
    iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = 'ignore'
    azc, altc = tangent_inv(bb[0], bb[1], az0, alt0); n1 = n1_air(LAM[band], P, Tc); be = 0.001254 * (Tc + 273.15) / 273.15; z_ = np.tan(0.5 * np.pi - altc); altt = altc - (n1 * (1. - be) * z_ - n1 * (be - 0.5 * n1) * z_ ** 3)
    c_ = SkyCoord(AltAz(az=azc * au.rad, alt=altt * au.rad, obstime=Time(mjd, format='mjd', scale='utc'), location=EarthLocation(lon=SITE[0] * au.deg, lat=SITE[1] * au.deg, height=SITE[2] * au.m), pressure=0 * au.hPa)).icrs
    return dict(NSTAR=int(gd.sum()), A=A.ravel(), B=bb, AZ0=float(az0), ALT0=float(alt0), RA_CEN=c_.ra.deg, DEC_CEN=c_.dec.deg, MJD=mjd, RMS=float(np.sqrt(np.mean((r[gd] ** 2).sum(1)))), PRESSURE=P, TEMPER=Tc, MEASURED=bool(meas), H=H, CE=CE, deg=deg,
                sx=sc[0], sy=sc[1], med_err=float(np.median(err[gd])), nin=len(k), nccd=int((cn > 0).sum()))

def chunk(arg):
    cen, ck, want = arg; fn = '%s/chunks/centroid-%05d.fits' % (cen, ck); out = []
    E = fitsio.read(fn, ext='EXPOSURES'); F = fitsio.FITS(fn)['STARS']; en = F['expnum'][:]
    for e in E:
        x = int(e['expnum'])
        if x not in want: continue
        ex = [S_(e['band']), x, float(e['exptime']), float(e['airmass']), want[x]]
        if S_(e['error']): out.append((ex, 'error in the centroid run: ' + S_(e['error'])[:80])); continue
        k = np.flatnonzero(en == x)
        if not len(k): out.append((ex, 'no stars measured')); continue
        T = F[int(k[0]):int(k[-1]) + 1]; T = T[T['expnum'] == x]
        try: out.append((ex, solve(T, e, ex[0], want[x])))
        except Exception as er: out.append((ex, 'solver: %s: %s' % (type(er).__name__, str(er)[:80])))
    return out

def main():
    provenance.begin(); cen, lst, od, sdr, nproc = sys.argv[1:5] + [int(sys.argv[5])]; want = set(int(v) for v in fitsio.read(lst, columns=['expnum'], ext=1)['expnum']); L = fitsio.read(cen + '/exposures.fits'); jobs = {}
    for r in L:
        if int(r['expnum']) in want: jobs.setdefault(int(r['chunk']), {})[int(r['expnum'])] = S_(r['ooi'])
    print('%d exposures in %d chunks' % (sum(len(v) for v in jobs.values()), len(jobs)), flush=True); R = []; sz = lambda c: os.path.getsize('%s/chunks/centroid-%05d.fits' % (cen, c))
    with mp.get_context('fork').Pool(nproc) as pool:
        for n, o in enumerate(pool.imap_unordered(chunk, [(cen, c, jobs[c]) for c in sorted(jobs, key=sz, reverse=True)])):
            R += o
            if n % 500 == 0: print('chunk', n, len(R), flush=True)
    for band in LAM:
        r = [v for v in R if v[0][0] == band]; g = [v for v in r if isinstance(v[1], dict)]
        if not r: continue
        tb = Table(rows=[(v[0][1], v[0][2], v[0][3], v[1] if isinstance(v[1], str) else 'solved') + (tuple(v[1][k] for k in ('nin', 'NSTAR', 'nccd', 'deg', 'sx', 'sy', 'med_err')) if isinstance(v[1], dict) else (0, 0, 0, 0, np.nan, np.nan, np.nan)) for v in r],
                   names=('expnum', 'exptime', 'airmass', 'status', 'nin', 'nstar', 'nccd', 'expdeg', 'scatter_x', 'scatter_y', 'formal_error'))
        tb.meta['comments'] = ['fp_expsolve.py: scatter_x, _y [mas]: robust scatter per star; formal_error [mas]: median centroid error; expdeg: degree of the exposure polynomial']; tb.write('%s/solve-%s.ecsv' % (od, band), format='ascii.ecsv', overwrite=True)
        print(band, len(r), 'exposures,', len(g), 'solved; median scatter %.1f mas' % (np.median([v[1]['sx'] for v in g]) if g else 0), '; not solved:', dict(zip(*np.unique([v[1].split(':')[0] for v in r if isinstance(v[1], str)] or ['-'], return_counts=True))), flush=True)
        if not g: continue
        s = static(band); h = s['h'].copy(); m = lambda k: np.array([v[1][k] for v in g]); os.makedirs('%s/%s' % (od, band), exist_ok=True); h['GAIADR'] = gaia_release(); h['NEXP'] = 0; h['EXPSOLVE'] = (True, 'each exposure solved alone on the installed static file')
        cols = [fits.Column('EXPNUM', 'K', array=np.array([v[0][1] for v in g])), fits.Column('USED', 'L', array=np.zeros(len(g), bool)), fits.Column('NSTAR', 'J', array=m('NSTAR')), fits.Column('A', '4D', array=m('A')), fits.Column('B', '2D', unit='arcsec', array=m('B'))]
        cols += [fits.Column(k, 'D', unit=u, array=m(k)) for k, u in (('AZ0', 'rad'), ('ALT0', 'rad'), ('RA_CEN', 'deg'), ('DEC_CEN', 'deg'), ('MJD', 'd'))] + [fits.Column(k, 'E', unit=u, array=m(k)) for k, u in (('RMS', 'mas'), ('PRESSURE', 'hPa'), ('TEMPER', 'deg_C'))]
        cols += [fits.Column('MEASURED', 'L', array=m('MEASURED')), fits.Column('H', '%dD' % (2 * len(HT)), unit='arcsec', dim='(2,%d)' % len(HT), array=m('H'))]; X = fits.BinTableHDU.from_columns(cols, name='EXPOSURES')
        for k, (i, j) in enumerate(HT): X.header['HU%d' % k] = i; X.header['HV%d' % k] = j
        F = fits.open(fppaths.static('decam', 'distortion', 'distortion-%s.fits' % band))
        fits.HDUList([fits.PrimaryHDU(header=h), fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '12A', array=np.array(s['M'].names))], name='POLY'), X, fits.ImageHDU(m('CE'), name='CCDEXP'), F['INTERVALS']]).writeto('%s/distortion-%s-solve.fits' % (od, band), overwrite=True); provenance.stamp('%s/distortion-%s-solve.fits' % (od, band))
        Table(dict(expnum=[v[0][1] for v in g], exptime=[v[0][2] for v in g], airmass=[v[0][3] for v in g])).write('%s/%s/exposures.ecsv' % (od, band), format='ascii.ecsv', overwrite=True); json.dump(dict(json.load(open('%s/%s/meta.json' % (sdr, band))), provenance=provenance.meta()), open('%s/%s/meta.json' % (od, band), 'w'), indent=1)
    print('SOLVEDONE')

if __name__ == '__main__': main()
