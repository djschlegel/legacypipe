"""Astrometric solution of single LSSTCam visits with the static model held fixed, for the visits the static fit (fp_distort.py) does not hold.
Same model as fp_distort.py and fp_expsolve.py:   t = A [ f + H(f) + d + C ] + b,   f: static position of the star, d: shift of its CCD in the
interval and the night of the visit, C: color terms, H: polynomial of degree 2 to 4.  Star positions: Rubin's catalog centroids (dp2.Source,
as in the star lists of the static fit), matched to Gaia; weight equal for all stars; 5-sigma clip about the CCD median.
Offset, matrix and polynomial are solved together.  Output: $FORWARD_CALIB_DIR/lsstcam/RUN/astrom/<night>/astrom-<visit>.fits, format ASTROMV = 2, USED = F.
usage: python -m legacypipe.forward.fp_expsolve_lsst SELECTION.ecsv RUN VISIT [VISIT ...]      SELECTION: visit, band, expMidptMJD, ra_bore or ra, dec_bore or dec, expTime, airmass"""
import sys, os, hashlib, numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from legacypipe.forward import fppaths, fp_distort_lsst, provenance
from legacypipe.forward.fp_distort_lsst import SITE, LAM, PRES, TEMP, CCDS
from legacypipe.forward.fp_distort import tangent, tangent_inv, n1_air, refraction, mad, gaia_release
from legacypipe.forward.fp_static import StaticModel
HT = [(i, j) for i in range(5) for j in range(5 - i) if i + j >= 2]

def solve(D, visit, band, mjd, P, Tc, meas, exptime, airmass, run):
    rel = 'lsstcam/static/distortion/distortion-%s.fits' % band; fn = os.path.join(fppaths.calib_dir(), rel); F = fits.open(fn); h = F[0].header; M = StaticModel(fn); C = F['COLOR'].data; kn = np.asarray(C['C'], float)
    nt = int(np.floor(mjd - 0.7)); iv = int(np.searchsorted(F['INTERVALS'].data['NIGHT_END'][:-1], nt, side='right')) if 'INTERVALS' in F else 0
    col = D['col'] - h['COLREF']; name = np.array(CCDS)[D['c']]; ok = np.isfinite(col) & (col >= kn[0]) & (col <= kn[-1]) & np.isin(name, [n for n, u in zip(M.names, M.used) if u]); D = {k: np.asarray(v)[ok].astype(float) for k, v in D.items() if k in ('x', 'y', 'az', 'alt')}; col = col[ok]; name = name[ok]
    n1 = n1_air(LAM[band], PRES, TEMP); be = 0.001254 * (TEMP + 273.15) / 273.15; tz = 1. / np.tan(D['alt']); at = D['alt'] - (n1 * (1. - be) * tz - n1 * (be - 0.5 * n1) * tz ** 3); alt = at + refraction(0.5 * np.pi - at, LAM[band], P, Tc); az = D['az']
    f = np.zeros((len(az), 2)); d = np.zeros_like(f); un = np.unique(name)
    for n in un: m = name == n; f[m] = M.focal(n, D['x'][m], D['y'][m], usemap=False); d[m] = M.moved(n, D['x'][m], D['y'][m], iv, nt)
    tz = 1. / np.tan(alt); se = (P / PRES) * (TEMP + 273.15) / (Tc + 273.15); rho2 = (f ** 2).sum(1) / 3600. ** 2; dcr = 1e-3 * np.interp(col, kn, C['DCR']) * tz * (1. + h['KTAN3'] * tz ** 2) * se; lat = 1e-3 * (np.interp(col, kn, C['LAT1']) + np.interp(col, kn, C['LAT3']) * rho2) / 3600.
    Rf = h['RFIELD']; a, b = f[:, 0] / Rf, f[:, 1] / Rf; vx, vy, vz = np.mean(np.cos(alt) * np.cos(az)), np.mean(np.cos(alt) * np.sin(az)), np.mean(np.sin(alt)); az0, alt0 = np.arctan2(vy, vx), np.arctan2(vz, np.hypot(vx, vy)); A = None; gd = np.ones(len(az), bool); ci = np.searchsorted(un, name)
    for it in range(12):
        t = np.stack(tangent(az, alt, az0, alt0), 1); g = f + d + lat[:, None] * f
        if A is not None: g = g + dcr[:, None] * np.linalg.inv(A)[:, 1]
        deg = 1 if it < 2 else 4 if gd.sum() > 1500 and len(np.unique(ci[gd])) > 60 else 2; tm = [p for p in HT if sum(p) <= deg]; B = np.stack([g[:, 0], g[:, 1], np.ones(len(az))] + [a ** i * b ** j for i, j in tm], 1); sol = np.linalg.lstsq(B[gd], t[gd], rcond=None)[0]; A = sol[:2].T.copy(); bb = sol[2].copy(); r = 1e3 * (t - B @ sol)
        cm = np.zeros((len(un), 2)); 
        for k in range(len(un)):
            m = gd & (ci == k)
            if m.sum() >= 5: cm[k] = np.median(r[m], 0)
        q = r - cm[ci]; sc = np.array([mad(q[gd, 0]), mad(q[gd, 1])]); gd = (np.abs(q) < 5. * np.maximum(sc, 5.)).all(1) & (np.abs(r) < (2000. if it < 2 else 400.)).all(1)
        if gd.sum() < 200: return 'fewer than 200 stars'
        if it in (2, 5): az0, alt0 = tangent_inv(bb[0], bb[1], az0, alt0)
    H = np.zeros((len(HT), 2)); H[[HT.index(p) for p in tm]] = np.linalg.solve(A, sol[3:].T).T if tm else 0.
    rf = np.linalg.solve(A, r.T).T; from astropy.coordinates import SkyCoord, AltAz, EarthLocation; import astropy.units as au; from astropy.utils import iers; iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = 'ignore'
    azc, altc = tangent_inv(bb[0], bb[1], az0, alt0); n1 = n1_air(LAM[band], P, Tc); be = 0.001254 * (Tc + 273.15) / 273.15; z_ = np.tan(0.5 * np.pi - altc); altt = altc - (n1 * (1. - be) * z_ - n1 * (be - 0.5 * n1) * z_ ** 3)
    c_ = SkyCoord(AltAz(az=azc * au.rad, alt=altt * au.rad, obstime=Time(mjd, format='mjd', scale='tai'), location=EarthLocation(lon=SITE[0] * au.deg, lat=SITE[1] * au.deg, height=SITE[2] * au.m), pressure=0 * au.hPa)).icrs
    p = fits.Header(); night = Time(mjd - 0.5, format='mjd').strftime('%Y%m%d')
    for k, v, c in (('ASTROMV', 2, 'format: our own solution on the static model'), ('CAMERA', 'lsstcam', ''), ('VISIT', visit, ''), ('BAND', band, ''), ('NIGHT', night, 'evening date of the night'), ('NIGHTMJD', nt, 'floor(MJD - 0.7): key of NIGHTS (static file)'), ('INTERVAL', iv, 'row of INTERVALS in the static file'), ('MJD', mjd, '[d] mid-exposure (TAI)'),
                    ('EXPTIME', exptime, '[s]'), ('AIRMASS', airmass, ''), ('RA_CEN', float(c_.ra.deg), '[deg] ICRS position of the focal-plane origin'), ('DEC_CEN', float(c_.dec.deg), '[deg]'), ('AZ0', float(az0), '[rad] tangent point, apparent azimuth'), ('ALT0', float(alt0), '[rad] tangent point, refracted altitude'),
                    ('A11', A[0, 0], 'matrix A: focal plane to tangent plane'), ('A12', A[0, 1], ''), ('A21', A[1, 0], ''), ('A22', A[1, 1], ''), ('B1', bb[0], '[arcsec] offset left after the fit'), ('B2', bb[1], '[arcsec]'), ('EXPDEG', 4, 'degree of the polynomial EXPOLY'), ('RFIELD', Rf, '[arcsec] EXPOLY: (fx/RFIELD)^I (fy/RFIELD)^J'),
                    ('LAMBDA', LAM[band], '[um] wavelength of the refraction'), ('PRESSURE', P, '[hPa] used for the refraction'), ('TEMPER', Tc, '[C] used for the refraction'), ('PTSOURCE', 'header' if meas else 'nominal', 'header: measured; nominal: assumed'), ('PRESS0', h['PRESSURE'], '[hPa] reference of the color refraction'), ('TEMPER0', h['TEMPER'], '[C] reference of the color refraction'),
                    ('NSTAR', int(gd.sum()), 'Gaia stars in the solution'), ('RMS', float(np.sqrt(np.mean((r[gd] ** 2).sum(1)))), '[mas] rms residual per star'), ('USED', False, 'exposure kept in the static fit'), ('GAIADR', gaia_release(), 'Gaia release of the reference positions'), ('STATIC', rel, 'in FORWARD_CALIB_DIR'), ('STATMD5', hashlib.md5(open(fn, 'rb').read()).hexdigest(), 'md5 of that file'),
                    ('CENTROID', 'catalog', 'star positions: pipeline catalog centroids'), ('PIXZERO', 0, 'pixel (0, 0) is the center of the first pixel')): p[k] = (float(v) if isinstance(v, (np.floating, float)) else v, c)
    cn = [(n, gd & (name == n)) for n in M.names]; hd = [fits.PrimaryHDU(header=p), fits.BinTableHDU.from_columns([fits.Column('I', 'J', array=[q_[0] for q_ in HT]), fits.Column('J', 'J', array=[q_[1] for q_ in HT]), fits.Column('HX', 'D', unit='arcsec', array=H[:, 0]), fits.Column('HY', 'D', unit='arcsec', array=H[:, 1])], name='EXPOLY'),
          fits.BinTableHDU.from_columns([fits.Column('CCDNAME', '12A', array=M.names), fits.Column('DX', 'E', unit='mas', array=[rf[m, 0].mean() if m.any() else 0. for _, m in cn]), fits.Column('DY', 'E', unit='mas', array=[rf[m, 1].mean() if m.any() else 0. for _, m in cn]), fits.Column('NSTAR', 'J', array=[int(m.sum()) for _, m in cn])], name='CCDS')]
    out = fppaths.product('lsstcam', run, 'astrom', visit, int(night), mkdir=True); fits.HDUList(hd).writeto(out + '.part', overwrite=True); provenance.stamp(out + '.part', final=out); os.chmod(out + '.part', 0o640); os.rename(out + '.part', out)
    return '%s: %d of %d stars on %d CCDs, degree %d, scatter within a CCD %.1f / %.1f mas, rms %.1f mas' % (out, gd.sum(), len(gd), len(np.unique(ci[gd])), deg, *sc, p['RMS'])

def main():
    provenance.begin(); S = Table.read(sys.argv[1]); run = sys.argv[2]; os.umask(0o027); W = os.path.join(fppaths.data_dir(), 'lsstcam/dp2/selections/distort-v1-weather.ecsv'); Wt = Table.read(W) if os.path.exists(W) else None
    for v in [int(a) for a in sys.argv[3:]]:
        provenance.item()
        r = S[[int(x) == v for x in S['visit']]][0]; g = lambda *k: float(r[[c for c in k if c in S.colnames][0]]); fp_distort_lsst.MINSTAR = 200
        D = fp_distort_lsst.one((v, str(r['band']), g('expMidptMJD', 'mjd'), g('ra_bore', 'tracking_ra', 'ra'), g('dec_bore', 'tracking_dec', 'dec'), os.path.join(fppaths.data_dir(), 'lsstcam/dp2/source')))
        if D is None or 'error' in D: print(v, 'no star list:', D); continue
        w = Wt[np.asarray(Wt['visit']).astype(np.int64) == v] if Wt is not None else []; Tc = float(w['temperature'][0]) if len(w) else np.nan; P = float(w['pressure'][0]) if len(w) else np.nan; meas = np.isfinite(Tc)
        print(v, r['band'], solve(D, v, str(r['band']), g('expMidptMJD', 'mjd'), P if np.isfinite(P) else PRES, Tc if meas else TEMP, meas, g('expTime', 'exptime'), g('airmass') if 'airmass' in S.colnames else np.nan, run), flush=True)
if __name__ == '__main__': main()
