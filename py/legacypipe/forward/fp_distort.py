"""Static distortion solution of a camera, per filter (layer 1 of the astrometric model), from star centroids in pixel
coordinates against Gaia.  Nothing of any pipeline's astrometric solution is used: only (CCD, x, y) of each star and the
Gaia position at the exposure epoch (proper motion and parallax), moved to its apparent, refracted direction (azimuth,
altitude) with the refraction from physics.

Model, per star i on CCD c of exposure e:    t_i = A_e [ f_i + H_e(f_i) ] + b_e,    f_i = P_c(x_i, y_i) + C_i + d_(c,night)
  t_i   tangent-plane position [arcsec] of the apparent direction, gnomonic about the exposure's tangent point; the second
        axis points to the zenith.  The tangent point is moved to the sky position of the focal-plane origin and refitted.
  P_c   static polynomial per CCD and filter (total degree --deg in u = (x - XC)/XS, v = (y - YC)/YS): pixel to focal-plane
        coordinates [arcsec].  It holds the optical distortion and the mean position, rotation and scale of each CCD.
        --form joint:  P_c = Q_c(u, v) + F(q) + E(x, y).  Q_c: polynomial of degree --deg (2) per CCD; q = QAFF . (1, u, v): a
        fixed affine per CCD (the affine part of Q_c at the fourth pass; columns QAFFX, QAFFY of POLY).  F, the same for all CCDs: a polynomial in q / RSCALE, terms of degree above --deg up to --fpdeg (7),
        plus a radial table (--rknots knots in r = |q - RCEN|, linear interpolation, displacement along the radius, with
        no odd power of r up to --fpdeg in it and a weak pull to zero, --rridge).  E, the same for all CCDs: a value per bin of --edgebin columns plus a value per bin of
        rows, for each axis (the bin of pixel x is floor((x + 0.5) / EDGEBIN)), with no polynomial of degree --deg.
  A_e, b_e   2x2 matrix and offset per exposure (pointing, rotation, scale, shear, linear part of refraction).
  H_e   polynomial per exposure in the focal-plane position, terms of degree 2 to --expdeg (default 4), in arcsec: the
        distortion changes from exposure to exposure with the state of the optics (LSSTCam: 30 to 40 mas, mostly degree 2;
        DECam: about 10 mas).  Fitted to the mean residuals in cells of 1024 pixels, jointly with A_e and b_e; its mean over the exposures is zero,
        so the mean distortion stays in P_c.
  C_i   color terms, functions of c = BP-RP minus its median, each a table at knots of c (--cstep; linear interpolation;
        zero at c = 0; stars outside --crange are not used): refraction along the zenith direction,
        D(c) tan z (1 + KTAN3 tan^2 z) (P/P0) (T0/T), and lateral color along the focal-plane radius,
        (L1(c) + L3(c) rho^2) rho, rho in degrees.  P, T: pressure and temperature [K] of the exposure; P0, T0: the
        nominal values of the star list.  KTAN3 (one number per filter): the catalog centroids follow the refraction
        less than linearly in tan z.
  d_(c,night)   offset of each CCD in each night (--night 1, the default), for nights with --nightmin stars or more on the
        CCD: detector positions move in steps and drift over the years.  Per night the offsets carry no polynomial of
        degree 0 to --expdeg of the CCD position (that belongs to A_e, b_e, H_e), and per CCD their star-weighted mean over the nights is zero.
  With --steps FILE (table of the dates at which the CCDs moved, distort_breaks.py) d also holds an affine function of
        (u, v) per CCD in each interval between steps: position, rotation and scale of a CCD change at a step.  Per
        interval these carry no common linear term and no affine trend of the offsets across the CCDs; per CCD their
        star-weighted mean over the intervals is zero.
Weather: the star lists hold the refracted altitude for the nominal pressure and temperature of meta.json.  If STARDIR
holds weather.ecsv (fp_distort_weather.py), that refraction is replaced, star by star, by the refraction at the measured
pressure and temperature of the exposure (--weather 0: keep the nominal).  The values used are columns of EXPOSURES.
Gauge: the mean over CCDs of the Jacobian of P_c at the CCD centers is a scalar times STRETCH, a symmetric matrix of
unit determinant chosen so that the median over the exposures of (A_e^T A_e)^(1/2) is a scalar times the identity: a
stretch common to all exposures belongs to the camera (--stretch 0: STRETCH = identity).  The focal-plane origin is the same for every filter of a camera: a fixed pixel position on one CCD,
carried to the focal plane by the affine map of that CCD (DECam: pixel (-358, 2022) of N4, the mean of the fitted centers
of the cubic distortion term in five filters; --origin CCD,x,y).  The tangent point of an exposure is the sky position
of that origin (RA_CEN, DEC_CEN in the output).
Solved by alternating linear least squares (exposures, then CCDs, then color terms) with 5-sigma clipping, until the part still missing
(from the changes of the last two passes) is below --tol, or the change below --tol / 5, for the whole model and for the
static, night, interval and color terms, in two passes in succession; header CONVERGD, CONVLEFT, NPASS; without convergence
after --iters passes the program ends with status 3, and fp_distort_joint.py and fp_distort_export.py refuse the fit.
usage: python -m legacypipe.forward.fp_distort STARDIR OUT.fits [--deg 7] [--iters 8] [--half 0|1] [--gmax 19] [--bin 64] [--threads 1] [--night 1] [--mjd LO,HI] [--exclude TABLE] [--form joint]
STARDIR holds e, c, x, y, az, alt, col, g (.npy, one value per star), exposures.ecsv and meta.json (fp_distort_decam.py,
fp_distort_lsst.py)."""
import sys, os, json, time, argparse, numpy as np
from multiprocessing.pool import ThreadPool
AS = 206264.806247

def n1_air(lam_um, P_hPa, T_C):
    """Refractivity n - 1 of air (Edlen 1966 at 15 C and 1013.25 hPa, scaled by pressure and temperature)."""
    s2 = 1. / lam_um ** 2
    return 1e-8 * (8342.13 + 2406030. / (130. - s2) + 15997. / (38.9 - s2)) * (P_hPa / 1013.25) * (288.15 / (T_C + 273.15))

def refraction(zd, lam_um, P_hPa, T_C):
    """Refraction [rad] at true zenith distance zd [rad]: R = A tan z + B tan^3 z in the observed z (z = zd - R)."""
    n1 = n1_air(lam_um, P_hPa, T_C); beta = 0.001254 * (T_C + 273.15) / 273.15
    A = n1 * (1. - beta); B = -n1 * (beta - 0.5 * n1); z = np.array(zd, dtype=float)
    for _ in range(4):
        t = np.tan(z); R = A * t + B * t ** 3; z = zd - R
    return R

def apparent_altaz(ra, dec, mjd, scale, site, lam_um, P_hPa, T_C):
    """Apparent azimuth and refracted altitude [rad] of ICRS positions at the epoch (ra, dec [deg], already moved by proper
    motion and parallax); aberration and Earth orientation from astropy, refraction from refraction()."""
    from astropy.coordinates import SkyCoord, AltAz, EarthLocation
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as u
    iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = 'ignore'
    loc = EarthLocation(lon=site[0] * u.deg, lat=site[1] * u.deg, height=site[2] * u.m)
    aa = SkyCoord(ra * u.deg, dec * u.deg).transform_to(AltAz(obstime=Time(mjd, format='mjd', scale=scale), location=loc, pressure=0 * u.hPa))
    az = aa.az.rad; alt = aa.alt.rad
    return az, alt + refraction(0.5 * np.pi - alt, lam_um, P_hPa, T_C)

def gaia_release():
    """Name of the Gaia release of the catalog (fppaths.gaia_release): 'DR4', 'DR3'."""
    from legacypipe.forward import fppaths
    return fppaths.gaia_release()

def gaia_astrom_ok(pmra, pmdec, parallax, params=None, unreliable=None, excess_noise=None, pgalaxy=None):
    """Gaia stars usable as astrometric references: a proper motion and a parallax (a missing value is 0 or NaN in the
    catalog files) and, where the catalog has the columns, (DR4) a single-star solution with five or six parameters
    (astrometric_params 31 or 95: the solutions with an acceleration or an orbit do not move on a straight line) that is
    not flagged unreliable_astrometry, and (to keep galaxies out) astrometric_excess_noise < GAIA_AEN_MAX [mas] and
    classprob_dsc_combmod_galaxy < GAIA_PGAL_MAX.  Tested with DESI DR1 spectra matched to DR4 (studies/gaia_refstar_eval.py):
    without the last two cuts 83% of the extended galaxies with 18 < G < 19 pass, with them 1.5%, at the cost of 0.6% of the
    stars.  Quasars are not removed.  A missing excess noise or class probability (0 or NaN) passes."""
    ok = np.isfinite(pmra) & np.isfinite(pmdec) & np.isfinite(parallax) & ((pmra != 0) | (pmdec != 0))
    if params is not None: ok &= (params == 31) | (params == 95)
    if unreliable is not None: ok &= np.char.strip(np.asarray(unreliable).astype(str)) != 'True'
    with np.errstate(invalid='ignore'):
        if excess_noise is not None: ok &= ~(np.asarray(excess_noise) >= GAIA_AEN_MAX)
        if pgalaxy is not None: ok &= ~(np.asarray(pgalaxy) >= GAIA_PGAL_MAX)
    return ok

GAIA_AEN_MAX = 1.0; GAIA_PGAL_MAX = 0.5
GAIA_EXTRA = ('ASTROMETRIC_PARAMS', 'UNRELIABLE_ASTROMETRY', 'ASTROMETRIC_EXCESS_NOISE', 'CLASSPROB_DSC_COMBMOD_GALAXY')        # used where the catalog has them (the first two: DR4 only)
def gaia_read_pix(p, cols, gmax, color=False):
    """Reference stars of one HEALPix pixel (nside 32, nested) of the Gaia catalog, $FORWARD_GAIA_DIR/healpix/healpix-<NNNNN>.fits,
    with G < gmax that pass gaia_astrom_ok; with color=True only stars that have a BP-RP.  The bright stars that the release
    lacks or has with a wrong brightness are corrected (legacypipe.gaiabright).  Returns the columns `cols`
    (upper-case names).  A pixel of a dense field has millions of fainter rows (4 GB in the LMC): there the file is
    mapped into memory, the magnitude column read, and then only the rows wanted (2 to 6 s; 30 s through fitsio)."""
    import fitsio
    from legacypipe.forward import fppaths
    from legacypipe.gaiabright import correct_array, brighter_than
    fn = fppaths.gaia_healpix(p); more = brighter_than(p, gmax, gaia_release()[2:])          # stars of G < gmax that the catalog has fainter
    F = fitsio.FITS(fn)[1]; have = F.get_colnames(); x = [c for c in GAIA_EXTRA if c in have]; n = F.get_nrows()
    need = list(dict.fromkeys(list(cols) + ['SOURCE_ID', 'PHOT_G_MEAN_MAG', 'PMRA', 'PMDEC', 'PARALLAX'] + (['BP_RP'] if color else []) + x))
    dt = F.get_rec_dtype()[0] if n > 300000 else None
    if dt is None: G = F.read(columns=need)
    elif dt.itemsize == F.read_header()['NAXIS1'] and all(c in dt.names for c in need):          # a plain binary table: rows of fixed width
        mm = np.memmap(fn, dtype=dt, mode='r', offset=F.get_info()['data_start'], shape=(n,)); g = np.array(mm['PHOT_G_MEAN_MAG']); sub = mm[np.flatnonzero(((g < gmax) & (g != 0)) | (np.isin(mm['SOURCE_ID'], more) if len(more) else False))]
        G = np.empty(len(sub), dtype=[(c, dt[c]) for c in need])
        for c in need: G[c] = sub[c]
        del sub, mm
    else:
        g = F.read(columns=['SOURCE_ID', 'PHOT_G_MEAN_MAG']); rows = np.flatnonzero(((g['PHOT_G_MEAN_MAG'] < gmax) & (g['PHOT_G_MEAN_MAG'] != 0)) | np.isin(g['SOURCE_ID'], more))
        G = F.read(columns=need, rows=rows) if len(rows) else F.read(columns=need, rows=[0])[:0]
    G = correct_array(G, p, gaia_release()[2:])
    ok = (G['PHOT_G_MEAN_MAG'] < gmax) & (G['PHOT_G_MEAN_MAG'] != 0) & gaia_astrom_ok(G['PMRA'], G['PMDEC'], G['PARALLAX'], G['ASTROMETRIC_PARAMS'] if 'ASTROMETRIC_PARAMS' in x else None,
                                                                                   G['UNRELIABLE_ASTROMETRY'] if 'UNRELIABLE_ASTROMETRY' in x else None,
                                                                                       G['ASTROMETRIC_EXCESS_NOISE'] if 'ASTROMETRIC_EXCESS_NOISE' in x else None, G['CLASSPROB_DSC_COMBMOD_GALAXY'] if 'CLASSPROB_DSC_COMBMOD_GALAXY' in x else None)
    if color: ok &= np.isfinite(G['BP_RP']) & (G['BP_RP'] != 0)
    return G[ok][list(cols)]

def gaia_epoch(ra, dec, pmra, pmdec, parallax, ref_epoch, mjd_tdb):
    """Gaia positions [deg] at mjd_tdb: proper motion [mas/yr], and parallax [mas] with the barycentric position of Earth."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    dt = (mjd_tdb - (51544.5 + (ref_epoch - 2000.) * 365.25)) / 365.25
    a, d = np.deg2rad(ra), np.deg2rad(dec); X, Y, Z = get_body_barycentric('earth', Time(mjd_tdb, format='mjd', scale='tdb')).xyz.to_value('au')
    da = pmra * dt + parallax * (X * np.sin(a) - Y * np.cos(a))                                   # mas, along RA (times cos dec)
    dd = pmdec * dt + parallax * (X * np.cos(a) * np.sin(d) + Y * np.sin(a) * np.sin(d) - Z * np.cos(d))
    return ra + da / 3.6e6 / np.cos(d), dec + dd / 3.6e6

def tangent(az, alt, az0, alt0):
    da = az - az0; ca, sa, c0, s0 = np.cos(alt), np.sin(alt), np.cos(alt0), np.sin(alt0); cd = np.cos(da)
    cc = s0 * sa + c0 * ca * cd
    return AS * ca * np.sin(da) / cc, AS * (c0 * sa - s0 * ca * cd) / cc

def tangent_inv(xi, eta, az0, alt0):
    x, y = xi / AS, eta / AS; c0, s0 = np.cos(alt0), np.sin(alt0)
    return az0 + np.arctan2(x, c0 - y * s0), np.arctan2((s0 + y * c0), np.hypot(x, c0 - y * s0))

def terms(deg): return [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]

def basis(u, v, deg):
    pu = [np.ones_like(u)]; pv = [np.ones_like(v)]
    for k in range(deg): pu.append(pu[-1] * u); pv.append(pv[-1] * v)
    return np.stack([pu[i] * pv[j] for i, j in terms(deg)], 1)

def sqrtm_sym(S):
    """Square root of symmetric positive 2x2 matrices, shape (n, 2, 2)."""
    ev, V = np.linalg.eigh(S); return np.einsum('eik,ek,ejk->eij', V, np.sqrt(np.abs(ev)), V)

def mad(a): return 1.4826 * np.median(np.abs(a - np.median(a))) if len(a) else np.nan

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stardir'); ap.add_argument('out')
    ap.add_argument('--deg', type=int, default=7); ap.add_argument('--iters', type=int, default=25, help='largest number of passes; the fit stops when it has converged (--tol)')
    ap.add_argument('--tol', type=float, default=0.05, help='[mas] converged: the error that is left, estimated from the last two passes, is below this (rms over the stars), or the change of a pass below a fifth of it, for the whole model, the static terms, the nights and intervals and the color terms, in two passes in succession; 0: always --iters passes')
    ap.add_argument('--itmin', type=int, default=5, help='smallest number of passes (the tangent points and the argument of the common terms are fixed at the fourth)'); ap.add_argument('--half', type=int, default=-1)
    ap.add_argument('--gmax', type=float, default=19.); ap.add_argument('--bin', type=int, default=64); ap.add_argument('--maxexp', type=int, default=0); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--mjd', default=''); ap.add_argument('--origin', default=''); ap.add_argument('--steps', default=''); ap.add_argument('--expdeg', type=int, default=4); ap.add_argument('--night', type=int, default=1); ap.add_argument('--nightmin', type=int, default=200)
    ap.add_argument('--weather', type=int, default=1); ap.add_argument('--stretch', type=int, default=1); ap.add_argument('--crange', default='-1.0,2.4'); ap.add_argument('--cstep', type=float, default=0.2); ap.add_argument('--ktan3', type=int, default=1)
    ap.add_argument('--exclude', default=''); ap.add_argument('--form', default='ccd'); ap.add_argument('--fpdeg', type=int, default=7); ap.add_argument('--rridge', type=float, default=1e-4); ap.add_argument('--rknots', type=int, default=64); ap.add_argument('--rcen', default=''); ap.add_argument('--edgebin', type=int, default=16)
    ap.add_argument('--mask', default='', help='table of CCD regions (ccdname, x0, x1, y0, y1 in 0-indexed pixels, inclusive; optional band, name, mjd_min): stars there are dropped, or with mjd_min > 0 kept without weight from that date on')
    ap.add_argument('--ivlclip', type=int, default=0, help='1: the affine per CCD and interval is fitted to the stars within 5 sigma of the median residual of that CCD and interval (finds steps larger than the clip)')
    ap.add_argument('--edgemin', type=float, default=0., help='joint form: an edge-profile bin with fewer stars than this fraction of the median bin takes the value of the nearest bin with enough stars (0: off)')
    ap.add_argument('--localclip', type=int, default=0, help='1: the 5-sigma clip of the static fit is taken about the median residual of the 64-pixel bin of the star')
    a = ap.parse_args(); t0 = time.time(); D = a.stardir
    from legacypipe.forward import provenance; provenance.begin(a)
    from astropy.table import Table
    from astropy.io import fits
    M = json.load(open(D + '/meta.json')); E = Table.read(D + '/exposures.ecsv'); L = lambda k: np.load('%s/%s.npy' % (D, k), mmap_mode='r')
    e = np.asarray(L('e')); g = np.asarray(L('g')); keep = (g < a.gmax) & np.isfinite(np.asarray(L('col')))
    if a.half >= 0: keep &= (e % 2 == a.half)
    if a.maxexp: keep &= (e < a.maxexp)
    if a.exclude:                                                         # exposures left out: a table with the exposure key and, optionally, a logical column 'dense' (LSSTCam: dp2_density.py)
        X_ = Table.read(a.exclude); ids_ = np.asarray(X_[M['expkey']])[np.asarray(X_['dense'], bool)] if 'dense' in X_.colnames else np.asarray(X_[M['expkey']]); ex_ = np.isin(np.asarray(E[M['expkey']]), ids_); keep &= ~ex_[e]
        print('excluded: %d of %d exposures (%s)' % (ex_.sum(), len(E), os.path.basename(a.exclude)), flush=True)
    if a.mjd: lo_, hi_ = [float(v_) for v_ in a.mjd.split(',')]; mj_ = np.asarray(E['mjd'], dtype=float); keep &= ((mj_ >= lo_) & (mj_ < hi_))[e]      # exposures of one epoch
    tmask = []                                                            # regions masked from a date on: (name, CCD, x0, x1, y0, y1, mjd_min)
    if a.mask:
        Mk = Table.read(a.mask); c_ = np.asarray(L('c')); x_ = np.asarray(L('x')); y_ = np.asarray(L('y')); nd_ = 0
        for r_ in Mk:
            if 'band' in Mk.colnames and str(r_['band']).strip() not in ('', '*', M['band']): continue
            if str(r_['ccdname']).strip() not in M['ccdnames']: continue
            ci_ = M['ccdnames'].index(str(r_['ccdname']).strip()); mj_ = float(r_['mjd_min']) if 'mjd_min' in Mk.colnames else 0.
            if mj_ > 0: tmask.append((str(r_['name']).strip() if 'name' in Mk.colnames else 'region', ci_, float(r_['x0']), float(r_['x1']), float(r_['y0']), float(r_['y1']), mj_))
            else: m_ = (c_ == ci_) & (x_ >= r_['x0']) & (x_ <= r_['x1']) & (y_ >= r_['y0']) & (y_ <= r_['y1']); nd_ += int((m_ & keep).sum()); keep &= ~m_
        print('mask %s: %d stars dropped; %d regions without weight from a date on' % (os.path.basename(a.mask), nd_, len(tmask)), flush=True); del c_, x_, y_
    c = np.asarray(L('c'))[keep]; o = np.argsort(c, kind='stable'); idx = np.flatnonzero(keep)[o]; del keep, o
    e = e[idx]; c = np.asarray(L('c'))[idx].astype(np.int64); g = g[idx]; x = np.asarray(L('x'))[idx].astype(float); y = np.asarray(L('y'))[idx].astype(float)
    az = np.asarray(L('az'))[idx]; alt = np.asarray(L('alt'))[idx]; col = np.asarray(L('col'))[idx].astype(float); col -= np.median(col)
    cp = os.path.exists(D + '/dxr.npy'); n = len(e); ne = len(E); nc = len(M['ccdnames']); deg = a.deg; nt = len(terms(deg))
    cs = np.searchsorted(c, np.arange(nc + 1)); u = (x - M['xc']) / M['xs']; v = (y - M['yc']) / M['ys']
    Pn, Tn = float(M['pressure']), float(M['temperature']); Pe = np.full(ne, Pn); Te = np.full(ne, Tn); wsrc = np.zeros(ne, bool); Tm = np.full(ne, np.nan)
    if os.path.exists(D + '/weather.ecsv'):                               # measured pressure and temperature of each exposure
        Wt = Table.read(D + '/weather.ecsv'); assert (np.asarray(Wt[M['expkey']]) == np.asarray(E[M['expkey']])).all()
        p_ = np.asarray(Wt['pressure'], dtype=float); t_ = np.asarray(Wt['temperature'], dtype=float); ms_ = np.asarray(Wt['measured'], dtype=bool) & np.isfinite(t_); Tm[ms_] = t_[ms_]
        if a.weather:                                                     # the refraction of the star list (nominal) is replaced by that of the exposure
            wsrc = ms_; Te[wsrc] = t_[wsrc]; Pe[wsrc & np.isfinite(p_)] = p_[wsrc & np.isfinite(p_)]; n1_ = n1_air(M['lam'], Pn, Tn); be_ = 0.001254 * (Tn + 273.15) / 273.15
            for s0 in range(0, n, 20000000):                              # take out the nominal refraction (formula in the observed zenith distance), put in the measured one
                sl = slice(s0, min(s0 + 20000000, n)); tz_ = 1. / np.tan(alt[sl]); at_ = alt[sl] - (n1_ * (1. - be_) * tz_ - n1_ * (be_ - 0.5 * n1_) * tz_ ** 3)
                alt[sl] = at_ + refraction(0.5 * np.pi - at_, M['lam'], Pe[e[sl]], Te[e[sl]])
            del tz_, at_
            print('weather: %d of %d exposures with measured temperature (pressure where measured); their refraction relative to nominal: rms %.2f%%' % (wsrc.sum(), ne, 100 * np.std(Pe[wsrc] / Pn * (Tn + 273.15) / (Te[wsrc] + 273.15) - 1.) if wsrc.any() else 0.), flush=True)
    se = ((Pe / Pn) * (Tn + 273.15) / (Te + 273.15))[e]                    # refraction of the exposure relative to nominal, per star
    print('%s %s: %d stars, %d exposures, %d CCDs, degree %d (%d terms per axis), half %d' % (M['camera'], M['band'], n, ne, nc, deg, nt, a.half), flush=True)
    S = lambda w_, q=None: np.bincount(e, weights=w_ if q is None else w_ * q, minlength=ne)
    # tangent point per exposure: mean direction of its stars
    ca = np.cos(alt); vx, vy, vz = S(ca * np.cos(az)), S(ca * np.sin(az)), S(np.sin(alt)); nst = S(np.ones(n))
    az0 = np.arctan2(vy, vx); alt0 = np.arctan2(vz, np.hypot(vx, vy)); del ca
    xi, eta = tangent(az, alt, az0[e], alt0[e]); tanz = np.cos(alt) / np.sin(alt)
    # start: quadratic per CCD from the exposure with the most CCDs holding 30 stars or more
    key = e * nc + c; cnt = np.bincount(key, minlength=ne * nc).reshape(ne, nc); er = int(np.argmax((cnt >= 30).sum(1) * 1e6 + cnt.sum(1)))
    P = np.zeros((nc, 2, nt)); have = np.zeros(nc, bool); t2 = [k for k, (i, j) in enumerate(terms(deg)) if i + j <= 2]
    for ci in range(nc):
        m = np.flatnonzero(e[cs[ci]:cs[ci + 1]] == er) + cs[ci]
        if len(m) < 30: continue
        B = basis(u[m], v[m], deg)[:, t2]; P[ci][:, t2] = np.linalg.lstsq(B, np.stack([xi[m], eta[m]], 1), rcond=None)[0].T; have[ci] = True
    print('start from exposure %s (%d stars, %d CCDs)' % (E[M['expkey']][er], cnt[er].sum(), have.sum()), flush=True)
    cr0, cr1 = [float(v_) for v_ in a.crange.split(',')]; kn0 = int(np.floor(cr0 / a.cstep + 1e-9)); knots = a.cstep * np.arange(kn0, int(np.ceil(cr1 / a.cstep - 1e-9)) + 1); nk = len(knots); k0 = -kn0      # knot k0: c = 0
    okr = (col >= knots[0]) & (col <= knots[-1]); cj = np.clip(np.floor((col - knots[0]) / a.cstep).astype(np.int64), 0, nk - 2); cf = np.clip((col - knots[cj]) / a.cstep, 0., 1.)
    tm_sel = []                                                           # stars of the regions masked from a date on: kept, never fitted
    for nm_, ci_, x0_, x1_, y0_, y1_, mj_ in tmask:
        sl_ = slice(cs[ci_], cs[ci_ + 1]); ii_ = np.flatnonzero((x[sl_] >= x0_) & (x[sl_] <= x1_) & (y[sl_] >= y0_) & (y[sl_] <= y1_) & (np.asarray(E['mjd'], dtype=float)[e[sl_]] >= mj_)) + cs[ci_]; okr[ii_] = False; tm_sel.append(ii_)
    if tmask: print('masked from a date on: %d stars in %d regions' % (sum(len(v_) for v_ in tm_sel), len(tmask)), flush=True)
    CT = np.zeros((3, nk)); gam = 0.; STR = np.eye(2); cstride = max(1, n // 20000000); csub = (np.arange(n) % cstride).astype(np.int8)        # tables D, L1, L3 at the knots; KTAN3; camera stretch
    w = okr.astype(float); px = np.zeros(n); py = np.zeros(n); ctx = np.zeros(n); cty = np.zeros(n); kc = np.zeros(3); okc = have[c]
    nights, ni = np.unique(np.floor(np.asarray(E['mjd'], dtype=float) - 0.7).astype(int), return_inverse=True); nn = len(nights); kn = ni[e] * nc + c
    DN = np.zeros((nn, nc, 3)); dnx = np.zeros(n); dny = np.zeros(n)
    if a.steps:
        st_ = np.asarray(Table.read(a.steps)['night_after'], dtype=int); ii = np.searchsorted(st_, nights, side='right'); nint = len(st_) + 1; ki = ii[ni][e] * nc + c
    else: nint = 0
    EA = np.zeros((max(nint, 1), nc, 2, 3)); EN = np.zeros((max(nint, 1), nc)); dcen = np.zeros(2)
    gu, gv = np.meshgrid(np.linspace(-0.95, 0.95, 7), np.linspace(-0.97, 0.97, 13)); gu, gv = gu.ravel(), gv.ravel(); Bgrid = basis(gu, gv, deg)
    gcell = np.clip(((gv * M['ys'] + M['yc']) // 1024).astype(int), 0, int(np.ceil(M['ny'] / 1024)) - 1) * int(np.ceil(M['nx'] / 1024)) + np.clip(((gu * M['xs'] + M['xc']) // 1024).astype(int), 0, int(np.ceil(M['nx'] / 1024)) - 1)
    ORIGIN = dict(decam=('N4', -358., 2022.), lsstcam=('R22_S11', 2036., 2000.))        # one focal-plane origin per camera, for every filter: a pixel position on one CCD
    oname, opx, opy = a.origin.split(',') if a.origin else ORIGIN[M['camera']]; opx, opy = float(opx), float(opy); oref = M['ccdnames'].index(oname); tmg = [(i_, j_) for i_ in range(8) for j_ in range(8 - i_) if i_ + j_ >= 2]
    JOINT = a.form == 'joint'; RCEN = dict(decam=(60., 18.), lsstcam=(0., 0.)); RMAXF = dict(decam=4080., lsstcam=7800.)[M['camera']]; RTAB = dict(decam=3960., lsstcam=6980.)[M['camera']]     # joint form: center of the radial table [arcsec from the origin], scale of the polynomial, last knot of the table
    rcen = np.array([float(v_) for v_ in a.rcen.split(',')]) if a.rcen else np.array(RCEN[M['camera']]); k00, k10, k01 = terms(deg).index((0, 0)), terms(deg).index((1, 0)), terms(deg).index((0, 1))
    ftm = [(i_, j_) for i_ in range(a.fpdeg + 1) for j_ in range(a.fpdeg + 1 - i_) if i_ + j_ > deg]; nf = len(ftm); nrk = a.rknots; rk = np.linspace(0., RTAB, max(nrk, 2))
    rpw = [p_ for p_ in (1, 3, 5, 7, 9) if p_ <= max(a.fpdeg, deg)]; RNb = np.linalg.qr(np.stack([(rk / RTAB) ** p_ for p_ in rpw], 1), mode='complete')[0][:, len(rpw):] if nrk else np.zeros((0, 0))
    nr = RNb.shape[1]; mg = 2 * nf + nr; gsol = np.zeros(mg); eb = a.edgebin; ncb = int(np.ceil(M['nx'] / max(eb, 1))); nrb = int(np.ceil(M['ny'] / max(eb, 1))); ECOL = np.zeros((ncb, 2)); EROW = np.zeros((nrb, 2)); ECN = np.zeros(ncb); ERN = np.zeros(nrb)
    if JOINT: kcol = np.clip(np.floor((x + 0.5) / max(eb, 1)).astype(np.int32), 0, ncb - 1); krow = np.clip(np.floor((y + 0.5) / max(eb, 1)).astype(np.int32), 0, nrb - 1); fq = np.zeros((2, n)); exy = np.zeros((2, n))
    JS = dict(PQ=None)                                                    # joint form: the fixed affine per CCD that gives the argument q of the common terms
    def radial_center(cellcount):
        # focal position of the origin pixel under the affine map of its CCD, from the joint fit of an affine per CCD and one
        # polynomial of degree 7 in focal position to P_c on a grid (the decomposition of the final file, fp_distort_tpv.py)
        ok_ = have[:, None] & (cellcount.reshape(nc, -1)[:, gcell] >= 50); G_ = np.einsum('gt,cat->cga', Bgrid, P); RS = 1.1 * np.hypot(G_[ok_][:, 0], G_[ok_][:, 1]).max()
        L_ = np.stack([gu, gv, np.ones(len(gu))], 1); ci_, pi_ = np.nonzero(ok_); N_ = len(ci_); q_ = G_.copy()
        for rep_ in range(4):
            a_, b_ = q_[ci_, pi_, 0] / RS, q_[ci_, pi_, 1] / RS; A_ = np.zeros((N_, 3 * nc + len(tmg))); A_[np.arange(N_)[:, None], 3 * ci_[:, None] + np.arange(3)] = L_[pi_]
            for k, (i_, j_) in enumerate(tmg): A_[:, 3 * nc + k] = a_ ** i_ * b_ ** j_
            us_ = np.abs(A_).sum(0) > 0; sol_ = np.zeros((A_.shape[1], 2)); sol_[us_] = np.linalg.lstsq(A_[:, us_], G_[ci_, pi_], rcond=None)[0]; af_ = sol_[:3 * nc].reshape(nc, 3, 2); q_ = np.einsum('pk,cka->cpa', L_, af_)
        return np.array([(opx - M['xc']) / M['xs'], (opy - M['yc']) / M['ys'], 1.]) @ af_[oref], None, RS
    ht = [(i, j) for i in range(a.expdeg + 1) for j in range(a.expdeg + 1 - i) if i + j >= 2]; nh = len(ht); H = np.zeros((ne, max(nh, 1), 2)); hx = np.zeros(n); hy = np.zeros(n); Rf = 1.
    ncx = int(np.ceil(M['nx'] / 1024)); ncy = int(np.ceil(M['ny'] / 1024)); NC = nc * ncx * ncy
    kcell = c * (ncx * ncy) + np.clip((y // 1024).astype(np.int64), 0, ncy - 1) * ncx + np.clip((x // 1024).astype(np.int64), 0, ncx - 1); ke = e.astype(np.int64) * NC + kcell
    def evalP():
        for ci in range(nc):
            if cs[ci + 1] > cs[ci]:
                B = basis(u[cs[ci]:cs[ci + 1]], v[cs[ci]:cs[ci + 1]], deg); px[cs[ci]:cs[ci + 1]] = B @ P[ci, 0]; py[cs[ci]:cs[ci + 1]] = B @ P[ci, 1]
    def solve_exp(wt):
        fx, fy = px + ctx + dnx + hx, py + cty + dny + hy; N = np.empty((ne, 3, 3)); R = np.empty((ne, 3, 2))
        N[:, 0, 0] = S(wt, fx * fx); N[:, 0, 1] = N[:, 1, 0] = S(wt, fx * fy); N[:, 0, 2] = N[:, 2, 0] = S(wt, fx); N[:, 1, 1] = S(wt, fy * fy)
        N[:, 1, 2] = N[:, 2, 1] = S(wt, fy); N[:, 2, 2] = S(wt)
        for k, t in enumerate((xi, eta)): R[:, 0, k] = S(wt, fx * t); R[:, 1, k] = S(wt, fy * t); R[:, 2, k] = S(wt, t)
        ok = N[:, 2, 2] >= nmin; N[~ok] = np.eye(3); R[~ok] = 0.; s = np.linalg.solve(N, R)
        A = np.transpose(s[:, :2, :], (0, 2, 1)).copy(); A[~ok] = np.eye(2); return A, s[:, 2, :].copy(), ok
    def skyres(A, b):
        fx, fy = px + ctx + dnx + hx, py + cty + dny + hy
        return xi - (A[e, 0, 0] * fx + A[e, 0, 1] * fy + b[e, 0]), eta - (A[e, 1, 0] * fx + A[e, 1, 1] * fy + b[e, 1])
    nbxL = int(np.ceil(M['nx'] / 64)); nbyL = int(np.ceil(M['ny'] / 64)); kbl = (np.clip((y // 64).astype(np.int32), 0, nbyL - 1) * nbxL + np.clip((x // 64).astype(np.int32), 0, nbxL - 1)) if a.localclip else None
    def locmed(r_, bins_, m_):                                            # at every star: median of r_ over the stars m_ of its 64-pixel bin (0 where fewer than 30)
        id_ = np.flatnonzero(m_); med_ = np.zeros(nbxL * nbyL)
        if len(id_):
            o_ = np.argsort(bins_[id_], kind='stable'); bs_ = bins_[id_][o_]; rs_ = r_[id_][o_]; b0_ = np.searchsorted(bs_, np.arange(nbxL * nbyL)); b1_ = np.searchsorted(bs_, np.arange(nbxL * nbyL), side='right')
            for k_ in np.flatnonzero(b1_ - b0_ >= 30): med_[k_] = np.median(rs_[b0_[k_]:b1_[k_]])
        return med_[bins_]
    if a.ivlclip and nint: OI = np.argsort(ki, kind='stable'); IB0 = np.searchsorted(ki[OI], np.arange(nint * nc)); IB1 = np.searchsorted(ki[OI], np.arange(nint * nc), side='right')
    def cen_terms(P_):                                                    # what the offsets of the CCDs in a night or interval may not contain: functions of the CCD position that belong to A_e, b_e and H_e
        s_ = 3600. * (1. if M['camera'] == 'decam' else 1.75); x_, y_ = P_[:, 0, k00] / s_, P_[:, 1, k00] / s_; return np.stack([x_, y_, np.ones(nc)] + [x_ ** i * y_ ** j for i, j in ht if nc >= 4 * (nh + 3)], 1)
    nmin = max(100., 0.2 * np.median(nst[nst > 0])); evalP(); A, b, oke = solve_exp(w * okc)
    # convergence: the change of the model at a fixed sample of stars in each pass, d_k; the passes contract, d_k = rho d_(k-1), so that rho / (1 - rho) d_k is still missing after pass k
    cvi = np.arange(0, n, max(1, n // 2000000)); CV = dict(prev=None, d=[], left={}, met=0, done=False); GRP = ('whole model', 'static', 'exposure polynomials', 'nights and intervals', 'color')
    def convergence(good):
        g_ = good[cvi]; now = [np.stack([1e3 * x_[cvi], 1e3 * y_[cvi]]) for x_, y_ in ((rx, ry), (px, py), (hx, hy), (dnx, dny), (ctx, cty))]; p_ = CV['prev']; CV['prev'] = (g_, now)
        if p_ is None: return
        m_ = g_ & p_[0]; CV['d'].append([float(np.sqrt(np.mean(np.sum((f1 - f0)[:, m_] ** 2, 0)))) for f0, f1 in zip(p_[1], now)])
        if len(CV['d']) < 2: return
        for k_, nm_ in enumerate(GRP): d0_, d1_ = CV['d'][-2][k_], CV['d'][-1][k_]; rho_ = min(d1_ / max(d0_, 1e-12), 0.95); CV['left'][nm_] = d1_ * rho_ / (1. - rho_)
        # rho is uncertain when the changes are small: converged only if the test is met in two passes in succession (no extrapolation in between).  Changes below tol / 5 come from
        # stars at the clipping limit and do not shrink further.  The polynomials per exposure are not tested by themselves: they are no part of the static solution, and their effect
        # on the stars is in the whole model.
        met_ = a.tol > 0 and all(CV['left'][q_] < a.tol or CV['d'][-1][k_] < 0.2 * a.tol for k_, q_ in enumerate(GRP) if q_ != 'exposure polynomials'); CV['met'] = CV['met'] + 1 if met_ else 0; CV['done'] = CV['done'] or CV['met'] >= 2
        print('    change of the model in this pass [mas rms]: %s; still missing: %s%s' % (', '.join('%s %.3f' % (g, v) for g, v in zip(GRP, CV['d'][-1])), ', '.join('%.3f' % v for v in CV['left'].values()), '; CONVERGED' if CV['done'] else '; below the limit' if met_ else ''), flush=True)
    # the passes converge slowly (rho 0.8 to 0.9) along a few directions in which the terms per exposure and the static terms look alike.  Every third pass from the seventh on, the terms that the
    # next pass starts from are moved to where the slowest one is heading: x + (x - x_prev) rho / (1 - rho), rho from the last two changes at the sample of stars
    AC = dict(prev=None, d=[]); SN = ('hx', 'hy', 'ctx', 'cty', 'dnx', 'dny')
    def accelerate():
        now = dict(hx=hx, hy=hy, ctx=ctx, cty=cty, dnx=dnx, dny=dny, A=A, b=b); g_ = use[e[cvi]]
        if AC['prev'] is None: AC['prev'] = {k_: np.array(v_, 'f4' if k_ in SN else 'f8') for k_, v_ in now.items()}; return
        AC['d'].append(np.concatenate([((now[k_][cvi] - AC['prev'][k_][cvi]) * g_) for k_ in SN]).astype('f8')); AC['d'] = AC['d'][-2:]; rho_ = 0.
        if len(AC['d']) == 2: d0_, d1_ = AC['d']; rho_ = float(np.sum(d1_ * d0_) / max(np.sum(d0_ * d0_), 1e-300))
        if it >= 6 and it % 3 == 0 and not CV['met'] and not CV['done'] and len(AC['d']) == 2 and 0.3 < rho_ < 1.2:
            fac = min(rho_ / max(1. - rho_, 1e-3), 10.)
            for k_ in SN + ('A', 'b'): now[k_] += fac * (now[k_] - AC['prev'][k_])
            print('    extrapolated along the slowest direction: rho %.3f, factor %.1f' % (rho_, fac), flush=True); AC['d'] = []; CV['d'] = []; CV['prev'] = None; AC['prev'] = None; return
        for k_, v_ in now.items(): AC['prev'][k_][...] = v_
    # which CCDs have a term of their own in a night or an interval is decided for the last time in the sixth pass: near the smallest number of stars the choice would flicker with the clipping
    FZ = {}
    def frozen(k_, now):
        if a.tol <= 0 or it < 5: return now
        return FZ.setdefault(k_, now.copy()).copy()
    it = -1; final = False
    while not final:
        it += 1; final = it == a.iters - 1 or (JOINT and CV['done'] and it >= a.itmin)          # joint form: after convergence one more pass, in the final form (see "last")
        Ai = np.linalg.inv(A); dx, dy = xi - b[e, 0], eta - b[e, 1]
        qx = Ai[e, 0, 0] * dx + Ai[e, 0, 1] * dy; qy = Ai[e, 1, 0] * dx + Ai[e, 1, 1] * dy; del dx, dy
        # exposures to use: enough stars and a scatter within 2.5 times the median
        rx, ry = skyres(A, b); wg = w * okc; r2 = S(wg, rx * rx + ry * ry) / np.maximum(S(wg), 1.); med = np.median(r2[oke])
        use = oke & (r2 < 6.25 * med); ue = use[e] & okr
        def ccd_fit(ci):                                                  # static polynomial per CCD
            sl = slice(cs[ci], cs[ci + 1]); m = ue[sl]
            if m.sum() < 20 * nt: have[ci] = False; return
            B = basis(u[sl], v[sl], deg); T = np.stack([qx[sl] - ctx[sl] - dnx[sl] - hx[sl], qy[sl] - cty[sl] - dny[sl] - hy[sl]], 1); gd = m & (w[sl] > 0) if have[ci] else m
            for rep in range(2 if it == 0 else 1):
                Bg = B[gd]; cf = np.linalg.solve(Bg.T @ Bg, Bg.T @ T[gd]); F = B @ cf; r = T - F
                rl = r - np.stack([locmed(r[:, 0], kbl[sl], m), locmed(r[:, 1], kbl[sl], m)], 1) if a.localclip else r
                sx, sy = mad(rl[gd, 0]), mad(rl[gd, 1]); gd = m & (np.abs(rl[:, 0]) < 5 * sx) & (np.abs(rl[:, 1]) < 5 * sy)
            P[ci] = cf.T; have[ci] = True; w[sl] = gd; px[sl] = F[:, 0]; py[sl] = F[:, 1]
        def joint_fit():                                                  # joint form: polynomial per CCD + the terms common to all CCDs in one solve, then the edge profiles
            CH = 200000
            if JS['PQ'] is None and (it >= 3 or final): JS['PQ'] = np.stack([P[:, :, k00], P[:, :, k10], P[:, :, k01]], 2).copy()      # fixed from here on: the common terms are then linear in their coefficients
            Pa = JS['PQ'] if JS['PQ'] is not None else np.stack([P[:, :, k00], P[:, :, k10], P[:, :, k01]], 2).copy()
            def jbasis(ci, s0, s1):                                       # common columns for stars s0:s1 of a CCD; argument q: the fixed affine of the CCD (before it is fixed: of the last pass)
                uu, vv = u[s0:s1], v[s0:s1]; q0 = Pa[ci, 0, 0] + Pa[ci, 0, 1] * uu + Pa[ci, 0, 2] * vv; q1 = Pa[ci, 1, 0] + Pa[ci, 1, 1] * uu + Pa[ci, 1, 2] * vv
                a_, b_ = q0 / RMAXF, q1 / RMAXF; Gp = np.stack([a_ ** i_ * b_ ** j_ for i_, j_ in ftm], 1) if nf else np.zeros((s1 - s0, 0))
                if not nr: return Gp, np.zeros((s1 - s0, 0)), np.zeros((s1 - s0, 0))
                d0, d1 = q0 - rcen[0], q1 - rcen[1]; r_ = np.hypot(d0, d1); t_ = np.clip(r_ / RTAB, 0., 1.) * (nrk - 1); kk = np.minimum(t_.astype(np.int64), nrk - 2); fr_ = t_ - kk
                Hh = np.zeros((s1 - s0, nrk)); ar_ = np.arange(s1 - s0); Hh[ar_, kk] = 1. - fr_; Hh[ar_, kk + 1] = fr_; Hn = Hh @ RNb; ri = 1. / np.maximum(r_, 1e-6)
                return Gp, Hn * (d0 * ri)[:, None], Hn * (d1 * ri)[:, None]
            def jacc(ci):
                if not have[ci] or (ue[cs[ci]:cs[ci + 1]] & (w[cs[ci]:cs[ci + 1]] > 0)).sum() < 20 * nt: return None
                Ncc = np.zeros((nt, nt)); rc = np.zeros((nt, 2)); Ncg = np.zeros((2, nt, mg)); Ngg = np.zeros((mg, mg)); rg = np.zeros(mg)
                for s0 in range(cs[ci], cs[ci + 1], CH):
                    s1 = min(s0 + CH, cs[ci + 1]); mm_ = ue[s0:s1] & (w[s0:s1] > 0)
                    if not mm_.any(): continue
                    B = basis(u[s0:s1], v[s0:s1], deg)[mm_]; Gp, Hx, Hy = [g_[mm_] for g_ in jbasis(ci, s0, s1)]
                    T0 = (qx[s0:s1] - ctx[s0:s1] - dnx[s0:s1] - hx[s0:s1] - exy[0, s0:s1])[mm_]; T1 = (qy[s0:s1] - cty[s0:s1] - dny[s0:s1] - hy[s0:s1] - exy[1, s0:s1])[mm_]
                    Ncc += B.T @ B; rc[:, 0] += B.T @ T0; rc[:, 1] += B.T @ T1; BG = B.T @ Gp; Ncg[0, :, :nf] += BG; Ncg[1, :, nf:2 * nf] += BG; Ncg[0, :, 2 * nf:] += B.T @ Hx; Ncg[1, :, 2 * nf:] += B.T @ Hy
                    GG = Gp.T @ Gp; Ngg[:nf, :nf] += GG; Ngg[nf:2 * nf, nf:2 * nf] += GG; GX = Gp.T @ Hx; GY = Gp.T @ Hy; Ngg[:nf, 2 * nf:] += GX; Ngg[2 * nf:, :nf] += GX.T; Ngg[nf:2 * nf, 2 * nf:] += GY; Ngg[2 * nf:, nf:2 * nf] += GY.T
                    Ngg[2 * nf:, 2 * nf:] += Hx.T @ Hx + Hy.T @ Hy; rg[:nf] += Gp.T @ T0; rg[nf:2 * nf] += Gp.T @ T1; rg[2 * nf:] += Hx.T @ T0 + Hy.T @ T1
                return Ncc, rc, Ncg, Ngg, rg
            with ThreadPool(a.threads) as tp: acc = tp.map(jacc, range(nc))
            S_ = np.zeros((mg, mg)); rs_ = np.zeros(mg); X_ = {}
            for ci, r_ in enumerate(acc):                                 # the per-CCD coefficients are eliminated
                if r_ is None: have[ci] = False; continue
                Ncc, rc, Ncg, Ngg, rg = r_; X = np.linalg.solve(Ncc, np.concatenate([Ncg[0], Ncg[1], rc], 1)); X_[ci] = X
                S_ += Ngg - Ncg[0].T @ X[:, :mg] - Ncg[1].T @ X[:, mg:2 * mg]; rs_ += rg - Ncg[0].T @ X[:, 2 * mg] - Ncg[1].T @ X[:, 2 * mg + 1]
            if nr: S_[2 * nf:, 2 * nf:] += a.rridge * np.median(np.diag(S_)[2 * nf:]) * np.eye(nr)        # the table takes only what the polynomials cannot: a weak pull to zero fixes the nearly free smooth part
            g_ = np.zeros(mg); d_ = np.diag(S_).copy(); us_ = d_ > 1e-14 * max(d_.max(), 1e-300) if mg else np.zeros(0, bool)
            if us_.any(): sc_ = np.sqrt(d_[us_]); g_[us_] = np.linalg.lstsq(S_[np.ix_(us_, us_)] / sc_[:, None] / sc_[None, :], rs_[us_] / sc_, rcond=1e-10)[0] / sc_
            gsol[:] = g_
            for ci, X in X_.items(): P[ci, 0] = X[:, 2 * mg] - X[:, :mg] @ g_; P[ci, 1] = X[:, 2 * mg + 1] - X[:, mg:2 * mg] @ g_
            def jeval(ci):
                if ci not in X_: return
                for s0 in range(cs[ci], cs[ci + 1], CH):
                    s1 = min(s0 + CH, cs[ci + 1]); B = basis(u[s0:s1], v[s0:s1], deg); Gp, Hx, Hy = jbasis(ci, s0, s1)
                    fq[0, s0:s1] = B @ P[ci, 0] + Gp @ g_[:nf] + Hx @ g_[2 * nf:]; fq[1, s0:s1] = B @ P[ci, 1] + Gp @ g_[nf:2 * nf] + Hy @ g_[2 * nf:]
            with ThreadPool(a.threads) as tp: tp.map(jeval, range(nc))
            inx = np.zeros(nc, bool); inx[list(X_)] = True; gd_ = ue & (w > 0) & inx[c]; rx_ = qx - ctx - dnx - hx - fq[0]; ry_ = qy - cty - dny - hy - fq[1]; dE = 0.
            if eb:                                                        # edge profiles: mean residual per bin of columns and per bin of rows, alternating; no polynomial of the per-CCD degree
                kc_, kr_ = kcol[gd_], krow[gd_]; ncol = np.bincount(kc_, minlength=ncb).astype(float); nrow = np.bincount(kr_, minlength=nrb).astype(float); Ec = np.zeros((ncb, 2)); Er = np.zeros((nrb, 2))
                for k_, r1 in enumerate((rx_[gd_], ry_[gd_])):
                    for rep_ in range(3):
                        Ec[:, k_] = np.bincount(kc_, weights=r1 - Er[kr_, k_], minlength=ncb) / np.maximum(ncol, 1.); Er[:, k_] = np.bincount(kr_, weights=r1 - Ec[kc_, k_], minlength=nrb) / np.maximum(nrow, 1.)
                if a.edgemin > 0:                                         # bins with (almost) no stars: the value of the nearest bin that has them
                    for Ev, nv in ((Ec, ncol), (Er, nrow)):
                        okb = nv >= a.edgemin * np.median(nv)
                        if okb.any() and not okb.all(): ib = np.flatnonzero(okb); jb = np.flatnonzero(~okb); Ev[jb] = Ev[ib[np.abs(jb[:, None] - ib[None, :]).argmin(1)]]; nv[jb] = 0.
                ECN[:] = ncol; ERN[:] = nrow
                for Ev, nv, sz, cen_, scl in ((Ec, ncol, ncb, M['xc'], M['xs']), (Er, nrow, nrb, M['yc'], M['ys'])):
                    tt = ((np.arange(sz) + 0.5) * eb - 0.5 - cen_) / scl; Bp = np.stack([tt ** p_ for p_ in range(deg + 1)], 1); sw_ = np.sqrt(nv)[:, None]; Ev -= Bp @ np.linalg.lstsq(Bp * sw_, Ev * sw_, rcond=None)[0]
                dE = 1e3 * np.sqrt(np.mean((Ec - ECOL) ** 2)); ECOL[:] = Ec; EROW[:] = Er; exy[0] = Ec[kcol, 0] + Er[krow, 0]; exy[1] = Ec[kcol, 1] + Er[krow, 1]
            dtot = 1e3 * np.sqrt(np.mean((fq[0] + exy[0] - px)[gd_] ** 2 + (fq[1] + exy[1] - py)[gd_] ** 2)); px[:] = fq[0] + exy[0]; py[:] = fq[1] + exy[1]; rx_ -= exy[0]; ry_ -= exy[1]
            for ci in X_:
                sl = slice(cs[ci], cs[ci + 1]); m = ue[sl]; gd = m & (w[sl] > 0); r0_ = rx_[sl] - locmed(rx_[sl], kbl[sl], m) if a.localclip else rx_[sl]; r1_ = ry_[sl] - locmed(ry_[sl], kbl[sl], m) if a.localclip else ry_[sl]
                sx, sy = mad(r0_[gd]), mad(r1_[gd]); w[sl] = m & (np.abs(r0_) < 5 * sx) & (np.abs(r1_) < 5 * sy)
            Rt = 1e3 * (RNb @ g_[2 * nf:]) if nr else np.zeros(1)
            print('    joint static fit: %d CCDs, %d common terms (%d not constrained); radial table rms %.2f mas (%.2f to %.2f); edge profiles rms %.2f / %.2f mas along columns, %.2f / %.2f along rows, changed by %.3f mas; static position of the stars changed by %.3f mas rms%s'
                  % (len(X_), mg, mg - int(us_.sum()), Rt.std(), Rt.min(), Rt.max(), *(1e3 * ECOL.std(0)), *(1e3 * EROW.std(0)), dE, dtot, '' if JS['PQ'] is None else '; argument fixed'), flush=True)
        if not JOINT or it == 0:
            with ThreadPool(a.threads) as tp: tp.map(ccd_fit, range(nc))
        if JOINT: joint_fit()
        okc = have[c]
        # gauge
        k10 = terms(deg).index((1, 0)); k01 = terms(deg).index((0, 1)); k00 = terms(deg).index((0, 0))
        J = np.mean([[[P[ci, 0, k10] / M['xs'], P[ci, 0, k01] / M['ys']], [P[ci, 1, k10] / M['xs'], P[ci, 1, k01] / M['ys']]] for ci in np.flatnonzero(have)], 0)
        sc = np.sqrt(abs(np.linalg.det(J)))
        last = JOINT and final                                # joint form: the last pass keeps the gauge, so that the common terms just fitted stay exact
        if a.stretch and it >= 1 and not last:                            # stretch common to the exposures: into the static model
            Nb = np.median(sqrtm_sym(np.einsum('eji,ejk->eik', A[use], A[use])), 0); Nb = 0.5 * (Nb + Nb.T); STR = Nb @ STR / np.sqrt(np.linalg.det(Nb)); STR = 0.5 * (STR + STR.T); STR /= np.sqrt(np.linalg.det(STR))
        G = np.eye(2) if last else sc * STR @ np.linalg.inv(J); P = np.einsum('ab,cbt->cat', G, P)
        if it == 0: o0 = P[have][:, :, k00].mean(0)
        elif it in (1, 2): o0 = (np.array([(opx - M['xc']) / M['xs'], (opy - M['yc']) / M['ys'], 1.]) @ np.stack([P[oref, :, k10], P[oref, :, k01], P[oref, :, k00]]) if JOINT else radial_center(np.bincount(kcell[w > 0], minlength=NC))[0]); dcen = dcen + o0      # origin fixed after two passes; the tangent points follow at it = 3
        else: o0 = np.zeros(2)
        P[:, :, k00] -= o0
        A = A @ np.linalg.inv(G); b = b + A @ o0; px, py = G[0, 0] * px + G[0, 1] * py - o0[0], G[1, 0] * px + G[1, 1] * py - o0[1]
        if JOINT and not last: exy = G @ exy; ECOL[:] = ECOL @ G.T; EROW[:] = EROW @ G.T          # the common terms are refitted at the next pass; the edge profiles, subtracted there, follow the gauge
        if JOINT and JS['PQ'] is not None and not last: JS['PQ'] = np.einsum('ab,cbk->cak', G, JS['PQ']); JS['PQ'][:, :, 0] -= o0
        # color terms from the focal-plane residuals
        Ai = np.linalg.inv(A); dx, dy = xi - b[e, 0], eta - b[e, 1]; qx = Ai[e, 0, 0] * dx + Ai[e, 0, 1] * dy; qy = Ai[e, 1, 0] * dx + Ai[e, 1, 1] * dy
        gd = (w > 0) & okc & use[e]; rho2 = (px * px + py * py) / 3600. ** 2
        # tables at the knots of c: D (refraction, along the zenith direction in the focal plane, times tan z and the weather), L1, L3 (lateral color); KTAN3 with D of the last pass
        tzs = tanz * se; Fx = [tzs * Ai[e, 0, 1], px / 3600., rho2 * px / 3600.]; Fy = [tzs * Ai[e, 1, 1], py / 3600., rho2 * py / 3600.]; del tzs
        tab = lambda i_: CT[i_][cj] * (1. - cf) + CT[i_][cj + 1] * cf; t3 = tanz ** 2 * tab(0)
        # a subset of the stars, another one in every pass; the same from the seventh on: its change (0.05 mas) would hide the convergence
        gs = gd & (csub == min(it, 6) % cstride) if cstride > 1 else gd; jg = cj[gs]; hw = [1. - cf[gs], cf[gs]]; nu = 3 * nk + 1; NN = np.zeros((nu, nu)); RR = np.zeros(nu); bc = lambda wt: np.bincount(jg, weights=wt, minlength=nk - 1)
        fxg = [f_[gs] for f_ in Fx]; fyg = [f_[gs] for f_ in Fy]; rxg = (qx - px - dnx - hx)[gs]; ryg = (qy - py - dny - hy)[gs]; gxg = t3[gs] * fxg[0]; gyg = t3[gs] * fyg[0]; ar = np.arange(nk - 1)
        NN[-1, -1] = np.sum(gxg * gxg + gyg * gyg); RR[-1] = np.sum(gxg * rxg + gyg * ryg)
        for i in range(3):
            for a_ in (0, 1):
                ia = i * nk + a_ + ar; RR[ia] += bc(hw[a_] * (fxg[i] * rxg + fyg[i] * ryg)); v_ = bc(hw[a_] * (fxg[i] * gxg + fyg[i] * gyg)); NN[ia, -1] += v_; NN[-1, ia] += v_
                for i2 in range(i, 3):
                    for b_ in (0, 1):
                        if i2 == i and b_ < a_: continue
                        ib = i2 * nk + b_ + ar; v_ = bc(hw[a_] * hw[b_] * (fxg[i] * fxg[i2] + fyg[i] * fyg[i2])); NN[ia, ib] += v_
                        if not (i2 == i and b_ == a_): NN[ib, ia] += v_
        D2 = np.diff(np.eye(nk), 2, axis=0); D2 = D2.T @ D2
        for i in range(3):                                                # a weak second-difference prior carries the tables over knots without stars
            dg_ = np.diag(NN)[i * nk:(i + 1) * nk]; NN[i * nk:(i + 1) * nk, i * nk:(i + 1) * nk] += 1e-2 * (dg_[dg_ > 0].min() if (dg_ > 0).any() else 1.) * D2
        fr = np.ones(nu, bool)
        if not a.ktan3 or NN[-1, -1] <= 0: fr[-1] = False
        sol_ = np.zeros(nu); sol_[fr] = np.linalg.solve(NN[np.ix_(fr, fr)], RR[fr]); CT = sol_[:3 * nk].reshape(3, nk); CT = CT - CT[:, k0:k0 + 1]; gam = sol_[-1]       # zero at c = 0: the constants go to b_e, A_e and P_c at the next solves
        kc = (CT[:, k0 + 1] - CT[:, k0 - 1]) / (2. * a.cstep)
        ctx = tab(0) * (1. + gam * tanz ** 2) * Fx[0] + tab(1) * Fx[1] + tab(2) * Fx[2]; cty = tab(0) * (1. + gam * tanz ** 2) * Fy[0] + tab(1) * Fy[1] + tab(2) * Fy[2]
        del Fx, Fy, dx, dy, fxg, fyg, rxg, ryg, gxg, gyg, hw, jg, gs, t3
        if a.night:                                                       # offset of each CCD in each night
            eax = np.zeros(n); eay = np.zeros(n)
            if nint:                                                      # affine per CCD in each interval between steps
                gi_ = gd
                if a.ivlclip:                                             # stars within 5 sigma of the median residual of their CCD and interval, whatever the static clip did
                    base_ = okc & use[e] & okr; mi_ = np.zeros((2, nint * nc)); bs_ = base_[OI]; gi_ = base_.copy()
                    for k_, f_ in enumerate((qx - px - ctx - hx, qy - py - cty - hy)):
                        fs_ = f_[OI]
                        for q_ in np.flatnonzero(IB1 - IB0 >= 200):
                            v_ = fs_[IB0[q_]:IB1[q_]][bs_[IB0[q_]:IB1[q_]]]
                            if len(v_) >= 200: mi_[k_, q_] = np.median(v_)
                        d_ = f_ - mi_[k_][ki]; gi_ &= np.abs(d_) < 5 * mad(d_[base_][::37]); del fs_, d_
                    del bs_, base_
                kg = ki[gi_]; ug = u[gi_]; vg = v[gi_]; Sb = lambda wt=None: np.bincount(kg, weights=wt, minlength=nint * nc).reshape(nint, nc)
                NM = np.empty((nint, nc, 3, 3)); EN = Sb(); NM[:, :, 0, 0] = Sb(ug * ug); NM[:, :, 0, 1] = NM[:, :, 1, 0] = Sb(ug * vg); NM[:, :, 0, 2] = NM[:, :, 2, 0] = Sb(ug)
                NM[:, :, 1, 1] = Sb(vg * vg); NM[:, :, 1, 2] = NM[:, :, 2, 1] = Sb(vg); NM[:, :, 2, 2] = EN; oki = frozen("oki", EN >= 3000) & (EN > 300); NM[~oki] = np.eye(3); RM_ = np.zeros((nint, nc, 3, 2))
                for k, f in enumerate((qx - px - ctx - hx, qy - py - cty - hy)): fg = f[gi_]; RM_[:, :, 0, k] = Sb(ug * fg); RM_[:, :, 1, k] = Sb(vg * fg); RM_[:, :, 2, k] = Sb(fg)
                RM_[~oki] = 0.; so = np.linalg.solve(NM, RM_); EA = np.stack([np.stack([so[:, :, 2, k], so[:, :, 0, k], so[:, :, 1, k]], -1) for k in (0, 1)], 2)        # (interval, CCD, axis, [1, u, v])
                cen = cen_terms(P)
                for j in range(nint):
                    m = oki[j]
                    if m.sum() >= max(10, 2 * cen.shape[1]):
                        sw = np.sqrt(EN[j, m])[:, None]; EA[j, m, :, 0] -= cen[m] @ np.linalg.lstsq(cen[m] * sw, EA[j, m, :, 0] * sw, rcond=None)[0]
                        EA[j, m, :, 1:] -= np.average(EA[j, m, :, 1:], axis=0, weights=EN[j, m])
                    else: EA[j] = 0.; oki[j] = False
                wi = np.where(oki, EN, 0.); EA -= (np.sum(wi[:, :, None, None] * EA, 0) / np.maximum(wi.sum(0), 1.)[:, None, None])[None] * oki[:, :, None, None]
                eax = EA[:, :, 0, 0].ravel()[ki] + EA[:, :, 0, 1].ravel()[ki] * u + EA[:, :, 0, 2].ravel()[ki] * v; eay = EA[:, :, 1, 0].ravel()[ki] + EA[:, :, 1, 1].ravel()[ki] * u + EA[:, :, 1, 2].ravel()[ki] * v
            cnn = np.bincount(kn[gd], minlength=nn * nc).reshape(nn, nc).astype(float); okn = frozen('okn', cnn >= a.nightmin) & (cnn > 0); DN[:, :, 2] = cnn
            for k, f in enumerate((qx - px - ctx - hx - eax, qy - py - cty - hy - eay)): DN[:, :, k] = np.where(okn, np.bincount(kn[gd], weights=f[gd], minlength=nn * nc).reshape(nn, nc) / np.maximum(cnn, 1.), 0.)
            cen = cen_terms(P)
            for j in range(nn):                                           # no affine function of the CCD position within a night
                m = okn[j]
                if m.sum() >= max(10, 2 * cen.shape[1]):
                    sw = np.sqrt(cnn[j, m])[:, None]; DN[j, m, :2] -= cen[m] @ np.linalg.lstsq(cen[m] * sw, DN[j, m, :2] * sw, rcond=None)[0]
                else: DN[j, :, :2] = 0.; okn[j] = False
            wn = np.where(okn, cnn, 0.); DN[:, :, :2] -= (np.sum(wn[:, :, None] * DN[:, :, :2], 0) / np.maximum(wn.sum(0), 1.)[:, None])[None] * okn[:, :, None]
            dnx = DN[:, :, 0].ravel()[kn] + eax; dny = DN[:, :, 1].ravel()[kn] + eay; del eax, eay
        if nh:                                                            # polynomial per exposure, from the mean residuals in cells
            Rf = 1.1 * np.hypot(P[have, 0, k00], P[have, 1, k00]).max(); cc = np.maximum(np.bincount(kcell[gd], minlength=NC), 1.)
            cxm = np.bincount(kcell[gd], weights=px[gd], minlength=NC) / cc / Rf; cym = np.bincount(kcell[gd], weights=py[gd], minlength=NC) / cc / Rf
            # solved together with an offset and a matrix (terms 1, x, y), which A and b then take up in solve_exp: terms of degree 2 to 4 are far from orthogonal to those of degree 0 and 1
            # (1 lies to 89% in the span of r^2 and r^4), so that fitting H and A, b in turn left a third of the misfit after eight passes (until 2026-12-23)
            nj = nh + 3; Bc = np.stack([np.ones(NC), cxm, cym] + [cxm ** i * cym ** j for i, j in ht], 1); BB = (Bc[:, :, None] * Bc[:, None, :]).reshape(NC, nj * nj)
            ng = np.bincount(ke[gd], minlength=ne * NC).reshape(ne, NC).astype(float); Nh = (ng @ BB).reshape(ne, nj, nj)
            Rh = np.stack([np.bincount(ke[gd], weights=f[gd], minlength=ne * NC).reshape(ne, NC) @ Bc for f in (qx - px - ctx - dnx, qy - py - cty - dny)], 2)
            okh = use & ((ng >= 5).sum(1) >= 3 * nh); ev_ = np.linalg.eigvalsh(Nh[okh]); okh[np.flatnonzero(okh)[~(ev_[:, 0] > 1e-6 * ev_[:, -1])]] = False      # stars on a part of the field only: no polynomial
            Nh[~okh] = np.eye(nj); Rh[~okh] = 0.; H = np.linalg.solve(Nh, Rh)[:, 3:]; H[okh] -= H[okh].mean(0); del ng, Nh, Rh
            uu = px / Rf; vv = py / Rf; hx = np.zeros(n); hy = np.zeros(n)
            for k, (i, j) in enumerate(ht): mk = uu ** i * vv ** j; hx += H[e, k, 0] * mk; hy += H[e, k, 1] * mk
            del uu, vv, mk
        del qx, qy
        if it in (1, 3):                                                  # tangent point to the sky position of the focal-plane origin
            az0, alt0 = tangent_inv(b[:, 0], b[:, 1], az0, alt0); xi, eta = tangent(az, alt, az0[e], alt0[e])
        A, b, oke = solve_exp(w * okc); use &= oke; rx, ry = skyres(A, b); gd = (w > 0) & okc & use[e]
        print('iter %d: %d exposures and %d CCDs used, %.1f%% of stars clipped, scatter %.2f / %.2f mas, scale %.5f arcsec/pixel, KDCR %.2f mas, KTAN3 %+.4f, KLAT1 %.2f KLAT3 %.2f mas/deg(^3), stretch y-x %+.2e, %.0f s'
              % (it, use.sum(), have.sum(), 100 * (1 - gd.mean()), 1e3 * mad(rx[gd]), 1e3 * mad(ry[gd]), sc, 1e3 * kc[0], gam, 1e3 * kc[1], 1e3 * kc[2], STR[1, 1] - STR[0, 0], time.time() - t0), flush=True)
        convergence(gd)
        final = final or (CV['done'] and not JOINT and it >= a.itmin - 1)
        if a.tol > 0 and it >= 4 and not final: accelerate()
    CONV = CV['done'] if a.tol > 0 else bool(CV['left']) and max(v_ for k_, v_ in CV['left'].items() if k_ != 'exposure polynomials') < 0.05
    print('%s after %d passes: largest part still missing %s' % ('CONVERGED' if CONV else 'NOT CONVERGED', it + 1, '%.3f mas (%s)' % max((v_, k_) for k_, v_ in CV['left'].items()) if CV['left'] else 'unknown'), flush=True)
    # products
    gd = (w > 0) & okc & use[e]; Ai = np.linalg.inv(A); dx, dy = xi - b[e, 0], eta - b[e, 1]
    mdl = (CT[0][cj] * (1. - cf) + CT[0][cj + 1] * cf) * (1. + gam * tanz ** 2) * tanz * se                 # color refraction toward the zenith [arcsec]
    print('color refraction D at the knots %.1f..%.1f [mas at tan z = 1]: %s' % (knots[0], knots[-1], ' '.join('%.1f' % (1e3 * v_) for v_ in CT[0])), flush=True)
    for nm_, q_, ed_ in (('tan z', tanz, (0., 0.4, 0.7, 1.0, 1.4, 9.)), ('measured temperature [C]', Tm[e], (-30., 6., 10., 14., 50.))):
        o_ = []
        for lo_, hi_ in zip(ed_[:-1], ed_[1:]):
            m_ = gd & (q_ >= lo_) & (q_ < hi_)
            if m_.sum() > 1000: o_.append('%g..%g: %+.2f%%' % (lo_, hi_, 100 * np.sum(ry[m_] * mdl[m_]) / max(np.sum(mdl[m_] ** 2), 1e-30)))
        print('fraction of the color refraction left in the zenith residual, bins of %s: %s' % (nm_, ', '.join(o_)), flush=True)
    del mdl
    fx = 1e3 * (Ai[e, 0, 0] * dx + Ai[e, 0, 1] * dy - px - ctx - dnx - hx); fy = 1e3 * (Ai[e, 1, 0] * dx + Ai[e, 1, 1] * dy - py - cty - dny - hy)     # focal-plane residual [mas]
    MKR = []                                                              # median residual of the stars masked from a date on, per region and interval
    for (nm_, ci_, x0_, x1_, y0_, y1_, mj_), ii_ in zip(tmask, tm_sel):
        ii_ = ii_[use[e[ii_]] & okc[ii_] & np.isfinite(fx[ii_])]; iv_ = (ki[ii_] // nc) if nint else np.zeros(len(ii_), int)
        for j_ in np.unique(iv_):
            s_ = ii_[iv_ == j_]
            if len(s_) >= 50: MKR.append((nm_, M['ccdnames'][ci_], x0_, x1_, y0_, y1_, mj_, int(j_), len(s_), float(np.median(fx[s_])), float(np.median(fy[s_]))))
    if MKR: print('regions masked from a date on: %d region-intervals; median residual of their stars: rms %.1f / %.1f mas, largest %.1f mas' % (len(MKR), np.std([r_[9] for r_ in MKR]), np.std([r_[10] for r_ in MKR]), max(max(abs(r_[9]), abs(r_[10])) for r_ in MKR)), flush=True)
    for lo, hi in ((0, 15), (15, 16), (16, 17), (17, 18), (18, 19), (19, 30)):
        m = gd & (g >= lo) & (g < hi)
        if m.sum() > 100: print('G %2d-%2d: %9d stars, residual %.2f / %.2f mas (focal-plane x / y)' % (lo, hi, m.sum(), mad(fx[m]), mad(fy[m])), flush=True)
    nb = a.bin; nbx = int(np.ceil(M['nx'] / nb)); nby = int(np.ceil(M['ny'] / nb)); kb = c * (nbx * nby) + np.clip((y // nb).astype(np.int64), 0, nby - 1) * nbx + np.clip((x // nb).astype(np.int64), 0, nbx - 1)
    cn = np.bincount(kb[gd], minlength=nc * nbx * nby).astype(float); RM = np.zeros((nc, 2, nby, nbx), 'f4')
    for k, f in enumerate((fx, fy)): RM[:, k] = (np.bincount(kb[gd], weights=f[gd], minlength=nc * nbx * nby) / np.maximum(cn, 1.)).reshape(nc, nby, nbx)
    RN = cn.reshape(nc, nby, nbx).astype('i4'); mm = RN > 20
    print('residual map in %d-pixel bins: rms %.2f / %.2f mas over %d bins with more than 20 stars (expected from noise %.2f mas)'
          % (nb, RM[:, 0][mm].std(), RM[:, 1][mm].std(), mm.sum(), np.sqrt(np.mean(mad(fx[gd]) ** 2 / RN[mm]))), flush=True)
    cn2 = np.bincount(key[gd], minlength=ne * nc).astype(float); CE = np.zeros((ne, nc, 3), 'f4'); CE[:, :, 2] = cn2.reshape(ne, nc)
    for k, f in enumerate((fx, fy)): CE[:, :, k] = (np.bincount(key[gd], weights=f[gd], minlength=ne * nc) / np.maximum(cn2, 1.)).reshape(ne, nc)
    mm = (CE[:, :, 2] >= 30) & use[:, None]
    print('mean residual per CCD and exposure (30 stars or more): rms %.2f / %.2f mas over %d' % (CE[:, :, 0][mm].std(), CE[:, :, 1][mm].std(), mm.sum()), flush=True)
    if nh:
        gh = np.flatnonzero(np.abs(H).sum((1, 2)) > 0)[:400]; gx = np.linspace(-0.9, 0.9, 13) / 1.1; GX, GY = np.meshgrid(gx, gx); mg = np.hypot(GX, GY) < 0.9 / 1.1
        Bg = np.stack([GX[mg] ** i * GY[mg] ** j for i, j in ht], 1); hv = np.einsum('gk,eka->ega', Bg, H[gh])
        print('polynomial per exposure (degree 2 to %d): rms over the field %.2f / %.2f mas (first %d exposures)' % (a.expdeg, 1e3 * hv[:, :, 0].std(), 1e3 * hv[:, :, 1].std(), len(gh)), flush=True)
    if a.night:
        okn = DN[:, :, 2] >= a.nightmin; print('offsets per CCD and night (%d nights, %d with offsets): rms %.2f / %.2f mas' % (nn, okn.any(1).sum(), 1e3 * DN[:, :, 0][okn].std(), 1e3 * DN[:, :, 1][okn].std()), flush=True)
    if nint and (EN >= 3000).any():
        oki = frozen('oki', EN >= 3000); hw = 1e3 * np.abs(EA[:, :, :, 1:]).max((2, 3))
        print('affine per CCD and interval (%d intervals): offsets rms %.2f / %.2f mas; largest linear term at the CCD edge, median %.2f mas, 90%% %.2f mas'
              % (nint, 1e3 * EA[:, :, 0, 0][oki].std(), 1e3 * EA[:, :, 1, 0][oki].std(), np.median(hw[oki]), np.percentile(hw[oki], 90)), flush=True)
    print('focal-plane origin at pixel (%.1f, %.1f) of %s (%.2f / %.2f arcsec from the mean of the CCD centers); offset b of the exposures: rms %.3f / %.3f arcsec' % (opx, opy, oname, dcen[0], dcen[1], b[use, 0].std(), b[use, 1].std()), flush=True)
    from astropy.coordinates import SkyCoord, AltAz, EarthLocation
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as au
    iers.conf.auto_download = False; iers.conf.iers_degraded_accuracy = 'ignore'
    azc, altc = tangent_inv(b[:, 0], b[:, 1], az0, alt0); n1 = n1_air(M['lam'], Pe, Te); be_ = 0.001254 * (Te + 273.15) / 273.15
    tz_ = np.tan(0.5 * np.pi - altc); altt = altc - (n1 * (1. - be_) * tz_ - n1 * (be_ - 0.5 * n1) * tz_ ** 3)            # remove the refraction (formula in the observed zenith distance)
    vg_ = np.isfinite(azc) & np.isfinite(altt) & (np.abs(altt) < 1.57) & (nst > 0); racen = np.full(ne, np.nan); deccen = np.full(ne, np.nan)        # exposures with stars in this fit
    sc_ = SkyCoord(AltAz(az=azc[vg_] * au.rad, alt=altt[vg_] * au.rad, obstime=Time(np.asarray(E['mjd'], dtype=float)[vg_], format='mjd', scale='tai' if M['camera'] == 'lsstcam' else 'utc'),
                         location=EarthLocation(lon=M['site'][0] * au.deg, lat=M['site'][1] * au.deg, height=M['site'][2] * au.m), pressure=0 * au.hPa)).icrs
    racen[vg_] = sc_.ra.deg; deccen[vg_] = sc_.dec.deg
    if cp:                                                                # the pipeline's own solution on the same stars (DECam: x_fit - x_ref)
        ps = 1e3 * sc; cx = ps * np.asarray(L('dxr'))[idx]; cy = ps * np.asarray(L('dyr'))[idx]
        print('pipeline WCS on the same stars: %.2f / %.2f mas (pixel x / y); ours %.2f / %.2f' % (mad(cx[gd]), mad(cy[gd]), mad(fx[gd]), mad(fy[gd])), flush=True)
        def demean(f):
            mu = np.bincount(key[gd], weights=f[gd], minlength=ne * nc) / np.maximum(cn2, 1.); return (f - mu[key])[gd & (cn2[key] >= 30)]
        print('after removing the mean per CCD and exposure: pipeline %.2f / %.2f mas, ours %.2f / %.2f' % (mad(demean(cx)), mad(demean(cy)), mad(demean(fx)), mad(demean(fy))), flush=True)
    if os.environ.get('FP_DISTORT_DUMP'):                                 # sample of stars with their static positions, to check a reader of the final file (studies/static_check.py)
        ii = np.flatnonzero(gd)[::max(1, int(gd.sum()) // 300000)]; np.savez(a.out.replace('.fits', '-dump.npz'), c=c[ii], x=x[ii], y=y[ii], px=px[ii], py=py[ii])
    h = fits.Header(); h['CAMERA'] = M['camera']; h['BAND'] = M['band']; h['DEGREE'] = (deg, 'total degree of the polynomial per CCD')
    if a.mask: h['MASK'] = (os.path.basename(a.mask), 'table of masked CCD regions')
    h['NPASS'] = (it + 1, 'passes of the fit'); h['CONVERGD'] = (CONV, 'part still missing below %.3f mas, static, color, whole model' % (a.tol if a.tol > 0 else 0.05)); h['CONVLEFT'] = (max(CV['left'].values()) if CV['left'] else -1., '[mas] largest part still missing (rms)')
    if a.ivlclip: h['IVLCLIP'] = (1, 'interval terms fitted about the median of CCD and interval')
    if a.localclip: h['LOCCLIP'] = (1, 'static clip about the median of the 64-pixel bin')
    if a.edgemin > 0: h['EDGEMIN'] = (a.edgemin, 'edge bins below this fraction of the median: nearest bin')
    for k_, v_, c_ in (('XC', M['xc'], '[pixel] u = (x - XC) / XS'), ('XS', M['xs'], '[pixel]'), ('YC', M['yc'], '[pixel] v = (y - YC) / YS'), ('YS', M['ys'], '[pixel]'),
                       ('SCALE', sc, '[arcsec/pixel] mean scale at the CCD centers'), ('KDCR', 1e3 * kc[0], '[mas per mag of BP-RP] slope of COLOR.DCR at c = 0'), ('KTAN3', gam, 'color refraction times (1 + KTAN3 tan^2 z)'),
                       ('KLAT1', 1e3 * kc[1], '[mas/deg per mag of BP-RP] slope of COLOR.LAT1 at c = 0'), ('KLAT3', 1e3 * kc[2], '[mas/deg^3 per mag of BP-RP] slope of COLOR.LAT3'),
                       ('COLREF', float(np.median(np.asarray(L('col'))[idx])), '[mag] BP-RP at which the color terms are zero'), ('LAMBDA', M['lam'], '[um] wavelength of the refraction'),
                       ('PRESSURE', M['pressure'], '[hPa] nominal: star lists, reference of COLOR.DCR'), ('TEMPER', M['temperature'], '[C] nominal'), ('NWEATHER', int((wsrc & use).sum()), 'exposures used with measured weather'),
                       ('STRETCH1', STR[0, 0], 'camera stretch in the mean Jacobian: xx'), ('STRETCH2', STR[0, 1], 'xy'), ('STRETCH3', STR[1, 1], 'yy'), ('NEXP', int(use.sum()), 'exposures used'),
                       ('NSTAR', int(gd.sum()), 'stars used'), ('GMAX', a.gmax, '[mag] faintest Gaia G used'), ('GAIADR', M.get('gaia', 'DR3'), 'Gaia release of the reference positions'), ('HALF', a.half, 'exposure half fitted (-1: all)'),
                       ('EXPDEG', a.expdeg, 'degree of the polynomial per exposure'), ('RFIELD', Rf, '[arcsec] H: terms (fx/RFIELD)^HU (fy/RFIELD)^HV'),
                       ('ORIGINX', float(dcen[0]), '[arcsec] origin minus mean CCD center'), ('ORIGINY', float(dcen[1]), '[arcsec]'), ('ORIGCCD', oname, 'the origin is pixel (ORIGPX, ORIGPY) of this CCD'),
                       ('ORIGPX', opx, '[pixel] counted from 0, under the affine map of that CCD'), ('ORIGPY', opy, '[pixel]'), ('PTSOURCE', 'header' if wsrc.any() else 'nominal', 'pressure, temperature per exposure: EXPOSURES'),
                       ('RMSX', mad(fx[gd]), '[mas] robust scatter per star, focal x'), ('RMSY', mad(fy[gd]), '[mas] robust scatter per star, focal y'), ('BINNING', nb, '[pixel] bins of RESMAP')):
        h[k_] = (v_, c_)
    h['FORM'] = (a.form, 'ccd: P_c = POLY; joint: POLY + FPOLY + RADIAL + EDGE')
    if JOINT:
        for k_, v_, c_ in (('FPDEG', a.fpdeg, 'degree of FPOLY'), ('RSCALE', RMAXF, '[arcsec] FPOLY terms (qx/RSCALE)^FU (qy/RSCALE)^FV'), ('RCENX', float(rcen[0]), '[arcsec] center of RADIAL in the focal plane'),
                           ('RCENY', float(rcen[1]), '[arcsec]'), ('EDGEBIN', eb, '[pixel] bins of EDGECOL, EDGEROW: floor((x+0.5)/EDGEBIN)')): h[k_] = (v_, c_)
    for s_ in __doc__.split('\n')[5:47]: h['COMMENT'] = s_[:72]
    h['COMMENT'] = 'POLY: focal x = sum_k COEFX[k] u^PU[k] v^PV[k], same for y [arcsec]'
    tm = terms(deg); pc = [fits.Column('CCDNAME', '12A', array=np.array(M['ccdnames'])), fits.Column('USED', 'L', array=have), fits.Column('NSTAR', 'J', array=np.diff(cs)),
          fits.Column('COEFX', '%dD' % nt, unit='arcsec', array=P[:, 0]), fits.Column('COEFY', '%dD' % nt, unit='arcsec', array=P[:, 1])]
    ec = [fits.Column(M['expkey'].upper(), 'K', array=np.asarray(E[M['expkey']])), fits.Column('USED', 'L', array=use), fits.Column('NSTAR', 'J', array=S((gd).astype(float)).astype(int)),
          fits.Column('A', '4D', array=A.reshape(ne, 4)), fits.Column('B', '2D', unit='arcsec', array=b), fits.Column('AZ0', 'D', unit='rad', array=az0), fits.Column('ALT0', 'D', unit='rad', array=alt0), fits.Column('RA_CEN', 'D', unit='deg', array=racen), fits.Column('DEC_CEN', 'D', unit='deg', array=deccen),
          fits.Column('MJD', 'D', unit='d', array=np.asarray(E['mjd'], dtype=float)),
          fits.Column('RMS', 'E', unit='mas', array=1e3 * np.sqrt(r2)), fits.Column('PRESSURE', 'E', unit='hPa', array=Pe), fits.Column('TEMPER', 'E', unit='deg_C', array=Te), fits.Column('MEASURED', 'L', array=wsrc)]
    if nh: ec.append(fits.Column('H', '%dD' % (2 * nh), unit='arcsec', dim='(2,%d)' % nh, array=H))
    if JOINT: pc += [fits.Column('QAFFX', '3D', unit='arcsec', array=JS['PQ'][:, 0]), fits.Column('QAFFY', '3D', unit='arcsec', array=JS['PQ'][:, 1])]
    hd = [fits.PrimaryHDU(header=h), fits.BinTableHDU.from_columns(pc, name='POLY'),
          fits.BinTableHDU.from_columns([fits.Column('PU', 'J', array=np.array([t[0] for t in tm])), fits.Column('PV', 'J', array=np.array([t[1] for t in tm]))], name='TERMS'),
          fits.ImageHDU(RM, name='RESMAP'), fits.ImageHDU(RN, name='RESN'), fits.BinTableHDU.from_columns(ec, name='EXPOSURES'), fits.ImageHDU(CE, name='CCDEXP')]
    for k, (i, j) in enumerate(ht): hd[5].header['HU%d' % k] = i; hd[5].header['HV%d' % k] = j
    hd[3].header['BUNIT'] = 'mas'; hd[3].header['COMMENT'] = 'mean focal-plane residual (CCD, axis, ybin, xbin); RESN: stars per bin'
    hd[6].header['COMMENT'] = '(exposure, CCD, [mean residual x, y in mas, number of stars])'
    if a.night:
        DN[:, :, :2] *= 1e3; hd.append(fits.BinTableHDU.from_columns([fits.Column('NIGHT', 'J', unit='d', array=nights), fits.Column('NEXP', 'J', array=np.bincount(ni[use], minlength=nn))], name='NIGHTS'))
        hd[-1].header['COMMENT'] = 'NIGHT = floor(MJD - 0.7); rows index the first axis of CCDNIGHT'
        hd.append(fits.ImageHDU(DN.astype('f4'), name='CCDNIGHT')); hd[-1].header['COMMENT'] = '(night, CCD, [offset x, y in mas, number of stars]); zero where fewer than NIGHTMIN'
        hd[-1].header['NIGHTMIN'] = a.nightmin
    if nint:
        lo_ = np.concatenate([[int(nights.min())], st_]); hi_ = np.concatenate([st_, [int(nights.max()) + 1]])
        hd.append(fits.BinTableHDU.from_columns([fits.Column('NIGHT_FIRST', 'J', unit='d', array=lo_), fits.Column('NIGHT_END', 'J', unit='d', array=hi_)], name='INTERVALS'))
        hd[-1].header['COMMENT'] = 'interval k holds the nights NIGHT_FIRST <= floor(MJD - 0.7) < NIGHT_END'
        EO = np.concatenate([1e3 * EA.reshape(nint, nc, 6), EN[:, :, None]], 2).astype('f4'); hd.append(fits.ImageHDU(EO, name='CCDINTERVAL'))
        hd[-1].header['COMMENT'] = '(interval, CCD, [x: 1, u, v; y: 1, u, v in mas; number of stars]): affine of each CCD'
    hd.append(fits.BinTableHDU.from_columns([fits.Column('C', 'D', unit='mag', array=knots), fits.Column('DCR', 'D', unit='mas', array=1e3 * CT[0]), fits.Column('LAT1', 'D', unit='mas/deg', array=1e3 * CT[1]),
                                             fits.Column('LAT3', 'D', unit='mas/deg^3', array=1e3 * CT[2]), fits.Column('NSTAR', 'K', array=np.bincount(np.clip(np.rint((col[gd] - knots[0]) / a.cstep).astype(np.int64), 0, nk - 1), minlength=nk))], name='COLOR'))
    hd[-1].header['COMMENT'] = 'Color terms at C = BP-RP - COLREF, linear interpolation, ends held outside.'; hd[-1].header['COMMENT'] = 'to zenith: DCR tan z (1 + KTAN3 tan^2 z) (P/PRESSURE) (TEMPER+273.15)/(T+273.15)'
    hd[-1].header['COMMENT'] = 'radial: (LAT1 + LAT3 rho^2) rho, rho [deg] the focal-plane radius'
    if JOINT:
        print('radial table [mas] at %d knots, 0 to %.0f arcsec: %s' % (len(rk), RTAB, ' '.join('%.1f' % v_ for v_ in (1e3 * (RNb @ gsol[2 * nf:]) if nr else np.zeros(len(rk))))), flush=True)
        hd.append(fits.BinTableHDU.from_columns([fits.Column('FU', 'J', array=np.array([t_[0] for t_ in ftm])), fits.Column('FV', 'J', array=np.array([t_[1] for t_ in ftm])),
                                                 fits.Column('COEFX', 'D', unit='arcsec', array=gsol[:nf]), fits.Column('COEFY', 'D', unit='arcsec', array=gsol[nf:2 * nf])], name='FPOLY'))
        hd[-1].header['COMMENT'] = 'added to the focal position of every CCD: sum_k COEF[k] (qx/RSCALE)^FU[k] (qy/RSCALE)^FV[k]'; hd[-1].header['COMMENT'] = '(qx, qy) [arcsec] = QAFFX, QAFFY of POLY . (1, u, v)'
        hd.append(fits.BinTableHDU.from_columns([fits.Column('R', 'D', unit='arcsec', array=rk), fits.Column('DR', 'D', unit='mas', array=1e3 * (RNb @ gsol[2 * nf:]) if nr else np.zeros(len(rk)))], name='RADIAL'))
        hd[-1].header['COMMENT'] = 'displacement along the radius from (RCENX, RCENY): DR at r = |q - RCEN|,'; hd[-1].header['COMMENT'] = 'linear interpolation in R, the last value held outside'
        hd.append(fits.ImageHDU((1e3 * ECOL.T).astype('f4'), name='EDGECOL')); hd[-1].header['BUNIT'] = 'mas'; hd[-1].header['COMMENT'] = '(axis, bin of columns): added to focal x, y for pixel x in the bin'
        hd.append(fits.ImageHDU((1e3 * EROW.T).astype('f4'), name='EDGEROW')); hd[-1].header['BUNIT'] = 'mas'; hd[-1].header['COMMENT'] = '(axis, bin of rows): added to focal x, y for pixel y in the bin'
        if eb and a.edgemin > 0:
            hd.append(fits.ImageHDU(ECN.astype('i4'), name='EDGECOLN')); hd[-1].header['COMMENT'] = 'stars per bin of EDGECOL; 0: fewer than EDGEMIN of the median, value of the nearest bin'
            hd.append(fits.ImageHDU(ERN.astype('i4'), name='EDGEROWN')); hd[-1].header['COMMENT'] = 'stars per bin of EDGEROW; 0: fewer than EDGEMIN of the median, value of the nearest bin'
    if MKR:
        hd.append(fits.BinTableHDU.from_columns([fits.Column('NAME', '24A', array=[r_[0] for r_ in MKR]), fits.Column('CCDNAME', '8A', array=[r_[1] for r_ in MKR])] + [fits.Column(n_, 'E', unit='pixel', array=[r_[k_] for r_ in MKR]) for k_, n_ in ((2, 'X0'), (3, 'X1'), (4, 'Y0'), (5, 'Y1'))]
                                                + [fits.Column('MJD_MIN', 'D', unit='d', array=[r_[6] for r_ in MKR]), fits.Column('INTERVAL', 'J', array=[r_[7] for r_ in MKR]), fits.Column('NSTAR', 'J', array=[r_[8] for r_ in MKR]),
                                                   fits.Column('DX', 'E', unit='mas', array=[r_[9] for r_ in MKR]), fits.Column('DY', 'E', unit='mas', array=[r_[10] for r_ in MKR])], name='MASKED'))
        hd[-1].header['COMMENT'] = 'regions given no weight from MJD_MIN on: median focal-plane residual (DX, DY) of their stars'; hd[-1].header['COMMENT'] = 'per interval of INTERVALS, against the solution fitted without them'
    fits.HDUList(hd).writeto(a.out, overwrite=True); provenance.stamp(a.out); os.chmod(a.out, 0o640); print('wrote %s  (%.0f s)' % (os.path.basename(a.out), time.time() - t0)); print('DISTORTDONE')
    if not CONV and a.tol > 0: sys.exit(3)

def check_converged(h, fn):
    """Stop unless the fit with primary header h says that it converged (FORWARD_ALLOW_UNCONVERGED=1: a warning only; fits before 2026-12-24 have no such keyword)."""
    if h.get('CONVERGD', False): return
    t = '%s: %s' % (fn, 'the fit did not converge (%.3f mas missing after %d passes)' % (h['CONVLEFT'], h['NPASS']) if 'CONVERGD' in h else 'no information on its convergence')
    if os.environ.get('FORWARD_ALLOW_UNCONVERGED', '0') != '1': raise SystemExit(t + ': not used')
    print('WARNING: ' + t, flush=True)

if __name__ == '__main__': main()
