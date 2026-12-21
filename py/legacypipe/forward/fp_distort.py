"""Static distortion solution of a camera, per filter (layer 1 of the astrometric model), from star centroids in pixel
coordinates against Gaia.  Nothing of any pipeline's astrometric solution is used: only (CCD, x, y) of each star and the
Gaia position at the exposure epoch (proper motion and parallax), moved to its apparent, refracted direction (azimuth,
altitude) with the refraction from physics.

Model, per star i on CCD c of exposure e:    t_i = A_e [ f_i + H_e(f_i) ] + b_e,    f_i = P_c(x_i, y_i) + C_i + d_(c,night)
  t_i   tangent-plane position [arcsec] of the apparent direction, gnomonic about the exposure's tangent point; the second
        axis points to the zenith.  The tangent point is moved to the sky position of the focal-plane origin and refitted.
  P_c   static polynomial per CCD and filter (total degree --deg in u = (x - XC)/XS, v = (y - YC)/YS): pixel to focal-plane
        coordinates [arcsec].  It holds the optical distortion and the mean position, rotation and scale of each CCD.
  A_e, b_e   2x2 matrix and offset per exposure (pointing, rotation, scale, shear, linear part of refraction).
  H_e   polynomial per exposure in the focal-plane position, terms of degree 2 to --expdeg (default 4), in arcsec: the
        distortion changes from exposure to exposure with the state of the optics (LSSTCam: 30 to 40 mas, mostly degree 2;
        DECam: about 10 mas).  Fitted to the mean residuals in cells of 1024 pixels; its mean over the exposures is zero,
        so the mean distortion stays in P_c.
  C_i   color terms, functions of c = BP-RP minus its median, each a table at knots of c (--cstep; linear interpolation;
        zero at c = 0; stars outside --crange are not used): refraction along the zenith direction,
        D(c) tan z (1 + KTAN3 tan^2 z) (P/P0) (T0/T), and lateral color along the focal-plane radius,
        (L1(c) + L3(c) rho^2) rho, rho in degrees.  P, T: pressure and temperature [K] of the exposure; P0, T0: the
        nominal values of the star list.  KTAN3 (one number per filter): the catalog centroids follow the refraction
        less than linearly in tan z.
  d_(c,night)   offset of each CCD in each night (--night 1, the default), for nights with --nightmin stars or more on the
        CCD: detector positions move in steps and drift over the years.  Per night the offsets carry no affine function of
        the CCD position (that belongs to A_e, b_e), and per CCD their star-weighted mean over the nights is zero.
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
Solved by alternating linear least squares (exposures, then CCDs, then color terms) with 5-sigma clipping.
usage: python -m legacypipe.forward.fp_distort STARDIR OUT.fits [--deg 7] [--iters 8] [--half 0|1] [--gmax 19] [--bin 64] [--threads 1] [--night 1] [--mjd LO,HI]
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

def gaia_astrom_ok(pmra, pmdec, parallax, params=None, unreliable=None):
    """Gaia stars usable as astrometric references: a proper motion and a parallax (a missing value is 0 or NaN in the
    catalog files) and, where the catalog has the columns (DR4), a single-star solution with five or six parameters
    (astrometric_params 31 or 95: the solutions with an acceleration or an orbit do not move on a straight line) that is
    not flagged unreliable_astrometry."""
    ok = np.isfinite(pmra) & np.isfinite(pmdec) & np.isfinite(parallax) & ((pmra != 0) | (pmdec != 0))
    if params is not None: ok &= (params == 31) | (params == 95)
    if unreliable is not None: ok &= np.char.strip(np.asarray(unreliable).astype(str)) != 'True'
    return ok

GAIA_EXTRA = ('ASTROMETRIC_PARAMS', 'UNRELIABLE_ASTROMETRY')        # DR4 only
def gaia_read_pix(p, cols, gmax, color=False):
    """Reference stars of one HEALPix pixel (nside 32, nested) of the Gaia catalog, $FORWARD_GAIA_DIR/healpix/healpix-<NNNNN>.fits,
    with G < gmax that pass gaia_astrom_ok; with color=True only stars that have a BP-RP.  Returns the columns `cols`
    (upper-case names).  A pixel of a dense field has millions of fainter rows (4 GB in the LMC): there the file is
    mapped into memory, the magnitude column read, and then only the rows wanted (2 to 6 s; 30 s through fitsio)."""
    import fitsio
    from legacypipe.forward import fppaths
    fn = fppaths.gaia_healpix(p); F = fitsio.FITS(fn)[1]; have = F.get_colnames(); x = [c for c in GAIA_EXTRA if c in have]; n = F.get_nrows()
    need = list(dict.fromkeys(list(cols) + ['PHOT_G_MEAN_MAG', 'PMRA', 'PMDEC', 'PARALLAX'] + (['BP_RP'] if color else []) + x))
    dt = F.get_rec_dtype()[0] if n > 300000 else None
    if dt is None: G = F.read(columns=need)
    elif dt.itemsize == F.read_header()['NAXIS1'] and all(c in dt.names for c in need):          # a plain binary table: rows of fixed width
        mm = np.memmap(fn, dtype=dt, mode='r', offset=F.get_info()['data_start'], shape=(n,)); g = np.array(mm['PHOT_G_MEAN_MAG']); sub = mm[np.flatnonzero((g < gmax) & (g > 0))]
        G = np.empty(len(sub), dtype=[(c, dt[c]) for c in need])
        for c in need: G[c] = sub[c]
        del sub, mm
    else:
        g = F.read(columns=['PHOT_G_MEAN_MAG'])['PHOT_G_MEAN_MAG']; rows = np.flatnonzero((g < gmax) & (g > 0))
        G = F.read(columns=need, rows=rows) if len(rows) else F.read(columns=need, rows=[0])[:0]
    ok = (G['PHOT_G_MEAN_MAG'] < gmax) & (G['PHOT_G_MEAN_MAG'] > 0) & gaia_astrom_ok(G['PMRA'], G['PMDEC'], G['PARALLAX'], G['ASTROMETRIC_PARAMS'] if 'ASTROMETRIC_PARAMS' in x else None,
                                                                                   G['UNRELIABLE_ASTROMETRY'] if 'UNRELIABLE_ASTROMETRY' in x else None)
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
    ap.add_argument('--deg', type=int, default=7); ap.add_argument('--iters', type=int, default=8); ap.add_argument('--half', type=int, default=-1)
    ap.add_argument('--gmax', type=float, default=19.); ap.add_argument('--bin', type=int, default=64); ap.add_argument('--maxexp', type=int, default=0); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--mjd', default=''); ap.add_argument('--origin', default=''); ap.add_argument('--steps', default=''); ap.add_argument('--expdeg', type=int, default=4); ap.add_argument('--night', type=int, default=1); ap.add_argument('--nightmin', type=int, default=200)
    ap.add_argument('--weather', type=int, default=1); ap.add_argument('--stretch', type=int, default=1); ap.add_argument('--crange', default='-1.0,2.4'); ap.add_argument('--cstep', type=float, default=0.2); ap.add_argument('--ktan3', type=int, default=1)
    a = ap.parse_args(); t0 = time.time(); D = a.stardir
    from astropy.table import Table
    from astropy.io import fits
    M = json.load(open(D + '/meta.json')); E = Table.read(D + '/exposures.ecsv'); L = lambda k: np.load('%s/%s.npy' % (D, k), mmap_mode='r')
    e = np.asarray(L('e')); g = np.asarray(L('g')); keep = (g < a.gmax) & np.isfinite(np.asarray(L('col')))
    if a.half >= 0: keep &= (e % 2 == a.half)
    if a.maxexp: keep &= (e < a.maxexp)
    if a.mjd: lo_, hi_ = [float(v_) for v_ in a.mjd.split(',')]; mj_ = np.asarray(E['mjd'], dtype=float); keep &= ((mj_ >= lo_) & (mj_ < hi_))[e]      # exposures of one epoch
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
    nmin = max(100., 0.2 * np.median(nst[nst > 0])); evalP(); A, b, oke = solve_exp(w * okc)
    for it in range(a.iters):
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
                sx, sy = mad(r[gd, 0]), mad(r[gd, 1]); gd = m & (np.abs(r[:, 0]) < 5 * sx) & (np.abs(r[:, 1]) < 5 * sy)
            P[ci] = cf.T; have[ci] = True; w[sl] = gd; px[sl] = F[:, 0]; py[sl] = F[:, 1]
        with ThreadPool(a.threads) as tp: tp.map(ccd_fit, range(nc))
        okc = have[c]
        # gauge
        k10 = terms(deg).index((1, 0)); k01 = terms(deg).index((0, 1)); k00 = terms(deg).index((0, 0))
        J = np.mean([[[P[ci, 0, k10] / M['xs'], P[ci, 0, k01] / M['ys']], [P[ci, 1, k10] / M['xs'], P[ci, 1, k01] / M['ys']]] for ci in np.flatnonzero(have)], 0)
        sc = np.sqrt(abs(np.linalg.det(J)))
        if a.stretch and it >= 1:                                         # stretch common to the exposures: into the static model
            Nb = np.median(sqrtm_sym(np.einsum('eji,ejk->eik', A[use], A[use])), 0); Nb = 0.5 * (Nb + Nb.T); STR = Nb @ STR / np.sqrt(np.linalg.det(Nb)); STR = 0.5 * (STR + STR.T); STR /= np.sqrt(np.linalg.det(STR))
        G = sc * STR @ np.linalg.inv(J); P = np.einsum('ab,cbt->cat', G, P)
        if it == 0: o0 = P[have][:, :, k00].mean(0)
        elif it in (1, 2): o0, krad, RSc = radial_center(np.bincount(kcell[w > 0], minlength=NC)); dcen = dcen + o0      # origin fixed after two passes; the tangent points follow at it = 3
        else: o0 = np.zeros(2)
        P[:, :, k00] -= o0
        A = A @ np.linalg.inv(G); b = b + A @ o0; px, py = G[0, 0] * px + G[0, 1] * py - o0[0], G[1, 0] * px + G[1, 1] * py - o0[1]
        # color terms from the focal-plane residuals
        Ai = np.linalg.inv(A); dx, dy = xi - b[e, 0], eta - b[e, 1]; qx = Ai[e, 0, 0] * dx + Ai[e, 0, 1] * dy; qy = Ai[e, 1, 0] * dx + Ai[e, 1, 1] * dy
        gd = (w > 0) & okc & use[e]; rho2 = (px * px + py * py) / 3600. ** 2
        # tables at the knots of c: D (refraction, along the zenith direction in the focal plane, times tan z and the weather), L1, L3 (lateral color); KTAN3 with D of the last pass
        tzs = tanz * se; Fx = [tzs * Ai[e, 0, 1], px / 3600., rho2 * px / 3600.]; Fy = [tzs * Ai[e, 1, 1], py / 3600., rho2 * py / 3600.]; del tzs
        tab = lambda i_: CT[i_][cj] * (1. - cf) + CT[i_][cj + 1] * cf; t3 = tanz ** 2 * tab(0)
        gs = gd & (csub == it % cstride) if cstride > 1 else gd; jg = cj[gs]; hw = [1. - cf[gs], cf[gs]]; nu = 3 * nk + 1; NN = np.zeros((nu, nu)); RR = np.zeros(nu); bc = lambda wt: np.bincount(jg, weights=wt, minlength=nk - 1)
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
                kg = ki[gd]; ug = u[gd]; vg = v[gd]; Sb = lambda wt=None: np.bincount(kg, weights=wt, minlength=nint * nc).reshape(nint, nc)
                NM = np.empty((nint, nc, 3, 3)); EN = Sb(); NM[:, :, 0, 0] = Sb(ug * ug); NM[:, :, 0, 1] = NM[:, :, 1, 0] = Sb(ug * vg); NM[:, :, 0, 2] = NM[:, :, 2, 0] = Sb(ug)
                NM[:, :, 1, 1] = Sb(vg * vg); NM[:, :, 1, 2] = NM[:, :, 2, 1] = Sb(vg); NM[:, :, 2, 2] = EN; oki = EN >= 3000; NM[~oki] = np.eye(3); RM_ = np.zeros((nint, nc, 3, 2))
                for k, f in enumerate((qx - px - ctx - hx, qy - py - cty - hy)): fg = f[gd]; RM_[:, :, 0, k] = Sb(ug * fg); RM_[:, :, 1, k] = Sb(vg * fg); RM_[:, :, 2, k] = Sb(fg)
                RM_[~oki] = 0.; so = np.linalg.solve(NM, RM_); EA = np.stack([np.stack([so[:, :, 2, k], so[:, :, 0, k], so[:, :, 1, k]], -1) for k in (0, 1)], 2)        # (interval, CCD, axis, [1, u, v])
                cen = np.stack([P[:, 0, k00], P[:, 1, k00], np.ones(nc)], 1)
                for j in range(nint):
                    m = oki[j]
                    if m.sum() >= 10:
                        sw = np.sqrt(EN[j, m])[:, None]; EA[j, m, :, 0] -= cen[m] @ np.linalg.lstsq(cen[m] * sw, EA[j, m, :, 0] * sw, rcond=None)[0]
                        EA[j, m, :, 1:] -= np.average(EA[j, m, :, 1:], axis=0, weights=EN[j, m])
                    else: EA[j] = 0.; oki[j] = False
                wi = np.where(oki, EN, 0.); EA -= (np.sum(wi[:, :, None, None] * EA, 0) / np.maximum(wi.sum(0), 1.)[:, None, None])[None] * oki[:, :, None, None]
                eax = EA[:, :, 0, 0].ravel()[ki] + EA[:, :, 0, 1].ravel()[ki] * u + EA[:, :, 0, 2].ravel()[ki] * v; eay = EA[:, :, 1, 0].ravel()[ki] + EA[:, :, 1, 1].ravel()[ki] * u + EA[:, :, 1, 2].ravel()[ki] * v
            cnn = np.bincount(kn[gd], minlength=nn * nc).reshape(nn, nc).astype(float); okn = cnn >= a.nightmin; DN[:, :, 2] = cnn
            for k, f in enumerate((qx - px - ctx - hx - eax, qy - py - cty - hy - eay)): DN[:, :, k] = np.where(okn, np.bincount(kn[gd], weights=f[gd], minlength=nn * nc).reshape(nn, nc) / np.maximum(cnn, 1.), 0.)
            cen = np.stack([P[:, 0, k00], P[:, 1, k00], np.ones(nc)], 1)
            for j in range(nn):                                           # no affine function of the CCD position within a night
                m = okn[j]
                if m.sum() >= 10:
                    sw = np.sqrt(cnn[j, m])[:, None]; DN[j, m, :2] -= cen[m] @ np.linalg.lstsq(cen[m] * sw, DN[j, m, :2] * sw, rcond=None)[0]
                else: DN[j, :, :2] = 0.; okn[j] = False
            wn = np.where(okn, cnn, 0.); DN[:, :, :2] -= (np.sum(wn[:, :, None] * DN[:, :, :2], 0) / np.maximum(wn.sum(0), 1.)[:, None])[None] * okn[:, :, None]
            dnx = DN[:, :, 0].ravel()[kn] + eax; dny = DN[:, :, 1].ravel()[kn] + eay; del eax, eay
        if nh:                                                            # polynomial per exposure, from the mean residuals in cells
            Rf = 1.1 * np.hypot(P[have, 0, k00], P[have, 1, k00]).max(); cc = np.maximum(np.bincount(kcell[gd], minlength=NC), 1.)
            cxm = np.bincount(kcell[gd], weights=px[gd], minlength=NC) / cc / Rf; cym = np.bincount(kcell[gd], weights=py[gd], minlength=NC) / cc / Rf
            Bc = np.stack([cxm ** i * cym ** j for i, j in ht], 1); BB = (Bc[:, :, None] * Bc[:, None, :]).reshape(NC, nh * nh)
            ng = np.bincount(ke[gd], minlength=ne * NC).reshape(ne, NC).astype(float); Nh = (ng @ BB).reshape(ne, nh, nh)
            Rh = np.stack([np.bincount(ke[gd], weights=f[gd], minlength=ne * NC).reshape(ne, NC) @ Bc for f in (qx - px - ctx - dnx, qy - py - cty - dny)], 2)
            okh = use & ((ng >= 5).sum(1) >= 3 * nh); Nh[~okh] = np.eye(nh); Rh[~okh] = 0.; H = np.linalg.solve(Nh, Rh); H[okh] -= H[okh].mean(0); del ng, Nh, Rh
            uu = px / Rf; vv = py / Rf; hx = np.zeros(n); hy = np.zeros(n)
            for k, (i, j) in enumerate(ht): mk = uu ** i * vv ** j; hx += H[e, k, 0] * mk; hy += H[e, k, 1] * mk
            del uu, vv, mk
        del qx, qy
        if it in (1, 3):                                                  # tangent point to the sky position of the focal-plane origin
            az0, alt0 = tangent_inv(b[:, 0], b[:, 1], az0, alt0); xi, eta = tangent(az, alt, az0[e], alt0[e])
        A, b, oke = solve_exp(w * okc); use &= oke; rx, ry = skyres(A, b); gd = (w > 0) & okc & use[e]
        print('iter %d: %d exposures and %d CCDs used, %.1f%% of stars clipped, scatter %.2f / %.2f mas, scale %.5f arcsec/pixel, KDCR %.2f mas, KTAN3 %+.4f, KLAT1 %.2f KLAT3 %.2f mas/deg(^3), stretch y-x %+.2e, %.0f s'
              % (it, use.sum(), have.sum(), 100 * (1 - gd.mean()), 1e3 * mad(rx[gd]), 1e3 * mad(ry[gd]), sc, 1e3 * kc[0], gam, 1e3 * kc[1], 1e3 * kc[2], STR[1, 1] - STR[0, 0], time.time() - t0), flush=True)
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
        oki = EN >= 3000; hw = 1e3 * np.abs(EA[:, :, :, 1:]).max((2, 3))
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
    h = fits.Header(); h['CAMERA'] = M['camera']; h['BAND'] = M['band']; h['DEGREE'] = (deg, 'total degree of the polynomial per CCD')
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
    for s_ in __doc__.split('\n')[5:42]: h['COMMENT'] = s_[:72]
    h['COMMENT'] = 'POLY: focal x = sum_k COEFX[k] u^PU[k] v^PV[k], same for y [arcsec]'
    tm = terms(deg); pc = [fits.Column('CCDNAME', '12A', array=np.array(M['ccdnames'])), fits.Column('USED', 'L', array=have), fits.Column('NSTAR', 'J', array=np.diff(cs)),
          fits.Column('COEFX', '%dD' % nt, unit='arcsec', array=P[:, 0]), fits.Column('COEFY', '%dD' % nt, unit='arcsec', array=P[:, 1])]
    ec = [fits.Column(M['expkey'].upper(), 'K', array=np.asarray(E[M['expkey']])), fits.Column('USED', 'L', array=use), fits.Column('NSTAR', 'J', array=S((gd).astype(float)).astype(int)),
          fits.Column('A', '4D', array=A.reshape(ne, 4)), fits.Column('B', '2D', unit='arcsec', array=b), fits.Column('AZ0', 'D', unit='rad', array=az0), fits.Column('ALT0', 'D', unit='rad', array=alt0), fits.Column('RA_CEN', 'D', unit='deg', array=racen), fits.Column('DEC_CEN', 'D', unit='deg', array=deccen),
          fits.Column('MJD', 'D', unit='d', array=np.asarray(E['mjd'], dtype=float)),
          fits.Column('RMS', 'E', unit='mas', array=1e3 * np.sqrt(r2)), fits.Column('PRESSURE', 'E', unit='hPa', array=Pe), fits.Column('TEMPER', 'E', unit='deg_C', array=Te), fits.Column('MEASURED', 'L', array=wsrc)]
    if nh: ec.append(fits.Column('H', '%dD' % (2 * nh), unit='arcsec', dim='(2,%d)' % nh, array=H))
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
    fits.HDUList(hd).writeto(a.out, overwrite=True); os.chmod(a.out, 0o640); print('wrote %s  (%.0f s)' % (os.path.basename(a.out), time.time() - t0)); print('DISTORTDONE')

if __name__ == '__main__': main()
