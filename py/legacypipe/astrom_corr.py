'''
Per-exposure astrometric corrections for Tractor fitting (chromatic-astrom
branch, phase 1).

For a source on one CCD of one exposure, the predicted position (from the
CCD's WCS) is corrected by, in mas of (East, North):

    delta = map_ccd(x, y)                                        [achromatic]
          + c * ( D tan(z) zhat + K + (L1 r + L3 r^3) rhat )     [color]

  map_ccd : smooth per-CCD, per-exposure map (atmospheric turbulence and any
            CCD-level astrometric error), fitted from Gaia stars.
  c       : source color minus the reference color (Gaia BP-RP - CREF).
            Sources with no color get c = 0, i.e. no color correction.
  D       : atmospheric DCR coefficient for the band.
  tan(z), zhat : tan of the zenith distance and the unit vector toward the
            zenith (East, North) AT THE SOURCE, from its own hour angle and
            declination (the boresight hour angle HA_BORE at mid-exposure plus
            RA_BORE - RA).  Across the 2.2-deg DECam field tan(z) changes by
            about 8% and the zenith direction by 1-4 deg.  The hour angle comes
            from the shutter time (MJD_OBS + EXPTIME/2) and the sidereal time,
            not from the header HA, which is written up to a minute before the
            shutter opens (0.2-0.25 deg early in 2015-2019 exposures).  Files
            without HA_BORE take MJD-OBS and EXPTIME from the image header;
            without those, the boresight values TANZ, ZHAT_E, ZHAT_N are used
            for every source (old behavior).
  K, L1, L3 : lateral color of the optics, radial about the boresight;
            r, rhat: offset of the source from the boresight (deg).

The correction is applied in LegacySurveyWcs.positionToPixel(), i.e. only
where Tractor renders models; it does not change the WCS used for resampling
(coadds, detection, outlier masks).

Files: $LEGACYPIPE_ASTROM_CORR_DIR/astrom-corr-EXPNUM.fits
  ext EXPOSURE: header BAND, HA_BORE, SITELAT, TANZ, ZHAT_E, ZHAT_N, RA_BORE,
                DEC_BORE, CREF, COEF_D, COEF_KE, COEF_KN, COEF_L1, COEF_L3
                (TANZ, ZHAT_*: at the boresight; used only without HA_BORE)
  ext CCDS    : one row per CCD: CCDNAME, GX0, GY0, GDX, GDY (grid origin and
                spacing in full-CCD 0-indexed pixels), MAP_E, MAP_N (mas,
                shape [NGY, NGX]), NSTAR
'''
import os
import numpy as np

import logging
logger = logging.getLogger('legacypipe.astrom_corr')
def info(*args):
    from legacypipe.utils import log_info
    log_info(logger, args)
def debug(*args):
    from legacypipe.utils import log_debug
    log_debug(logger, args)

ENV = 'LEGACYPIPE_ASTROM_CORR_DIR'

def focal_plane(ra, dec, ra_bore, dec_bore):
    '''Gnomonic offset (xi East, eta North) in degrees from the boresight.'''
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    r0, d0 = np.deg2rad(ra_bore), np.deg2rad(dec_bore)
    cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - r0)
    xi = np.rad2deg(np.cos(dec) * np.sin(ra - r0) / cosc)
    eta = np.rad2deg((np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - r0)) / cosc)
    return xi, eta

SITE_LAT = -30.16527778     # [deg] CTIO Blanco
SITE_LON = -70.81489        # [deg] East longitude of CTIO Blanco (header OBS-LONG, given West)

def zenith_at(ra, dec, ha_bore, ra_bore, lat=SITE_LAT):
    '''tan(zenith distance) and unit vector toward the zenith (East, North) at
    a source (ra, dec) [deg], in an exposure whose boresight (RA ra_bore) has
    hour angle ha_bore [deg] at mid-exposure.'''
    h = np.deg2rad(ha_bore + ((ra_bore - ra + 180.) % 360. - 180.))
    d, p = np.deg2rad(dec), np.deg2rad(lat)
    cz = np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)
    tz = np.sqrt(max(1. - cz ** 2, 0.)) / cz
    # parallactic angle, from North through East: direction of the zenith
    pa = np.arctan2(np.sin(h), np.tan(p) * np.cos(d) - np.sin(d) * np.cos(h))
    return float(tz), (float(np.sin(pa)), float(np.cos(pa)))

def gmst_deg(mjd):
    '''Greenwich mean sidereal time [deg] at UTC MJD (UT1 - UTC < 0.9 s is
    ignored: 0.004 deg of hour angle).'''
    d = np.asarray(mjd, float) + 2400000.5 - 2451545.0
    t = d / 36525.
    return (280.46061837 + 360.98564736629 * d + 0.000387933 * t ** 2 - t ** 3 / 38710000.) % 360.

def hour_angle_bore(mjd_mid, ra_bore, lon=SITE_LON):
    '''Hour angle [deg, -180..180] at UTC MJD mjd_mid of a right ascension OF DATE.
    For ICRS coordinates use hour_angle_icrs().'''
    return float((gmst_deg(mjd_mid) + lon - ra_bore + 180.) % 360. - 180.)

def zenith_icrs(mjd, lon=SITE_LON, lat=SITE_LAT):
    '''ICRS position (RA, Dec) [deg] of the zenith of a site at UTC MJD mjd: the
    zenith of date (sidereal time, latitude) taken back to J2000 by precession
    (IAU 2006 angles; nutation, 0.005 deg, is left out).'''
    t = (float(mjd) - 51544.5) / 36525.
    zeta = np.deg2rad((2306.083227 * t + 0.2988499 * t ** 2 + 0.01801828 * t ** 3) / 3600.)
    z = np.deg2rad((2306.077181 * t + 1.0927348 * t ** 2 + 0.01826837 * t ** 3) / 3600.)
    th = np.deg2rad((2004.191903 * t - 0.4294934 * t ** 2 - 0.04182264 * t ** 3) / 3600.)
    a, d = np.deg2rad(gmst_deg(mjd) + lon), np.deg2rad(lat)
    # date -> J2000: the inverse of Rz(-z) Ry(theta) Rz(-zeta)
    x, y, w = np.cos(d) * np.cos(a - z), np.cos(d) * np.sin(a - z), np.sin(d)
    x, w = x * np.cos(th) + w * np.sin(th), -x * np.sin(th) + w * np.cos(th)
    return float((np.rad2deg(np.arctan2(y, x) - zeta)) % 360.), float(np.rad2deg(np.arctan2(w, np.hypot(x, y))))

def hour_angle_icrs(mjd_mid, ra_bore, lon=SITE_LON, lat=SITE_LAT):
    '''(hour angle, latitude) [deg] to use with ICRS coordinates in zenith_at():
    RA of the zenith minus RA of the boresight, and the Dec of the zenith, all
    ICRS.  (The sidereal time of date minus an ICRS right ascension, hour_angle_bore,
    leaves out the precession since 2000: 0.33 deg in 2025.)  The zenith direction
    then is relative to ICRS North, as are the East and North of the maps.'''
    raz, decz = zenith_icrs(mjd_mid, lon, lat)
    return float((raz - ra_bore + 180.) % 360. - 180.), decz

def hour_angle_from_header(primhdr, ra_bore):
    '''(hour angle, latitude) of hour_angle_icrs() at mid-exposure for the boresight
    (RA ra_bore [deg]) from a DECam primary header: MJD-OBS (shutter open) plus half
    of EXPTIME; None without MJD-OBS.'''
    if primhdr is None:
        return None
    try:
        mjd = float(primhdr.get('MJD-OBS'))
        return hour_angle_icrs(mjd + 0.5 * float(primhdr.get('EXPTIME', 0.)) / 86400., ra_bore)
    except (ValueError, TypeError):
        return None

class ZenithGeometry(object):
    '''tan(z) and the zenith direction at any source of one exposure; with no
    hour angle, the boresight values for every source.'''
    def __init__(self, ha_bore, ra_bore, tanz0, zhat0, lat=SITE_LAT):
        self.ha_bore = None if ha_bore is None else float(ha_bore)
        self.ra_bore = float(ra_bore)
        self.lat = float(lat)
        self.tanz0 = float(tanz0)
        self.zhat0 = (float(zhat0[0]), float(zhat0[1]))
    def at(self, ra, dec):
        if self.ha_bore is None or ra is None or dec is None:
            return self.tanz0, self.zhat0
        return zenith_at(ra, dec, self.ha_bore, self.ra_bore, self.lat)

class ChromaticCentroidModel(object):
    '''Color-dependent centroid shift for one exposure (mas, East/North).'''
    def __init__(self, geom, ra_bore, dec_bore, cref, D, K, L1, L3):
        self.geom = geom
        self.ra_bore = float(ra_bore)
        self.dec_bore = float(dec_bore)
        self.cref = float(cref)
        self.D = float(D)
        self.K = np.array(K, float)
        self.L1 = float(L1)
        self.L3 = float(L3)

    def shift(self, color, ra, dec):
        # This model takes a Gaia BP-RP color (a number).  A source carrying
        # broad-band fluxes (SourceColor, for the DECam-color model) gets no
        # shift here rather than an error.
        if color is None or isinstance(color, SourceColor) or not np.isfinite(color):
            return 0., 0.
        c = color - self.cref
        xi, eta = focal_plane(ra, dec, self.ra_bore, self.dec_bore)
        r = np.hypot(xi, eta)
        f = self.L1 * r + self.L3 * r ** 3
        if r > 0:
            re, rn = xi / r, eta / r
        else:
            re, rn = 0., 0.
        tanz, zhat = self.geom.at(ra, dec)
        de = c * (self.D * tanz * zhat[0] + self.K[0] + f * re)
        dn = c * (self.D * tanz * zhat[1] + self.K[1] + f * rn)
        return de, dn

COLOR_MODEL_ENV = 'LEGACYPIPE_ASTROM_COLOR_MODEL'

class SourceColor(object):
    '''
    Broad-band photometry of a source (nanomaggies, by band), used only to
    predict what depends on its SED (chromatic centroid shift, PSF); it is an
    input, never fitted.  *origin* records where it came from
    (legacypipe.astrom_colors.ORIGIN_*).  Measured spectra are attached with
    add_sed(): objects of legacypipe.forward.sed; sed.choose() keeps those
    that are used and sets, by band, *refs* (which one) and *weights* (its
    weight), and *template* (the TEMPLATEID of the library template nearest in
    the colors).
    '''
    def __init__(self, fluxes, origin=0, bprp=None):
        self.fluxes = dict((k, float(v)) for k, v in fluxes.items())
        self.origin = int(origin)
        # Gaia BP-RP, used where there are no two bands
        self.bprp = bprp
        self.seds = ()
        self.weights = {}
        self.refs = {}
        self.template = -1

    def add_sed(self, sed):
        '''Attach a measured spectrum (legacypipe.forward.sed.SED).'''
        self.seds = tuple(self.seds) + (sed,)
        self._key = None

    def get_sed(self, kind):
        '''The attached spectrum of this kind ('gaia', 'desi', ...), or None.'''
        for s in self.seds:
            if s.kind == kind:
                return s
        return None

    def color(self, b1, b2):
        f1 = self.fluxes.get(b1, 0.)
        f2 = self.fluxes.get(b2, 0.)
        if not (f1 > 0 and f2 > 0):
            return None
        return -2.5 * np.log10(f1 / f2)

    def __repr__(self):
        return 'SourceColor(%s, origin=%i)' % (
            ', '.join('%s=%.3g' % kv for kv in sorted(self.fluxes.items())), self.origin)

class ColorModel(object):
    '''
    Survey-wide chromatic centroid model in DECam colors (color_refit.py).
    For band b with color x = clip(b1 - b2, lo, hi) - cref:

      shift = sum_k x^k [ D_k tan(z) zhat + (L1_k + L3_k r^2) (xi, eta) ]   [mas]

    (xi, eta): offset from the boresight (deg), r = |(xi, eta)|; tan(z) and
    zhat at the source (ZenithGeometry).
    A color term constant across exposures is not included: it only moves
    the mean position, which is then the position at the reference color.
    '''
    def __init__(self, fn):
        import json
        J = json.load(open(fn))
        self.fn = fn
        self.bands = {}
        names = J['names']
        for b, cf in J['coefs'].items():
            cf = dict(zip(names, cf))
            nk = len([n for n in names if n.startswith('D')])
            self.bands[b] = dict(
                color=tuple(J['color'][b]), cref=float(J['cref'][b]),
                lo=float(J['crange'][b][0]), hi=float(J['crange'][b][1]),
                D=np.array([cf['D%i' % k] for k in range(1, nk + 1)]),
                L1=np.array([cf['L1_%i' % k] for k in range(1, nk + 1)]),
                L3=np.array([cf['L3_%i' % k] for k in range(1, nk + 1)]))

_color_model = {}
def get_color_model():
    fn = os.environ.get(COLOR_MODEL_ENV)
    if not fn:
        return None
    if fn not in _color_model:
        _color_model[fn] = ColorModel(fn)
        info('Chromatic centroid model:', fn)
    return _color_model[fn]

class ExposureChromaticModel(object):
    '''ColorModel evaluated for one exposure (band, zenith geometry, boresight).'''
    def __init__(self, model, band, geom, ra_bore, dec_bore):
        self.p = model.bands.get(band)
        self.geom = geom
        self.ra_bore = float(ra_bore)
        self.dec_bore = float(dec_bore)

    def shift(self, color, ra, dec):
        if self.p is None or not isinstance(color, SourceColor):
            return 0., 0.
        p = self.p
        c = color.color(*p['color'])
        if c is None or not np.isfinite(c):
            return 0., 0.
        x = np.clip(c, p['lo'], p['hi']) - p['cref']
        xk = x ** np.arange(1, len(p['D']) + 1)
        tanz, zhat = self.geom.at(ra, dec)
        dcr = np.dot(p['D'], xk) * tanz
        xi, eta = focal_plane(ra, dec, self.ra_bore, self.dec_bore)
        f = np.dot(p['L1'], xk) + np.dot(p['L3'], xk) * (xi ** 2 + eta ** 2)
        return dcr * zhat[0] + f * xi, dcr * zhat[1] + f * eta

class CCDAstromCorr(object):
    '''
    Correction for one CCD of one exposure.  delta_pix() returns the pixel
    shift to add to WCS-predicted (full-CCD, 0-indexed) pixel coordinates.
    '''
    def __init__(self, gx0, gy0, gdx, gdy, map_e, map_n, chromatic, jinv):
        self.gx0, self.gy0 = float(gx0), float(gy0)
        self.gdx, self.gdy = float(gdx), float(gdy)
        self.map_e = np.asarray(map_e, np.float64)
        self.map_n = np.asarray(map_n, np.float64)
        self.chromatic = chromatic
        # pixels per mas: [dx,dy] = jinv @ [dE, dN]
        self.jinv = np.asarray(jinv, np.float64)

    def _interp(self, m, x, y):
        ny, nx = m.shape
        fx = np.clip((x - self.gx0) / self.gdx, 0, nx - 1.000001)
        fy = np.clip((y - self.gy0) / self.gdy, 0, ny - 1.000001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        return ((1 - tx) * (1 - ty) * m[iy, ix] + tx * (1 - ty) * m[iy, ix + 1] +
                (1 - tx) * ty * m[iy + 1, ix] + tx * ty * m[iy + 1, ix + 1])

    def delta_mas(self, x, y, color=None, ra=None, dec=None):
        de = self._interp(self.map_e, x, y)
        dn = self._interp(self.map_n, x, y)
        if color is not None and self.chromatic is not None:
            ce, cn = self.chromatic.shift(color, ra, dec)
            de += ce
            dn += cn
        return de, dn

    def delta_pix(self, x, y, color=None, ra=None, dec=None):
        de, dn = self.delta_mas(x, y, color=color, ra=ra, dec=dec)
        dx = self.jinv[0, 0] * de + self.jinv[0, 1] * dn
        dy = self.jinv[1, 0] * de + self.jinv[1, 1] * dn
        return dx, dy

def jacobian_mas_per_pix(wcs, x, y):
    '''Local Jacobian [[dE/dx, dE/dy], [dN/dx, dN/dy]] in mas/pixel of an
    astrometry.net WCS at full-CCD 0-indexed pixel (x, y).'''
    eps = 0.5
    # astrometry.net returns (ra, dec) or (ok, ra, dec) depending on the class
    r0, d0 = wcs.pixelxy2radec(x + 1., y + 1.)[-2:]
    r1, d1 = wcs.pixelxy2radec(x + 1. + eps, y + 1.)[-2:]
    r2, d2 = wcs.pixelxy2radec(x + 1., y + 1. + eps)[-2:]
    cosd = np.cos(np.deg2rad(d0))
    dra1 = ((r1 - r0 + 180.) % 360. - 180.) * cosd
    dra2 = ((r2 - r0 + 180.) % 360. - 180.) * cosd
    return np.array([[dra1, dra2], [d1 - d0, d2 - d0]]) * 3.6e6 / eps

_cache = {}

def get_ccd_astrom_corr(expnum, ccdname, wcs, primhdr=None):
    '''
    Return a CCDAstromCorr for this CCD, or None if corrections are not
    enabled ($LEGACYPIPE_ASTROM_CORR_DIR unset) or not available.
    *wcs* is the full-CCD astrometry.net WCS used by the tim; *primhdr* the
    image's primary header (hour angle for files written without HA_BORE).
    '''
    d = os.environ.get(ENV)
    if not d:
        return None
    fn = os.path.join(d, 'astrom-corr-%i.fits' % expnum)
    if fn not in _cache:
        if not os.path.exists(fn):
            debug('No astrometric correction file', fn)
            _cache[fn] = None
        else:
            import fitsio
            hdr = fitsio.read_header(fn, ext='EXPOSURE')
            T = fitsio.read(fn, ext='CCDS')
            _cache[fn] = (hdr, T)
    if _cache[fn] is None:
        return None
    hdr, T = _cache[fn]
    names = np.array([n.strip() if isinstance(n, str) else n.decode().strip() for n in T['CCDNAME']])
    I = np.flatnonzero(names == ccdname.strip())
    if len(I) != 1:
        debug('No astrometric correction for', expnum, ccdname)
        return None
    row = T[I[0]]
    lat = hdr.get('SITELAT', SITE_LAT)
    if 'HA_BORE' in hdr:
        ha, src = float(hdr['HA_BORE']), 'file'
    else:
        r = hour_angle_from_header(primhdr, float(hdr['RA_BORE']))
        ha, src = None, None
        if r is not None:
            (ha, lat), src = r, 'image header'
    if src is None:
        info('Astrometric correction for expnum %i: no hour angle; boresight tan z and zenith direction used for every source' % expnum)
    geom = ZenithGeometry(ha, hdr['RA_BORE'], hdr['TANZ'], (hdr['ZHAT_E'], hdr['ZHAT_N']),
                          lat=lat)
    cmodel = get_color_model()
    if cmodel is not None:
        chrom = ExposureChromaticModel(cmodel, hdr['BAND'].strip(), geom,
                                       hdr['RA_BORE'], hdr['DEC_BORE'])
    else:
        chrom = ChromaticCentroidModel(geom, hdr['RA_BORE'], hdr['DEC_BORE'], hdr['CREF'],
                                       hdr['COEF_D'], (hdr['COEF_KE'], hdr['COEF_KN']),
                                       hdr['COEF_L1'], hdr['COEF_L3'])
    W, H = wcs.get_width(), wcs.get_height()
    J = jacobian_mas_per_pix(wcs, W / 2., H / 2.)
    corr = CCDAstromCorr(row['GX0'], row['GY0'], row['GDX'], row['GDY'],
                         row['MAP_E'], row['MAP_N'], chrom, np.linalg.inv(J))
    info('Astrometric correction for expnum %i %s: map rms %.1f mas, %i stars; hour angle %s' %
         (expnum, ccdname, np.sqrt(np.mean(row['MAP_E'] ** 2 + row['MAP_N'] ** 2) / 2), row['NSTAR'],
          ('%.3f deg (%s)' % (ha, src)) if src else 'none'))
    return corr

# ---------------------------------------------------------------------------
# Builder (prototype calibration step): from per-star Gaia centroid offsets
# measured against the DR11 tims (expnum, ccdname, band, airmass, parang,
# x, y [full-CCD 0-indexed], ra, dec [epoch], bp_rp, source_id,
# psfex_dra, psfex_ddec, psfex_era, psfex_edec, psfex_rchi2).

DEFAULT_COEFS = {
    # From fits to 32 DECaLS exposures over the full focal plane (fp_analyze.py):
    # D [mas/mag/tanz], K [mas/mag], L1 [mas/mag/deg], L3 [mas/mag/deg^3]
    'g': dict(D=-40.1, K=(-1.1, -0.3), L1=-2.3, L3=25.0),
    'r': dict(D=-12.6, K=(-0.3, -0.5), L1=-2.9, L3=7.9),
    'z': dict(D=-1.5, K=(-0.1, -0.2), L1=-0.6, L3=0.7),
}
CREF = 1.2

def half_of(source_id):
    '''Deterministic 50/50 split of Gaia sources (0 or 1) by hashing source_id.'''
    s = np.asarray(source_id).astype(np.uint64)
    with np.errstate(over='ignore'):
        h = s * np.uint64(11400714819323198485)
    return (h >> np.uint64(63)).astype(int)

def build_exposure_corr(T, expnum, outfn, ra_bore, dec_bore, ccd_sizes,
                        coefs=DEFAULT_COEFS, sigma_pix=229., grid=128,
                        prior_nstar=2., use=None, color_model=None, src_colors=None,
                        ha_bore=None, lat=SITE_LAT):
    '''
    T: star table (one exposure); use: boolean mask of stars allowed to
    constrain the map (e.g. one half of the Gaia stars); ha_bore: hour angle
    [deg] of the boresight at mid-exposure (tan z and the zenith direction are
    then evaluated at each star; without it, from the table's airmass and
    parallactic angle, one value for the exposure).
    '''
    import fitsio
    st = lambda v: np.array([s.strip() if isinstance(s, str) else s.decode().strip() for s in v])
    band = st(T['band'])[0]
    ccd = st(T['ccdname'])
    P = coefs[band]
    if ha_bore is not None:
        tanz, zhat = zenith_at(ra_bore, dec_bore, ha_bore, ra_bore, lat)
    else:
        tanz = np.sqrt(max(float(T['airmass'][0]) ** 2 - 1, 0.))
        pa = np.deg2rad(float(T['parang'][0]))
        zhat = (np.sin(pa), np.cos(pa))
    geom = ZenithGeometry(ha_bore, ra_bore, tanz, zhat, lat=lat)
    if color_model is not None:
        chrom = ExposureChromaticModel(color_model, band, geom, ra_bore, dec_bore)
        ok = np.array([c is not None for c in src_colors])
        cols = src_colors
    else:
        chrom = ChromaticCentroidModel(geom, ra_bore, dec_bore, CREF,
                                       P['D'], P['K'], P['L1'], P['L3'])
        ok = np.isfinite(T['bp_rp']) & (T['bp_rp'] > -0.5) & (T['bp_rp'] < 4)
        cols = T['bp_rp']
    ok &= (T['psfex_era'] < 15) & (T['psfex_edec'] < 15) & (T['psfex_rchi2'] < 3)
    if use is not None:
        ok &= use
    ce = np.zeros(len(T)); cn = np.zeros(len(T))
    for i in np.flatnonzero(ok):
        ce[i], cn[i] = chrom.shift(cols[i], T['ra'][i], T['dec'][i])
    re = T['psfex_dra'] - ce
    rn = T['psfex_ddec'] - cn
    err = np.hypot(T['psfex_era'], T['psfex_edec']) / np.sqrt(2)
    w = 1. / (err ** 2 + 5. ** 2)
    rows = []
    for c in np.unique(ccd):
        W, H = ccd_sizes.get(c, (2046, 4094))
        s = ok & (ccd == c)
        gx = np.arange(0, W + grid, grid, dtype=float)
        gy = np.arange(0, H + grid, grid, dtype=float)
        me = np.zeros((len(gy), len(gx))); mn = np.zeros_like(me)
        if s.sum() > 0:
            w0 = prior_nstar * np.median(w[s])
            kx = np.exp(-0.5 * ((gx[:, None] - T['x'][s][None, :]) / sigma_pix) ** 2)
            ky = np.exp(-0.5 * ((gy[:, None] - T['y'][s][None, :]) / sigma_pix) ** 2)
            # K[j, i, k] = ky[j,k] kx[i,k] w[k]
            K = np.einsum('jk,ik->jik', ky, kx) * w[s][None, None, :]
            den = K.sum(axis=2) + w0
            me = (K @ re[s]) / den
            mn = (K @ rn[s]) / den
        rows.append((c, 0., 0., float(grid), float(grid), me, mn, int(s.sum())))
    ny = max(r[5].shape[0] for r in rows); nx = max(r[5].shape[1] for r in rows)
    def pad(m):
        out = np.zeros((ny, nx)); out[:m.shape[0], :m.shape[1]] = m
        out[m.shape[0]:, :] = out[m.shape[0] - 1:m.shape[0], :]
        out[:, m.shape[1]:] = out[:, m.shape[1] - 1:m.shape[1]]
        return out
    cols = dict(CCDNAME=np.array([r[0] for r in rows]),
                GX0=np.array([r[1] for r in rows]), GY0=np.array([r[2] for r in rows]),
                GDX=np.array([r[3] for r in rows]), GDY=np.array([r[4] for r in rows]),
                MAP_E=np.array([pad(r[5]) for r in rows]).astype(np.float32),
                MAP_N=np.array([pad(r[6]) for r in rows]).astype(np.float32),
                NSTAR=np.array([r[7] for r in rows], np.int32))
    hdr = dict(CMODEL=os.path.basename(color_model.fn) if color_model is not None else 'BP-RP',
               EXPNUM=int(expnum), BAND=band, TANZ=tanz, ZHAT_E=zhat[0], ZHAT_N=zhat[1],
               SITELAT=lat,
               RA_BORE=float(ra_bore), DEC_BORE=float(dec_bore), CREF=CREF,
               COEF_D=P['D'], COEF_KE=P['K'][0], COEF_KN=P['K'][1],
               COEF_L1=P['L1'], COEF_L3=P['L3'], SIGMAPIX=sigma_pix, GRID=grid)
    if ha_bore is not None:
        hdr['HA_BORE'] = float(ha_bore)
    units = dict(CCDNAME='', GX0='pixel', GY0='pixel', GDX='pixel', GDY='pixel', MAP_E='mas', MAP_N='mas', NSTAR='')
    comm = dict(CCDNAME='CCD name', GX0='x of the first map node (0-indexed CCD pixel)',
                GY0='y of the first map node (0-indexed CCD pixel)', GDX='map node spacing in x',
                GDY='map node spacing in y', MAP_E='correction toward East, rows = y nodes',
                MAP_N='correction toward North, rows = y nodes', NSTAR='stars used for this CCD')
    hcom = dict(CMODEL='chromatic model: color-model file or BP-RP', EXPNUM='DECam exposure', BAND='filter',
                TANZ='tan(zenith distance) at the boresight (sources: their own)',
                ZHAT_E='unit vector toward zenith at the boresight, East',
                ZHAT_N='unit vector toward zenith at the boresight, North',
                HA_BORE='[deg] RA(zenith) - RA_BORE at mid-exposure, ICRS',
                SITELAT='[deg] ICRS Dec of the zenith', RA_BORE='[deg] boresight RA',
                DEC_BORE='[deg] boresight Dec', CREF='[mag] BP-RP reference color',
                COEF_D='[mas/mag per tan z] BP-RP model refraction', COEF_KE='[mas/mag] BP-RP model const East',
                COEF_KN='[mas/mag] BP-RP model const North', COEF_L1='[mas/mag/deg] BP-RP lateral color',
                COEF_L3='[mas/mag/deg^3] BP-RP lateral color', SIGMAPIX='[pixel] Gaussian smoothing sigma',
                GRID='[pixel] map node spacing')
    hrec = [dict(name=k, value=v, comment=hcom.get(k, '')) for k, v in hdr.items()]
    names = list(cols.keys())
    with fitsio.FITS(outfn, 'rw', clobber=True) as F:
        F.write(None, header=hrec, extname='EXPOSURE')
        F[0].write_comment('Per-exposure astrometric correction (legacypipe.astrom_corr).')
        F[0].write_comment('For a source at CCD pixel (x, y): delta(E, N) [mas] = bilinear')
        F[0].write_comment('interpolation of MAP_E, MAP_N (HDU CCDS) + the chromatic term; the')
        F[0].write_comment('pixel shift = inverse WCS Jacobian x delta, added to the WCS position.')
        F.write([cols[k] for k in names], names=names, units=[units[k] for k in names], extname='CCDS')
        for i, k in enumerate(names):
            F[-1].write_key('TCOMM%i' % (i + 1), comm[k])
    return outfn

def main():
    import argparse
    import fitsio
    p = argparse.ArgumentParser(description='Build per-exposure astrometric correction files '
                                'from Gaia-star centroid offsets.')
    p.add_argument('offsets', nargs='?')
    p.add_argument('outdir', nargs='?')
    p.add_argument('--add-ha', default=None, metavar='DIR',
                   help='Only add HA_BORE and SITELAT (from survey-ccds MJD_OBS, EXPTIME, RA_BORE) '
                   'to the existing astrom-corr-*.fits files in DIR that lack them')
    p.add_argument('--survey-ccds', default='/global/cfs/cdirs/cosmo/data/legacysurvey/dr11/survey-ccds-decam-dr11.fits.gz')
    p.add_argument('--half', type=int, default=None,
                   help='Use only Gaia stars in this half (0 or 1) to build the maps')
    p.add_argument('--sigma-arcmin', type=float, default=1.0)
    p.add_argument('--no-maps', action='store_true', help='Color terms only (zero maps)')
    p.add_argument('--no-color', action='store_true', help='Maps only (zero color coefficients)')
    p.add_argument('--color-model', default=None, help='ColorModel JSON (DECam colors); default: BP-RP model')
    p.add_argument('--colors', default=None, help='FITS table ref_id, flux_g/r/i/z, flux_ivar_*: DECam '
                   'photometry of the Gaia stars (required with --color-model)')
    a = p.parse_args()
    C = fitsio.read(a.survey_ccds, columns=['expnum', 'ccdname', 'ra_bore', 'dec_bore', 'width', 'height',
                                            'mjd_obs', 'exptime'])
    def ha_of(e):
        c = C[C['expnum'] == e]
        return hour_angle_icrs(c['mjd_obs'][0] + 0.5 * c['exptime'][0] / 86400., c['ra_bore'][0])
    if a.add_ha:
        import glob
        for fn in sorted(glob.glob(os.path.join(a.add_ha, 'astrom-corr-*.fits'))):
            with fitsio.FITS(fn, 'rw') as F:
                h = F['EXPOSURE'].read_header()
                if 'HA_BORE' in h:
                    continue
                e = int(h['EXPNUM'])
                if not np.any(C['expnum'] == e):
                    print('not in survey-ccds:', fn)
                    continue
                ha, lat = ha_of(e)
                F['EXPOSURE'].write_key('HA_BORE', ha, comment='[deg] RA(zenith) - RA_BORE at mid-exposure, ICRS')
                F['EXPOSURE'].write_key('SITELAT', lat, comment='[deg] ICRS Dec of the zenith')
            print('added HA_BORE to', fn)
        return
    os.makedirs(a.outdir, exist_ok=True)
    T = fitsio.read(a.offsets)
    use = np.ones(len(T), bool)
    if a.half is not None:
        use = half_of(T['source_id']) == a.half
    coefs = DEFAULT_COEFS
    if a.no_color:
        coefs = {b: dict(D=0., K=(0., 0.), L1=0., L3=0.) for b in DEFAULT_COEFS}
    if a.no_maps:
        use = np.zeros(len(T), bool)
    cmodel = None
    src_colors = np.array([None] * len(T), object)
    if a.color_model:
        cmodel = ColorModel(a.color_model)
        G = fitsio.read(a.colors)
        row = {int(s): i for i, s in enumerate(G['ref_id'])}
        for i, s in enumerate(T['source_id']):
            j = row.get(int(s))
            if j is None:
                continue
            fl = {}
            for b in 'griz':
                if 'flux_' + b in G.dtype.names:
                    f, iv = G['flux_' + b][j], G['flux_ivar_' + b][j]
                    if f > 0 and f * np.sqrt(max(iv, 0)) >= 3:
                        fl[b] = f
            if len(fl) >= 2:
                src_colors[i] = SourceColor(fl, origin=1)
    for e in np.unique(T['expnum']):
        s = T['expnum'] == e
        c = C[C['expnum'] == e]
        sizes = {n.strip(): (int(w), int(h)) for n, w, h in zip(c['ccdname'], c['width'], c['height'])}
        fn = os.path.join(a.outdir, 'astrom-corr-%i.fits' % e)
        build_exposure_corr(T[s], e, fn, c['ra_bore'][0], c['dec_bore'][0], sizes, coefs=coefs,
                            sigma_pix=a.sigma_arcmin * 60. / 0.262, use=use[s],
                            color_model=cmodel, src_colors=src_colors[s], ha_bore=ha_of(e)[0], lat=ha_of(e)[1])
        print('wrote', fn, 'stars used for map:', int((use[s]).sum()))

if __name__ == '__main__':
    main()
