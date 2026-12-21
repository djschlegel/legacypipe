'''
Source colors for chromatic astrometric corrections (chromatic-astrom
branch).

Colors are never fitted here: they are taken from an input catalog and
attached to each source's position (legacypipe.astrom_corr.SourceColor),
where LegacySurveyWcs.positionToPixel() uses them to predict the source's
color-dependent centroid shift in each exposure.  Sources without a match
get no color, i.e. no chromatic shift.  The fitted RA, Dec are then the
position at the model's reference color.

Input: $LEGACYPIPE_ASTROM_COLOR_CAT = directory of Legacy Surveys tractor
catalogs (e.g. DR11 south/tractor, or a previous run of this pipeline).
Gaia stars are matched by Gaia source_id (ref_id), all others by position.
'''
import os
import numpy as np

import logging
logger = logging.getLogger('legacypipe.astrom_colors')
def info(*args):
    from legacypipe.utils import log_info
    log_info(logger, args)
def debug(*args):
    from legacypipe.utils import log_debug
    log_debug(logger, args)

ENV = 'LEGACYPIPE_ASTROM_COLOR_CAT'
MATCH_RADIUS = 0.5    # arcsec
MIN_SNR = 3.
COLOR_BANDS = ['g', 'r', 'i', 'z']

# values of the output column ASTROM_COL_SRC
ORIGIN_NONE, ORIGIN_REFID, ORIGIN_POS = 0, 1, 2

def read_color_catalog(survey, targetwcs, catdir, margin_arcsec=5.):
    '''Read the catalog sources (brick_primary) overlapping *targetwcs*.'''
    import fitsio
    from astrometry.util.fits import fits_table, merge_tables
    r0, r1, d0, d1 = targetwcs.radec_bounds()
    m = margin_arcsec / 3600.
    bricks = survey.get_bricks_readonly()
    # bricks whose area overlaps the (padded) target
    cosd = np.cos(np.deg2rad(0.5 * (d0 + d1)))
    if r1 - r0 > 180:
        # RA wrap: be generous
        I = np.flatnonzero((bricks.dec2 >= d0 - m) & (bricks.dec1 <= d1 + m))
    else:
        I = np.flatnonzero((bricks.dec2 >= d0 - m) & (bricks.dec1 <= d1 + m) &
                           (bricks.ra2 >= r0 - m / cosd) & (bricks.ra1 <= r1 + m / cosd))
    cols = ['ra', 'dec', 'type', 'ref_cat', 'ref_id', 'brick_primary']
    for b in COLOR_BANDS:
        cols += ['flux_' + b, 'flux_ivar_' + b]
    TT = []
    for name in bricks.brickname[I]:
        fn = os.path.join(catdir, name[:3], 'tractor-%s.fits' % name)
        if not os.path.exists(fn):
            continue
        hdr_cols = fitsio.FITS(fn)[1].get_colnames()
        T = fits_table(fn, columns=[c for c in cols if c in hdr_cols])
        T.cut(T.brick_primary)
        TT.append(T)
    if not len(TT):
        return None
    T = merge_tables(TT, columns='fillzero')
    T.type = np.array([t.strip() for t in T.type])
    T.cut(T.type != 'DUP')
    T.ref_cat = np.array([t.strip() for t in T.ref_cat])
    info('Read', len(T), 'color-catalog sources from', len(TT), 'bricks in', catdir)
    return T

def _source_color(C, i, origin):
    from legacypipe.astrom_corr import SourceColor
    fl = {}
    for b in COLOR_BANDS:
        if not 'flux_' + b in C.get_columns():
            continue
        f = C.get('flux_' + b)[i]
        iv = C.get('flux_ivar_' + b)[i]
        if f > 0 and f * np.sqrt(max(iv, 0.)) >= MIN_SNR:
            fl[b] = float(f)
    if len(fl) < 2:
        return None
    return SourceColor(fl, origin=origin)

def attach_astrom_colors(survey, targetwcs, cat, T):
    '''
    Attach colors from $LEGACYPIPE_ASTROM_COLOR_CAT to the positions of the
    sources in *cat* (in place; *T* is the row-aligned table, for ref_cat /
    ref_id).  Returns the number of sources given a color.
    '''
    catdir = os.environ.get(ENV)
    if not catdir:
        return 0
    from astrometry.libkd.spherematch import match_radec
    from legacypipe.survey import GaiaPosition, ColorRaDecPos
    from tractor import RaDecPos
    C = read_color_catalog(survey, targetwcs, catdir)
    if C is None:
        info('No color catalog sources found in', catdir)
        return 0
    srcs = [(i, s) for i, s in enumerate(cat) if s is not None]
    pos = [s.getPosition() for _, s in srcs]
    ra = np.array([p.ra for p in pos]); dec = np.array([p.dec for p in pos])
    match = {}
    # Gaia stars: by source_id
    gaia_ids = {}
    refcat = np.array([str(r).strip() for r in T.ref_cat]) if 'ref_cat' in T.get_columns() else None
    for k, (i, _) in enumerate(srcs):
        if refcat is not None and refcat[i][:1] == 'G' and refcat[i][1:].isdigit():      # G3, G4: identifiers that differ between releases fall to the position match below
            gaia_ids[int(T.ref_id[i])] = k
    if len(gaia_ids):
        for j in np.flatnonzero(C.ref_cat == 'G3'):
            k = gaia_ids.get(int(C.ref_id[j]))
            if k is not None:
                match[k] = (j, ORIGIN_REFID)
    # everything else: nearest within MATCH_RADIUS
    I, J, d = match_radec(ra, dec, C.ra, C.dec, MATCH_RADIUS / 3600., nearest=True)
    for k, j in zip(I, J):
        if k not in match:
            match[k] = (j, ORIGIN_POS)
    n = 0
    for k, (j, origin) in match.items():
        col = _source_color(C, j, origin)
        if col is None:
            continue
        i, s = srcs[k]
        p = pos[k]
        if isinstance(p, GaiaPosition):
            p.color = col
        elif type(p) in (RaDecPos, ColorRaDecPos):
            s.pos = ColorRaDecPos(p.ra, p.dec, color=col)
        else:
            continue
        n += 1
    info('Attached colors to %i of %i sources (%i by Gaia id)' %
         (n, len(srcs), sum(1 for v in match.values() if v[1] == ORIGIN_REFID)))
    return n

def catalog_color_columns(cat, T):
    '''Add ASTROM_COL_* output columns (row-aligned *cat*, *T*); only if colors are in use.'''
    if not os.environ.get(ENV):
        return
    from legacypipe.astrom_corr import SourceColor
    n = len(T)
    gr = np.full(n, np.nan, np.float32); rz = np.full(n, np.nan, np.float32)
    origin = np.zeros(n, np.uint8)
    for i, s in enumerate(cat):
        if s is None:
            continue
        c = getattr(s.getPosition(), 'color', None)
        if isinstance(c, SourceColor):
            v = c.color('g', 'r'); gr[i] = np.nan if v is None else v
            v = c.color('r', 'z'); rz[i] = np.nan if v is None else v
            origin[i] = c.origin
    T.astrom_col_gr = gr
    T.astrom_col_rz = rz
    T.astrom_col_src = origin
