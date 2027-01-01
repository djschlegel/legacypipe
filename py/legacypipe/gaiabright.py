'''
Corrections to the bright stars of a Gaia release.

The table gaia_source of Gaia DR4 lacks some bright stars, lists some twice and
gives others a wrong brightness, and in many of the close pairs that are new in
DR4 the light of the pair is counted twice.  The magnitudes of variable stars
are means that favor their faint epochs, by more than 1 mag for Miras.  The file
data/gaia-dr4-bright-corrections.fits.gz corrects this for the stars of
G < 13.  It belongs to DR4 only, and it is matched to gaia_source by source_id
and by nothing else.  Its column "action" says what to do:

  remove   leave out the row of gaia_source with this source_id
  replace  keep the row of gaia_source, but take every value that our file
           gives (not NaN; not 0 for astrometric_params) from our file
  add      gaia_source has no row with this source_id: add the star

The columns have the names, units and epoch (2017.5) of gaia_source.  The
result has each star once, so that Tycho-2 is not needed.  For variable stars
of G < 12 the columns g_scatter, bp_scatter and rp_scatter have the rms of the
magnitudes about the mean.  How the file was made is described in its header.

This is done wherever the healpix files of gaia_source are read:
gaiacat.GaiaCatalog and forward.fp_distort.gaia_read_pix.

The environment variable GAIA_CAT_BRIGHT = 0 switches it off; any other value
is the name of the file to use.
'''
import os
import numpy as np

import logging
logger = logging.getLogger('legacypipe.gaiabright')

# The file for each Gaia release ($GAIA_CAT_VER)
FILES = {'4': 'gaia-dr4-bright-corrections.fits.gz'}

# HEALPix pixels (nested) of the files of gaia_source, and of the column healpix32
NSIDE = 32

# The columns that our file can change
VALUES = ['ra', 'dec', 'ra_error', 'dec_error', 'pmra', 'pmdec', 'pmra_error', 'pmdec_error',
          'parallax', 'parallax_error', 'astrometric_params',
          'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag']

_cache = {}

def bright_star_file(version=None):
    '''Name of the file for Gaia release *version* (default: $GAIA_CAT_VER), or None'''
    if version is None:
        version = os.getenv('GAIA_CAT_VER', '1')
    fn = os.getenv('GAIA_CAT_BRIGHT', '')
    if fn == '0' or not str(version) in FILES:
        return None
    if fn == '':
        fn = os.path.join(os.path.dirname(__file__), 'data', FILES[str(version)])
    return fn

def read_corrections(version=None):
    '''
    The file for Gaia release *version* as a dictionary of arrays, sorted by
    healpix32, or None if there is no file for this release.
    '''
    fn = bright_star_file(version)
    if fn is None:
        return None
    if not fn in _cache:
        import fitsio
        t = fitsio.read(fn, ext=1)
        t = t[np.argsort(t[[c for c in t.dtype.names if c.lower() == 'healpix32'][0]], kind='stable')]
        T = {}
        for c in t.dtype.names:
            x = np.array(t[c])
            if x.dtype.kind in 'SU':
                x = np.char.strip(x.astype(str))
            else:
                x = x.astype(x.dtype.newbyteorder('='))
            T[c.lower()] = x
        logger.debug('Read %i corrections of bright stars from %s' % (len(t), fn))
        _cache[fn] = T
    return _cache[fn]

def rows_of_pixel(T, healpix):
    '''The numbers of the rows of our file for the pixel *healpix* (nside 32, nested)'''
    lo,hi = np.searchsorted(T['healpix32'], [healpix, healpix + 1])
    return np.arange(lo, hi)

def find(ids, sid):
    '''For each of *ids* the number of its row in *sid* (any order), or -1'''
    res = np.zeros(len(ids), int) - 1
    if len(ids) == 0 or len(sid) == 0:
        return res
    order = np.argsort(ids)
    k = np.searchsorted(ids[order], sid).clip(max=len(ids) - 1)
    hit = np.flatnonzero(ids[order][k] == sid)
    res[order[k[hit]]] = hit
    return res

def brighter_than(healpix, gmax, version=None):
    '''
    The source_ids of the stars in the pixel that are fainter than *gmax* (or
    have no magnitude) in gaia_source, but not after the correction: who reads
    only the rows of G < gmax must read these, too.
    '''
    T = read_corrections(version)
    if T is None:
        return np.array([], np.int64)
    I = rows_of_pixel(T, healpix)
    with np.errstate(invalid='ignore'):
        I = I[(T['action'][I] == 'replace') & (T['phot_g_mean_mag'][I] < gmax) &
              np.logical_not(T['g_released'][I] < gmax)]
    return T['source_id'][I]

def scatter(ids, version=None):
    '''
    The rms of G, BP and RP [mag] of the stars with these source_ids, an
    array (number of stars, 3): NaN for stars that do not vary.
    '''
    res = np.zeros((len(ids), 3), np.float32) + np.nan
    T = read_corrections(version)
    if T is None or not 'g_scatter' in T:
        return res
    I = np.flatnonzero(np.isfinite(T['g_scatter']))
    I = I[np.argsort(T['source_id'][I], kind='stable')]
    ids = np.asarray(ids, np.int64)
    k = np.searchsorted(T['source_id'][I], ids).clip(max=len(I) - 1)
    hit = (T['source_id'][I[k]] == ids)
    for i, b in enumerate(['g', 'bp', 'rp']):
        res[hit, i] = T['%s_scatter' % b][I[k[hit]]]
    return res

def correct_healpix(cols, healpix, version=None):
    '''
    Corrects the stars of one file of gaia_source.

    *cols*: dictionary, column name (lower case) -> array, with all rows of
    the file; source_id must be there.
    *healpix*: number of the pixel (nside 32, nested).

    Returns the dictionary with the same columns, and the numbers of rows
    removed, replaced and added.
    '''
    T = read_corrections(version)
    if T is None:
        return cols, 0, 0, 0
    I = rows_of_pixel(T, healpix)
    if len(I) == 0:
        return cols, 0, 0, 0
    sid = np.asarray(cols['source_id'])
    n = len(sid)
    action = T['action'][I]
    row = find(T['source_id'][I], sid)
    remove = row[(action == 'remove') & (row >= 0)]
    replace = np.flatnonzero((action == 'replace') & (row >= 0))
    add = np.flatnonzero(action == 'add')
    # the table with new rows at its end, for the stars that are added
    row[add] = n + np.arange(len(add))
    new = {}
    for c, x in cols.items():
        x = np.asarray(x)
        y = np.zeros((n + len(add),) + x.shape[1:], x.dtype)
        y[:n] = x
        new[c] = y
    J = np.append(replace, add)
    set_values(new, row[J], T, I[J], cols)
    keep = np.ones(n + len(add), bool)
    keep[remove] = False
    if len(remove):
        new = dict([(c, x[keep]) for c, x in new.items()])
    return new, len(remove), len(replace), len(add)

def set_values(new, k, T, I, cols):
    '''Sets the values in the rows *k* of the columns *new* from the rows *I* of our file *T*'''
    added = (T['action'][I] == 'add')
    if 'source_id' in new:
        new['source_id'][k] = T['source_id'][I]
    for c in VALUES:
        x = T[c][I]
        given = (x != 0) if c == 'astrometric_params' else np.isfinite(x)
        # astrometric_params_solved: the name in the releases before DR4
        for name in [c, 'astrometric_params_solved'] if c == 'astrometric_params' else [c]:
            if name in new:
                new[name][k[given]] = x[given]
                if x.dtype.kind == 'f' and new[name].dtype.kind == 'f':
                    new[name][k[added & np.logical_not(given)]] = np.nan
    if 'ref_epoch' in new:
        new['ref_epoch'][k[added]] = 2017.5
    # what follows from the values
    par = T['astrometric_params'][I]
    J = np.flatnonzero(par != 0)
    if 'unreliable_astrometry' in new:
        # 3: only the position is known well
        x = new['unreliable_astrometry']
        for i in J:
            x[k[i]] = (par[i] == 3) if x.dtype.kind == 'b' else ('True' if par[i] == 3 else 'False')
    if 'pm' in new and 'pmra' in new and 'pmdec' in new:
        new['pm'][k[J]] = np.hypot(new['pmra'][k[J]], new['pmdec'][k[J]])
    err = np.maximum(np.where(np.isfinite(T['g_error'][I]), T['g_error'][I], 0.), 0.001)
    for b in ['g', 'bp', 'rp']:
        m = T['phot_%s_mean_mag' % b][I]
        J = np.flatnonzero(np.isfinite(m))
        c = 'phot_%s_mean_flux' % b
        if c in new and len(J):
            new[c][k[J]] = 10.**(-0.4 * (m[J] - zeropoint(cols, b)))
        c = 'phot_%s_mean_flux_over_error' % b
        if c in new:
            new[c][k[J]] = 1.0857 / err[J]
    if 'bp_rp' in new:
        bp, rp = T['phot_bp_mean_mag'][I], T['phot_rp_mean_mag'][I]
        J = np.flatnonzero(np.isfinite(bp - rp) | added)
        new['bp_rp'][k[J]] = (bp - rp)[J]

def zeropoint(cols, band):
    '''Zero point of the fluxes in the columns *cols* of gaia_source: mag + 2.5 log10(flux)'''
    m, f = cols.get('phot_%s_mean_mag' % band), cols.get('phot_%s_mean_flux' % band)
    if m is None or f is None:
        return np.nan
    with np.errstate(invalid='ignore', divide='ignore'):
        z = np.asarray(m, float) + 2.5 * np.log10(np.asarray(f, float))
    ok = np.isfinite(z) & (np.asarray(m) != 0)
    return np.median(z[ok]) if np.any(ok) else np.nan

def correct_table(cat, healpix, version=None):
    '''The same as correct_healpix() for a table of astrometry.util.fits'''
    if bright_star_file(version) is None:
        return cat
    from astrometry.util.fits import fits_table
    cols = dict([(c, cat.get(c)) for c in cat.get_columns()])
    new, nremove, nreplace, nadd = correct_healpix(cols, healpix, version)
    if nremove + nreplace + nadd == 0:
        return cat
    logger.debug('Healpix %i: bright stars of gaia_source: removed %i, corrected %i, added %i' %
                 (healpix, nremove, nreplace, nadd))
    T = fits_table()
    for c in cat.get_columns():
        T.set(c, new[c])
    return T

def correct_array(a, healpix, version=None):
    '''The same for a structured array with the column names of gaia_source in upper or lower case'''
    if bright_star_file(version) is None:
        return a
    cols = dict([(c.lower(), a[c]) for c in a.dtype.names])
    new, nremove, nreplace, nadd = correct_healpix(cols, healpix, version)
    if nremove + nreplace + nadd == 0:
        return a
    b = np.empty(len(new['source_id']), a.dtype)
    for c in a.dtype.names:
        b[c] = new[c.lower()]
    return b
