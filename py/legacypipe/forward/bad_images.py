"""Images that must not be used: two lists, one for the raw data and one per reduction of them, and the functions that every reader here asks.

1. Raw data: $FORWARD_DATA_DIR/<camera>/raw/<night>/manifest-<night>.ecsv, one line per exposure.  For what is wrong with the exposure itself (the telescope moved,
   out of focus, a dead detector).
      flag      bad = do not use the exposure; ok; - = no judgment
      bad_ccds  detectors of this exposure not to be used, names separated by commas (R01_S01,R22_S10), - = none.  The rest of the exposure is usable.  A file without this column: none.
      comment   why
2. A reduction: for Rubin's DP2 images $FORWARD_DATA_DIR/lsstcam/dp2/bad_images.ecsv, one line per visit with a problem that is in the reduced image and not in the raw one
   (for example a wrong flat).  Columns visit, night, band, bad_ccds (all = the whole visit, or names separated by commas), comment.

What is based on raw data uses list 1; what is based on DP2 images or DP2 catalogs uses both.  Both files are edited by hand or by visit_check.py, which only adds and
never changes an entry.
Functions: why(camera, exposure, release='dp2') -> '' or the reason why the whole exposure is out; bad_ccds(camera, exposure, release) -> set of names;
usable(camera, exposures, release) -> the exposures not out.  release None: raw data only.  FORWARD_ALLOW_BAD=1 in the environment switches all of it off (tests)."""
import os, re, datetime
from legacypipe.forward import fppaths
KEY = {'lsstcam': 'exposure', 'decam': 'expnum'}
_M = {}; _R = {}
def _camera(c): return fppaths.CAMDIR.get(c, c)
def _off(): return os.environ.get('FORWARD_ALLOW_BAD', '0') == '1'
def _names(s): return set(x for x in str(s).strip().split(',') if x not in ('', '-', '--', 'None', 'masked'))
def manifest_file(camera, night, write=False): return '%s/%s/raw/%d/manifest-%d.ecsv' % (fppaths.data_dir(write=write), _camera(camera), night, night)
def list_file(camera='lsstcam', release='dp2', write=False): return '%s/%s/%s/bad_images.ecsv' % (fppaths.data_dir(write=write), _camera(camera), release)
def _raw(camera, exposure, night=None):
    """(flag, set of detectors, comment) from the raw manifest"""
    camera = _camera(camera); night = int(exposure) // 100000 if camera == 'lsstcam' else night
    if night is None: return '-', set(), ''
    if (camera, night) not in _M:
        fn = manifest_file(camera, night); d = {}
        if os.path.exists(fn):
            from astropy.table import Table
            T = Table.read(fn, format='ascii.ecsv'); b = T['bad_ccds'] if 'bad_ccds' in T.colnames else ['-'] * len(T); d = {int(e): (str(f), _names(x), str(c)) for e, f, x, c in zip(T[KEY[camera] if KEY[camera] in T.colnames else T.colnames[0]], T['flag'], b, T['comment'])}
        _M[camera, night] = d
    return _M[camera, night].get(int(exposure), ('-', set(), ''))
def _reduced(camera, exposure, release):
    """(set of detectors or {'all'}, comment) from the list of the reduction"""
    camera = _camera(camera)
    if release is None: return set(), ''
    if (camera, release) not in _R:
        fn = list_file(camera, release); d = {}
        if os.path.exists(fn):
            from astropy.table import Table
            for r in Table.read(fn, format='ascii.ecsv'): x, c = d.get(int(r['visit']), (set(), '')); d[int(r['visit'])] = (x | _names(r['bad_ccds']), (c + '; ' if c else '') + str(r['comment']))
        _R[camera, release] = d
    return _R[camera, release].get(int(exposure), (set(), ''))
def why(camera, exposure, release='dp2', night=None):
    if _off(): return ''
    f, x, c = _raw(camera, exposure, night)
    if f == 'bad': return 'raw exposure marked bad: %s' % c
    x, c = _reduced(camera, exposure, release if _camera(camera) == 'lsstcam' else None); return '%s image listed as bad: %s' % (release, c) if 'all' in x else ''
def bad_ccds(camera, exposure, release='dp2', night=None):
    if _off(): return set()
    return _raw(camera, exposure, night)[1] | (_reduced(camera, exposure, release if _camera(camera) == 'lsstcam' else None)[0] - {'all'})
def usable(camera, exposures, release='dp2'): return [e for e in exposures if not why(camera, e, release)]

def cut_ccds(ccds):
    """Remove from a survey-ccds table (columns camera, expnum, ccdname, mjd_obs; in place) what is listed as bad; returns the messages.  Used by runbrick with our calibrations."""
    import numpy as np
    keep = np.ones(len(ccds), bool); msg = []
    for cam, e in sorted(set((str(c).strip(), int(x)) for c, x in zip(ccds.camera, ccds.expnum))):
        if cam not in KEY: continue
        k = np.flatnonzero((np.array([str(c).strip() for c in ccds.camera]) == cam) & (ccds.expnum == e)); night = fppaths.night_of(cam, e, float(ccds.mjd_obs[k[0]])); w = why(cam, e, night=night)
        if w: keep[k] = False; msg.append('%s %d left out (%s)' % (cam, e, w)); continue
        b = bad_ccds(cam, e, night=night); j = [i for i in k if str(ccds.ccdname[i]).strip() in b]
        if j: keep[j] = False; msg.append('%s %d: detectors left out: %s' % (cam, e, ', '.join(sorted(b))))
        if _off(): continue
        from legacypipe.forward.fpcalib import ccd_failed
        f = ccd_failed(e, [str(ccds.ccdname[i]).strip() for i in k]); j = [i for i in k if str(ccds.ccdname[i]).strip() in f]          # detectors for which our PSF or astrometry fails (HDU CCDERR of the PSF file)
        if j: keep[j] = False; msg.append('%s %d: CALIBRATION FAILED, detectors left out: %s' % (cam, e, ', '.join('%s (error of the PSF model %.0f%%)' % (c, 100 * x) for c, x in sorted(f.items()))))
    if not keep.all(): ccds.cut(keep)
    return msg

# ---------------------------------------------------------------- writing (one entry at a time; nothing else in the file changes)
def mark_raw(exposure, comment, bad=True, ccds=(), who='visit_check', force=False, camera='lsstcam'):
    """Enter a judgment in the raw manifest of an LSSTCam exposure: flag = bad, or (bad=False) bad_ccds = ccds, and the comment.  Without force an existing flag, list or comment
    is left as it is.  Returns what was done."""
    from astropy.table import Table
    night = int(exposure) // 100000; fn = manifest_file(camera, night, True)
    if not os.path.exists(fn): return 'no manifest'
    L = open(fn).read().split('\n'); h = next(i for i, l in enumerate(L) if l and l[0] != '#'); names = L[h].split(); new = {'comment': '"%s %s: %s"' % (who, datetime.date.today().isoformat(), comment.replace('"', "'"))}
    if bad: new['flag'] = 'bad'
    if ccds: new['bad_ccds'] = ','.join(sorted(ccds))
    if any(k not in names for k in new): return 'no column for it'
    for i in range(h + 1, len(L)):
        if not L[i].startswith('%d ' % int(exposure)): continue
        t = [m.group() for m in re.finditer(r'"[^"]*"|\S+', L[i])]; at = [m.start() for m in re.finditer(r'"[^"]*"|\S+', L[i])]; old = {k: t[names.index(k)] for k in new}
        if not force and any(v not in ('-', '""') for v in old.values()): return 'already judged (%s): left' % old
        out = ''
        for j, (v, n) in enumerate(zip(t, names)): out = out.ljust(at[j]) + (' ' if len(out) >= at[j] and out else '') + new.get(n, v)
        L[i] = out; break
    else: return 'not listed'
    tmp = fn + '.part'; open(tmp, 'w').write('\n'.join(L)); A, B = Table.read(fn, format='ascii.ecsv'), Table.read(tmp, format='ascii.ecsv'); d = [(n, j) for n in A.colnames for j in range(len(A)) if str(A[n][j]) != str(B[n][j])]
    if A.colnames != B.colnames or len(A) != len(B) or any(n not in new or int(A[names[0]][j]) != int(exposure) for n, j in d): os.remove(tmp); raise RuntimeError('%s: the edit would change something else; nothing written' % fn)
    os.chmod(tmp, 0o640); os.replace(tmp, fn); _M.pop((_camera(camera), night), None); return 'marked: ' + ', '.join('%s = %s' % x for x in new.items() if x[0] != 'comment')
HEAD = """# %ECSV 1.0
# ---
# delimiter: ' '
# datatype:
# - {name: visit, datatype: int64, description: 'LSSTCam visit (equal to the exposure identifier)'}
# - {name: night, datatype: int64, description: 'day_obs: the date at the start of the night (YYYYMMDD)'}
# - {name: band, datatype: string, description: 'filter'}
# - {name: bad_ccds, datatype: string, description: 'detectors whose DP2 image is not to be used, separated by commas; all = the whole visit'}
# - {name: comment, datatype: string, description: 'what is wrong, in double quotes, starting with who and when'}
# meta: !!omap
# - {note: 'Rubin DP2 images (visit_image) with a problem of the reduction; the raw exposure is not affected.  Problems of the raw exposure itself are in lsstcam/raw/<night>/manifest-<night>.ecsv.  To add a visit, append a line.'}
# schema: astropy-2.0
visit         night    band bad_ccds             comment
"""
def list_reduced(visit, band, ccds, comment, who='visit_check', release='dp2'):
    """Append a visit to the list of bad reduced images, unless a line holds these detectors already."""
    from astropy.table import Table
    fn = list_file('lsstcam', release, True); have = _names(','.join(str(r['bad_ccds']) for r in Table.read(fn, format='ascii.ecsv') if int(r['visit']) == int(visit))) if os.path.exists(fn) else set(); add = set(ccds) - have
    if not add or 'all' in have: return 'already listed'
    s = open(fn).read() if os.path.exists(fn) else HEAD
    s = s.rstrip('\n') + '\n%d %d %-4s %-20s "%s %s: %s"\n' % (visit, visit // 100000, band, ','.join(sorted(add)), who, datetime.date.today().isoformat(), comment.replace('"', "'")); tmp = fn + '.part'; open(tmp, 'w').write(s); Table.read(tmp, format='ascii.ecsv'); os.chmod(tmp, 0o640); os.replace(tmp, fn); _R.clear(); return 'listed: %s' % ','.join(sorted(add))
