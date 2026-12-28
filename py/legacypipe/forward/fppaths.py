"""Where the forward-modeling images, calibrations and outputs live.

The top-level directories come only from environment variables; the layout below each is fixed and is defined here.

  FORWARD_DATA_DIR     images as received (reading is enough)
  FORWARD_CALIB_DIR    our calibrations, all cameras (read and write)
  FORWARD_CP_DIR       Community Pipeline images (DECam, Bok, Mosaic): the directory that image_filename of the
                       survey-ccds tables is relative to
  FORWARD_REFCAT_DIR   Tractor catalogs of a previous reduction (<AAA>/tractor-<brick>.fits below it): the input star
                       colors and the neighbors of the PSF stars
  FORWARD_WORK_DIR     outputs that are not calibrations: fit diagnostics, test-brick runs, logs, download staging
  FORWARD_GAIA_DIR     the directory of one Gaia release; everything Gaia is read below it and from nowhere else:
                       healpix/healpix-<NNNNN>.fits   the catalog by HEALPix pixel (nside 32, nested): the form legacypipe reads
                       parquet/Spectroscopy/XpContinuousMeanSpectrum/, index/   the BP/RP spectra and the index of their files (gaia_xp.py)
  FORWARD_DESI_DIR     one DESI spectroscopic reduction (.../spectro/redux/<name>, with healpix/ below it): spectra as SEDs of sources (desi_spectra.py)
optional
  FORWARD_GAIA_VER         number of the Gaia release in FORWARD_GAIA_DIR (default 4)
  FORWARD_DATA_WRITE_DIR   FORWARD_DATA_DIR through a mount that allows writing (ingest of new images); default FORWARD_DATA_DIR
  FORWARD_RUBIN_DP2_DIR    a complete copy of the Rubin DP2 repository, read where our own zips do not have a visit (at NERSC the copy of
                           DESC, .../lsst/shared/rubin/rucio/dp2/LSSTCam/runs/DRP/DP2): one FITS file per CCD, the same files as in our zips
  FORWARD_CALIB_ALIASES    other names of FORWARD_CALIB_DIR (other mounts), colon-separated: recognized when a path is
                           stored relative to the calibration root

  $FORWARD_DATA_DIR/lsstcam/raw/<night>/MC_O_<night>_<seq>.zip                       Rubin raw exposures (Rubin's zips)
  $FORWARD_DATA_DIR/lsstcam/<release>/visit_image/<night>/visit_image_LSSTCam_<band>_<visit>.zip   single-visit images, one stored zip per visit
  $FORWARD_DATA_DIR/lsstcam/<release>/selections/                                    visit lists
  $FORWARD_DATA_DIR/decam/raw/<night>/DECam_<expnum, 8 digits>.fits.fz               DECam raw exposures
  .../<night>/index.ecsv                                                             what each file of the night directory holds
  $FORWARD_DATA_DIR/gaia/xp/                                                         Gaia XP spectra (subset)
  $FORWARD_CALIB_DIR/<camera>/static/...                                             fixed inputs (passbands, star library, tree rings, ...)
  $FORWARD_CALIB_DIR/<camera>/<run>/<kind>/<night>/<kind>-<expnum>.fits              kind = psf, astrom, stars, imcal, wcsmap
  $FORWARD_CALIB_DIR/<camera>/<run>/index.ecsv                                       which files each exposure of the run has
  $FORWARD_WORK_DIR/<camera>/analysis/<name>/                                        fit diagnostics and logs
  $FORWARD_WORK_DIR/<camera>/runs/b<brick>/<configuration>/                          test-brick runs of legacypipe
  $FORWARD_WORK_DIR/logs/, $FORWARD_WORK_DIR/stage/                                  job logs; downloads in progress
camera = decam or lsstcam; run = input release and model version (dr11-v1, dp2-v1, raw-v1); night = YYYYMMDD of the evening the
night starts (Rubin day_obs; for any camera the UTC date of MJD - 0.5).  Paths stored inside calibration files are
relative to $FORWARD_CALIB_DIR.  No dependencies beyond the standard library."""
import os, glob, csv, datetime
CAMDIR = {'decam': 'decam', 'lsst': 'lsstcam', 'lsstcam': 'lsstcam'}
DEFAULT_RUN = {'decam': 'dr11-v1', 'lsst': 'dp2-v1', 'lsstcam': 'dp2-v1'}
def root(var):
    """The directory named by an environment variable; an error that names the variable if it is not set."""
    v = os.environ.get(var, '').strip()
    if not v: raise RuntimeError('environment variable %s is not set (top-level directories: legacypipe/forward/fppaths.py)' % var)
    return v.rstrip('/')
def data_dir(write=False):
    if write and os.environ.get('FORWARD_DATA_WRITE_DIR', '').strip(): return root('FORWARD_DATA_WRITE_DIR')
    return root('FORWARD_DATA_DIR')
def calib_dir(): return root('FORWARD_CALIB_DIR')
def cp_dir(): return root('FORWARD_CP_DIR')
def refcat_dir(): return root('FORWARD_REFCAT_DIR')
def work_dir(): return root('FORWARD_WORK_DIR')
def gaia_dir():
    """The directory of the Gaia release (FORWARD_GAIA_DIR)."""
    return root('FORWARD_GAIA_DIR')
def gaia_release():
    """Name of the Gaia release in gaia_dir(): 'DR4' unless FORWARD_GAIA_VER says otherwise."""
    return 'DR' + (os.environ.get('FORWARD_GAIA_VER', '').strip() or '4')
def gaia_healpix(pix=None):
    """The directory of the catalog by HEALPix pixel (nside 32, nested), or the file of one pixel."""
    d = os.path.join(gaia_dir(), 'healpix')
    return d if pix is None else os.path.join(d, 'healpix-%05d.fits' % pix)
def gaia_legacypipe_env():
    """Point legacypipe's own Gaia variables (read by legacypipe.gaiacat.GaiaCatalog) at the same catalog."""
    os.environ.update(GAIA_CAT_DIR=gaia_healpix(), GAIA_CAT_PREFIX='healpix', GAIA_CAT_SCHEME='nested', GAIA_CAT_VER=gaia_release()[2:])
def makedirs(d):
    """Directories readable by the group, closed to others, new files inherit the group."""
    made = []
    p = d
    while p and not os.path.isdir(p): made.append(p); p = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    for m in made:
        try: os.chmod(m, 0o2750)
        except OSError: pass
    return d
def night_from_mjd(mjd_utc):
    return int((datetime.datetime(1858, 11, 17) + datetime.timedelta(days=float(mjd_utc) - 0.5)).strftime('%Y%m%d'))
def night_of(camera, expnum, mjd_utc=None):
    if CAMDIR[camera] == 'lsstcam': return int(str(int(expnum))[:8])            # visit = day_obs x 100000 + sequence number
    if mjd_utc is None: raise ValueError('the night of a %s exposure needs its MJD' % camera)
    return night_from_mjd(mjd_utc)
def static(camera, *parts): return os.path.join(calib_dir(), CAMDIR[camera], 'static', *parts)
def run_dir(camera, run): return os.path.join(calib_dir(), CAMDIR[camera], run)
def product(camera, run, kind, expnum, night, mkdir=False):
    d = os.path.join(run_dir(camera, run), kind, '%d' % int(night))
    if mkdir: makedirs(d)
    return os.path.join(d, '%s-%d.fits' % (kind, int(expnum)))
def find_product(rundir, kind, expnum):
    """The file of one exposure in a run directory (night subdirectories, or flat as in older sets); None if absent."""
    p = os.path.join(rundir, kind, '%s-%d.fits' % (kind, int(expnum)))
    if os.path.exists(p): return p
    g = sorted(glob.glob(os.path.join(rundir, kind, '[0-9]*', '%s-%d.fits' % (kind, int(expnum)))))
    return g[0] if g else None
def work(camera, *parts):
    """A path below $FORWARD_WORK_DIR/<camera>/."""
    return os.path.join(work_dir(), CAMDIR[camera], *parts)
def relpath(p):
    """Path relative to $FORWARD_CALIB_DIR if the file is inside it (under any of its names), else absolute."""
    if not p or p == 'none': return 'none'
    a, c = os.path.abspath(p), os.path.abspath(calib_dir())
    names = [c, os.path.realpath(c)] + [os.path.abspath(x) for x in os.environ.get('FORWARD_CALIB_ALIASES', '').split(':') if x.strip()]
    for pre in names:
        if a.startswith(pre + os.sep): return a[len(pre) + 1:]
    return a
def resolve(p, near=None):
    """Absolute path of a path stored in a calibration file: as is if it exists, else under $FORWARD_CALIB_DIR, else under the
    calibration root that holds the file `near` (ROOT/<camera>/<run>/<kind>/<night>/file)."""
    if not p or p == 'none': return None
    if os.path.isabs(p): return p
    roots = [calib_dir()]
    if near:
        r = os.path.abspath(near)
        for _ in range(5): r = os.path.dirname(r)
        roots.append(r)
    for r in roots:
        if os.path.exists(os.path.join(r, p)): return os.path.join(r, p)
    return os.path.join(roots[0], p)
# ---- Rubin image bundles
def rubin_visit_zip(visit, release='dp2', product='visit_image'):
    g = sorted(glob.glob(os.path.join(data_dir(), 'lsstcam', release, product, str(int(visit))[:8], '%s_LSSTCam_?_%d.zip' % (product, int(visit)))))
    if not g: raise RuntimeError('no %s zip for visit %s under %s/lsstcam/%s' % (product, visit, data_dir(), release))
    return g[0]
def read_index(d):
    """Rows (dicts) of the index.ecsv of a night directory."""
    with open(os.path.join(d, 'index.ecsv')) as f: lines = [l for l in f if not l.startswith('#')]
    r = csv.reader(lines, delimiter=' ', quotechar='"'); names = next(r)
    return [dict(zip(names, row)) for row in r if row]
def rubin_members(zipfn):
    """[(member, detector name, offset, size)] of one visit zip, from the index of its night directory."""
    b = os.path.basename(zipfn)
    return [(x['member'], x.get('detector_name', ''), int(x['offset']), int(x['size'])) for x in read_index(os.path.dirname(zipfn)) if x['zipfile'] == b]
def rubin_images(visit, release='dp2', product='visit_image'):
    """{detector name: (file, offset, size)} of the CCD images of a visit: members of our zip if we have the visit, else the files of
    the DP2 repository under $FORWARD_RUBIN_DP2_DIR (one per CCD, offset 0).  Read with open(file), seek(offset)."""
    v = int(visit)
    try: z = rubin_visit_zip(v, release, product)
    except RuntimeError:
        d = os.environ.get('FORWARD_RUBIN_DP2_DIR', '').strip()
        if not d or release != 'dp2': raise
        out = {}
        for q in sorted(glob.glob(os.path.join(d, '*', '*', product + '_rewrite', '*', product, str(v)[:8], '?', '*', '%d' % v))):
            with os.scandir(q) as it:
                for e in it:
                    if e.name.endswith('.fits'): n = e.name.split('_%d_' % v)[1].split('_LSSTCam')[0]; out[n] = (e.path, 0, e.stat().st_size)
        if not out: raise RuntimeError('visit %d is neither in our zips nor under %s' % (v, d))
        return out
    return {n: (z, off, size) for _, n, off, size in rubin_members(z)}
