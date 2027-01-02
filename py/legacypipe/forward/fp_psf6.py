#!/usr/bin/env python
"""
Focal-plane chromatic PSF model, one exposure at a time (version 6: core plus wings).

PSF model.  The effective PSF (convolved with the pixel) of monochromatic light, in SKY coordinates
(East, North; arcsec), is the sum of
  (1) an analytic profile that spans the core and the wings continuously: two circular Moffat profiles,
      a core (FWHM, beta) and a wing (fraction of the flux and scale fitted; power-law index fixed per band
      from bright-star profiles), with a common center offset, fitted per exposure; it is the same
      everywhere in the field apart from the size and shape
      distortion below; and
  (2) a small-scale PSF map, on a 0.131" grid (half a DECam pixel) inside a circular aperture (radius 2.5",
      tapered smoothly to zero over its last 0.4"), holding only the values added to or subtracted from
      the analytic profile.  The correction varies over the focal plane as a polynomial in (xi, eta), the
      gnomonic offsets from the boresight:  G(u; xi, eta) = sum_t f_t(xi, eta) G_t(u).
A star on any CCD is modeled by projecting through that CCD's local WCS Jacobian J (pixels -> arcsec):
    model(pixel) = flux * sum_k w_k [A + G](J (pixel - c) - D_k; xi, eta) + brighter-fatter
on images from which legacypipe's sky model (calib/sky) has been subtracted; no further sky is fitted under a star by
default (--sky-mode fit adds a constant per stamp, --sky-mode wide one measured 10.5-21 arcsec from the star);
with the star's SED kernel (w_k, D_k): photon weights of 12 wavelength bins and their displacements by
refraction (header pressure and temperature; each star's own zenith distance and parallactic angle) and by
the optics' lateral color.  Gaia positions c are fixed (proper motion and parallax at the exposure epoch);
positions of fainter non-Gaia stars are fitted.

Normalization: at the field center the PSF integrates to 1 within a circle of radius --norm-radius about the star
position (default 3.5 arcsec, the 7-arcsec-diameter aperture by which PSFEx scaled its stars in DR9 and DR11); the
terms describing variation over the field add no flux inside it.  The integrals over the whole sky, over a
63 x 63 pixel box and over the fitted stamp are recorded in the header (ENC_SKY, ENC_B63, ENC_STMP).

Most stars are used in the fit: a fraction (--holdout, default 10%) chosen by a hash is held out for
assessing the fit.  Reads the CP images, DQ masks, WCS and DR11 PSFEx in place
through legacypipe's image classes, in memory; nothing is copied.  Star colors come from the Tractor catalogs of a
previous reduction ($FORWARD_REFCAT_DIR).  Directories come only from environment variables (fppaths.py); runs in
the legacypipe DR11 container.

usage: python -m legacypipe.forward.fp_psf6 OUTPREFIX EXPNUM [--deg 4] [--nproc 128] [options]   (job scripts: fp6_job.sh, fp6_lsst_job.sh)
"""
import os, sys, argparse, time
import numpy as np, fitsio
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.ndimage import shift as ndshift
from scipy.ndimage import map_coordinates

p = argparse.ArgumentParser()
p.add_argument('outprefix'); p.add_argument('expnum', type=int)
p.add_argument('--deg', type=int, default=3)
p.add_argument('--batch', type=int, default=64)
p.add_argument('--nproc', type=int, default=32)
p.add_argument('--nacc', type=int, default=8)
p.add_argument('--niter', type=int, default=6)
p.add_argument('--niter-warm', type=int, default=2)
p.add_argument('--map-rounds', type=int, default=2, help='at most this many further rounds of turbulence map and PSF after the first (0: as until 2026-12-29)')
p.add_argument('--map-tol', type=float, default=1., help='[mas] another round is made if the positions of the stars with the last PSF differ from those that made the map by more than this '
               'in the part that neighbors share (rms per coordinate)')
p.add_argument('--no-achro', action='store_true')
p.add_argument('--achro', action='store_true', help='also fit the achromatic variant (overrides --no-achro), for comparison')
p.add_argument('--only-chrom', action='store_true')
p.add_argument('--beta', type=float, default=None,
               help='seeing width versus wavelength, FWHM ~ lambda^-beta: per-star Gaussian broadening of the red-end PSF')
p.add_argument('--moderr', type=float, default=None, help='fractional model error per pixel (default: MODERR for the filter to start with, then measured on the stars held out: psf_error())')
p.add_argument('--no-shape-map', dest='shape_map', action='store_false', help='LSSTCam: no map of the shape of the PSF in more patterns than the moment map has (fp_shape.py)')
p.add_argument('--ccd-lin', action='store_true', help='per-CCD size and shape terms that vary linearly across each CCD (9 per CCD)')
p.add_argument('--ccd-lin-prior', type=float, default=0.01,
               help='Gaussian prior width on each end-to-end gradient of the per-CCD terms (dimensionless)')
p.add_argument('--ccd-terms', default='static', choices=['static', 'none', 'stretch'],
               help='how each CCD may differ from the focal-plane PSF.  static (default): a broadening kernel per CCD, the same '
                    'in every exposure, from the table --ccd-static (second moments per CCD).  none: no per-CCD term.  stretch: '
                    'the former behavior, a stretch and two shears of the whole PSF per CCD fitted in each exposure; it is nearly '
                    'degenerate with the static term (design doc, Degenerate terms), so only one of the two can be on')
p.add_argument('--allow-degenerate', action='store_true',
               help='(tests only) run option combinations that are refused because they free two terms the data cannot tell apart')
p.add_argument('--bf-mode', choices=['fixed', 'fit', 'ccd', 'off'], default='fixed',
               help='brighter-fatter: fixed per-CCD amplitudes from lib/bf-amplitudes.fits (default), one pair fitted per exposure, '
                    'a pair fitted per CCD (calibration runs), or off')
p.add_argument('--stamp-radius', type=int, default=None, help='half-size R of the star stamps in pixels; stamps are (2R+1)^2 '
               '(default: from the seeing rule, 15 in seeing below 1.32 arcsec)')
p.add_argument('--holdout', type=float, default=0.1, help='fraction of the stars held out of the fit for assessing it')
p.add_argument('--fold', type=int, default=0, help='which held-out fraction (0 .. 1/holdout - 1)')
p.add_argument('--max-fit', type=int, default=12000,
               help='at most this many Gaia stars in the fit (a random subset in dense fields; the rest are held out)')
p.add_argument('--max-faint', type=int, default=5000, help='at most this many non-Gaia stars in the fit')
p.add_argument('--no-faint', action='store_true', help='do not use the fainter non-Gaia point sources in the PSF fit')
STATIC_MAP_DEFAULT = 'default'       # decam: decam/static/detmaps/v2/detmap-<band>.fits (--wcs cp: decam/static/treerings/ringmaps-dr10.fits); lsst: lsstcam/static/sensormaps/sensormap-<band>.fits
p.add_argument('--wcs', default='own', choices=('own', 'cp'), help='DECam: own = our static model and exposure solution (fp_wcs.py; default); cp = the '
                    'WCS of the Community Pipeline, as in the fits before 2026-12-23.  LSSTCam always uses ours')
p.add_argument('--static-map', default=STATIC_MAP_DEFAULT, help='FITS file of static astrometric offsets in CCD coordinates (tree rings, edge '
               'distortions and other fixed residuals of the CP astrometric solution): one HDU per CCD and band named CCDNAME-band, '
               'array [ny/BINNING, nx/BINNING, 2] = (x, y) offset in pixels; added to the Gaia-predicted pixel positions '
               '(default since 2026-12-13: the DR10 mean residual maps, read in place; none = not applied)')
p.add_argument('--static-amp', type=float, default=1.0, help='factor applied to the static astrometric offsets')
p.add_argument('--bf-lib', default=None, help='brighter-fatter amplitude library for --bf-mode fixed (default: lib/bf-amplitudes.fits)')
p.add_argument('--no-wing-refit', action='store_true',
               help='keep the wings of the analytic profile as first fitted (default: refit the wing fraction and index on the pixels '
                    'outside the small-scale PSF map before every solve of that map, until they stop changing)')
p.add_argument('--wing-index-fixed', action='store_true', help='in the wing refit, keep the wing index at its value for the filter '
               '(the default on stamps smaller than 63 x 63 pixels, where index and fraction are 0.97 to 0.99 degenerate)')
p.add_argument('--wing-index-free', action='store_true', help='refit the wing index with the wing fraction (the default on stamps of 63 x 63 pixels or more)')
p.add_argument('--wing-nstar', type=int, default=3000, help='brightest fitting stars used in the wing refit')
p.add_argument('--subtract-neighbors', action='store_true',
               help='subtract the DR11 Tractor models of all cataloged sources from each CCD before the star stamps are cut; '
                    "each PSF star's own model is added back to its stamp")
p.add_argument('--ignore-ccd-cuts', action='store_true',
               help='(tests only) use all CCDs of the exposure whatever their DR11 ccd_cuts; the default uses only CCDs with ccd_cuts = 0')
p.add_argument('--wide-radii', default='40,80', help='[pixel] inner radius and half-size of the box for the wide local sky (default 10.5 to 21 arcsec)')
p.add_argument('--no-sky-model', action='store_true',
               help='(tests on CCDs that have no DR11 sky calibration) read the images without the legacypipe sky model; the sky under '
                    'each star is then the level measured 10.5 to 21 arcsec from it (implies --sky-mode wide)')
p.add_argument('--ccd-list', default=None, help='(debugging) comma-separated CCD names: use only these CCDs')
p.add_argument('--load-only', action='store_true', help='(debugging) load the stars, print statistics and stop')
p.add_argument('--sky-mode', choices=['model', 'fit', 'wide'], default='model',
               help='sky under each star: model (default) = none, the legacypipe sky model already subtracted by the image reader is '
                    'accepted; fit = a constant per stamp fitted with the flux; wide = a constant measured in a wide region around the '
                    'star, 10.5 to 21 arcsec from it, subtracted and then held fixed')
p.add_argument('--norm-radius', type=float, default=3.5,
               help='[arcsec] radius of the circle about the star within which the PSF integrates to 1 (default 3.5: the 7-arcsec-diameter '
                    'aperture by which PSFEx scaled its stars in DR9 and DR11); 0 = over the whole sky')
p.add_argument('--grid-step', type=float, default=None, help='[arcsec] node spacing of the small-scale PSF map (default: seeing rule, at least 0.131)')
p.add_argument('--grid-half', type=float, default=None, help='[arcsec] half-width of the grid of the small-scale PSF map (a multiple of --grid-step; default: seeing rule)')
p.add_argument('--r-core', type=float, default=None, help='[arcsec] radius of the small-scale PSF map (default: seeing rule, at least 2.5)')
p.add_argument('--fixed-map', action='store_true', help='do not scale the small-scale PSF map with the seeing: radius 2.5 arcsec, spacing 0.131 arcsec, '
               '31 x 31-pixel stamps, as before 2026-12-12')
p.add_argument('--quick-fwhm-only', action='store_true', help='print the quick seeing estimate and the map settings that follow from it, then stop')
p.add_argument('--taper', type=float, default=0.4, help='[arcsec] width of the taper of the small-scale PSF map at its edge')
p.add_argument('--wing-grid', action='store_true',
               help='add a coarse two-dimensional correction to the wings (0.524 arcsec grid out to 5.2 arcsec, constant over the field)')
p.add_argument('--wing-prior', type=float, default=1.0, help='prior width of the wing correction, in units of the analytic profile')
p.add_argument('--reg-mean', type=float, default=None,
               help='prior on the small-scale PSF map of the mean PSF beyond the core: Gaussian of width REG_MEAN x the analytic profile (default: none)')
p.add_argument('--reg-var', type=float, default=None,
               help='the same prior for the terms describing variation over the focal plane (default: none)')
p.add_argument('--reg-rt', type=float, default=1.5, help='radius where the priors set in, in units of the fitted FWHM')
p.add_argument('--bf-r0', type=float, default=0.3, help='softening length of the brighter-fatter kernel (pixels)')
p.add_argument('--no-contam', action='store_true', help='do not mask neighbors or reject blended stars')
p.add_argument('--clip', type=float, default=3.0, help='reject fitting stars with reduced chi2 above CLIP x the median at their magnitude (0 = off)')
p.add_argument('--save-stamps', action='store_true', help='validation only (render_check2.py): write the stamps, models and per-star model inputs of the held-out Gaia stars (G < 19) to -stamps.fits; residuals of any star are otherwise rendered from the calibration files (fprender.py)')
p.add_argument('--lam', type=float, default=1e-5, help='smoothness penalty weight (x tot/NP)')
p.add_argument('--lam-hi', type=float, default=None,
               help='smoothness penalty weight for the non-constant spatial terms (default: same as --lam)')
p.add_argument('--optics-point', action='store_true', help='point-sample the optical PSF at the coarse grid points (no deposit blur)')
p.add_argument('--optics-scale', type=float, default=1.0, help='shrink the optical PSF about its center (test; 0 = lateral color only)')
p.add_argument('--no-astpoly', action='store_true', help='do not fit the per-exposure astrometric polynomial (same field terms as the '
               'PSF) before the turbulence map.  It is on by default: the PSF first moment is held at zero, so smooth shifts over '
               'the field belong to astrometry')
p.add_argument('--gmax', type=float, default=None, help='Gaia G limit of the Gaia stars that are loaded (default: 20.7 for LSSTCam, 20.0 for DECam)')
p.add_argument('--map-gmax', type=float, default=None,
               help='--astro-map gp: Gaia stars of the fitting half with Gaia G below this make the map, all of them with a proper motion and a parallax (default for LSSTCam: --gmax; for DECam: those brighter than 19.5 in the band of the exposure instead)')
p.add_argument('--optics', action='store_true', help='fold in the batoid optical PSF table (lib/optics-<band>.fits); lateral color from the table')
p.add_argument('--lat-raytrace', action='store_true',
               help='lateral color from the ray-traced optics table, without folding in the optical PSF (default: linear-in-wavelength fit to Gaia XP)')
p.add_argument('--lat-law', default='rho5', choices=['xp', 'rho5'],
               help='radial law of the lateral color: rho5 (default since 2026-12-13; refit of 2026-12-12 with a rho^5 term, steeper '
                    'toward the field edge) or xp (terms in rho and rho^3 fitted to Gaia XP; the default before)')
p.add_argument('--outer', default='auto', help='PSF beyond the core that is fixed to telescope and detectors (scattered light, spikes; fp_outer.py): auto (the file of the filter, LSSTCam only), none, or a file')
p.add_argument('--no-xp', action='store_true', help='SEDs from colors alone, without the Gaia BP/RP spectra (gaia_xpsed.py)')
p.add_argument('--ana-rings', type=float, default=0.3, help='(LSSTCam: needs --wing-prof) weight of the bright-star rings (--wing-prof) in the first fit of the analytic profile, relative to the pixels of the fitting stars; with it the wing scale is tied to 0.9 +- 0.05 of the core FWHM; 0: not used')
p.add_argument('--wing-prof', default='auto', help='profile of the bright stars of the visit (fp_outer.wing_profile) that fixes the wing fraction, in place of the fitting stars: auto ($FORWARD_WORK_DIR/lsstcam/outer/wingprof/wingprof-<visit>.ecsv if there), none, or a file')
p.add_argument('--no-thread-limit', action='store_true',
               help='do not limit the linear-algebra threads of worker processes.  By default (since 2026-12-13) each '
                    'process of a pool gets OMP_NUM_THREADS / (processes in the pool) threads, at least 1; before, every '
                    'process could start OMP_NUM_THREADS threads, far more than the cores of the node')
p.add_argument('--accel', default='off', choices=['off', 'numpy', 'cupy', 'torch'],
               help='build and solve the normal equations of the small-scale PSF map with fp_accel.py.  numpy: CPU, only the '
                    'node pairs one pixel can reach, sparse products in --nacc processes.  cupy or torch: on a GPU (cupy is in '
                    'the legacypipe container; torch also runs on an Apple GPU, see --accel-device).  off (default): the code in '
                    'this file.  Same equations and regularization in all cases.  Not used with --bf-mode fit or ccd')
p.add_argument('--accel-device', default='cuda', help='device for --accel torch: cuda (NVIDIA), mps (Apple) or cpu')
p.add_argument('--dump-normal', default=None,
               help='benchmark input for fp_accel.py: after the first accumulate-and-solve of the first stage, write the inputs of that '
                    'step (per-star operators, weights, residuals, field terms, regularization) and its solution and timings to this '
                    '.npz file, then stop.  A temporary test file, not a product')
p.add_argument('--gp-kernel', default='ellipse', choices=['ellipse', 'iso', 'iso2', '2d'],
               help='kernel of --astro-map gp: ellipse (default since 2026-12-28; fp_turb.py: A exp(-(rho/L)^g) with elliptical distance rho, E and N separately, and the noise of the stars by '
                    'maximum likelihood), iso (the default before; A exp(-(r/L)^g) fitted to the radial correlation function of the offsets: too smooth below 3 arcmin), iso2 (test: A1 exp(-(r/L1)^g) + A2 exp(-(r/L2)^2), a short and a long '
                    'component, which follows the offsets better where stars are dense) or 2d (the binned two-dimensional correlation function itself; its '
                    'zero lag is biased high where pairs are few)')
p.add_argument('--astro-sigma', type=float, default=None, help='[arcmin] kernel width of --astro-map mean (default: from the density of '
               'its stars, about 4 under the kernel, between 1 and 3 arcmin)')
p.add_argument('--astro-map', default='gp', choices=['mean', 'gp'],
               help='per-exposure astrometric map: mean (Gaussian-weighted mean of the fitting stars offsets; --astro-sigma) or '
                    'gp (default since 2026-12-13; Gaussian-process interpolation with the two-dimensional correlation function of the offsets measured '
                    'in this exposure as kernel, E and N separately, after a cubic polynomial over the field; Gomes, Bernstein & Hebert 2025)')
p.add_argument('--ccd-astro', default='off', choices=['off', 'affine'],
               help='(test) per-CCD astrometric term fitted to the Gaia fitting stars before the Gaussian-process map (--astro-map gp only): '
                    'affine = an offset and a linear term per CCD, on what the cubic polynomial over the field leaves, shrunk toward zero '
                    'by the scatter of the terms over the CCDs beyond their errors; a term more than 5 sigma from zero is kept whole '
                    '(a CCD whose WCS is off).  The terms go into the SMOOTH grids of the astrometry file')
p.add_argument('--model-var', action='store_true',
               help='test: variance of each pixel = background (the CP variance at the stamp edge) + model flux / (gain x zeropoint), '
                    'i.e. the source Poisson term from the model instead of from the data as in the CP weights; updated every iteration')
p.add_argument('--ccd-static', default=None,
               help='table of the static per-CCD term for --ccd-terms static (ccd_static.py; second moments per CCD and their '
                    'gradients).  The PSF of each CCD is the focal-plane PSF plus (sxx Pxx + syy Pyy)/2 + sxy Pxy, a small extra '
                    'broadening or sharpening.  Default: lib/ccdstatic/ccdbroad-<band>.fits')
p.add_argument('--ccd-static-fit', action='store_true',
               help='with --ccd-static: fit one amplitude for the whole exposure that multiplies the table (default: fixed at 1)')
p.add_argument('--optics-lat', default='table', choices=['table', 'law'],
               help='with --optics: lateral color from the ray-trace table (default) or from the fitted law (--lat-law, --lat-coef), '
                    'keeping only the optical PSF shape from the table')
p.add_argument('--lat-scale', type=float, default=1.0, help='factor applied to the ray-traced lateral color (--lat-raytrace, or --optics with --optics-lat table)')
p.add_argument('--lat-coef', default=None, help='lateral color coefficients L1,L3,L5 [mas/nm/deg, /deg^3, /deg^5], overriding --lat-law')
p.add_argument('--ccd-map', default=None,
               help='test: after the last stage, fit a small-scale PSF map per CCD to the residuals from the focal-plane model. '
                    'Comma-separated settings DEG:WIDTH, e.g. 0:0.03,1:0.03 (DEG 0: one map per CCD; 1: plus its gradients across '
                    'the CCD; WIDTH: Gaussian prior width in units of the analytic profile), or mDEG (m0, m1): only three second '
                    'moments of an extra kernel per CCD (and their gradients) instead of a free map. Stars-file columns chi2*_ccdmapK')
p.add_argument('--ccd-map-iter', type=int, default=3, help='solve / flux refit iterations of the per-CCD maps')
p.add_argument('--psfex-file', default=None,
               help='further merged PSFEx files, comma-separated (e.g. refitted with stars withheld), scored on the same stamps: '
                    'columns chi2*_psfex2, chi2*_psfex3, ... in the order given')
p.add_argument('--mu-center', type=float, default=1e4,
               help='weight (x tot/NP) of the penalty that holds the first moment of the small-scale PSF map at zero, for the mean PSF '
                    'and for every term of its variation over the field.  A shift of the PSF is fully degenerate with a shift of the '
                    'star positions, so it belongs to astrometry: the zero point, the astrometric polynomial and the astrometric map')
p.add_argument('--center-mode', default='recenter', choices=['recenter', 'free', 'penalty'],
               help='where position offsets live.  recenter (default): the small-scale PSF map is fitted with its center free; after '
                    'each stage its first moment, a polynomial in the field terms, is moved into the star positions (the astrometric '
                    'polynomial) and the map is shifted back, so the PSF has zero first moment and the chi2 of the free fit.  free: the '
                    'offset stays in the PSF.  penalty: the first moment is held at zero during the fit (--mu-center) and a polynomial '
                    'is fitted to the refitted offsets (the default on 2026-12-13 until the evening; it costs chi2)')
p.add_argument('--no-mom-map', action='store_true',
               help='do not fit the smooth map of second moments of the exposure (PSF size and shape between the CCD scale and the '
                    'field scale), which is on top of the static per-CCD table')
p.add_argument('--mom-sigma', type=float, default=None,
               help='[arcmin] Gaussian width of the smooth moment map (default: from the density of fitting stars, 1 to 3 arcmin)')
p.add_argument('--chrom-width', default='fit',
               help='PSF width versus wavelength within the band, FWHM ~ lambda^-beta, to first order in the broadening: fit (default; '
                    'one beta per exposure), off, or a number (beta held at that value)')
p.add_argument('--calib-run', default=None,
               help='write the products into the calibration tree, $FORWARD_CALIB_DIR/<camera>/<RUN>/<kind>/<night>/<kind>-<expnum>.fits '
                    '(e.g. dr11-v1, dp2-v1, raw-v1); the output prefix is then not used')
p.add_argument('--instrument', default='decam', choices=['decam', 'lsst'],
               help='camera: decam (CP images and DR11 calibrations through legacypipe) or lsst (Rubin LSSTCam visit images, read by fp_lsst.py; '
                    'the exposure number is the visit)')
p.add_argument('--ref-psf', default='none', choices=['none', 'rubin'],
               help="lsst: score Rubin's own PSF on the same stamps (columns *_psfex), for comparison only; it never enters the fit. Default none: those columns are NaN")
p.add_argument('--image-dir', default=None, help='lsst: a directory of loose per-CCD visit_image files (default: the per-visit zips under $FORWARD_DATA_DIR)')
a = p.parse_args()
from legacypipe.forward import provenance
from legacypipe.forward.sed import psf_lam
if __name__ == '__main__': provenance.begin(a)
if a.ccd_astro != 'off' and a.astro_map != 'gp': sys.exit('--ccd-astro needs --astro-map gp')
if a.ccd_astro != 'off' and a.gp_kernel == 'ellipse': a.gp_kernel = 'iso'          # the terms per CCD exist for the older kernels only
INSTR = a.instrument; PIX0 = 0.262
if a.gmax is None: a.gmax = 20.7 if INSTR == 'lsst' else 20.0      # fainter than 20.7 most Gaia sources have no proper motion or a poor one
if a.map_gmax is None and INSTR == 'lsst': a.map_gmax = a.gmax
from legacypipe.forward import fppaths
fppaths.gaia_legacypipe_env()                       # legacypipe's GaiaCatalog reads $FORWARD_GAIA_DIR/healpix
if a.calib_run: os.umask(0o027)          # products: group may read, others not
if INSTR == 'lsst':
    from legacypipe.forward import fp_lsst; import types
    PIX0 = fp_lsst.PIX
    a.bf_mode = 'off'                 # brighter-fatter is corrected in the visit images; it comes back with raw images
    if a.ccd_terms == 'static' and not a.ccd_static: a.ccd_terms = 'none'      # no static per-CCD table for LSSTCam yet
    # LSSTCam, default: the fine pattern of the sensors (fp_sensormap.py), one file per band, found when the band is known (load_stars); the WCS is ours and holds the static model without it
    a.psfex_file = None
if a.static_map == STATIC_MAP_DEFAULT and INSTR != 'lsst' and a.wcs == 'cp': a.static_map = fppaths.static('decam', 'treerings', 'ringmaps-dr10.fits')
if a.static_map and str(a.static_map).lower() in ('none', 'off', '0'): a.static_map = None
if a.static_map and a.static_map != STATIC_MAP_DEFAULT and not os.path.exists(a.static_map):
    sys.exit('static astrometric map %s not found; give --static-map FILE, or --static-map none to run without it' % a.static_map)

def _pool_threads(nproc):
    """Initializer of every worker pool: limits the threads of the OpenBLAS copies loaded in this process (NumPy's and
    SciPy's) to OMP_NUM_THREADS / nproc, so that a pool does not start more threads than the node has cores.  Linux
    only; does nothing elsewhere, or when no OpenBLAS thread function is found."""
    if a.no_thread_limit: return
    import ctypes
    nt = max(1, int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)) // max(1, int(nproc)))
    try:
        libs = {l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l.lower() and '.so' in l}
    except OSError:
        return
    for lib in libs:
        try:
            h = ctypes.CDLL(lib)
        except OSError:
            continue
        for name in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads', 'openblas_set_num_threads64_', 'openblas_set_num_threads'):
            if hasattr(h, name):
                getattr(h, name)(nt); break

if a.no_sky_model: a.sky_mode = 'wide'
if a.achro: a.no_achro = False
a.bf = a.bf_mode != 'off'
a.no_ccd_project = False
a.astpoly = not a.no_astpoly
if a.center_mode != 'penalty': a.mu_center = 0.; a.astpoly = False
a.mom_map = not a.no_mom_map
a.cw_fit = a.chrom_width == 'fit'; a.cw_on = a.chrom_width != 'off'
a.cw_value = 0. if a.chrom_width in ('fit', 'off') else float(a.chrom_width)

def quick_fwhm(expnum, nccd=6):
    """Full width at half maximum [arcsec] of the mean star image of the exposure, measured on the pixels of a few CCDs
    spread over the focal plane (Gaia stars 16 < G < 18.5 at their epoch positions; median radial profile per unit flux).
    Used only to scale the small-scale PSF map and the stamps with the seeing; nothing is taken from the survey-ccds table."""
    from legacypipe.survey import LegacySurveyData, radec_at_mjd
    from legacypipe.gaiacat import GaiaCatalog
    survey = LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])
    ccds = survey.find_ccds(expnum=expnum)
    if not a.ignore_ccd_cuts: ccds.cut(ccds.ccd_cuts == 0)
    if a.ccd_list: ccds.cut(np.isin(np.array([c_.strip() for c_ in ccds.ccdname]), a.ccd_list.split(',')))
    sel = np.unique(np.linspace(0, len(ccds) - 1, min(nccd, len(ccds))).round().astype(int))
    rr, vv, nst = [], [], 0; h = 10; py_, px_ = np.mgrid[-h:h + 1, -h:h + 1]
    for i in sel:
        ccd = ccds[int(i)]; im = survey.get_image_object(ccd)
        tim = im.get_tractor_image(pixPsf=True, hybridPsf=False, normalizePsf=False, trim_edges=False,
                                   **(dict(readsky=False, subsky=False) if a.no_sky_model else {}))
        img = tim.getImage(); iv = tim.getInvvar(); H_, W_ = img.shape
        if a.no_sky_model: img = img - np.median(img[iv > 0])
        mjd = tim.time.toMjd() + 0.5 * float(ccd.exptime) / 86400.
        gaia = GaiaCatalog().get_catalog_in_wcs(tim.subwcs)
        ep = gaia.ref_epoch.astype(float); ep[ep == 0] = np.median(ep[ep > 0]) if np.any(ep > 0) else 2016.0      # reference epoch of the release (DR3 2016.0, DR4 2017.5)
        ra_e, dec_e = radec_at_mjd(gaia.ra, gaia.dec, ep, np.nan_to_num(gaia.pmra), np.nan_to_num(gaia.pmdec), np.nan_to_num(gaia.parallax), mjd)
        _, gx, gy = tim.subwcs.radec2pixelxy(ra_e, dec_e); x = gx - 1.; y = gy - 1.; g = gaia.phot_g_mean_mag
        tree = cKDTree(np.vstack([x, y]).T)
        for j in np.flatnonzero((g > 16.) & (g < 18.5) & (x > h + 3) & (x < W_ - h - 4) & (y > h + 3) & (y < H_ - h - 4)):
            if len(tree.query_ball_point([x[j], y[j]], 25.)) > 1: continue
            ix, iy = int(round(x[j])), int(round(y[j])); sl = (slice(iy - h, iy + h + 1), slice(ix - h, ix + h + 1))
            if np.any(iv[sl] <= 0): continue
            d_ = img[sl]; r_ = np.hypot(px_ - (x[j] - ix), py_ - (y[j] - iy)); f_ = d_[r_ < 9.].sum()
            if not f_ > 0: continue
            m_ = r_ < 8.; rr.append(r_[m_]); vv.append(d_[m_] / f_); nst += 1
    if nst < 20: return np.nan, nst
    rr = np.concatenate(rr); vv = np.concatenate(vv)
    edges = np.arange(0., 8.01, 0.2); rc = 0.5 * (edges[:-1] + edges[1:])
    prof = np.array([np.median(vv[(rr >= lo) & (rr < hi)]) if np.any((rr >= lo) & (rr < hi)) else np.nan for lo, hi in zip(edges[:-1], edges[1:])])
    inner = (rc < 1.0) & np.isfinite(prof); c1, c0 = np.polyfit(rc[inner] ** 2, prof[inner], 1)        # peak: intercept of profile against r^2
    below = np.flatnonzero(np.isfinite(prof) & (prof < 0.5 * c0))
    if not len(below) or below[0] == 0: return np.nan, nst
    k = below[0]; rh = rc[k - 1] + (prof[k - 1] - 0.5 * c0) / (prof[k - 1] - prof[k]) * (rc[k] - rc[k - 1])
    return 2. * rh * 0.262, nst

# Small-scale PSF map and stamp size.  Seeing rule (default): radius max(2.5, 1.9 x FWHM) arcsec, node spacing
# max(0.131, FWHM / 9 rounded down to 0.01) arcsec, stamp half-size ceil((radius + 1.43 arcsec) / pixel), with FWHM the
# half-maximum width of the mean star image from quick_fwhm() (5-40% above the core FWHM of the analytic profile).  Below
# 1.26 arcsec this is the fixed setting: 2.5 arcsec, 0.131 arcsec, 31 x 31 pixels; the radius grows above 1.32 arcsec.
# Explicit --r-core, --grid-step, --grid-half or --stamp-radius override the rule one by one.
QFWHM = 0.; MAPRULE = 'fixed'
if not a.fixed_map and (a.r_core is None or a.grid_step is None or a.stamp_radius is None) and __name__ == '__main__':
    _t0 = time.time(); QFWHM, _nq = (quick_fwhm(a.expnum) if INSTR == 'decam' else fp_lsst.quick_fwhm(a.expnum, a.image_dir, a.ccd_list, a.calib_run)); MAPRULE = 'seeing'
    print('quick seeing estimate: FWHM %.2f arcsec from %i stars (%.0f s)' % (QFWHM, _nq, time.time() - _t0), flush=True)
    if not np.isfinite(QFWHM): QFWHM = 0.; print('  no estimate: fixed map settings used', flush=True)
_rc = max(2.5, 1.9 * QFWHM) if MAPRULE == 'seeing' else 2.5
_gs = max(PIX0 / 2., np.floor(100. * QFWHM / 9.) / 100.) if MAPRULE == 'seeing' else PIX0 / 2.
if a.r_core is None: a.r_core = round(_rc, 2)
if a.grid_step is None: a.grid_step = _gs
if a.grid_half is None: a.grid_half = a.grid_step * np.ceil((a.r_core + 0.12) / a.grid_step - 1e-6)
if a.stamp_radius is None: a.stamp_radius = int(np.ceil((a.r_core + 1.43) / PIX0 - 1e-6))
print('small-scale PSF map: radius %.2f arcsec, node spacing %.3f arcsec, grid half-width %.3f arcsec; stamps %i x %i pixels (%s)' %
      (a.r_core, a.grid_step, a.grid_half, 2 * a.stamp_radius + 1, 2 * a.stamp_radius + 1, MAPRULE + ' rule' if MAPRULE == 'seeing' else 'fixed or set by hand'), flush=True)
if a.quick_fwhm_only: sys.exit(0)
R = a.stamp_radius; n = 2 * R + 1
if a.wing_index_fixed and a.wing_index_free: sys.exit('--wing-index-fixed and --wing-index-free exclude each other')
a.wing_index_fixed = a.wing_index_fixed or (R < 31 and not a.wing_index_free)
# Rule: two terms that the data cannot tell apart are not free in the same fit (design doc, Degenerate terms).
_deg = []
if a.wing_index_free and R < 31: _deg.append('--wing-index-free on stamps smaller than 63 x 63 pixels: wing index and wing fraction are 0.97 to 0.99 degenerate there')
if a.wing_grid and not a.no_wing_refit: _deg.append('--wing-grid with the wing refit: the grid and the analytic wing describe the same pixels (use --no-wing-refit)')
if a.sky_mode == 'fit' and not (a.wing_index_fixed and R >= 31): _deg.append('--sky-mode fit: a constant per stamp is 0.85 to 0.95 degenerate with the wing unless the wing index is fixed and the stamps are 63 x 63 pixels or more')
if a.ccd_terms != 'static' and a.ccd_static: _deg.append('--ccd-static with --ccd-terms %s: the static table and the per-exposure stretch are 0.82 to 0.98 degenerate' % a.ccd_terms)
if a.ccd_lin and a.ccd_terms != 'stretch': _deg.append('--ccd-lin belongs to --ccd-terms stretch')
if a.beta is not None and a.cw_on: _deg.append('--beta with --chrom-width %s: both describe the PSF width versus wavelength (use --chrom-width off with --beta)' % a.chrom_width)
if a.ccd_terms == 'stretch' and a.mom_map: _deg.append('--ccd-terms stretch with the smooth moment map: both follow the PSF size and shape within the exposure (use --no-mom-map)')
if a.optics: _deg.append('--optics: the achromatic part of the ray-traced optical PSF duplicates the mean small-scale PSF map')
if _deg:
    print('degenerate option combinations:\n  ' + '\n  '.join(_deg), flush=True)
    if not a.allow_degenerate: sys.exit('refused (see the design doc, Degenerate terms); --allow-degenerate runs them for tests')
PIX = PIX0            # [arcsec] nominal pixel (camera parameter)
ISO = 25              # [pixel] isolation radius for star selection
RUWE_MAX = 1.4        # Gaia stars: renormalized unit weight error below this (above: the single-star solution does not fit)
IPD_MULTI_MAX = 2     # [%] Gaia stars: at most this fraction of transits with a double peak (ipd_frac_multi_peak)
RIN = 9.5             # [pixel] radius of the inner zone for which chi^2 is also reported
BF_DEFAULT = (6.3e-8, 7.5e-8)   # [pixel/electron] serial, parallel boundary-shift amplitudes if no library file
BWING = {'g': 1.75, 'r': 1.55, 'z': 1.35}   # Moffat index of the wing profile: wings fall as r^(-2 BWING) (bright-star profiles)
RAD2MAS = 180 / np.pi * 3600e3
# Lateral color of the optics: radial shift per nm of wavelength = (L1 + L3 rho^2 + L5 rho^4) rho, rho the field radius in
# degrees [mas / nm / deg, / deg^3, / deg^5].  L1, L3: fit to Gaia XP (default).  --lat-law rho5 uses LAT5, refitted on
# 2026-12-12 with a rho^5 term from the radial trend with color of the refitted positions (latcolor_fit.py: 6 g and 2 r
# exposures); --lat-coef sets the three numbers by hand.
LAT = {'g': (0.453, 0.896, 0.), 'r': (-0.187, 0.844, 0.), 'z': (0., 0., 0.)}
LAT5 = {'g': (0.770, -0.751, 2.501), 'r': (-0.262, 0.363, 0.845), 'z': (0., 0., 0.)}
LREF = {'g': 480., 'r': 640., 'z': 915.}
LRED = {'g': 550., 'r': 720., 'z': 1000.}     # [nm] red end of each band: wavelength of the PSF grid with --beta
# Fractional PSF-model error per pixel, by filter, added in quadrature to the CP noise in the fit weights.
# Measured (moderr_est.py) as the excess variance, (c x model)^2, of held-out star residuals beyond the CP weights
# (which already include sky, read and source Poisson noise), positions fixed as in the fit, stars clipped as in
# the fit: g 0.015 (1272372) and 0.019 (808620); r 0.027 (724411); z 0.053 (724417).  Override with --moderr.
MODERR = {'g': 0.017, 'r': 0.027, 'z': 0.053}
SITE_LAT = -30.16527778   # [deg] CTIO (camera/site parameter)
# observed Gaia BP-RP (Vega) minus library synthetic BP-RP (AB): DR3 from DR11 point sources (studies/bprp_calib.py); DR4 = DR3 + 0.007,
# the median DR4 - DR3 BP-RP of the same stars (13 < G < 17, the same within 0.001 mag from BP-RP 0 to 3.5; studies/gaia_phot_cmp.py)
BPRP_ZP = {'DR3': 0.357, 'DR4': 0.364}.get(fppaths.gaia_release(), 0.364)
REFCOL = (0.79, 0.37)    # reference star (g-r, r-z) used when no color is available
def starlib_file(band):
    return fppaths.static(INSTR, 'starlib', 'starlib-%s.fits' % (('lsst-' if INSTR == 'lsst' else '') + band))
def outfile(kind):
    """File of one product: in the calibration tree with --calib-run, else OUTPREFIX-<kind>.fits."""
    if not a.calib_run: return a.outprefix + '-%s.fits' % kind
    mjd_ = next(iter(CTX['geo'].values()))['mjd'] if INSTR == 'decam' else None
    return fppaths.product(INSTR, a.calib_run, kind, a.expnum, fppaths.night_of(INSTR, a.expnum, mjd_), mkdir=True)
SITE_LON = None       # None: CTIO (default of legacypipe.astrom_corr.hour_angle_bore)
CATBAND = {'g': 'g', 'r': 'r', 'z': 'z'}       # DR11 band that gives a star's brightness in the band of the exposure
if INSTR == 'lsst':
    SITE_LAT = fp_lsst.SITE_LAT; SITE_LON = fp_lsst.SITE_LON; CATBAND = fp_lsst.CATBAND
    LREF = fp_lsst.LREF; LRED = fp_lsst.LRED; MODERR = fp_lsst.MODERR; BWING = fp_lsst.BWING; LAT = fp_lsst.LAT0; LAT5 = fp_lsst.LAT0
def n1_std(lam_nm):
    s2 = (1000. / lam_nm) ** 2
    return (8342.13 + 2406030 / (130 - s2) + 15997 / (38.9 - s2)) * 1e-8
def keys(t):
    aa = -0.5; t = np.abs(t)
    return np.where(t < 1, (aa + 2) * t ** 3 - (aa + 3) * t ** 2 + 1,
                    np.where(t < 2, aa * t ** 3 - 5 * aa * t ** 2 + 8 * aa * t - 4 * aa, 0.))
def half(sid):
    s_ = np.asarray(sid).astype(np.uint64)
    with np.errstate(over='ignore'):
        return ((s_ * np.uint64(11400714819323198485)) >> np.uint64(63)).astype(int)
def hash01(sid):
    """Deterministic pseudo-random number in [0, 1) from an integer id."""
    s_ = np.asarray(sid).astype(np.uint64)
    with np.errstate(over='ignore'):
        return ((s_ * np.uint64(11400714819323198485)) >> np.uint64(40)).astype(np.float64) / 2. ** 24
def held_out(sid):
    h = hash01(sid); return bool((h >= a.fold * a.holdout) and (h < (a.fold + 1) * a.holdout))
def zenith_pa(ha_deg, dec_deg, lat_deg):
    """tan(zenith distance) and parallactic angle (radians, from North through East) at hour angle, declination."""
    h, d, p = np.deg2rad([ha_deg, dec_deg, lat_deg])
    cz = np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)
    return np.sqrt(max(1. - cz ** 2, 0.)) / cz, np.arctan2(np.sin(h), np.tan(p) * np.cos(d) - np.sin(d) * np.cos(h))
def fit_weights(s, m_unit):
    """Weights of the PSF fit: CP inverse variance, with (moderr x flux x unit model)^2 added to the variance."""
    w = 1. / (1. / np.maximum(s['w'], 1e-30) + (CTX['moderr'] * s['f'] * m_unit) ** 2); w[s['w'] <= 0] = 0
    return w
SKYFIT = a.sky_mode == 'fit'
RWI, RWO = [int(v_) for v_ in a.wide_radii.split(',')]     # [pixel] wide local sky: pixels farther than RWI from the star, in a box of half-size RWO
def wide_sky(img, iv, ix, iy):
    """Sky level around a star from a wide region well outside its PSF (10.5 to 21 arcsec): good pixels farther than
    RWI from the star in a box of half-size RWO; clipped median (5 passes at 2.5 sigma, sigma from the median absolute
    deviation), so that other sources in the region drop out.  Returns (level, pixels kept)."""
    H_, W_ = img.shape
    ya, yb = max(iy - RWO, 0), min(iy + RWO + 1, H_); xa, xb = max(ix - RWO, 0), min(ix + RWO + 1, W_)
    yy_, xx_ = np.mgrid[ya:yb, xa:xb]
    m_ = (iv[ya:yb, xa:xb] > 0) & (np.hypot(xx_ - ix, yy_ - iy) > RWI)
    v = img[ya:yb, xa:xb][m_].astype(np.float64)
    if len(v) < 500: return 0., 0
    med = np.median(v)
    for _ in range(5):
        sg = 1.4826 * np.median(np.abs(v - med)); k_ = np.abs(v - med) < 2.5 * sg
        if k_.sum() < 200 or k_.all(): break
        v = v[k_]; med = np.median(v)
    return float(med), len(v)

def fit_flux_sky(d, w, m):
    if not SKYFIT:           # no sky term: the flux alone
        den = np.sum(w * m * m)
        return np.array([np.sum(w * d * m) / den if den > 0 else 0., 0.])
    A = np.vstack([m, np.ones_like(m)]).T * np.sqrt(w)[:, None]
    c, *_ = np.linalg.lstsq(A, d * np.sqrt(w), rcond=None)
    return c
GSA = a.grid_step; RGA = a.grid_half
gax = np.arange(-RGA, RGA + GSA / 2, GSA); NG = len(gax); NP = NG * NG
pix = np.arange(-R, R + 1); PY, PX = np.meshgrid(pix, pix, indexing='ij')
_gy, _gx = np.meshgrid(gax, gax, indexing='ij'); GR = np.hypot(_gx, _gy).ravel()       # [arcsec] radius of each grid node
RCORE = a.r_core
# taper of the small-scale PSF map: 1 inside RCORE - taper, cosine roll-off to 0 at RCORE, 0 outside
TAPER = np.where(GR <= RCORE - a.taper, 1., np.where(GR >= RCORE, 0., 0.5 * (1 + np.cos(np.pi * (GR - (RCORE - a.taper)) / a.taper))))
# normalization aperture: the PSF integrates to 1 within RNORM of the star position.  APW is the weight of each grid node in
# that integral (1 inside, 0 outside, linear across the edge over one grid step); all 1 when the aperture holds the whole grid.
RNORM = a.norm_radius
APW = np.ones(NP) if RNORM <= 0 else np.clip((RNORM - GR) / GSA + 0.5, 0., 1.)

# coarse wing grid: a two-dimensional correction to the analytic wings, the same everywhere in the field.  It takes over
# from the core correction across the core taper (weight 1 - TAPER there) and is tapered to zero at its outer edge.
GSW = 2 * PIX; RGW = 10 * GSW; RWOUT = RGW - 0.04
gaxw = np.arange(-RGW, RGW + GSW / 2, GSW); NGW = len(gaxw); NPW = NGW * NGW
_wy, _wx = np.meshgrid(gaxw, gaxw, indexing='ij'); GRW = np.hypot(_wx, _wy).ravel()
TAPERW = np.where(GRW <= RCORE - a.taper, 0., np.where(GRW >= RCORE, 1., 0.5 * (1 - np.cos(np.pi * (GRW - (RCORE - a.taper)) / a.taper))))
TAPERW = TAPERW * np.where(GRW <= RWOUT - 0.6, 1., np.where(GRW >= RWOUT, 0., 0.5 * (1 + np.cos(np.pi * (GRW - (RWOUT - 0.6)) / 0.6))))
APWW = np.ones(NPW) if RNORM <= 0 else np.clip((RNORM - GRW) / GSW + 0.5, 0., 1.)
CORE_GRID = (GSA, RGA, NG, TAPER); WING_GRID = (GSW, RGW, NGW, TAPERW)

# ---------------- analytic profile spanning core and wings
def ana_profile(r2, prm, sk2=1., deriv=False):
    """Analytic effective PSF at squared radius r2 [arcsec^2], as a fraction of the flux per PIX^2 pixel:
    norm x [(1 - fw) Moffat(fwhm, beta) + fw Moffat(scale aw, index bw)], each Moffat with unit integral over
    the sky.  sk2 scales the core width squared (PSF width versus wavelength).  deriv: also d/d(r2)."""
    fwhm, beta, fw, aw, bw, norm = prm[:6]
    a2 = (fwhm / (2. * np.sqrt(2. ** (1. / beta) - 1.))) ** 2 * sk2; w2 = aw ** 2
    c1 = norm * PIX ** 2 * (1. - fw) * (beta - 1.) / (np.pi * a2); c2 = norm * PIX ** 2 * fw * (bw - 1.) / (np.pi * w2)
    u = 1. + r2 / a2; v = 1. + r2 / w2
    val = c1 * u ** (-beta) + c2 * v ** (-bw)
    if not deriv: return val
    return val, -c1 * beta / a2 * u ** (-beta - 1.) - c2 * bw / w2 * v ** (-bw - 1.)

def ana_enclosed(prm, rad):
    """Integral of the analytic profile, in units of its norm, over the circle of radius rad [arcsec] about the origin
    (the star position; the profile's own center is offset from it by prm[6:8]).  rad <= 0: the whole sky (1)."""
    if rad <= 0: return 1.
    nr, nt = 4000, 96
    rr = (np.arange(nr) + 0.5) * rad / nr; th = (np.arange(nt) + 0.5) * 2. * np.pi / nt
    x = rr[:, None] * np.cos(th)[None, :] - prm[6]; y = rr[:, None] * np.sin(th)[None, :] - prm[7]
    v = ana_profile(x * x + y * y, tuple(prm[:5]) + (1.,) + tuple(prm[6:])) / PIX ** 2
    return float(np.sum(v * rr[:, None]) * (rad / nr) * (2. * np.pi / nt))

def psf_sums(P0, prm, W=None):
    """Integrals of the PSF at the field center (analytic profile prm + correction P0 [+ wing grid W]): within the
    normalization aperture, over the whole sky, and summed over centered boxes of 63 x 63 pixels (the DR11 PSFEx stamp)
    and of the fitted stamp."""
    g0 = TAPER * P0; sc = (GSA / PIX) ** 2; gE = np.tile(gax, NG); gN = np.repeat(gax, NG)
    out = dict(norm=prm[5] * ana_enclosed(prm, RNORM) + np.sum(APW * g0) * sc, sky=prm[5] + g0.sum() * sc)
    for key, nb in (('b63', 63), ('stamp', 2 * a.stamp_radius + 1)):
        xb = (np.arange(nb) - nb // 2) * PIX; Xb, Yb = np.meshgrid(xb, xb); hb = nb * PIX / 2.
        out[key] = ana_profile((Xb - prm[6]) ** 2 + (Yb - prm[7]) ** 2, prm).sum() + np.sum(g0[(np.abs(gE) <= hb) & (np.abs(gN) <= hb)]) * sc
    if W is not None:
        w0 = TAPERW * W; scw = (GSW / PIX) ** 2; wE = np.tile(gaxw, NGW); wN = np.repeat(gaxw, NGW)
        out['norm'] += np.sum(APWW * w0) * scw; out['sky'] += w0.sum() * scw
        for key, nb in (('b63', 63), ('stamp', 2 * a.stamp_radius + 1)):
            hb = nb * PIX / 2.; out[key] += np.sum(w0[(np.abs(wE) <= hb) & (np.abs(wN) <= hb)]) * scw
    return {k: float(v) for k, v in out.items()}

def _lib():
    """The compiled inner loops (fp_render.c, in the library of cpu_one_source.py), or None: then numpy does the same, 20 times slower."""
    if 'clib' not in CTX:
        import ctypes
        from legacypipe.forward import cpu_one_source as c1
        L = c1.LIB; CTX['clib'] = L if L is not None and hasattr(L, 'render_map') else None
        if CTX['clib'] is not None: L.operator_map.restype = ctypes.c_long
        else: print('fp_psf6: no compiled library (python -m legacypipe.forward.cpu_one_source --build); slow numpy loops', flush=True)
    return CTX['clib']

class _Workers(object):
    """Pool for work per star: threads when the compiled loops are there (they run outside Python's lock, and nothing is copied between processes:
    with 20 to 60 GB in the parent, starting processes and returning their results cost more than the work), processes otherwise."""
    def __init__(self, nproc):
        from multiprocessing import get_context; from multiprocessing.pool import ThreadPool
        self.P = ThreadPool(min(nproc, 16)) if _lib() is not None else get_context('fork').Pool(nproc, initializer=_pool_threads, initargs=(nproc,))
    def __enter__(self): return self.P
    def __exit__(self, *x): self.P.terminate()

def _bins(wts, dE, dN):
    wts = np.asarray(wts, float); keep = wts > 0
    return [np.ascontiguousarray(v) for v in (wts[keep], np.asarray(dE, float)[keep], np.asarray(dN, float)[keep])]

def _cargs():
    import ctypes
    return ctypes.c_int, ctypes.c_double, (lambda v: v.ctypes.data_as(ctypes.c_void_p))

def ana_render(fx, fy, J, wts, dE, dN, prm, sk2=None, grad=False):
    """The analytic profile of a star on its stamp: SED-weighted sum over wavelength bins, each displaced by
    (dE, dN); with grad=True also d/d(fx), d/d(fy).  Evaluated at every stamp pixel, so it covers the wings."""
    wts = np.asarray(wts, float); keep = wts > 0
    w_ = wts[keep]; dE_ = np.asarray(dE, float)[keep]; dN_ = np.asarray(dN, float)[keep]
    s2 = 1. if sk2 is None else np.asarray(sk2, float)[keep][:, None]
    ox = (PX - fx).ravel(); oy = (PY - fy).ravel()
    sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy
    L = _lib()
    if L is not None:
        ci, cd, cp = _cargs(); w_, eE, eN = np.ascontiguousarray(w_), dE_ + prm[6], dN_ + prm[7]; fwhm, beta, fw, aw, bw, norm = prm[:6]; q = len(sE)
        a2 = (fwhm / (2. * np.sqrt(2. ** (1. / beta) - 1.))) ** 2 * (np.ones(len(w_)) if sk2 is None else s2.ravel()); c1 = norm * PIX ** 2 * (1. - fw) * (beta - 1.) / (np.pi * a2); c2 = norm * PIX ** 2 * fw * (bw - 1.) / (np.pi * aw ** 2)
        m, gE, gN = np.empty(q), np.empty(q if grad else 1), np.empty(q if grad else 1)
        L.render_ana(ci(q), cp(sE), cp(sN), ci(len(w_)), cp(w_), cp(eE), cp(eN), cp(c1), cp(a2), cd(beta), cd(c2), cd(aw ** 2), cd(bw), ci(int(grad)), cp(m), cp(gE), cp(gN))
        return (m, gE * J[0, 0] + gN * J[1, 0], gE * J[0, 1] + gN * J[1, 1]) if grad else m
    uE = sE[None, :] - dE_[:, None] - prm[6]; uN = sN[None, :] - dN_[:, None] - prm[7]      # prm[6:8]: center offset (E, N)
    r2 = uE ** 2 + uN ** 2
    if not grad:
        return (w_[:, None] * ana_profile(r2, prm, s2)).sum(axis=0)
    val, dv = ana_profile(r2, prm, s2, deriv=True)
    wd = w_[:, None] * dv * (-2.)
    return (w_[:, None] * val).sum(axis=0), (wd * (uE * J[0, 0] + uN * J[1, 0])).sum(axis=0), (wd * (uE * J[0, 1] + uN * J[1, 1])).sum(axis=0)

def star_model(s, var, Pt, fx=None, fy=None, J=None, grad=False):
    """Unit-flux model of a star: analytic profile plus the small-scale PSF map (if Pt is given)."""
    wts, dE, dN = _kernel(s, var)
    fx = s['fx'] if fx is None else fx; fy = s['fy'] if fy is None else fy; J = s['J'] if J is None else J
    A = ana_render(fx, fy, J, wts, dE, dN, CTX['ana'], s.get('sk2'), grad=grad)
    if CTX.get('W') is not None:
        Wm = render(fx, fy, J, wts, dE, dN, CTX['W'], grad=grad, grid=WING_GRID)
        A = (A[0] + Wm[0], A[1] + Wm[1], A[2] + Wm[2]) if grad else A + Wm
    if 'mo' in s: A = (A[0] + s['mo'], A[1], A[2]) if grad else A + s['mo']          # smooth: taken as it is for shifts of a fraction of a pixel
    if Pt is None: return A
    G = render(fx, fy, J, wts, dE, dN, peff(s, pgrid(s, Pt)), grad=grad)
    return (A[0] + G[0], A[1] + G[1], A[2] + G[2]) if grad else A + G

def psf_error(stars, tag, pos='', lo=0., hi=1e9, gmax=99.):
    """Error of the PSF model of this exposure per pixel, as a fraction f of the light of the star in the pixel, from the Gaia stars held out of the fit:
    variance = formal variance + (f x light)^2, f such that the sum over pixels of light x (residual^2 / variance / (1 - leverage) - 1) is zero.  So sky
    pixels and faint stars hardly count, and galaxies not at all.  pos 'free': the position of every star refitted.  lo, hi: only pixels at these distances
    [pixel] from the star.  Stars with 3 x the median chi2 of their magnitude (neighbors) are left out.  Returns (f, stars used, flux-weighted
    share of the pixels beyond 3 sigma with f)."""
    from scipy.optimize import brentq
    ev = [s for s in stars if s['half'] == 1 and s['f'] > 0 and s.get('nmask', 0) == 0 and not s.get('bad', False) and s['gmag_gaia'] < min(gmax, 19.) and ('mod_' + tag) in s and np.all(np.isfinite(s['mod_' + tag]))]
    if len(ev) < 50: return np.nan, len(ev), np.nan
    k_ = np.hypot(PX, PY).ravel() <= 15.; M, V, E, L, R, G = [], [], [], [], [], []
    for s in ev:
        md = s['mod%s_%s' % (pos, tag)].astype(float); sk = s['skyfit_' + tag] if not pos else s['skyfree_' + tag]; m = (md - sk)[k_]; w = s['w'][k_]; ok = w > 0; v = np.where(ok, 1. / np.where(ok, w, 1.), np.inf); wf = np.where(ok, 1. / (v + (.02 * m) ** 2), 0.)
        a_, b_, c_ = np.sum(wf * m * m), np.sum(wf * m), np.sum(wf); dt = max(a_ * c_ - b_ * b_, 1e-300); M.append(m); V.append(v); E.append(np.where(ok, (s['d'] - md)[k_], 0.)); L.append(np.clip(wf * (c_ * m * m - 2 * b_ * m + a_) / dt, 0., .8)); R.append(np.hypot(PX - s['fx'], PY - s['fy']).ravel()[k_]); G.append(s['gmag_gaia'])
    M, V, E, L, R, G = map(np.array, (M, V, E, L, R, G)); c2 = np.mean(np.where(np.isfinite(V), E ** 2 / (V + (.02 * M) ** 2), 0.), 1); b = np.floor(G * 2); good = np.ones(len(G), bool)
    for x in np.unique(b): good[b == x] = c2[b == x] < 3. * np.median(c2[b == x])
    q = np.isfinite(V) & good[:, None] & (M > 0) & (R >= lo) & (R < hi); m, v, e, l = M[q], V[q], E[q] ** 2, 1. - L[q]
    if q.sum() < 300: return np.nan, int(good.sum()), np.nan
    fun = lambda f: np.sum(m * (e / (v + (f * m) ** 2) / l - 1.)); f = 0. if fun(0.) <= 0 else float(brentq(fun, 0., 3., xtol=1e-5)); return f, int(good.sum()), float(np.sum(m[e / (v + (f * m) ** 2) / l > 9.]) / np.sum(m))

def _shape_normal(idx):
    """Normal equations of the coefficients of the shape patterns for stars; flux and sky of the star eliminated."""
    fs, Pt = CTX['shfit']; B = CTX['shraw']; J = len(B); out = []
    for i in idx:
        s = fs[i]; mu = star_model(s, 'chrom', Pt); w = fit_weights(s, mu); A_ = operator(s['fx'], s['fy'], s['J'], *_kernel(s, 'chrom')); D = np.hstack([(A_ @ B.T) * s['f'], (mu * s['f'])[:, None], np.ones((len(mu), 1)) * np.sqrt(np.median(1. / s['w'][s['w'] > 0]))]); r = s['d'] - s['sky'] - s['f'] * mu
        if not np.all(np.isfinite(mu)): out.append((np.full((J, J), np.nan), np.full(J, np.nan))); continue
        G = (D * w[:, None]).T @ D; h = (D * w[:, None]).T @ r; Ai = np.linalg.inv(G[J:, J:] + 1e-9 * np.diag(np.diag(G[J:, J:]))); out.append((G[:J, :J] - G[:J, J:] @ Ai @ G[J:, :J], h[:J] - G[:J, J:] @ Ai @ h[J:]))
    return out

def _shape_at(arg):
    k, nb = arg; S, q, own = CTX['shp']; i = np.array_split(np.arange(len(q)), nb)[k]; return S.at(q[i], own=own[i], block=500) if len(i) else np.zeros((0, len(S.L.T)))

def fit_shape(stars, fitset, Pt):
    """Map of the shape of the PSF in the patterns of fp_shape.py, from what the finished fit leaves at the fitting stars; a fitting star gets the prediction made without itself."""
    from multiprocessing import get_context
    from legacypipe.forward import fp_shape
    ts = time.time(); sg = max(QFWHM, .5) / 2.355; gE = np.tile(gax, NG); gN = np.repeat(gax, NG); tf = lambda r: np.where(r <= RCORE - a.taper, 1., np.where(r >= RCORE, 0., .5 * (1. + np.cos(np.pi * (r - RCORE + a.taper) / a.taper))))
    K = fp_shape.constraint(sg, tf, 1.2 * RCORE); CTX['shraw'] = K @ fp_shape.hermite(gE, gN, sg); fs = [s for s in fitset if s['f'] > 0 and not s.get('clipped', False) and not s.get('bad', False)]; CTX['shfit'] = (fs, Pt)
    chunks = [c for c in np.array_split(np.arange(len(fs)), 4 * a.nproc) if len(c)]
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P: res = P.map(_shape_normal, chunks)
    M = np.array([m_ for r_ in res for m_, _ in r_]); v = np.array([v_ for r_ in res for _, v_ in r_]); xy = np.array([[s['xi'], s['eta']] for s in fs]) * 60.; S = fp_shape.Shape(xy, M, v); row = {id(s): k for k, s in enumerate(fs)}
    CTX['shbasis'] = S.L.T @ CTX['shraw']; half = fp_lsst.FP_HALF_ARCMIN if INSTR == 'lsst' else 69; check_grid(stars, half); ax = np.arange(-half, half + 1.); X, Y = np.meshgrid(ax, ax); near = S.tree.query(np.c_[X.ravel(), Y.ravel()])[0] < 15.; img = np.zeros((X.size, len(S.L.T)))
    qs = np.c_[X.ravel(), Y.ravel()][near]; CTX['shp'] = (S, np.concatenate([qs, xy]), np.r_[np.full(len(qs), -1), np.arange(len(fs))]); nb = 4 * a.nproc
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P: c = np.concatenate(P.map(_shape_at, [(k, nb) for k in range(nb)], chunksize=1))
    img[near] = c[:len(qs)]; c = c[len(qs):]; img = img.T.reshape(-1, *X.shape); CTX['shape_image'] = (img, 1., half)
    for k, s in enumerate(fs): s['csh'] = c[k]
    oth = [s for s in stars if id(s) not in row]; co = np.array([[s['eta'] * 60. + half, s['xi'] * 60. + half] for s in oth]).T; val = np.array([map_coordinates(p, co, order=1, mode='nearest') for p in img]).T
    for s, u in zip(oth, val): s['csh'] = u
    print('map of the PSF shape in %d patterns from %d stars; rms of the coefficients over the stars (1: that of the stars themselves): %s (%.0f s)' % (len(S.L.T), len(fs), ' '.join('%.2f' % x for x in val.std(0)[:8]), time.time() - ts), flush=True)

def pgrid(s, Pt):
    """Small-scale PSF map at the star: the focal-plane polynomial, plus the star's per-CCD map if one is set (--ccd-map)."""
    g_ = s['ft'] @ Pt
    if 'Pc' in s: g_ = g_ + s['Pc']
    sg_ = sgrid(s)
    return g_ if sg_ is None else g_ + sg_

def sgrid(s):
    """Fixed additions to the small-scale PSF map at the star, each a set of moments times derivatives of the PSF (bases
    set per fit stage by set_static_basis): the static per-CCD term (--ccd-static; s['cs'] times the exposure amplitude),
    the smooth moment map of the exposure (s['cm']), and the PSF width versus wavelength (s['cb'] times beta)."""
    g_ = _sgrid3(s)
    if 'csh' in s: h_ = s['csh'] @ CTX['shbasis']; g_ = h_ if g_ is None else g_ + h_
    return g_

def _sgrid3(s):
    if CTX.get('sbasis') is None: return None
    m3 = None
    if 'cs' in s and CTX.get('sstat', 0.): m3 = CTX['sstat'] * s['cs']
    if 'cm' in s: m3 = s['cm'] if m3 is None else m3 + s['cm']
    bw = CTX.get('beta_w', 0.) if 'cb' in s else 0.
    if bw:
        b3 = bw * s['cb'][0] * np.array([1., 1., 0.]); m3 = b3 if m3 is None else m3 + b3
    if m3 is None: return None
    g = m3 @ CTX['sbasis']
    if bw: g = g + bw * (s['cb'][1:] @ CTX['tbasis'])
    return g

def bpattern(s):
    """Derivative with respect to beta of the star's addition to the map (PSF width versus wavelength)."""
    return s['cb'][0] * (CTX['sbasis'][0] + CTX['sbasis'][1]) + s['cb'][1:] @ CTX['tbasis']

def set_static_basis(Pt):
    """Second derivatives of the field-center PSF (analytic profile plus the current map) on the map grid: rows
    Pxx/2, Pyy/2, Pxy with x = East, y = North [per arcsec^2]."""
    prm = CTX['ana']; gE = np.tile(gax, NG); gN = np.repeat(gax, NG)
    P = ana_profile((gE - prm[6]) ** 2 + (gN - prm[7]) ** 2, prm)
    if Pt is not None: P = P + TAPER * Pt[0]
    P = P.reshape(NG, NG); Py, Px = np.gradient(P, GSA); Pyy, _ = np.gradient(Py, GSA); Pxy, Pxx = np.gradient(Px, GSA)
    CTX['sbasis'] = np.array([Pxx.ravel() / 2., Pyy.ravel() / 2., Pxy.ravel()])
    # gradient (E, N) of the Laplacian term Pxx/2 + Pyy/2 [per arcsec^3]: the lopsided part of a broadening that changes along the spectrum
    Ly, Lx = np.gradient(Pxx / 2. + Pyy / 2., GSA); CTX['tbasis'] = np.array([Lx.ravel(), Ly.ravel()])

def outer_window(r):
    """The fixed outer light comes in where the small-scale PSF map goes out."""
    return np.where(r <= RCORE - a.taper, 0., np.where(r >= RCORE, 1., 0.5 * (1 - np.cos(np.pi * (r - (RCORE - a.taper)) / a.taper))))

def _outer_density(idx):
    """Per star: pixels, light per unit flux, window, squared distance [arcsec^2] and field factor of the fixed outer light."""
    from legacypipe.forward import fp_outer
    from legacypipe.forward.fp_outer_stamps import up_pa
    stars, O, fw, be, q0, G = CTX['odens']; out = []
    for i in idx:
        s = stars[i]; ox = (PX - s['fx']).ravel(); oy = (PY - s['fy']).ravel(); J = s['J']; E = J[0, 0] * ox + J[0, 1] * oy; N = J[1, 0] * ox + J[1, 1] * oy; w = outer_window(np.hypot(E, N)); k = np.flatnonzero(w > 0)
        tt = fp_outer.field_tel(s['xi'], s['eta'], q0); fac = O.field_factor(np.hypot(*tt), s['ccd']) if O.fldr is None and O.colr is None else O.factor(np.hypot(E[k], N[k]), np.hypot(*tt), s['ccd'], s.get('bprp'))      # as fprender.outer_static
        m0 = w[k] * PIX ** 2 * O.density(E[k], N[k], up_pa(s['ra'], s['dec'], (G['rb'], G['db']), q0), fw, be, ox[k], oy[k], s['ccd'], tt, fac, True, (s['wk'], s['lk']) if O.sil is not None else None, s.get('bprp'))
        out.append((k.astype(np.int32), m0.astype(np.float32), w[k].astype(np.float32), (E[k] ** 2 + N[k] ** 2).astype(np.float32), fac.astype(np.float32) if np.ndim(fac) else fac))
    return out

def set_outer(stars):
    """s['mo']: the fixed outer light (fp_outer.py) of every star on its stamp, per unit flux, with the present core profile across the spikes;
    CTX['oenc']: its integral within the normalization aperture.  Not scaled by anything in the fit."""
    O = CTX.get('outer')
    if O is None: return
    from legacypipe.forward import fp_outer
    from legacypipe.forward.fp_outer_stamps import up_pa
    fw, be = (max(QFWHM, 0.5), 3.5) if CTX.get('ana') is None else CTX['ana'][:2]; G = next(iter(CTX['geo'].values())); q0 = CTX['outq0'] = fp_outer.boresight_up(G["ha_b"], G["db"], G["zlat"])
    an_ = CTX.get('ana')
    def wing_(r2):                      # analytic profile per pixel
        f_, b_, w_, aw_, bw_, n_ = an_[:6]; a2_ = (f_ / 2. / np.sqrt(2. ** (1. / b_) - 1.)) ** 2
        return n_ * PIX ** 2 * ((1. - w_) * (b_ - 1.) / (np.pi * a2_) * (1. + r2 / a2_) ** (-b_) + w_ * (bw_ - 1.) / (np.pi * aw_ ** 2) * (1. + r2 / aw_ ** 2) ** (-bw_))
    # the slow part (density) depends on the position and the core profile only: kept until one of them changes
    key_ = lambda s: (s['fx'], s['fy'], fw, be, q0, tuple(np.ravel(s['J'])), getattr(O, 'spk', None), getattr(O, 'exp', None))
    todo = [i for i, s in enumerate(stars) if s.get('_mo0') is None or s['_mo0'][0] != key_(s)]
    if todo:
        CTX['odens'] = (stars, O, fw, be, q0, G); np_ = min(a.nproc, len(todo) // 100)
        if np_ > 1:
            from multiprocessing import get_context
            ch_ = np.array_split(np.array(todo), 8 * np_)
            with get_context('fork').Pool(np_, initializer=_pool_threads, initargs=(np_,)) as P:
                for idx, res in zip(ch_, P.imap(_outer_density, ch_)):
                    for i, r_ in zip(idx, res): stars[i]['_mo0'] = (key_(stars[i]),) + r_
        else:
            for i, r_ in zip(todo, _outer_density(todo)): stars[i]['_mo0'] = (key_(stars[i]),) + r_
    for s in stars:
        _, k, v, wk_, r2_, fac = s['_mo0']
        if CTX.get('oedge'): x_ = 16. / r2_; v = v + wk_ * CTX['oedge'] * (x_ * x_ * x_ * np.sqrt(x_))
        if an_ is not None and np.any(fac != 1.): v = v + wk_ * (fac - 1.) * wing_(r2_)
        m = np.zeros(PX.size, np.float32); m[k] = v; s['mo'] = m
    if an_ is not None: CTX['fw_outer'] = an_[2]
    CTX['ed_outer'] = CTX.get('oedge', 0.)
    x = np.arange(-RNORM, RNORM + 1e-6, 0.05); X, Y = np.meshgrid(x, x); r = np.hypot(X, Y); k = (r <= RNORM) & (r > RCORE - a.taper); t = [None] if not O.polar else [next(c for c, v in O.type.items() if v == ty) for ty in O.polar]
    CTX['oenc'] = float(np.mean([np.sum(outer_window(r[k]) * O.density(X[k], Y[k], 0., fw, be, X[k], Y[k], c_)) * 0.05 ** 2 for c_ in t]))
    CTX['oenc'] += CTX.get('oedge', 0.) / PIX ** 2 * float(np.sum(outer_window(r[k]) * (r[k] ** 2 / 16.) ** -3.5) * 0.05 ** 2)
    print('fixed outer light (%s): %.2f%% of the flux within %.1f arcsec; telescope up at position angle %.2f deg' % (os.path.basename(O.fn), 100 * CTX['oenc'], RNORM, q0), flush=True)

def unit_model(s, Pt):
    """The same from the star's stored analytic image and sparse operator (inside a fit stage)."""
    m = s['ma'] + s['mw'] if 'mw' in s else s['ma']        # analytic profile (+ wing correction)
    if 'mo' in s: m = m + s['mo']                          # fixed outer light
    return m if Pt is None else m + s['A'] @ pgrid(s, Pt)

def fit_analytic(fit_gaia, band):
    """Fit the analytic profile (core FWHM and beta; wing fraction and scale, with the wing index fixed per band from
    bright-star profiles, since stamps of this size cannot separate a shallow wing from the sky; a center offset) to the
    brightest fitting Gaia stars, each with its own flux and sky.  The result stays fixed while the gridded
    correction is fitted."""
    from scipy.optimize import least_squares
    ta = time.time()
    sel = sorted(fit_gaia, key=lambda s: s['g'])[:400]
    W = []
    for s in sel:
        # weights for this first fit: 5% of the star's own signal added to the noise, so that the brightest pixels do
        # not dominate before there is a model (no PSFEx model is used: the fit takes nothing from PSFEx)
        w = 1. / (1. / np.maximum(s['w'], 1e-30) + (0.05 * np.maximum(s['d'], 0.)) ** 2); w[s['w'] <= 0] = 0
        W.append(w)
    bw = BWING[band]; ring = None; WP = CTX.get('wingprof')
    if a.ana_rings > 0 and WP is not None:          # the light of the bright stars outside the small-scale map, with a free constant
        q_ = np.asarray(WP['R'], float) > RCORE + 0.1; ring = (np.asarray(WP['R'], float)[q_] ** 2, np.asarray(WP['V'], float)[q_] - (0. if CTX.get('hprior') is None else PIX ** 2 * CTX['outer'].exposure_light(np.asarray(WP['R'], float)[q_])), np.asarray(WP['E'], float)[q_], np.sqrt(a.ana_rings * sum(int((w > 0).sum()) for w in W) / q_.sum()))
    def resid(x):
        prm = (x[0], x[1], x[2], x[3], bw, 1., x[4], x[5])
        out = []
        for s, w in zip(sel, W):
            m = ana_render(s['fx'], s['fy'], s['J'], s['wk'], s['dE'], s['dN'], prm)
            if 'mo' in s: m = m + s['mo']
            c = fit_flux_sky(s['d'], w, m)
            out.append(np.sqrt(w) * (s['d'] - c[0] * m - c[1]))
        if ring is not None:
            r2, y, e, wt = ring; a2 = (x[0] / (2. * np.sqrt(2. ** (1. / x[1]) - 1.))) ** 2; en = (1 - x[2]) * (1 - (1 + RNORM ** 2 / a2) ** (1 - x[1])) + x[2] * (1 - (1 + RNORM ** 2 / x[3] ** 2) ** (1 - bw))
            m = (1. - CTX.get('oenc', 0.)) / en * PIX ** 2 * ((1 - x[2]) * (x[1] - 1) / (np.pi * a2) * (1 + r2 / a2) ** -x[1] + x[2] * (bw - 1) / (np.pi * x[3] ** 2) * (1 + r2 / x[3] ** 2) ** -bw)
            q = (y - m) / e; c = np.sum(q / e) / np.sum(1. / e ** 2); out.append(wt * (q - c / e)); out.append(np.array([wt * np.sqrt(len(y)) * (x[3] / x[0] - 0.9) / 0.05]))
        return np.concatenate(out)
    res = least_squares(resid, [1.0, 3.0, 0.1, 2.0, 0., 0.], bounds=([0.35, 1.5, 0., 0.6, -0.3, -0.3], [4., 8., 0.6, 12., 0.3, 0.3]),
                        x_scale=[0.3, 1., 0.05, 1., 0.02, 0.02], max_nfev=50)
    x = res.x; CTX['ana'] = (float(x[0]), float(x[1]), float(x[2]), float(x[3]), bw, 1., float(x[4]), float(x[5]))
    npx = sum(int(np.sum(w > 0)) for w in W)
    r_ = np.array([2.6, 4.0]); enc = []
    for rr_ in r_:      # fraction of the light beyond rr_ (analytic integrals of the two Moffat profiles)
        a2 = (x[0] / (2. * np.sqrt(2. ** (1. / x[1]) - 1.))) ** 2
        enc.append((1 - x[2]) * (1 + rr_ ** 2 / a2) ** (1 - x[1]) + x[2] * (1 + rr_ ** 2 / x[3] ** 2) ** (1 - bw))
    print('analytic profile from %i stars: core FWHM %.3f arcsec, beta %.2f; wing fraction %.3f, scale %.2f arcsec, index %.2f (fixed); '
          'center E %+.1f N %+.1f mas; reduced chi2 %.2f; light beyond 2.6 arcsec %.1f%%, beyond 4 arcsec %.1f%%  (%.0f s)' %
          (len(sel), x[0], x[1], x[2], x[3], bw, 1e3 * x[4], 1e3 * x[5], np.sum(res.fun ** 2) / max(npx - 2 * len(sel) - 6, 1), 100 * enc[0], 100 * enc[1], time.time() - ta), flush=True)

def reg_ridge(t):
    """Prior on the small-scale PSF map of spatial term t, as a ridge per node [1 / PSF units^2]: Gaussian of width
    s x A(r) (A the analytic profile), with s = --reg-mean for the mean PSF and --reg-var for the terms describing
    its variation over the focal plane; released inside r_t = --reg-rt x FWHM as (1 + (r_t / r)^6).  It is in
    absolute units, so it matters where bright stars are few and fades where they are many."""
    s_ = a.reg_mean if t == 0 else a.reg_var
    if s_ is None: return np.zeros(NP)
    prm = CTX['ana']; rt = a.reg_rt * prm[0]
    sig2 = (s_ * ana_profile(GR ** 2, prm)) ** 2 * (1. + (rt / np.maximum(GR, 1e-3)) ** 6)
    return 1. / sig2

def fp_terms(xi, eta, deg):
    u, v = xi / 1.1, eta / 1.1
    return np.array([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)])
NT = len(fp_terms(0., 0., a.deg))

def operator(fx, fy, J, wts, dE, dN, grid=None):
    """sparse (n*n, NP): unit-flux star at stamp center + (fx, fy) pixels; sky-frame grid (the core correction by
    default, or grid = WING_GRID).  Vectorised over wavelength bins and the 4x4 Keys taps."""
    GSA, RGA, NG, TAPER = CORE_GRID if grid is None else grid; NP = NG * NG
    wts = np.asarray(wts, float); keep = wts > 0
    wts = wts[keep]; dE = np.asarray(dE, float)[keep]; dN = np.asarray(dN, float)[keep]
    ox = (PX - fx).ravel(); oy = (PY - fy).ravel()
    sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy      # arcsec
    L = _lib()
    if L is not None:
        ci, cd, cp = _cargs(); w_, eE, eN = _bins(wts, dE, dN); q = len(sE); cap = 16 * q * len(w_); ptr = np.empty(q + 1, np.int32); col = np.empty(cap, np.int32); val = np.empty(cap); T_ = np.ascontiguousarray(TAPER, float)
        import ctypes
        nz = L.operator_map(ci(q), cp(sE), cp(sN), ci(len(w_)), cp(w_), cp(eE), cp(eN), cd(GSA), cd(RGA), ci(NG), cp(T_), ctypes.c_long(cap), cp(ptr), cp(col), cp(val), cp(np.zeros(NP)))
        assert nz >= 0
        return sp.csr_matrix((val[:nz].copy(), col[:nz].copy(), ptr), shape=(n * n, NP))
    gx = (sE[None, :] - dE[:, None] + RGA) / GSA; gy = (sN[None, :] - dN[:, None] + RGA) / GSA
    q = np.arange(-1, 3)
    jx = np.floor(gx).astype(int)[..., None] + q; jy = np.floor(gy).astype(int)[..., None] + q
    wx = keys(gx[..., None] - jx); wy = keys(gy[..., None] - jy)
    cols = jy[..., :, None] * NG + jx[..., None, :]
    vals = wts[:, None, None, None] * wy[..., :, None] * wx[..., None, :] * TAPER[np.clip(cols, 0, NP - 1)]
    ok = ((jy >= 0) & (jy < NG))[..., :, None] & ((jx >= 0) & (jx < NG))[..., None, :] & (vals != 0)
    rows = np.broadcast_to(np.arange(n * n)[None, :, None, None], vals.shape)
    return sp.csr_matrix((vals[ok], (rows[ok], cols[ok])), shape=(n * n, NP))

HK = 6; NK = 2 * HK + 1       # coarse optical kernel: 13x13 grid cells (+-0.79")
_jy, _jx = np.divmod(np.arange(NP), NG)
_cv = []
for _a in range(-HK, HK + 1):
    for _b in range(-HK, HK + 1):
        _my, _mx = _jy - _a, _jx - _b
        _ok = (_my >= 0) & (_my < NG) & (_mx >= 0) & (_mx < NG)
        _cv.append((np.flatnonzero(_ok), (_my * NG + _mx)[_ok], np.full(_ok.sum(), (_a + HK) * NK + (_b + HK))))
CV_R = np.concatenate([c[0] for c in _cv]); CV_C = np.concatenate([c[1] for c in _cv]); CV_K = np.concatenate([c[2] for c in _cv])
def conv_matrix(Kc):
    """sparse (NP, NP): (Cv @ P)[j] = sum_m Kc[j - m] P[m], i.e. the grid PSF convolved with the kernel."""
    return sp.csr_matrix((Kc.ravel()[CV_K], (CV_R, CV_C)), shape=(NP, NP))
def conv_grid(P, Kc):
    from scipy.signal import convolve2d
    return convolve2d(P.reshape(NG, NG), Kc, mode='same').ravel()
def width_kernel(wk, lk, band):
    """Photon-weighted sum over SED bins of pixel-integrated Gaussians of variance
    sig_atm^2 ((lam_k/lam_red)^(-2 beta) - 1) on the coarse sky grid (unit sum): the broadening of a
    bin at lam_k relative to the PSF at the red end of the band."""
    sa2 = CTX['sig_atm'] ** 2
    e = (np.arange(NK + 1) - HK - 0.5) * GSA
    from scipy.special import erf
    K = np.zeros((NK, NK))
    for w, l in zip(wk, lk):
        if w <= 0: continue
        v = max(sa2 * ((l / LRED[band]) ** (-2 * a.beta) - 1.), 1e-8)
        c = 0.5 * np.diff(erf(e / np.sqrt(2 * v)))
        K += w * np.outer(c, c)
    return K / K.sum()

def set_width_kernels(stars, band):
    """PSF width versus wavelength (--beta): the atmospheric width is that of the fitted analytic core (pixel box
    variance removed; the optics are left in, a small overestimate).  Each wavelength bin's analytic core is
    dilated by (lambda / lambda_red)^(-beta); the small-scale PSF map gets the photon-weighted Gaussian broadening."""
    sig = CTX['ana'][0] / 2.3548
    CTX['sig_atm'] = float(np.sqrt(max(sig ** 2 - PIX ** 2 / 12., 1e-4)))
    from scipy.signal import convolve2d
    for s in stars:
        s['sk2'] = (psf_lam(s['lk'], LREF[band]) / LRED[band]) ** (-2. * a.beta)
        Kw = width_kernel(s['wk'], psf_lam(s['lk'], LREF[band]), band)
        if s.get('Kopt0') is None: s['Kopt'] = Kw
        else:
            K_ = convolve2d(s['Kopt0'], Kw, mode='same'); s['Kopt'] = K_ / K_.sum()
    print('width versus wavelength: sigma_atm %.3f arcsec from the analytic core, beta %.2f' % (CTX['sig_atm'], a.beta), flush=True)

def peff(s, P):
    return P if s.get('Kopt') is None else conv_grid(P, s['Kopt'])

def lateral_raytrace(rf, lk):
    """Radial lateral color (mas) of each wavelength bin from the ray-traced centroids, relative to the chief ray
    at the band reference wavelength; linear interpolation in field radius and wavelength.  The table is not valid
    at the last radii (rays vignetted), so the radius is held at the last valid row."""
    O = CTX['optics']; rad = O['radii']; nv = O['nvalid']
    t = np.clip(rf / (rad[1] - rad[0]), 0, nv - 1.000001); i = int(t); t -= i
    cen = (1 - t) * O['centroid'][i, :, 0] + t * O['centroid'][i + 1, :, 0]
    return np.interp(lk, O['lams'], cen) * 1000.

def optics_for_star(rf, xi, eta, wk, lk):
    """From the batoid table: per-bin radial lateral color (mas, relative to the band reference
    wavelength's chief ray) and the photon-weighted, per-bin re-centerd optical PSF, rotated to the
    star's position angle and deposited on the coarse sky grid (cloud-in-cell), normalized to unit sum."""
    O = CTX['optics']; rad = O['radii']; lams = O['lams']; os_ = float(O['pixscale'])
    ir = int(np.clip(np.round(rf / (rad[1] - rad[0])), 0, O['nvalid'] - 1))     # nearest valid radius for the images
    cen = O['centroid'][ir]                    # (nlam, 2) arcsec
    latr = lateral_raytrace(rf, lk)
    hw = O['images'].shape[-1] // 2
    yy, xx = (np.mgrid[-hw:hw + 1, -hw:hw + 1] * os_)
    img = np.zeros((2 * hw + 1, 2 * hw + 1))
    for w, l in zip(wk, lk):
        if w <= 0: continue
        j = np.clip(np.searchsorted(lams, l) - 1, 0, len(lams) - 2); t = np.clip((l - lams[j]) / (lams[j + 1] - lams[j]), 0, 1)
        im = (1 - t) * O['images'][ir, j] + t * O['images'][ir, j + 1]
        c = (1 - t) * cen[j] + t * cen[j + 1]
        img += w * ndshift(im.astype(np.float64), (-c[1] / os_, -c[0] / os_), order=1, mode='constant')
    ux, uy = (xi / rf, eta / rf) if rf > 0 else (1., 0.)
    E = xx * ux - yy * uy; N = xx * uy + yy * ux      # table x radial, y tangential -> sky E, N
    E = E * a.optics_scale; N = N * a.optics_scale
    if a.optics_point:
        # inverse rotation: coarse-grid sky point (E, N) -> table frame (x radial, y tangential)
        from scipy.ndimage import map_coordinates
        gE = (np.arange(NK) - HK) * GSA / max(a.optics_scale, 1e-6)
        EE, NN = np.meshgrid(gE, gE)
        xt = EE * ux + NN * uy; yt = -EE * uy + NN * ux
        Kc = map_coordinates(img, [yt / os_ + hw, xt / os_ + hw], order=1, mode='constant')
        Kc = np.maximum(Kc, 0); Kc /= Kc.sum()
        return latr, Kc
    fx = E / GSA + HK; fy = N / GSA + HK
    i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int); tx = fx - i0; ty = fy - j0
    Kc = np.zeros((NK, NK))
    for di, wx in ((0, 1 - tx), (1, tx)):
        for dj, wy in ((0, 1 - ty), (1, ty)):
            ii = i0 + di; jj = j0 + dj; ok = (ii >= 0) & (ii < NK) & (jj >= 0) & (jj < NK)
            np.add.at(Kc, (jj[ok], ii[ok]), (img * wx * wy)[ok])
    Kc /= Kc.sum()
    return latr, Kc

def dkeys(t):
    aa = -0.5; at = np.abs(t); sg = np.sign(t)
    return sg * np.where(at < 1, 3 * (aa + 2) * at ** 2 - 2 * (aa + 3) * at,
                         np.where(at < 2, 3 * aa * at ** 2 - 10 * aa * at + 8 * aa, 0.))

def render(fx, fy, J, wts, dE, dN, P, grad=False, grid=None):
    """Same model as operator(...) @ P, evaluated directly (no sparse matrix), vectorised over
    wavelength bins and the 4x4 Keys taps; with grad=True also d(model)/d(fx), d(model)/d(fy).
    P is a small-scale PSF map (core by default, or grid = WING_GRID); its taper is applied here, as in operator()."""
    GSA, RGA, NG, TAPER = CORE_GRID if grid is None else grid
    P2 = (P * TAPER).reshape(NG, NG)
    wts = np.asarray(wts, float); keep = wts > 0
    wts = wts[keep]; dE = np.asarray(dE, float)[keep]; dN = np.asarray(dN, float)[keep]
    ox = (PX - fx).ravel(); oy = (PY - fy).ravel()
    sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy
    L = _lib()
    if L is not None:
        ci, cd, cp = _cargs(); w_, eE, eN = _bins(wts, dE, dN); q = len(sE); P2 = np.ascontiguousarray(P2, float); m, gX, gY = np.empty(q), np.empty(q if grad else 1), np.empty(q if grad else 1)
        L.render_map(ci(q), cp(sE), cp(sN), ci(len(w_)), cp(w_), cp(eE), cp(eN), cd(GSA), cd(RGA), ci(NG), cp(P2), ci(int(grad)), cp(m), cp(gX), cp(gY))
        return (m, -(gX * J[0, 0] + gY * J[1, 0]) / GSA, -(gX * J[0, 1] + gY * J[1, 1]) / GSA) if grad else m
    gx = (sE[None, :] - dE[:, None] + RGA) / GSA; gy = (sN[None, :] - dN[:, None] + RGA) / GSA   # (K, npix)
    q = np.arange(-1, 3)
    jx = np.floor(gx).astype(int)[..., None] + q; jy = np.floor(gy).astype(int)[..., None] + q   # (K, npix, 4)
    tx = gx[..., None] - jx; ty = gy[..., None] - jy
    okx = (jx >= 0) & (jx < NG); oky = (jy >= 0) & (jy < NG)
    Pv = P2[np.clip(jy, 0, NG - 1)[..., :, None], np.clip(jx, 0, NG - 1)[..., None, :]]          # (K, npix, 4y, 4x)
    Pv = Pv * (oky[..., :, None] & okx[..., None, :]) * wts[:, None, None, None]
    wx = keys(tx); wy = keys(ty)
    m = np.einsum('kpyx,kpy,kpx->p', Pv, wy, wx)
    if not grad:
        return m
    gX = np.einsum('kpyx,kpy,kpx->p', Pv, wy, dkeys(tx)); gY = np.einsum('kpyx,kpy,kpx->p', Pv, dkeys(ty), wx)
    mx = -(gX * J[0, 0] + gY * J[1, 0]) / GSA; my = -(gX * J[0, 1] + gY * J[1, 1]) / GSA
    return m, mx, my

_Iw = sp.identity(NGW, format='csr'); _Dw = sp.diags([1., -2., 1.], [-1, 0, 1], shape=(NGW, NGW), format='csr')
REGW = (sp.kron(_Iw, _Dw).T @ sp.kron(_Iw, _Dw) + sp.kron(_Dw, _Iw).T @ sp.kron(_Dw, _Iw)).toarray()
I = sp.identity(NG, format='csr'); Dm = sp.diags([1., -2., 1.], [-1, 0, 1], shape=(NG, NG), format='csr')
REG = (sp.kron(I, Dm).T @ sp.kron(I, Dm) + sp.kron(Dm, I).T @ sp.kron(Dm, I)).toarray()

CTX = {}

def read_model_catalog(survey, bounds, catdir, band):
    """DR11 Tractor catalog rows (brick_primary, positive flux in the band) over the exposure footprint, with the columns
    needed to render their models in one band."""
    from astrometry.util.fits import fits_table, merge_tables
    r0, r1, d0, d1 = bounds.radec_bounds(); bricks = survey.get_bricks_readonly()
    if r1 - r0 > 180: I = np.flatnonzero((bricks.dec2 >= d0) & (bricks.dec1 <= d1))
    else: I = np.flatnonzero((bricks.dec2 >= d0) & (bricks.dec1 <= d1) & (bricks.ra2 >= r0) & (bricks.ra1 <= r1))
    cols = ['ra', 'dec', 'type', 'ref_cat', 'ref_id', 'brick_primary', 'flux_' + band, 'shape_r', 'shape_e1', 'shape_e2', 'sersic',
            'pmra', 'pmdec', 'parallax', 'ref_epoch']
    TT = []
    for name in bricks.brickname[I]:
        fn = os.path.join(catdir, name[:3], 'tractor-%s.fits' % name)
        if not os.path.exists(fn): continue
        T = fits_table(fn, columns=cols); T.cut(T.brick_primary); TT.append(T)
    T = merge_tables(TT, columns='fillzero')
    T.type = np.array([t.strip() for t in T.type]); T.ref_cat = np.array([t.strip() for t in T.ref_cat])
    f = T.get('flux_' + band)
    T.cut((T.type != 'DUP') & np.isfinite(f) & (f > 0) & np.isfinite(T.ra) & np.isfinite(T.dec))
    for c in ('shape_r', 'shape_e1', 'shape_e2', 'pmra', 'pmdec', 'parallax'):
        T.set(c, np.nan_to_num(T.get(c)).astype(np.float32))
    sersic = np.nan_to_num(T.sersic); sersic[(T.type == 'SER') & ~(sersic > 0)] = 1.; T.sersic = sersic.astype(np.float32)
    return T

SUBMARG = 35; SUBRMAX = 30.     # [pixel] margin around the CCD for sources to render; [arcsec] larger galaxies are left in the image
def neighbor_models(tim, im, wcs, mjd, band, H, W):
    """Model image of the DR11 Tractor sources on one CCD (all types; Gaia stars moved to the exposure epoch), rendered
    with the DR11 PSFEx model normalized as it was when the catalog fluxes were measured.  Returns (model image, tractor
    object, sources, their pixel x, y, Gaia source ids (0 if none)); tim.psf is left set to the PSF used for the models."""
    from legacypipe.survey import radec_at_mjd
    from legacypipe.catalog import read_fits_catalog
    from tractor import Tractor
    M = CTX['mcat']
    rc, dc = wcs.pixelxy2radec(np.array([1., W, 1., W, W / 2.]), np.array([1., 1., H, H, H / 2.]))[-2:]
    cosd = np.cos(np.deg2rad(dc[4])); dra = ((M.ra - rc[4] + 180.) % 360. - 180.) * cosd
    hr = np.max(np.abs(((rc[:4] - rc[4] + 180.) % 360. - 180.) * cosd)) + 0.01; hd = np.max(np.abs(dc[:4] - dc[4])) + 0.01
    near = np.flatnonzero((np.abs(dra) < hr) & (np.abs(M.dec - dc[4]) < hd))
    T = M[near]
    ra, dec = T.ra.copy(), T.dec.copy()
    pm = np.flatnonzero((T.ref_cat == 'G3') & ((T.pmra != 0) | (T.pmdec != 0)) & (T.ref_epoch > 0))
    if len(pm):
        ra[pm], dec[pm] = radec_at_mjd(T.ra[pm], T.dec[pm], T.ref_epoch[pm].astype(float), T.pmra[pm].astype(float), T.pmdec[pm].astype(float),
                                       T.parallax[pm].astype(float), mjd)
    _, px, py = wcs.radec2pixelxy(ra, dec); px = px - 1.; py = py - 1.
    k = np.flatnonzero((px > -SUBMARG) & (px < W + SUBMARG) & (py > -SUBMARG) & (py < H + SUBMARG) & ~(T.shape_r > SUBRMAX))
    T = T[k]; T.ra = ra[k]; T.dec = dec[k]
    srcs = read_fits_catalog(T, hdr={}, bands=[band])
    tim.psf = im.read_psf_model(tim.x0, tim.y0, pixPsf=True, hybridPsf=True, normalizePsf=True, psf_sigma=tim.psf_sigma, w=W, h=H)
    tr = Tractor([tim], srcs)
    mod = tr.getModelImage(0, sky=False)
    gid = np.where(T.ref_cat == 'G3', T.ref_id, 0).astype(np.int64)
    return mod, tr, srcs, px[k], py[k], gid

def self_stamp(tr, tim, src, ix, iy):
    """The model of one source on the stamp centered at pixel (ix, iy), exactly as it entered the model image."""
    out = np.zeros((n, n)); p = tr.getModelPatch(tim, src)
    if p is None: return out
    ph, pw = p.patch.shape
    xa, xb = max(p.x0, ix - R), min(p.x0 + pw, ix + R + 1); ya, yb = max(p.y0, iy - R), min(p.y0 + ph, iy + R + 1)
    if xb > xa and yb > ya:
        out[ya - (iy - R):yb - (iy - R), xa - (ix - R):xb - (ix - R)] = p.patch[ya - p.y0:yb - p.y0, xa - p.x0:xb - p.x0]
    return out

def static_shift(ccdname, band, x, y):
    """Static astrometric offset [pixel] (x, y) at 0-based CCD pixel positions x, y: bilinear interpolation of the binned
    map of this CCD and band (bin i covers pixels BINNING*i .. BINNING*(i+1)-1).  Zero if the file has no such HDU."""
    from scipy.ndimage import map_coordinates
    try:
        with fitsio.FITS(a.static_map) as F:
            hdu = F['%s-%s' % (ccdname, band)]; M = hdu.read(); b = float(hdu.read_header().get('BINNING', 16))
    except Exception as ex:
        print('static map: nothing for %s-%s (%s); no offsets applied' % (ccdname, band, repr(ex)[:80]), flush=True)
        return np.zeros_like(x), np.zeros_like(y)
    co = [(y - (b - 1) / 2.) / b, (x - (b - 1) / 2.) / b]
    return (map_coordinates(M[..., 0].astype(float), co, order=1, mode='nearest'),
            map_coordinates(M[..., 1].astype(float), co, order=1, mode='nearest'))

def alt_psfex(fn, expnum, ccdname):
    """PSFEx model of one CCD from a merged PSFEx file (as legacypipe read_psf_model does)."""
    from astrometry.util.fits import fits_table
    from tractor import PsfExModel
    T = fits_table(fn)
    I, = np.nonzero((T.expnum == expnum) * np.array([c.strip() == ccdname for c in T.ccdname]))
    if len(I) != 1:
        raise RuntimeError('%s: %i rows for %i %s' % (fn, len(I), expnum, ccdname))
    Ti = T[I[0]]
    if Ti.psf_samp == 0.0: Ti.psf_samp = 1.0
    ne = (Ti.poldeg1 + 1) * (Ti.poldeg1 + 2) // 2
    Ti.psf_mask = Ti.psf_mask[:ne, :Ti.psfaxis1, :Ti.psfaxis2]
    return PsfExModel(Ti=Ti)

ASTEP = 64            # [pixel] node spacing of the per-CCD grids of the astrometry file
WDEG = 9 if INSTR == 'decam' and a.wcs == 'own' else 7; WSCALE = 0.15       # degree of the per-CCD polynomial sky -> pixel, and the scale [deg] of its variables
def gnomonic(ra, dec, rb, db):
    """Tangent-plane offsets (xi East, eta North) [deg] of (ra, dec) [deg] from the tangent point (rb, db)."""
    r_, de_ = np.deg2rad(ra), np.deg2rad(dec); rb_, db_ = np.deg2rad(rb), np.deg2rad(db)
    cosc = np.sin(db_) * np.sin(de_) + np.cos(db_) * np.cos(de_) * np.cos(r_ - rb_)
    return (np.rad2deg(np.cos(de_) * np.sin(r_ - rb_) / cosc),
            np.rad2deg((np.cos(db_) * np.sin(de_) - np.sin(db_) * np.cos(de_) * np.cos(r_ - rb_)) / cosc))
def wcs_terms(u, v):
    return np.array([u ** i * v ** j for i in range(WDEG + 1) for j in range(WDEG + 1 - i)]).T
def ccd_geometry(wcs, H, W, x0, y0, rb, db, ha_b):
    """What the astrometry file holds for one CCD.  (1) Polynomials of degree WDEG giving the 0-indexed CCD pixel (x, y) of
    the calibrated WCS (the one the fit used) as a function of u = (xi - xi0) / WSCALE, v = (eta - eta0) / WSCALE, fitted to
    the WCS on a grid of pixels; wres is the largest residual [pixel].  (2) Focal-plane positions of the grid nodes
    (node k is on pixel k ASTEP, 0-indexed), and the refraction vector there: tan(zenith distance) times the
    unit vector toward the zenith (East, North)."""
    xs = np.linspace(0, W - 1, 30); ys = np.linspace(0, H - 1, 60); X, Y = [v_.ravel() for v_ in np.meshgrid(xs, ys)]
    rd = wcs.pixelxy2radec(X + 1., Y + 1.); xi, eta = gnomonic(np.asarray(rd[-2]), np.asarray(rd[-1]), rb, db)
    xi0, eta0 = float(xi.mean()), float(eta.mean()); T = wcs_terms((xi - xi0) / WSCALE, (eta - eta0) / WSCALE)
    cx = np.linalg.lstsq(T, X + x0, rcond=None)[0]; cy = np.linalg.lstsq(T, Y + y0, rcond=None)[0]
    wres = float(np.max(np.hypot(T @ cx - (X + x0), T @ cy - (Y + y0))))
    # nodes in the pixel coordinates of the whole CCD (the image read may be a part of it, offset by x0, y0)
    # node k sits on pixel k ASTEP; the last node is at or beyond the last pixel, so every pixel lies between nodes
    nx, ny = int(np.ceil((x0 + W - 1) / ASTEP)) + 1, int(np.ceil((y0 + H - 1) / ASTEP)) + 1
    XN, YN = np.meshgrid(np.arange(nx) * float(ASTEP), np.arange(ny) * float(ASTEP))
    rd = wcs.pixelxy2radec(XN.ravel() - x0 + 1., YN.ravel() - y0 + 1.); ran, decn = np.asarray(rd[-2]), np.asarray(rd[-1])
    nxi, neta = gnomonic(ran, decn, rb, db)
    h_, d_, p_ = np.deg2rad(ha_b + ((rb - ran + 180.) % 360.) - 180.), np.deg2rad(decn), np.deg2rad(CTX['zlat'])
    cz = np.sin(p_) * np.sin(d_) + np.cos(p_) * np.cos(d_) * np.cos(h_); tz = np.sqrt(np.maximum(1. - cz ** 2, 0.)) / cz
    pa = np.arctan2(np.sin(h_), np.tan(p_) * np.cos(d_) - np.sin(d_) * np.cos(h_))
    return dict(cx=cx, cy=cy, xi0=xi0, eta0=eta0, wres=wres, W=int(W), H=int(H), x0=int(x0), y0=int(y0),
                node_xi=nxi.reshape(ny, nx), node_eta=neta.reshape(ny, nx),
                refr=np.array([(tz * np.sin(pa)).reshape(ny, nx), (tz * np.cos(pa)).reshape(ny, nx)]))

def astro_map_at(xi, eta, ccd=None):
    """(n, 2) [mas] East, North: the per-exposure astrometric map at focal-plane positions [deg], as it applies to a star
    that was not used to build it (Gaussian process: polynomial plus kernel times the solved weights of all training stars;
    mean map: kernel-weighted mean of all map stars)."""
    m = CTX.get('amap'); xi = np.asarray(xi, float).ravel(); eta = np.asarray(eta, float).ravel(); out = np.zeros((len(xi), 2))
    if m is None: return out
    if m[0] == 'ellipse': return m[1](np.c_[xi, eta] * 60., ccd)          # with the terms of the CCD
    if m[0] == 'gp':
        xy, sol = m[1], m[2]
        P = np.array([xi ** i * eta ** j for i in range(4) for j in range(4 - i)]).T
        L = _lib(); L = L if L is not None and hasattr(L, 'gp_sum') else None
        for k, (c, al, kfun) in enumerate(sol):
            if L is not None and hasattr(kfun, 'par'):
                ci, cd, cp = _cargs(); q = [np.ascontiguousarray(v, float) for v in (xi, eta, xy[:, 0], xy[:, 1], al)]; o = np.empty(len(xi))
                L.gp_sum(ci(len(xi)), cp(q[0]), cp(q[1]), ci(len(al)), cp(q[2]), cp(q[3]), cp(q[4]), *[cd(float(v)) for v in kfun.par], cp(o)); out[:, k] = P @ c + o
                continue
            for i0 in range(0, len(xi), 2000):
                sl = slice(i0, i0 + 2000)
                out[sl, k] = P[sl] @ c + kfun(xi[sl, None] - xy[None, :, 0], eta[sl, None] - xy[None, :, 1]) @ al
        ca = CTX.get('ccdast', {}).get(ccd) if ccd is not None else None          # --ccd-astro: offset and linear term of this CCD
        if ca is not None: out += np.c_[np.ones(len(xi)), (xi - ca[0][0]) / CCDAST_U, (eta - ca[0][1]) / CCDAST_U] @ ca[1].T
        return out
    xy, w, off, sig, w0, cpoly = m[1:]; kd = cKDTree(xy); q = np.c_[xi, eta] * 60.
    for i, qi in enumerate(q):
        base = fp_terms(xi[i], eta[i], a.deg) @ cpoly if cpoly is not None else np.zeros(2)
        idx = kd.query_ball_point(qi, 3 * sig)
        if idx:
            k_ = w[idx] * np.exp(-0.5 * np.sum((xy[idx] - qi) ** 2, axis=1) / sig ** 2)
            base = base + (k_[:, None] * off[idx]).sum(axis=0) / (k_.sum() + w0)
        out[i] = base
    return out

def load_ccd(ccd):
    try:
        return _load_ccd(ccd)
    except Exception as ex:
        print('FAILED', ccd.ccdname, repr(ex), flush=True); return [], 0, None

def on_spike(L_, ix, iy):
    """Rubin's mask plane SPIKE (diffraction spikes of bright stars and the bright stars themselves) in the central 7 x 7 pixels of a stamp?  The
    pixels are good and keep their weight, but a fitting star (G > 16) there sits on the light of a brighter one, or is not a star at all."""
    return L_ is not None and bool(np.any(L_['spike'][iy - 3:iy + 4, ix - 3:ix + 4]))

def contam_mask(ww, cx, cy, fb, typ, inccd, xs, ys, ix, iy, fstar):
    """Mask pixels of a star's stamp near other DR11 sources. A neighbor with flux ratio q = f/fstar
    (in the exposure band) masks a disc of radius 2 + 3 (log10 q + 3) pixels (2 px at q = 1e-3, 11 px at q = 1;
    +2 px for extended sources; q < 1e-3 ignored). The star is rejected (bad = True) if a neighbor with q > 0.05
    lies within 3 px, if masking reaches the central 7 x 7 pixels, or if more than 30% of the stamp is masked."""
    sel = inccd & (np.abs(cx - ix) < R + 16) & (np.abs(cy - iy) < R + 16) & (np.hypot(cx - xs, cy - ys) > 0.75)
    ww = ww.copy().reshape(n, n); nm0 = np.sum(ww <= 0)
    for j in np.flatnonzero(sel):
        q = fb[j] / fstar
        if not q > 1e-3: continue
        d = np.hypot(cx[j] - xs, cy[j] - ys)
        if d < 3 and q > 0.05: return ww.ravel(), 0, True
        rm = min(2. + 3. * (np.log10(q) + 3.), 15.) + (2. if typ[j].strip() != 'PSF' else 0.)
        m = np.hypot(PX - (cx[j] - ix), PY - (cy[j] - iy)) < rm
        ww[m] = 0
    nmask = int(np.sum(ww <= 0) - nm0)
    bad = np.any(ww[R - 3:R + 4, R - 3:R + 4] <= 0) or np.mean(ww <= 0) > 0.3
    return ww.ravel(), nmask, bad

def _load_ccd(ccd):
    TM = {}; tm0 = time.time()          # seconds of this CCD by step (summed over the CCDs by load_stars)
    from legacypipe.survey import radec_at_mjd
    from legacypipe.gaiacat import GaiaCatalog
    survey = CTX['survey']; band = CTX['band']; L_ = None
    # RAW: everything below comes from the CP and DR11 through legacypipe: the image (bias, overscan, cross-talk,
    # non-linearity, dome flat, star flat, fringe and pupil templates already applied; units scaled to nanomaggies by
    # the DR11 zero point), its inverse variance (with the source's own Poisson noise, taken from the data), its mask
    # (bad pixels, saturation, bleed trails, cosmic rays), the legacypipe sky model (subtracted here), the CP WCS,
    # and the PSFEx model.  A fit to raw images replaces each of these (design doc, Changes needed for raw images).
    if INSTR == 'lsst':
        # Rubin visit image: instrument signature removed, background subtracted, calibrated to nJy by the DRP; converted here
        # to nanomaggy.  Masked pixels get zero weight.  RAW: all of this is the Rubin pipeline's.  The WCS is ours (fp_wcs.py).
        L_ = fp_lsst.load_image(ccd, a.ref_psf == 'rubin'); im = None; img = L_['img']; iv = L_['iv']; H, W = img.shape; wcs = L_['wcs']; x0 = y0 = 0
        TM['read'] = L_.get('tread', 0.); TM['decode'] = L_.get('tdecode', 0.)
        tim = types.SimpleNamespace(psf=types.SimpleNamespace(psfex=L_['psf']))        # None, or Rubin's PSF for comparison (--ref-psf rubin)
        mjd = ccd.mjd_tai_mid; gain, skye = 1.0, 0.0
        P_, T_ = ccd.pressure, ccd.outtemp; sc = (P_ / 1013.25) * (288.15 / (T_ + 273.15))
        from legacypipe.astrom_corr import hour_angle_icrs          # with the ICRS position of the zenith (precession)
        ha_b, CTX['zlat'] = hour_angle_icrs(float(ccd.mjd_obs) + 0.5 * float(ccd.exptime) / 86400., float(ccd.ra_bore), lon=SITE_LON, lat=SITE_LAT)
        airmass = float(ccd.airmass); tanz_hdr = float(np.tan(np.deg2rad(ccd.zd))); eper = 1.0
        rb, db = float(ccd.ra_bore), float(ccd.dec_bore)
    else:
        im = survey.get_image_object(ccd)
        tim = im.get_tractor_image(pixPsf=True, hybridPsf=False, normalizePsf=False, trim_edges=False,
                                   **(dict(readsky=False, subsky=False) if a.no_sky_model else {}))
        img = tim.getImage(); iv = tim.getInvvar(); H, W = img.shape
        x0, y0 = tim.x0, tim.y0
        if a.wcs == 'own':
            wcs = CTX['ownwcs'].get(str(ccd.ccdname).strip())
            if wcs is None: raise RuntimeError('%s: no static astrometric solution for this CCD' % ccd.ccdname)
            if (x0, y0) != (0, 0): raise RuntimeError('%s: our WCS counts pixels from the corner of the CCD; the image starts at (%d, %d)' % (ccd.ccdname, x0, y0))
        else: wcs = tim.subwcs
        mjd = tim.time.toMjd() + 0.5 * float(ccd.exptime) / 86400.      # mid-exposure (tim.time is the start)
        phdr = im.read_image_primary_header()
        try:
            ihdr = im.read_image_header()
            # RAW: one gain per CCD, the mean of its two amplifiers; raw images need gain, bias and non-linearity per amplifier
            gain = 0.5 * (float(ihdr.get('GAINA', 4.0)) + float(ihdr.get('GAINB', 4.0)))
            skye = float(ihdr.get('AVSKY', 0.0)) * gain           # sky level, electrons per pixel
        except Exception:
            gain, skye = 4.0, 0.0
        P_ = float(phdr.get('PRESSURE', 778.)); T_ = float(phdr.get('OUTTEMP', 12.))
        if not np.isfinite(P_) or P_ < 500: P_ = 778.
        if not np.isfinite(T_): T_ = 12.
        sc = (P_ / 1013.25) * (288.15 / (T_ + 273.15))
        # [deg] hour angle of the boresight at mid-exposure, from the shutter time and the sidereal time; each star gets its
        # own below.  Not the header HA: it is written up to a minute before the shutter opens (0.19-0.25 deg early in
        # 2015-2019 exposures, which is 0.9% in tan z at airmass 2)
        # (RA of the zenith minus RA of the boresight, both ICRS: the sidereal time of date minus an ICRS RA would leave out precession)
        from legacypipe.astrom_corr import hour_angle_icrs
        # (UTC: survey-ccds mjd_obs, not the tim's TAI time, which is 36-37 s later)
        ha_b, CTX['zlat'] = hour_angle_icrs(float(ccd.mjd_obs) + 0.5 * float(ccd.exptime) / 86400., float(ccd.ra_bore), lat=SITE_LAT)
        airmass = float(ccd.airmass)
        # check value only: the header ZD at the boresight (the AIRMASS keyword is rounded to 0.01, which is 2% in
        # tan z at airmass 1.08 and far worse nearer the zenith, so it is not used for the refraction)
        zd = phdr.get('ZD'); tanz_hdr = np.tan(np.deg2rad(float(zd))) if zd is not None else np.sqrt(max(airmass ** 2 - 1, 0))
        # RAW: the DR11 zero point of the CCD (fitted with a PSFEx model that sums to 1 on the pixels); raw images need our own
        eper = float(ccd.exptime) * 10 ** (0.4 * (float(ccd.ccdzpt) - 22.5))     # counts (ADU) per nanomaggy
        rb, db = float(ccd.ra_bore), float(ccd.dec_bore)
    TM['image'] = time.time() - tm0; tm1 = time.time()
    geo = ccd_geometry(wcs, H, W, x0, y0, rb, db, ha_b)
    geo.update(ccdname=str(ccd.ccdname).strip(), zlat=CTX['zlat'], gain=gain, skye=skye, eper=eper, sc=sc, ha_b=ha_b, rb=rb, db=db, mjd=mjd, pressure=P_, outtemp=T_)
    TM['geometry'] = time.time() - tm1; tm1 = time.time()
    gaia = GaiaCatalog().get_catalog_radec_box(*wcs.radec_box()) if INSTR == 'lsst' or a.wcs == 'own' else GaiaCatalog().get_catalog_in_wcs(wcs)
    ep = gaia.ref_epoch.astype(float); ep[ep == 0] = np.median(ep[ep > 0]) if np.any(ep > 0) else 2016.0      # reference epoch of the release (DR3 2016.0, DR4 2017.5)
    ra_e, dec_e = radec_at_mjd(gaia.ra, gaia.dec, ep, np.nan_to_num(gaia.pmra), np.nan_to_num(gaia.pmdec),
                               np.nan_to_num(gaia.parallax), mjd)
    _, gx, gy = wcs.radec2pixelxy(ra_e, dec_e); x = gx - 1.; y = gy - 1.
    if a.static_map:              # detector-fixed offsets the smooth CP astrometric solution does not contain
        sdx, sdy = static_shift(str(ccd.ccdname).strip(), band, x + x0, y + y0)
        gx = gx + a.static_amp * sdx; gy = gy + a.static_amp * sdy       # gx, gy (1-indexed) are what each star's position is built from
        x = gx - 1.; y = gy - 1.
        print('static map %s: rms offset %.1f mas (x) %.1f mas (y) at %i Gaia positions' % (str(ccd.ccdname).strip(), 1000 * PIX * np.nanstd(sdx), 1000 * PIX * np.nanstd(sdy), int(np.isfinite(sdx).sum())), flush=True)
    g = gaia.phot_g_mean_mag
    # Gaia stars need a full astrometric solution: without proper motion and parallax the epoch position is unknown
    haspm = np.isfinite(gaia.pmra) & np.isfinite(gaia.pmdec) & np.isfinite(gaia.parallax) & ((gaia.pmra != 0) | (gaia.pmdec != 0))
    ok = (x > R + 2) & (x < W - R - 3) & (y > R + 2) & (y < H - R - 3) & np.isfinite(g) & (g > 16.0) & (g < a.gmax) & (gaia.astrometric_excess_noise < 1) & haspm
    # unresolved doubles: Gaia's single-star position is not where the light is, and the image is not a point source
    _gc = gaia.get_columns(); nok0 = int(ok.sum())
    if 'ruwe' in _gc: ok &= ~(gaia.ruwe >= RUWE_MAX)
    if 'ipd_frac_multi_peak' in _gc: ok &= ~(gaia.ipd_frac_multi_peak > IPD_MULTI_MAX)
    # Gaia DR4: single-star solutions only (astrometric_params 31 or 95; with an acceleration or an orbit the star does not move on a straight line), not flagged unreliable
    if 'astrometric_params' in _gc: ok &= (gaia.astrometric_params == 31) | (gaia.astrometric_params == 95)
    if 'unreliable_astrometry' in _gc: ok &= np.char.strip(np.asarray(gaia.unreliable_astrometry).astype(str)) != 'True'
    if not ('ruwe' in _gc and 'ipd_frac_multi_peak' in _gc): print('  Gaia catalog without ruwe or ipd_frac_multi_peak: cut not applied', flush=True)
    print('  %s: %i of %i Gaia stars removed by RUWE < %.1f, ipd_frac_multi_peak <= %i%s' % (str(ccd.ccdname).strip(), nok0 - int(ok.sum()), nok0, RUWE_MAX, IPD_MULTI_MAX, ', and the DR4 flags (single star, reliable astrometry)' if 'astrometric_params' in _gc else ''), flush=True)
    kd, LW, LL = CTX['lib']; cmap = CTX['colors']
    psfex = tim.psf.psfex
    if psfex is not None: psfex.alt = [alt_psfex(f_, int(ccd.expnum), str(ccd.ccdname).strip()) for f_ in a.psfex_file.split(',')] if a.psfex_file else []
    img0 = img; sub = None
    if a.subtract_neighbors:
        ts_ = time.time(); psf_fit = tim.psf
        mod, trm, msrcs, mpx, mpy, mgid = neighbor_models(tim, im, wcs, mjd, band, H, W)
        img = img - mod                                       # every cataloged source removed; own models are added back per stamp
        gmap = {int(g_): j_ for j_, g_ in enumerate(mgid) if g_ != 0}
        mtree = cKDTree(np.vstack([mpx, mpy]).T) if len(mpx) else None
        def own_model(xs_, ys_, ix_, iy_, sid_=None):
            """Model stamp of the catalog source that is this star: by Gaia id, else the nearest source within 1.5 pixels."""
            j_ = gmap.get(int(sid_)) if sid_ is not None else None
            if j_ is None and mtree is not None:
                d_, jj_ = mtree.query([xs_, ys_])
                if d_ < 1.5: j_ = int(jj_)
            return None if j_ is None else self_stamp(trm, tim, msrcs[j_], ix_, iy_).ravel()
        gdp = iv > 0
        sub = (len(msrcs), float(mod[gdp].sum()), float(img0[gdp].sum()), time.time() - ts_)
    stars = []
    TM['gaia'] = time.time() - tm1; tm1 = time.time()
    Cc = CTX['cat']
    # The catalog covers the whole field (millions of sources): keep those on this CCD before anything else.  First a cut
    # on the sky around the CCD (a circle 20% beyond its farthest corner), then the pixel test with its 20-pixel margin.
    # Every step below used only sources with inccd true, so the result is the same; the arrays are 100 times shorter.
    rc_, dc_ = wcs.pixelxy2radec(np.array([1., W, 1., W, W / 2.]), np.array([1., 1., H, H, H / 2.]))[-2:]
    rc_ = np.asarray(rc_, float); dc_ = np.asarray(dc_, float)
    rad_ = 1.2 * np.max(np.hypot(((rc_[:4] - rc_[4] + 180.) % 360. - 180.) * np.cos(np.deg2rad(dc_[4])), dc_[:4] - dc_[4])) + 0.01
    cmin_ = max(np.cos(np.deg2rad(min(abs(dc_[4]) + rad_, 89.9))), 1e-3)
    Cc = Cc[np.flatnonzero((np.abs(Cc.dec - dc_[4]) < rad_) & (np.abs((Cc.ra - rc_[4] + 180.) % 360. - 180.) < rad_ / cmin_))]
    ok2, cx, cy = wcs.radec2pixelxy(Cc.ra, Cc.dec); cx = cx - 1.; cy = cy - 1.
    inccd = (cx > -20) & (cx < W + 20) & (cy > -20) & (cy < H + 20)
    Cc = Cc[np.flatnonzero(inccd)]; cx = cx[inccd]; cy = cy[inccd]; inccd = np.ones(len(cx), bool)
    TM['catalog'] = time.time() - tm1; tm1 = time.time()
    fb = Cc.get('flux_' + CATBAND[band]); ivb = Cc.get('flux_ivar_' + CATBAND[band])
    gk_ = np.flatnonzero(inccd & (Cc.ref_cat == 'G3')); ctree = cKDTree(np.vstack([cx[gk_], cy[gk_]]).T) if len(gk_) else None     # colors by position, for stars whose Gaia identifier differs between releases
    for i in np.flatnonzero(ok):
        d2 = np.hypot(x - x[i], y - y[i])
        if np.any((d2 > 0) & (d2 < ISO) & (g < g[i] + 3)): continue
        col = cmap.get(int(gaia.source_id[i]))
        if col is None and ctree is not None:                 # the catalog of the previous reduction carries Gaia DR3 identifiers; about 2% differ in DR4
            d_, j_ = ctree.query([x[i], y[i]])
            if d_ < 1.5: col = cmap.get(int(Cc.ref_id[gk_[j_]]))
        bprp = float(gaia.phot_bp_mean_mag[i] - gaia.phot_rp_mean_mag[i])
        if not (gaia.phot_bp_mean_mag[i] > 0 and gaia.phot_rp_mean_mag[i] > 0): bprp = np.nan
        if col is None: col = (0., 0., 0., 0., 0., 0., bprp)
        else: col = col + (bprp,)
        fg, fr, fz = col[:3]
        ix, iy = int(round(x[i])), int(round(y[i]))
        sl = (slice(iy - R, iy + R + 1), slice(ix - R, ix + R + 1))
        dd = img[sl].astype(np.float64).ravel(); ww = iv[sl].astype(np.float64).ravel()
        if np.any(ww.reshape(n, n)[R - 3:R + 4, R - 3:R + 4] <= 0): continue
        if on_spike(L_, ix, iy): continue
        if a.subtract_neighbors:
            own_ = own_model(x[i], y[i], ix, iy, gaia.source_id[i])
            if own_ is not None: dd = dd + own_
        nmask = 0
        if not a.no_contam:
            fstar = {'g': col[0], 'r': col[1], 'z': col[2]}[CATBAND[band]]
            if not fstar > 0: fstar = 10 ** ((22.5 - g[i]) / 2.5)
            ww, nmask, bad = contam_mask(ww, cx, cy, fb, Cc.type, inccd, x[i], y[i], ix, iy, fstar)
            if bad: continue
        skw, nskw = wide_sky(img, iv, ix, iy)
        if a.sky_mode == 'wide': dd = dd - skw
        st = make_star(wcs, gx[i], gy[i], ra_e[i], dec_e[i], col, ha_b, sc, rb, db, band, psfex, x0, y0, dd, ww, xp=None if CTX.get('xptab') is None else CTX['xptab'].get(gaia.source_id[i]))
        st['sky_wide'] = skw; st['nsky_wide'] = nskw
        if a.subtract_neighbors and a.load_only: st['sky_wide0'] = wide_sky(img0, iv, ix, iy)[0]
        st['tanz_hdr'] = tanz_hdr
        st['nmask'] = nmask; st['uccd'] = x[i] / W - 0.5; st['vccd'] = y[i] / H - 0.5
        fbg = {'g': fg, 'r': fr, 'z': fz}[CATBAND[band]]
        st.update(gain=gain, skye=skye)
        st.update(expnum=int(ccd.expnum), ccd=ccd.ccdname.strip(), sid=int(gaia.source_id[i]),
                  g=float(22.5 - 2.5 * np.log10(fbg)) if fbg > 0 else float(g[i]), gmag_gaia=float(g[i]),
                  half=1 if held_out(gaia.source_id[i]) else 0, sub=int(half(gaia.source_id[i])), h01=float(hash01(gaia.source_id[i])),
                  airmass=airmass, eper=eper)
        stars.append(st)
    TM['gaia_stars'] = time.time() - tm1; tm1 = time.time()
    # ---- fainter, non-Gaia point sources from DR11.  Their stamps are cut at the DR11 position, which is only a
    #      starting value: their centers are fitted (adopt_centers).  half = 3 used in the fit, 2 held out.
    cand = np.flatnonzero(inccd & (Cc.type == 'PSF') & (Cc.ref_cat != 'G3') & (cx > R + 2) & (cx < W - R - 3) & (cy > R + 2) & (cy < H - R - 3)
                          & (fb * np.sqrt(np.maximum(ivb, 0)) > 20))
    near = np.flatnonzero(inccd)
    nng = 0
    for i in cand:
        dd2 = np.hypot(cx[near] - cx[i], cy[near] - cy[i])
        if np.any((dd2 > 0.5) & (dd2 < ISO) & (fb[near] > 0.2 * fb[i])): continue
        if np.any((np.hypot(x - cx[i], y - cy[i]) < ISO)): continue      # any Gaia neighbor
        ix, iy = int(round(cx[i])), int(round(cy[i]))
        sl = (slice(iy - R, iy + R + 1), slice(ix - R, ix + R + 1))
        dd = img[sl].astype(np.float64).ravel(); ww = iv[sl].astype(np.float64).ravel()
        if np.any(ww.reshape(n, n)[R - 3:R + 4, R - 3:R + 4] <= 0): continue
        if on_spike(L_, ix, iy): continue
        if a.subtract_neighbors:
            own_ = own_model(cx[i], cy[i], ix, iy)
            if own_ is not None: dd = dd + own_
        nmask = 0
        if not a.no_contam:
            ww, nmask, bad = contam_mask(ww, cx, cy, fb, Cc.type, inccd, cx[i], cy[i], ix, iy, fb[i])
            if bad: continue
        colc = tuple(float(Cc.get(k_)[i]) for k_ in ('flux_g', 'flux_r', 'flux_z', 'flux_ivar_g', 'flux_ivar_r', 'flux_ivar_z')) + (np.nan,)
        pid = int(round((Cc.ra[i] % 360.) * 3.6e6)) * 1000003 + int(round((Cc.dec[i] + 90.) * 3.6e6))
        skw, nskw = wide_sky(img, iv, ix, iy)
        if a.sky_mode == 'wide': dd = dd - skw
        st = make_star(wcs, cx[i] + 1., cy[i] + 1., Cc.ra[i], Cc.dec[i], colc,
                       ha_b, sc, rb, db, band, psfex, x0, y0, dd, ww)
        st['sky_wide'] = skw; st['nsky_wide'] = nskw
        if a.subtract_neighbors and a.load_only: st['sky_wide0'] = wide_sky(img0, iv, ix, iy)[0]
        st['tanz_hdr'] = tanz_hdr
        st.update(expnum=int(ccd.expnum), ccd=ccd.ccdname.strip(), sid=-1, g=float(22.5 - 2.5 * np.log10(fb[i])),
                  half=2 if held_out(pid) else 3, sub=int(half(pid)), h01=float(hash01(pid)), airmass=airmass, eper=eper, gain=gain, skye=skye)
        st['nmask'] = nmask; st['uccd'] = cx[i] / W - 0.5; st['vccd'] = cy[i] / H - 0.5
        stars.append(st); nng += 1
    TM['faint_stars'] = time.time() - tm1; TM['total'] = time.time() - tm0; geo['timing'] = TM
    ngaia = int(np.sum((x >= 0) & (x < W) & (y >= 0) & (y < H) & np.isfinite(g) & (g < 20)))      # stellar density of the field
    print('  %s %s: %i Gaia + %i non-Gaia stars (Gaia sources with G < 20 on the CCD: %i)' % (ccd.expnum, ccd.ccdname.strip(), len(stars) - nng, nng, ngaia), flush=True)
    if sub is not None:
        tim.psf = psf_fit
        print('    %s: %i catalog sources subtracted, model sum %.0f of image sum %.0f nanomaggy (%.0f s)' % (ccd.ccdname.strip(), *sub), flush=True)
    return stars, ngaia, geo


def sed_lookup(col):
    """Library template indices (k=5) from whatever colors exist.
    col = (fg, fr, fz, ivg, ivr, ivz, bprp).  Returns (idx, source code, g-r or nan).
    codes: 3 = g-r and r-z; 2 = one DECam color; 1 = Gaia BP-RP; 0 = reference star."""
    kd, LW, LL = CTX['lib']; Lc = CTX['libc']
    fg, fr, fz, ivg, ivr, ivz, bprp = col
    ok = {b: (f > 0) and (f * np.sqrt(max(iv, 0)) >= 3) for b, f, iv in (('g', fg, ivg), ('r', fr, ivr), ('z', fz, ivz))}
    def near1(arr, v):
        return np.argsort(np.abs(arr - v))[:5]
    if ok['g'] and ok['r'] and ok['z']:
        gr = 2.5 * np.log10(fr / fg); rz = 2.5 * np.log10(fz / fr)
        return kd.query([gr, rz], k=5)[1], 3, gr
    if ok['g'] and ok['r']:
        gr = 2.5 * np.log10(fr / fg); return near1(Lc['gr'], gr), 2, gr
    if ok['r'] and ok['z']:
        return near1(Lc['rz'], 2.5 * np.log10(fz / fr)), 2, np.nan
    if ok['g'] and ok['z']:
        return near1(Lc['gz'], 2.5 * np.log10(fz / fg)), 2, np.nan
    if np.isfinite(bprp):
        return near1(Lc['bprp_ab'] + BPRP_ZP, bprp), 1, np.nan
    return kd.query(list(REFCOL), k=5)[1], 0, np.nan

def make_star(wcs, gx1, gy1, ra, dec, col, ha_b, sc, rb, db, band, psfex, x0, y0, dd, ww, xp=None):
    """gx1, gy1: 1-indexed pixel position; ha_b: hour angle of the boresight (deg).
    Returns the star dict (kernel, Jacobian, PSFEx reference)."""
    # refraction geometry at the star itself: across the 2.2-deg field tan z changes by several percent
    tanz, pa = zenith_pa(ha_b + ((rb - ra + 180.) % 360.) - 180., dec, CTX['zlat'])          # ICRS zenith, so pa is from ICRS North
    kd, LW, LL = CTX['lib']
    x_, y_ = gx1 - 1., gy1 - 1.; ix, iy = int(round(x_)), int(round(y_))
    eps = 0.5
    r0_, d0_ = wcs.pixelxy2radec(gx1, gy1)[-2:]
    r1, d1 = wcs.pixelxy2radec(gx1 + eps, gy1)[-2:]; r2, d2_ = wcs.pixelxy2radec(gx1, gy1 + eps)[-2:]
    r1m, d1m = wcs.pixelxy2radec(gx1 - eps, gy1)[-2:]; r2m, d2m = wcs.pixelxy2radec(gx1, gy1 - eps)[-2:]
    cosd = np.cos(np.deg2rad(d0_))
    dra1 = ((r1 - r0_ + 180.) % 360.) - 180.; dra2 = ((r2 - r0_ + 180.) % 360.) - 180.
    dra1 = ((r1 - r1m + 180.) % 360.) - 180.; dra2 = ((r2 - r2m + 180.) % 360.) - 180.          # central differences
    J = np.array([[dra1 * cosd, dra2 * cosd], [d1 - d1m, d2_ - d2m]]) * 3600. / (2. * eps)
    idx, sedsrc, gr = sed_lookup(col)
    # SED inputs as a renderer needs them (NaN = not available): one DECam color needs S/N >= 3 in both of its bands
    _okc = {b_: (f_ > 0) and (f_ * np.sqrt(max(iv_, 0)) >= 3) for b_, f_, iv_ in (('g', col[0], col[3]), ('r', col[1], col[4]), ('z', col[2], col[5]))}
    c_rz = 2.5 * np.log10(col[2] / col[1]) if (_okc['r'] and _okc['z']) else np.nan
    c_gz = 2.5 * np.log10(col[2] / col[0]) if (_okc['g'] and _okc['z']) else np.nan
    c_bprp = float(col[6]) if np.isfinite(col[6]) else np.nan
    wk = LW[idx].mean(axis=0); lk = (LW[idx] * LL[idx]).sum(axis=0) / np.maximum(LW[idx].sum(axis=0), 1e-30)
    if xp is not None and CTX.get('xpbins') is not None:          # Gaia BP/RP spectrum of the star itself, weighted by its noise (gaia_xpsed.py)
        (wk, lk), wxp_ = CTX['xpbins'].blend((wk, lk), *xp); sedsrc += 10 if wxp_ > 0 else 0
    dr = tanz * sc * (n1_std(lk) - n1_std(LREF[band])) * RAD2MAS
    r_, de_ = np.deg2rad(ra), np.deg2rad(dec); rb_, db_ = np.deg2rad(rb), np.deg2rad(db)
    cosc = np.sin(db_) * np.sin(de_) + np.cos(db_) * np.cos(de_) * np.cos(r_ - rb_)
    xi = np.rad2deg(np.cos(de_) * np.sin(r_ - rb_) / cosc)
    eta = np.rad2deg((np.cos(db_) * np.sin(de_) - np.sin(db_) * np.cos(de_) * np.cos(r_ - rb_)) / cosc)
    rf = np.hypot(xi, eta)
    if a.optics or a.lat_raytrace:
        if a.optics:
            latr, Kopt = optics_for_star(rf, xi, eta, wk, lk)        # mas (radial), coarse-grid kernel
        else:
            latr, Kopt = lateral_raytrace(rf, lk), None
        if a.optics and a.optics_lat == 'law':
            # optical PSF shape from the ray trace, lateral color from the fitted law (the ray trace gives about twice
            # the lateral color the stars show)
            L1, L3, L5 = CTX['lat']; latr = (L1 + L3 * rf ** 2 + L5 * rf ** 4) * rf * (psf_lam(lk, LREF[band]) - LREF[band])
        else:
            latr = latr * a.lat_scale
        ux, uy = (xi / rf, eta / rf) if rf > 0 else (1., 0.)
        dE = (dr * np.sin(pa) + latr * ux) / 1000.; dN = (dr * np.cos(pa) + latr * uy) / 1000.
    else:
        L1, L3, L5 = CTX['lat']; rho2 = xi ** 2 + eta ** 2; lat = (L1 + L3 * rho2 + L5 * rho2 ** 2) * (psf_lam(lk, LREF[band]) - LREF[band]); Kopt = None
        dE = (dr * np.sin(pa) + lat * xi) / 1000.; dN = (dr * np.cos(pa) + lat * eta) / 1000.
    # Re-reference: subtract the net displacement of a reference-color star at this field position, so that the
    # PSF (core and wings alike) is centered where the light of a typical star lands, which is what the WCS
    # was calibrated on.  Without this the core must shift by the refraction between LREF and the typical star's
    # effective wavelength (80 mas at airmass 1.8 in g), which the wings outside the small-scale PSF map cannot follow.
    wr, lr = CTX['refsed']
    drr = tanz * sc * (n1_std(lr) - n1_std(LREF[band])) * RAD2MAS
    if a.optics or a.lat_raytrace:
        if a.optics and a.optics_lat == 'law':
            L1, L3, L5 = CTX['lat']; lar = (L1 + L3 * rf ** 2 + L5 * rf ** 4) * rf * (psf_lam(lr, LREF[band]) - LREF[band])
        else:
            lar = lateral_raytrace(rf, lr) * a.lat_scale
        ux, uy = (xi / rf, eta / rf) if rf > 0 else (1., 0.)
        rE = np.sum(wr * (drr * np.sin(pa) + lar * ux)) / wr.sum(); rN = np.sum(wr * (drr * np.cos(pa) + lar * uy)) / wr.sum()
    else:
        L1, L3, L5 = CTX['lat']; rho2 = xi ** 2 + eta ** 2; lar = (L1 + L3 * rho2 + L5 * rho2 ** 2) * (psf_lam(lr, LREF[band]) - LREF[band])
        rE = np.sum(wr * (drr * np.sin(pa) + lar * xi)) / wr.sum(); rN = np.sum(wr * (drr * np.cos(pa) + lar * eta)) / wr.sum()
    dE = dE - rE / 1000.; dN = dN - rN / 1000.
    if psfex is None: alt_ = {'psfex_sum': np.nan}; mref = None        # no reference PSF to compare with
    else:
        pim = psfex.at(x_ + x0, y_ + y0)
        pim = ndshift(pim, (y_ - iy, x_ - ix), order=3, mode='constant')
        if pim.shape[0] < n + 2:       # PSFEx image smaller than the stamp: it is zero beyond its own extent
            pim = np.pad(pim, (n + 2 - pim.shape[0] + 1) // 2 + 1)
        c = pim.shape[0] // 2
        alt_ = {'psfex_sum': float(pim.sum())}       # sum of the PSFEx model over its own stamp: DR9 and DR11 divide by it (normalizePsf)
        for k_, px_ in enumerate(getattr(psfex, 'alt', [])):
            pim2 = ndshift(px_.at(x_ + x0, y_ + y0), (y_ - iy, x_ - ix), order=3, mode='constant')
            if pim2.shape[0] < n + 2: pim2 = np.pad(pim2, (n + 2 - pim2.shape[0] + 1) // 2 + 1)
            c2 = pim2.shape[0] // 2; alt_['m_psfex%i' % (k_ + 2)] = pim2[c2 - R:c2 + R + 1, c2 - R:c2 + R + 1].ravel()
        mref = pim[c - R:c + R + 1, c - R:c + R + 1].ravel()
    return dict(**alt_, ra=float(ra), dec=float(dec), rz=float(c_rz), gz=float(c_gz), bprp=c_bprp, ixf=ix + x0, iyf=iy + y0, xc=(x_ + x0 - 1023.5) / 1024., yc=(y_ + y0 - 2047.5) / 2048., refE=rE, refN=rN, tanz=tanz, pa=pa, gr=gr, xi=xi, eta=eta, fx=x_ - ix, fy=y_ - iy, J=J, d=dd, w=ww, wk=wk, lk=lk, dE=dE, dN=dN, sedsrc=sedsrc, Kopt=Kopt, Kopt0=Kopt,
                m_psfex=mref, ft=fp_terms(xi, eta, a.deg), gmag_gaia=np.nan)

class _Bounds(object):
    def __init__(self, r0, r1, d0, d1): self.b = (r0, r1, d0, d1)
    def radec_bounds(self): return self.b

T_LOAD0 = time.time()
def load_stars(expnum):
    global T_LOAD0
    T_LOAD0 = time.time()
    from legacypipe.survey import LegacySurveyData
    from legacypipe.astrom_colors import read_color_catalog
    survey = LegacySurveyData(survey_dir=os.environ['LEGACY_SURVEY_DIR'])
    if INSTR == 'lsst':
        ccds = fp_lsst.visit_ccds(expnum, a.image_dir, a.calib_run)
        if a.ccd_list: ccds = [c_ for c_ in ccds if c_.ccdname in a.ccd_list.split(',')]
        band = ccds[0].filter
        if a.static_map == STATIC_MAP_DEFAULT:
            a.static_map = fppaths.static('lsst', 'sensormaps', 'sensormap-%s.fits' % band)
            if not os.path.exists(a.static_map): print('no sensor maps for %s (%s): none applied' % (band, a.static_map), flush=True); a.static_map = None
    else:
        ccds = survey.find_ccds(expnum=expnum)
        from legacypipe.forward import bad_images
        n_ = fppaths.night_of('decam', expnum, float(ccds.mjd_obs[0])); w_ = bad_images.why('decam', expnum, night=n_); b_ = bad_images.bad_ccds('decam', expnum, night=n_)
        if w_: sys.exit('exposure %d is not to be used: %s' % (expnum, w_))
        if b_: print('detectors not used (raw manifest): %s' % ', '.join(sorted(b_)), flush=True); ccds.cut(~np.isin(np.array([c_.strip() for c_ in ccds.ccdname]), list(b_)))
        if a.ignore_ccd_cuts:
            print('TEST MODE: ccd_cuts ignored; values present: %s' % sorted(set(int(v_) for v_ in ccds.ccd_cuts)), flush=True)
        else:
            ccds.cut(ccds.ccd_cuts == 0)          # only CCDs used in DR11   (RAW: the selection is DR11's)
        if a.ccd_list:
            ccds.cut(np.isin(np.array([c_.strip() for c_ in ccds.ccdname]), a.ccd_list.split(',')))
        band = ccds.filter[0].strip()
        if a.wcs == 'own':
            from legacypipe.forward import fp_wcs
            CTX['solution'] = fp_wcs.find_solution('decam', expnum, a.calib_run); S_ = fp_wcs.ExposureSolution(CTX['solution'])
            CTX['ownwcs'] = S_.ccd_wcs({c_.ccdname.strip(): (int(c_.width), int(c_.height)) for c_ in ccds}); no_ = [c_.strip() for c_ in ccds.ccdname if c_.strip() not in CTX['ownwcs']]
            print('WCS of %d CCDs from our static model and exposure solution (%s; %s); largest residual of the per-CCD polynomials %.1e pixel%s' % (len(CTX['ownwcs']), CTX['solution'],
                  os.path.basename(S_.static_fn), max(w_.residpix for w_ in CTX['ownwcs'].values()), '; no static solution: ' + ', '.join(no_) if no_ else ''), flush=True)
            if no_: ccds.cut(~np.isin(np.array([c_.strip() for c_ in ccds.ccdname]), no_))
            if a.static_map == STATIC_MAP_DEFAULT:
                a.static_map = fppaths.static("decam", "detmaps", "v2", "detmap-%s.fits" % band)
                if not os.path.exists(a.static_map): print('no detector maps for %s (%s): none applied' % (band, a.static_map), flush=True); a.static_map = None
    from legacypipe.forward import fpio
    L = fpio.read_starlib(starlib_file(band))
    CTX['moderr'] = a.moderr if a.moderr is not None else MODERR[band]; CTX['moderr0'] = CTX['moderr']
    _kd = cKDTree(np.vstack([L['gr'], L['rz']]).T); _ir = _kd.query(list(REFCOL), k=5)[1]
    _W = L['W'][_ir]; _L = L['L'][_ir]
    CTX['refsed'] = (_W.mean(axis=0), (_W * _L).sum(axis=0) / np.maximum(_W.sum(axis=0), 1e-30))      # reference-color star
    CTX.update(survey=survey, band=band, lib=(cKDTree(np.vstack([L['gr'], L['rz']]).T), L['W'], L['L']))
    CTX['lat'] = (tuple(float(v_) for v_ in a.lat_coef.split(',')) if a.lat_coef else (LAT5 if a.lat_law == 'rho5' else LAT)[band])
    print('lateral color: (%.3f %+.3f rho^2 %+.3f rho^4) rho mas/nm (%s)' % (*CTX['lat'], 'set by hand' if a.lat_coef else a.lat_law), flush=True)
    # DR11 photometry of the Gaia stars over the exposure footprint
    pad = 0.15
    _ra = np.array([c_.ra for c_ in ccds]) if INSTR == 'lsst' else ccds.ra; _de = np.array([c_.dec for c_ in ccds]) if INSTR == 'lsst' else ccds.dec
    r0, r1 = _ra.min(), _ra.max(); d0, d1 = _de.min(), _de.max()
    cosd = np.cos(np.deg2rad(0.5 * (d0 + d1)))
    # RAW: DR11 Tractor catalogs give the star colors (SEDs), the non-Gaia stars, and the neighbors to mask or subtract.
    # A previous reduction may stay an input, but its fluxes carry the DR11 PSFs and zero points.
    C = read_color_catalog(survey, _Bounds(r0 - pad / cosd, r1 + pad / cosd, d0 - pad, d1 + pad),
                            fppaths.refcat_dir())
    CTX['cat'] = C.copy()
    if a.subtract_neighbors:
        tm_ = time.time()
        CTX['mcat'] = read_model_catalog(survey, _Bounds(r0 - pad / cosd, r1 + pad / cosd, d0 - pad, d1 + pad),
                                         fppaths.refcat_dir(), band)
        print('neighbor models: %i DR11 sources read (%.0f s)' % (len(CTX['mcat']), time.time() - tm_), flush=True)
    C.cut(C.ref_cat == 'G3')
    CTX['colors'] = {int(s): (float(fg), float(fr), float(fz), float(ig), float(ir), float(iz))
                      for s, fg, fr, fz, ig, ir, iz in zip(C.ref_id, C.flux_g, C.flux_r, C.flux_z, C.flux_ivar_g, C.flux_ivar_r, C.flux_ivar_z)}
    CTX['libc'] = {k_: L[k_] for k_ in ('gr', 'rz', 'gz', 'bprp_ab')}
    CTX['xpbins'] = CTX['xptab'] = None
    if not a.no_xp:
        from legacypipe.forward import gaia_xpsed
        xf_ = gaia_xpsed.bins_file(starlib_file(band)); xb_ = gaia_xpsed.XpBins(xf_) if xf_ else None
        if xb_ is not None and xb_.use:
            gr_, gd_ = np.meshgrid(np.linspace(r0 - pad / cosd, r1 + pad / cosd, 25), np.linspace(d0 - pad, d1 + pad, 25)); xt_ = gaia_xpsed.XpTable(gr_.ravel(), gd_.ravel())
            print('Gaia BP/RP spectra: %i sources in %i healpix files; files missing: %s' % (xt_.n, len(xt_.pixels) - len(xt_.missing), xt_.missing or 'none'), flush=True)
            CTX['xpbins'], CTX['xptab'] = xb_, xt_
        else: print('Gaia BP/RP spectra not used in %s (%s)' % (band, 'no xpbins file' if xb_ is None else "not covered by the spectra"), flush=True)
    if a.optics or a.lat_raytrace:
        O = fpio.read_optics(fppaths.static(INSTR, 'optics', 'optics-%s.fits' % band))
        # rows at the largest field radii are invalid (vignetted rays: NaN centroids, empty images)
        good = np.isfinite(O['centroid']).all(axis=(1, 2)) & (np.nan_to_num(O['images']).sum(axis=(2, 3)) > 0.5).all(axis=1)
        O['nvalid'] = int(np.argmin(good)) if not good.all() else len(good)
        print('optics table: valid to field radius %.2f deg' % O['radii'][O['nvalid'] - 1], flush=True)
        CTX['optics'] = O
    print('exposure %i band %s: %i CCDs, %i Gaia stars with DR11 colors' % (expnum, band, len(ccds), len(CTX['colors'])), flush=True)
    from multiprocessing import get_context
    tp_ = time.time()
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(load_ccd, [ccds[j] for j in range(len(ccds))])
    TS_ = {}
    for r_ in res:
        for k_, v_ in ((r_[2].pop('timing', None) if r_[2] else None) or {}).items(): TS_[k_] = TS_.get(k_, 0.) + float(v_)       # taken out of the geometry record
    print('loading: %i CCDs in %.0f s with %i processes (%.0f s before the CCDs: catalogs, star library); summed over the CCDs [s]: %s'
          % (len(ccds), time.time() - tp_, a.nproc, tp_ - T_LOAD0, ', '.join('%s %.0f' % (k_, TS_[k_]) for k_ in ('total', 'image', 'read', 'decode', 'geometry', 'gaia', 'catalog', 'gaia_stars', 'faint_stars') if k_ in TS_)), flush=True)
    CTX['ngaia_ccd'] = float(np.mean([r_[1] for r_ in res if len(r_[0])]))
    CTX['geo'] = {r_[2]['ccdname']: r_[2] for r_ in res if r_[2] is not None}
    print('per-CCD polynomial sky -> pixel (degree %i): largest residual from the WCS %.5f pixel over %i CCDs' %
          (WDEG, max(g_['wres'] for g_ in CTX['geo'].values()), len(CTX['geo'])), flush=True)
    if a.load_only:
        st_ = [s_ for r_ in res for s_ in r_[0]]
        print('load-only: %i stars' % len(st_))
        for lo_, hi_ in ((0, 17), (17, 18), (18, 19), (19, 20), (20, 30)):
            m_ = [s_ for s_ in st_ if lo_ <= s_['g'] < hi_ and s_.get('nsky_wide', 0) > 2000]
            if len(m_) < 3: continue
            w1 = np.array([s_['sky_wide'] for s_ in m_]); line = '  mag %2i-%2i: %5i stars, wide sky median %+.5f nanomaggy/pixel' % (lo_, hi_, len(m_), np.median(w1))
            if 'sky_wide0' in m_[0]: line += ' (before subtracting the models: %+.5f)' % np.median([s_['sky_wide0'] for s_ in m_])
            print(line)
        sys.stdout.flush(); sys.exit(0)
    return band, [s_ for r_ in res for s_ in r_[0]]

def _accumulate(rows):
    """Normal-matrix columns for grid rows [r0, r1) of the small-scale PSF map, from ALL fit stars; the data are the
    residuals from the analytic profile, d - sky - f x analytic.  Splitting by output rows rather than by stars
    means each worker returns only its slice, so the full matrix (not one copy per worker) is passed back once."""
    fs, Pt = CTX['acc']; r0, r1 = rows; nr = r1 - r0
    ATA = np.zeros((NT * NT, nr * NP)); ATb = np.zeros((NT, nr)); tot = 0.
    for b0 in range(0, len(fs), a.batch):
        bs = fs[b0:b0 + a.batch]
        Ms = np.empty((len(bs), nr * NP)); Fs = np.empty((len(bs), NT * NT))
        for q, s in enumerate(bs):
            w = fit_weights(s, unit_model(s, Pt))
            Aw = s['A'].multiply(np.sqrt(w)[:, None]).tocsc() * s['f']
            Awr = Aw[:, r0:r1]
            Ms[q] = (Awr.T @ Aw).toarray().ravel()
            sg_ = sgrid(s); m0_ = unit_model(s, None) if sg_ is None else unit_model(s, None) + s['A'] @ sg_
            ATb += np.outer(s['ft'], Awr.T @ ((s['d'] - s['sky'] - s['f'] * m0_) * np.sqrt(w)))
            Fs[q] = np.outer(s['ft'], s['ft']).ravel(); tot += np.sum(w * s['f'] ** 2)
        ATA += Fs.T @ Ms
    return ATA, ATb, tot

def _acc_inputs(idx):
    """Inputs of fp_accel.py for fit stars idx: per star the operator of the small-scale PSF map as (pixel, node, value)
    triplets, the pixel weights, and the residual from the analytic profile, d - sky - f x analytic."""
    fs, Pt = CTX['acc']; out = []
    for i in idx:
        s = fs[i]; m0_ = unit_model(s, None); sg_ = sgrid(s)
        if sg_ is not None: m0_ = m0_ + s['A'] @ sg_
        trip = None
        if s.get('_coo') is None or s['_coo'][0] is not s['A']:      # triplets not yet kept by the parent for this operator
            A_ = s['A'].tocoo(); trip = (A_.row.astype(np.int32), A_.col.astype(np.int32), A_.data.astype(np.float64))
        out.append((trip, fit_weights(s, unit_model(s, Pt)), s['d'] - s['sky'] - s['f'] * m0_))
    return out

def _build_ops(idx):
    """Per star: sparse operator of the small-scale PSF map, the analytic image, and a first flux and sky."""
    stars, var, Pt0 = CTX['ops']; out = []
    for i in idx:
        s = stars[i]; wts, dE, dN = _kernel(s, var)
        A_ = operator(s['fx'], s['fy'], s['J'], wts, dE, dN)
        if s.get('Kopt') is not None:
            A_ = (A_ @ conv_matrix(s['Kopt'])).tocsr()
        ma = ana_render(s['fx'], s['fy'], s['J'], wts, dE, dN, CTX['ana'], s.get('sk2'))
        B_ = mw = None
        if a.wing_grid:
            B_ = operator(s['fx'], s['fy'], s['J'], wts, dE, dN, grid=WING_GRID)
            mw = B_ @ CTX['W'] if CTX.get('W') is not None else np.zeros(n * n)
            ma_ = ma + mw
        else:
            ma_ = ma
        if 'mo' in s: ma_ = ma_ + s['mo']
        m0 = ma_ if Pt0 is None else ma_ + A_ @ pgrid(s, Pt0)
        c = fit_flux_sky(s['d'], s['w'], m0)
        out.append((A_, ma, c[0], c[1], B_, mw))
    return out

def _acc_wing(idx):
    fs, Pt = CTX['accw']; M = np.zeros((NPW, NPW)); v = np.zeros(NPW); tot = 0.
    for i in idx:
        s = fs[i]
        w = fit_weights(s, unit_model(s, Pt))
        Bw = (s['B'].multiply(np.sqrt(w)[:, None])).tocsr() * s['f']
        M += (Bw.T @ Bw).toarray()
        v += Bw.T @ ((s['d'] - s['sky'] - s['f'] * (unit_model(s, Pt) - s['mw'])) * np.sqrt(w)); tot += np.sum(w * s['f'] ** 2)
    return M, v, tot

def fit_wing(stars, fs, Pt):
    """Coarse two-dimensional wing correction W (one grid for the whole field), fitted to the residuals from the
    analytic profile and the core correction; alternates with the core solve inside the iterations."""
    CTX['accw'] = (fs, Pt)
    chunks = [c for c in np.array_split(np.arange(len(fs)), a.nproc) if len(c)]
    from multiprocessing import get_context
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P_:
        parts = P_.map(_acc_wing, chunks)
    M = sum(p_[0] for p_ in parts); v = sum(p_[1] for p_ in parts); tot = sum(p_[2] for p_ in parts)
    sig = a.wing_prior * ana_profile(GRW ** 2, CTX['ana'])
    M += 1e-4 * tot / NPW * REGW + np.diag(1. / sig ** 2 + (TAPERW <= 0) * 1e3 * tot / NPW + 1e-8 * tot / NPW)
    W = np.linalg.solve(M, v); CTX['W'] = W
    for s in stars:
        s['mw'] = s['B'] @ W
    tw = TAPERW * W
    print('    wing correction: %.2f%% of the flux; rms %.0f%% of the analytic profile between 2.5 and 4 arcsec' %
          (100 * tw.sum() * (GSW / PIX) ** 2, 100 * np.sqrt(np.mean((tw / ana_profile(GRW ** 2, CTX['ana']))[(GRW > 2.5) & (GRW < 4.)] ** 2))), flush=True)


# ---------------- brighter-fatter (Antilogus et al. 2014 boundary-shift model, applied to the model image)
BFK = 8
_by, _bx = np.mgrid[-BFK:BFK + 1, -BFK:BFK + 1].astype(float)
def bf_kernels(r0):
    """Shift (pixels per electron, before the amplitude) of the right boundary (KR: between x and x+1) and
    the top boundary (KT: between y and y+1) of a pixel, as a function of the offset (dy, dx) of that pixel
    from a source charge. Boundaries move toward the charge, with magnitude ~ 1/r^2 (Gruen et al. 2015)."""
    dxr = _bx + 0.5; KR = -dxr / (dxr ** 2 + _by ** 2 + r0 ** 2) ** 1.5
    dyt = _by + 0.5; KT = -dyt / (dyt ** 2 + _bx ** 2 + r0 ** 2) ** 1.5
    return KR, KT
def bf_response(star_e, total_e):
    """Charge moved by boundary shifts for unit serial (x) and parallel (y) amplitudes. star_e: source charge
    (electrons, n x n); total_e: all charge including sky. Returns (dI_serial, dI_parallel) in electrons.
    The factor 1/2 for charge accumulating during the exposure is absorbed in the fitted amplitudes."""
    from scipy.signal import fftconvolve
    KR, KT = CTX['bfk']
    P = BFK + 1
    Q = np.pad(star_e, P); E = np.pad(total_e, P, mode='edge')
    dR = fftconvolve(Q, KR, mode='same'); dT = fftconvolve(Q, KT, mode='same')
    tR = dR * 0.5 * (E + np.roll(E, -1, axis=1))       # into pixel (y, x) from (y, x+1)
    tT = dT * 0.5 * (E + np.roll(E, -1, axis=0))       # into pixel (y, x) from (y+1, x)
    Is = tR - np.roll(tR, 1, axis=1); Ip = tT - np.roll(tT, 1, axis=0)
    sl = (slice(P, P + n), slice(P, P + n))
    return Is[sl], Ip[sl]
def _bf_units(idx):
    stars, Pt = CTX['bfjob']; out = []
    for i in idx:
        s = stars[i]
        cv = s['eper'] * s['gain']                     # electrons per nanomaggy
        star_e = np.maximum(unit_model(s, Pt) * s['f'], 0).reshape(n, n) * cv
        Is, Ip = bf_response(star_e, star_e + s['skye'] + max(s['sky'], 0) * cv)
        out.append(((Is / cv).ravel(), (Ip / cv).ravel()))
    return out

def fit_bf(stars, Pt):
    """Unit brighter-fatter responses of every star from its current model and flux, times the amplitudes of its
    group (its CCD, or the whole exposure); the predicted effect is removed from the star's data
    (s['d'] = s['d0'] - bf), so every fit step sees the model plus brighter-fatter."""
    CTX['bfjob'] = (stars, Pt)
    chunks = [c for c in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c)]
    from multiprocessing import get_context
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P_:
        res = P_.map(_bf_units, chunks)
    amp = CTX['bf_amp']
    for idx, rr in zip(chunks, res):
        for i, (us, up) in zip(idx, rr):
            s = stars[i]; s['bf_s'], s['bf_p'] = us, up
            s['bf'] = amp[s['bfg'], 0] * us + amp[s['bfg'], 1] * up; s['d'] = s['d0'] - s['bf']

def _bf_cross(idx):
    fs, Pt = CTX['bfx']; ng = len(CTX['bf_amp'])
    C = {}; BB = np.zeros((ng, 2, 2)); Bb = np.zeros((ng, 2))
    for i in idx:
        s = fs[i]; g_ = s['bfg']
        w = fit_weights(s, unit_model(s, Pt))
        U = np.vstack([s['bf_s'], s['bf_p']])
        AtWU = (s['A'].T @ (U * w).T) * s['f']                     # (NP, 2)
        if g_ not in C: C[g_] = np.zeros((2, NT, NP))
        C[g_] += np.einsum('t,pk->ktp', s['ft'], AtWU)
        BB[g_] += (U * w) @ U.T; Bb[g_] += (U * w) @ (s['d0'] - s['sky'] - s['f'] * unit_model(s, None))
    return C, BB, Bb

def bf_cross(fs, Pt):
    """Cross terms between the grid values and the brighter-fatter amplitudes (two per group), with the weights
    of the PSF normal equations: returns Cx (NT*NP, 2 ng), BB (ng, 2, 2), Bb (ng, 2)."""
    CTX['bfx'] = (fs, Pt); ng = len(CTX['bf_amp'])
    chunks = [c for c in np.array_split(np.arange(len(fs)), a.nacc) if len(c)]
    from multiprocessing import get_context
    with get_context('fork').Pool(a.nacc, initializer=_pool_threads, initargs=(a.nacc,)) as P_:
        parts = P_.map(_bf_cross, chunks)
    Cx = np.zeros((NT * NP, 2 * ng))
    for p_ in parts:
        for g_, c in p_[0].items():
            Cx[:, 2 * g_] += c[0].ravel(); Cx[:, 2 * g_ + 1] += c[1].ravel()
    return Cx, sum(p_[1] for p_ in parts), sum(p_[2] for p_ in parts)

def _rerender(idx):
    """The analytic image of each star with the current analytic parameters."""
    stars, var = CTX['rr']; out = []
    for i in idx:
        s = stars[i]; wts, dE, dN = _kernel(s, var)
        out.append(ana_render(s['fx'], s['fy'], s['J'], wts, dE, dN, CTX['ana'], s.get('sk2')))
    return out

def refit_wings(stars, fs, Pt, var):
    """Refit the wing component of the analytic profile (its flux fraction and, unless --wing-index-fixed, its power-law
    index) with the star fluxes and the small-scale PSF map held fixed, on the pixels that map cannot reach: each
    pixel is weighted by 1 - taper, which is 0 inside the small-scale PSF map and 1 outside it.  Non-linear least squares
    over the brightest fitting stars; the core profile and the wing scale stay as first fitted (inside the aperture the
    correction absorbs whatever they get wrong).  Updates CTX['ana'] and every star's analytic image; returns the
    change in (fraction, index)."""
    from scipy.optimize import least_squares
    tw0 = time.time(); prm = CTX['ana']
    if any(s_.get('sk2') is not None for s_ in fs[:20]):
        print('    wing refit skipped (PSF width versus wavelength is on)', flush=True); return 0., 0.
    sel = sorted(fs, key=lambda s_: -s_['f'])[:a.wing_nstar]
    fwhm, beta, fw0, aw, bw0, norm = prm[:6]
    a2 = (fwhm / (2. * np.sqrt(2. ** (1. / beta) - 1.))) ** 2; w2 = aw ** 2
    D = []
    WP = CTX.get('wingprof')
    if WP is not None:
        # from the bright stars of the visit: a constant (local sky) and the wing fraction, linear; rings outside the small-scale PSF map
        q = WP['R'] > RCORE + 0.1; r2_ = np.asarray(WP['R'][q], float) ** 2; e_ = np.asarray(WP['E'][q], float); y_ = np.asarray(WP['V'][q], float)
        c_ = norm * PIX ** 2 * (beta - 1.) / (np.pi * a2) * (1. + r2_ / a2) ** (-beta); g_ = norm * PIX ** 2 * (bw0 - 1.) / (np.pi * w2) * (1. + r2_ / w2) ** (-bw0)
        # and the edge of the core, r^-7, which the Moffat core of the fit does not always describe at 2.5 to 4 arcsec
        t_ = (r2_ / 16.) ** -3.5 * 1e-6; A_ = np.c_[(g_ - c_) / e_, 1e-8 / e_, t_ / e_]; hp_ = CTX.get('hprior')
        if hp_ is None: A2_ = np.r_[A_, [[0., 0., 0.05]]]; x_ = np.linalg.lstsq(A2_, np.r_[(y_ - c_) / e_, 0.], rcond=None)[0]
        else:
            # one fit of wing, gray part and cloud light: the rings of this exposure (visit images: own constant) and what the raw frames say (7 to 400 arcsec; mean and covariance)
            Kw = norm * (bw0 - 1.) / np.pi * aw ** (2. * bw0 - 2.); r_ = np.sqrt(r2_); A_ = np.c_[A_, PIX ** 2 * hp_['gray'](r_) / e_, PIX ** 2 * hp_['cloud'](r_) / e_]; Li = np.linalg.cholesky(np.linalg.inv(hp_['cov'])).T; P_ = np.zeros((4, 5)); P_[0, 2] = 0.05; P_[1:, [0, 3, 4]] = Li * np.array([Kw, 1., 1.])
            A2_ = np.r_[A_, P_]; b2_ = np.r_[(y_ - c_) / e_, 0., Li @ hp_['x']]; x_ = np.linalg.lstsq(A2_, b2_, rcond=None)[0]
            if x_[4] < 0.: k_ = [0, 1, 2, 3]; x_ = np.r_[np.linalg.lstsq(A2_[:, k_], b2_, rcond=None)[0], 0.]
            new_ = (float(x_[3]), float(x_[4])); ch_ = max(abs(new_[0] - CTX['hterms'][0]), 20. * abs(new_[1] - CTX['hterms'][1])); CTX['hwing'] = (float(x_[0] * Kw), float(hp_['x'][0])); CTX['hrest'] = ch_
            if ch_ > 2e-3: CTX['hterms'] = new_; CTX['outer'].exp = hp_['terms'](*new_)          # smaller changes are left out: each makes the light of all stars beyond the core new
            print('    joint fit with the raw frames: wing %.4f (raw frames alone %.4f +- %.4f), gray part %.2f (%.2f), cloud %.4f (%.4f)' % (x_[0] * Kw, hp_['x'][0], np.sqrt(hp_['cov'][0, 0]), 1 + new_[0], 1 + hp_['x'][1], new_[1], hp_['x'][2]), flush=True)
        fw1 = float(np.clip(x_[0], 0.001, 0.95)); rs_ = (y_ - c_) / e_ - A_ @ x_
        CTX['oedge'] = float(x_[2] * 1e-6)
        CTX['wing_info'] = (len(y_), float(x_[1] * 1e-8)); CTX['ana'] = (fwhm, beta, fw1, aw, bw0, norm) + tuple(prm[6:]); CTX['rr'] = (stars, var)
        if abs(fw1 - CTX.get('fw_outer', -1.)) > 1e-4 or abs(CTX['oedge'] - CTX.get('ed_outer', 0.)) > 1e-9 or (hp_ is not None and ch_ > 2e-3): set_outer(stars)                 # its field term scales the wing
        from multiprocessing import get_context
        chunks = [c_ for c_ in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c_)]
        with _Workers(a.nproc) as P:
            for idx, res_ in zip(chunks, P.imap(_rerender, chunks)):
                for i, ma_ in zip(idx, res_): stars[i]['ma'] = ma_
        print('    wing from the bright stars (%d rings, %.1f to %.1f arcsec): fraction %.4f -> %.4f, constant %+.2e per pixel, edge of the core %+.2e per pixel at 4 arcsec, chi %.2f; light left over / light %s  (%.0f s)' % (len(y_), WP['R'][q][0], WP['R'][-1], fw0, fw1, x_[1] * 1e-8, CTX['oedge'], np.sqrt(np.mean(rs_ ** 2)), ' '.join('%.1f:%+.0f%%' % (np.sqrt(r2_[k]), 100 * rs_[k] * e_[k] / WP['LIGHT'][q][k]) for k in range(0, len(r2_), 5)), time.time() - tw0), flush=True)
        return fw1 - fw0, 0.
    for s_ in sel:
        wts, dE, dN = _kernel(s_, var); wts = np.asarray(wts, float); kp = wts > 0
        ox = (PX - s_['fx']).ravel(); oy = (PY - s_['fy']).ravel(); J = s_['J']
        sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy; rp = np.hypot(sE, sN)
        tw = np.where(rp <= RCORE - a.taper, 0., np.where(rp >= RCORE, 1., 0.5 * (1 - np.cos(np.pi * (rp - (RCORE - a.taper)) / a.taper))))
        m = (tw > 0) & (s_['w'] > 0)
        if m.sum() < 20: continue
        r2 = (sE[m][None, :] - np.asarray(dE, float)[kp][:, None] - prm[6]) ** 2 + (sN[m][None, :] - np.asarray(dN, float)[kp][:, None] - prm[7]) ** 2
        wk_ = wts[kp][:, None]
        core = (wk_ * (beta - 1.) / (np.pi * a2) * (1. + r2 / a2) ** (-beta)).sum(axis=0) * PIX ** 2
        corr = (unit_model(s_, Pt) - s_['ma'])[m]                       # correction (and wing grid) per unit flux
        y = (s_['d'] - s_['sky'])[m] / s_['f'] - corr                     # data per unit flux, less the small-scale PSF map
        D.append((np.log1p(r2 / w2), wk_, core, y, np.sqrt(s_['w'][m] * tw[m]) * s_['f']))
    if len(D) < 20:
        print('    wing refit skipped (too few stars)', flush=True); return 0., 0.
    def resid(x):
        fw = x[0]; bw = x[1] if len(x) > 1 else bw0
        out = []
        for lr, wk_, core, y, sw in D:
            wing = (wk_ * np.exp(-bw * lr)).sum(axis=0) * (bw - 1.) / (np.pi * w2) * PIX ** 2
            out.append(sw * (y - norm * ((1. - fw) * core + fw * wing)))
        return np.concatenate(out)
    x0 = [fw0] if a.wing_index_fixed else [fw0, bw0]
    c0 = float(np.sum(resid(x0) ** 2)); npx = sum(len(d_[3]) for d_ in D)
    if a.wing_index_fixed: res = least_squares(resid, x0, bounds=([0.], [0.9]), x_scale=[0.05], max_nfev=40)
    else: res = least_squares(resid, x0, bounds=([0., 1.05], [0.9, 3.5]), x_scale=[0.05, 0.3], max_nfev=60)
    fw1 = float(res.x[0]); bw1 = bw0 if a.wing_index_fixed else float(res.x[1])
    CTX['ana'] = (fwhm, beta, fw1, aw, bw1, norm) + tuple(prm[6:])
    CTX['rr'] = (stars, var)
    from multiprocessing import get_context
    chunks = [c_ for c_ in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c_)]
    with _Workers(a.nproc) as P:
        for idx, res_ in zip(chunks, P.imap(_rerender, chunks)):
            for i, ma_ in zip(idx, res_): stars[i]['ma'] = ma_
    print('    wing refit on %i stars, %i pixels outside the aperture: fraction %.4f -> %.4f, index %.3f -> %.3f (wings fall as r^-%.2f); '
          'reduced chi2 there %.3f -> %.3f  (%.0f s)' % (len(D), npx, fw0, fw1, bw0, bw1, 2 * bw1, c0 / npx, float(np.sum(res.fun ** 2)) / npx, time.time() - tw0), flush=True)
    return fw1 - fw0, bw1 - bw0

def set_chrom_width(stars, fit_gaia, band):
    """PSF width versus wavelength to first order (--chrom-width).  A wavelength bin at lambda_k is broader than the
    PSF of the band by a Gaussian of variance beta x sig_atm^2 x q_k, q_k = -2 ln(lambda_k / lambda_ref), the first
    order in beta of sig_atm^2 ((lambda_k/lambda_ref)^(-2 beta) - 1).  Summed over a star's bins with its photon weights
    this is (i) a round second moment beta sig_atm^2 Q, Q = <q>, and (ii) because q and the displacement D of a bin
    (refraction, lateral color) change together along the spectrum, a lopsided term -beta sig_atm^2 Cov(q, D) . grad
    of the Laplacian term.  The median of Q and of Cov over the fitting stars is removed: what is common to all stars
    is already in the small-scale PSF map, so beta is measured only by how stars of different color differ.
    Per star: s['cb'] = sig_atm^2 x (Q - median, -(Cov_E - median), -(Cov_N - median)) [arcsec^2, arcsec^3, arcsec^3]."""
    sig2 = max((CTX['ana'][0] / 2.3548) ** 2 - PIX ** 2 / 12., 1e-4); CTX['sig_atm'] = float(np.sqrt(sig2))
    for s in stars:
        w = np.asarray(s['wk'], float); w = w / w.sum(); q = -2. * np.log(psf_lam(s['lk'], LREF[band]) / LREF[band])
        Q = w @ q; dE = np.asarray(s['dE'], float); dN = np.asarray(s['dN'], float)
        s['_bq'] = np.array([Q, w @ ((q - Q) * (dE - w @ dE)), w @ ((q - Q) * (dN - w @ dN))])
    med = np.median([s['_bq'] for s in fit_gaia], axis=0); CTX['cw_med'] = np.array(med, float)
    for s in stars:
        b = s.pop('_bq') - med; s['cb'] = sig2 * np.array([b[0], -b[1], -b[2]])
    cb = np.array([s['cb'] for s in fit_gaia])
    print('width versus wavelength (first order): sigma_atm %.3f arcsec; per unit beta the round moment differs between stars by %.4f arcsec^2 rms, '
          'the lopsided term by %.5f arcsec^3 rms; beta %s' % (CTX['sig_atm'], cb[:, 0].std(), np.hypot(cb[:, 1], cb[:, 2]).std(),
          'fitted' if a.cw_fit else 'held at %.2f' % a.cw_value), flush=True)

def recenter(stars, Pt, tag):
    """--center-mode recenter: move the first moment of the small-scale PSF map into the star positions.
    For each field term t the first moment of the tapered map is M_t = sum(node coordinate x G_t) (grid step / pixel)^2
    [arcsec x flux].  Adding delta_t . grad(analytic profile) to G_t shifts the PSF inside the map by -delta_t and
    changes that moment by -delta_t F, F = -sum(coordinate x taper x d(analytic)/d(coordinate)) (grid step / pixel)^2,
    the flux the map radius holds; so delta_t = M_t / F makes the moment of every term exactly zero.  Over the field the
    shift is sum_t f_t(xi, eta) delta_t, a polynomial in the fit's own field terms: every star is moved by it, and the
    polynomial accumulates in CTX['astpoly'] [mas].  The model images are unchanged to first order in the shift."""
    cE = np.tile(gax, NG); cN = np.repeat(gax, NG); k_ = (GSA / PIX) ** 2
    _, dA = ana_profile(cE ** 2 + cN ** 2, CTX['ana'], deriv=True); gE = 2. * cE * dA; gN = 2. * cN * dA
    F_ = -float(np.sum(cE * TAPER * gE)) * k_
    d = np.array([[(cE @ (TAPER * Pt[t])) * k_ / F_, (cN @ (TAPER * Pt[t])) * k_ / F_] for t in range(NT)])        # (NT, 2) [arcsec]
    Pn = Pt + d[:, 0:1] * gE[None, :] + d[:, 1:2] * gN[None, :]
    sh = np.array([s['ft'] @ d for s in stars])                    # [arcsec] E, N at each star
    for s, e_ in zip(stars, sh):
        dp_ = np.linalg.solve(s['J0'], e_)
        s['fx'] += dp_[0]; s['fy'] += dp_[1]; s['fx0'] += dp_[0]; s['fy0'] += dp_[1]
    CTX['astpoly'] = CTX['astpoly'] + 1000. * d
    tot = np.array([s['ft'] @ CTX['astpoly'] for s in stars])
    left = np.array([(cE @ (TAPER * Pn[0])) * k_, (cN @ (TAPER * Pn[0])) * k_]) * 1000.
    print('re-centering after %s: first moment of the map at the field center E %+.1f N %+.1f mas, rms over the stars %.1f, %.1f mas; moved into the '
          'positions (left in the map %+.3f, %+.3f mas).  Astrometric polynomial so far: field center E %+.1f N %+.1f mas, rms over the stars %.1f, %.1f mas' %
          (tag, 1000. * d[0, 0], 1000. * d[0, 1], 1000. * sh[:, 0].std(), 1000. * sh[:, 1].std(), left[0], left[1],
           CTX['astpoly'][0, 0], CTX['astpoly'][0, 1], tot[:, 0].std(), tot[:, 1].std()), flush=True)
    return Pn

def _mom_normal_fit(idx):
    """Per fitting star: normal equations for three second moments (sxx, syy, sxy) of a small extra kernel, from the
    star's residual from the rest of the model (its present value of the smooth moment map taken out)."""
    fs, Pt = CTX['momfit']; Bm = CTX['sbasis']; out = []
    for i in idx:
        s = fs[i]
        mu = unit_model(s, Pt); w = fit_weights(s, mu)
        V = (s['A'] @ Bm.T) * s['f']
        cur = s['A'] @ (s['cm'] @ Bm) if 'cm' in s else 0.
        r = s['d'] - s['sky'] - s['f'] * (mu - cur)
        out.append((V.T @ (V * w[:, None]), V.T @ (w * r)))
    return out

def moment_at(q, kd, xy, Mi, vi, sigma, skip=None, prior=0.01):
    """Three second moments at focal-plane position q [arcmin]: fitted to the fitting stars around it, each weighted by a
    Gaussian of width sigma [arcmin] in its distance; a weak prior (rms `prior` arcsec^2 about zero) where there are no stars."""
    idx = np.array(kd.query_ball_point(q, 3. * sigma), int)
    if skip is not None: idx = idx[idx != skip]
    if not len(idx): return np.zeros(3), 0.
    k = np.exp(-0.5 * np.sum((xy[idx] - q) ** 2, axis=1) / sigma ** 2)
    return np.linalg.solve(np.einsum('i,ijk->jk', k, Mi[idx]) + np.eye(3) / prior ** 2, k @ vi[idx]), float(k.sum())

def update_moment_map(stars, fitset, Pt, tag):
    """Smooth map of second moments of the exposure (on by default; --no-mom-map).  What the focal-plane polynomial and
    the static per-CCD table leave in the PSF size and shape is a field that is coherent over several arcmin and crosses
    CCD edges.  At each star the three moments are fitted to the residuals of the fitting stars around it (Gaussian
    weights in distance; a fitting star does not use itself, so its own chi^2 stays an honest test) and enter the
    model as (sxx Pxx + syy Pyy)/2 + sxy Pxy, like the static term.  The map is estimated from the residuals of a
    finished stage and held fixed in the next; it is not a free term of the linear solve."""
    from multiprocessing import get_context
    tm = time.time(); set_static_basis(Pt)
    fs = [s for s in fitset if s['f'] > 0 and not s.get('clipped', False) and not s.get('bad', False)]
    CTX['momfit'] = (fs, Pt)
    chunks = [c for c in np.array_split(np.arange(len(fs)), 4 * a.nproc) if len(c)]
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(_mom_normal_fit, chunks)
    Mi = np.array([m_ for r_ in res for m_, _ in r_]); vi = np.array([v_ for r_ in res for _, v_ in r_])
    ok = np.all(np.isfinite(Mi.reshape(len(Mi), -1)), axis=1) & np.all(np.isfinite(vi), axis=1)
    fs = [s for s, o_ in zip(fs, ok) if o_]; Mi, vi = Mi[ok], vi[ok]
    xy = np.array([[s['xi'], s['eta']] for s in fs]) * 60.
    if a.mom_sigma: sigma = float(a.mom_sigma)
    else:           # about 10 fitting stars under the kernel, between 1 and 3 arcmin (a DECam CCD covers 160.7 arcmin^2)
        dens = len(fs) / (160.7 * len({s['ccd'] for s in stars})); sigma = float(np.clip(np.sqrt(10. / (2. * np.pi * dens)), 1., 3.))
    kd = cKDTree(xy); row = {id(s): k for k, s in enumerate(fs)}; nn = []; CTX['mom_ids'] = set(row)
    for s in stars:
        s['cm'], k_ = moment_at(np.array([s['xi'], s['eta']]) * 60., kd, xy, Mi, vi, sigma, skip=row.get(id(s)))
        nn.append(k_)
    CTX['mom_store'] = (xy, Mi, vi, sigma)
    cm = np.array([s['cm'] for s in stars])
    print('smooth moment map after %s: Gaussian sigma %.2f arcmin, %i fitting stars, summed kernel weight per star median %.1f; moments rms over the stars: '
          'round %.4f, elongation %.4f, %.4f arcsec^2  (%.0f s)' % (tag, sigma, len(fs), np.median(nn), (0.5 * (cm[:, 0] + cm[:, 1])).std(),
          (0.5 * (cm[:, 0] - cm[:, 1])).std(), cm[:, 2].std(), time.time() - tm), flush=True)

def check_grid(stars, half):
    """The grid of a focal-plane map (half-width `half` [arcmin]) must hold every star: outside of it a renderer has nothing."""
    m = 60. * max(max(abs(s['xi']), abs(s['eta'])) for s in stars)
    if m > half: raise ValueError('stars reach %.1f arcmin from the axis along XI or ETA, the maps of the PSF end at %.1f' % (m, half))

def moment_map_image(step=1.0, half=69):
    """The smooth moment map on a regular grid of the focal plane, for the PSF file: (3, 2 half + 1, 2 half + 1), axes eta
    then xi, `step` arcmin apart, centered on the boresight.  Same weights as at the stars, all fitting stars used."""
    if CTX.get('mom_store') is None: return None
    xy, Mi, vi, sigma = CTX['mom_store']; kd = cKDTree(xy); ax = np.arange(-half, half + 1) * step
    from multiprocessing import get_context
    CTX['momimg'] = (kd, xy, Mi, vi, sigma, ax)
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P: img = np.array(P.map(_moment_row, range(len(ax)), chunksize=2)).transpose(1, 0, 2)
    return img, step, sigma

def _moment_row(j):
    kd, xy, Mi, vi, sigma, ax = CTX['momimg']
    return np.array([moment_at(np.array([x, ax[j]]), kd, xy, Mi, vi, sigma)[0] for x in ax]).T

def fit_variant(stars, var, fitset, tag=None, Pt0=None, niter=None, mom=False):
    """One fit stage of the small-scale PSF map (the analytic profile is fixed): build the operators at the stars'
    current positions and Jacobians, iterate solve / flux refit / rejection until the rejected set is unchanged,
    then every star's chi^2 and a refit with its position free."""
    tag = tag or var
    if var == 'achro':
        Wk = np.array([s['wk'] for s in stars]); mw = Wk.mean(axis=0)
        mE = (Wk * np.array([s['dE'] for s in stars])).sum(axis=0) / Wk.sum(axis=0)
        mN = (Wk * np.array([s['dN'] for s in stars])).sum(axis=0) / Wk.sum(axis=0)
        CTX['achro_kernel'] = (mw, mE, mN)
    tb = time.time()
    if a.ccd_static or a.mom_map or a.cw_on: set_static_basis(Pt0)
    if CTX.get('ana') is not None: set_outer(stars)          # at the positions of this stage
    CTX['ops'] = (stars, var, Pt0)
    chunks = [c for c in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c)]
    from multiprocessing import get_context
    with _Workers(a.nproc) as P:
        for idx, res in zip(chunks, P.imap(_build_ops, chunks)):
            for i, (A_, ma_, f_, sky_, B_, mw_) in zip(idx, res):
                stars[i]['A'] = A_; stars[i]['ma'] = ma_; stars[i]['f'] = f_; stars[i]['sky'] = sky_
                if B_ is not None: stars[i]['B'] = B_; stars[i]['mw'] = mw_
    print('    operators built %.0f s' % (time.time() - tb), flush=True)
    Pt = Pt0     # warm start: later stages begin from the previous stage's correction
    ctot_prev = 0.; converged = False
    if a.bf:
        fit_bf(stars, Pt)          # brighter-fatter from the current model (analytic only at the very start)
        for s in stars:
            c = fit_flux_sky(s['d'], s['w'], unit_model(s, Pt)); s['f'], s['sky'] = c
    cE = np.tile(gax, NG); cN = np.repeat(gax, NG)
    CEN = np.array([TAPER * cE, TAPER * cN])          # [arcsec] first-moment vectors of the small-scale PSF map
    wing_conv = True
    for it in range((niter or a.niter) + (0 if a.no_wing_refit else 4)):
        t0 = time.time()
        fs = [s for s in fitset if s['f'] > 0 and not s.get('clipped', False) and not s.get('bad', False)]
        if not a.no_wing_refit:
            # wings first, from the previous small-scale PSF map and fluxes; the map is then solved again below, so the
            # iterations always end with a correction that matches the final wings
            if Pt is None: wing_conv = False
            else:
                dfw_, dbw_ = refit_wings(stars, fs, Pt, var)
                wing_conv = abs(dfw_) < 0.002 and abs(dbw_) < 0.01
        joint_bf = a.bf_mode in ('fit', 'ccd')
        if joint_bf:
            for s_ in stars: s_['d'] = s_['d0']          # amplitudes are refitted jointly with the small-scale PSF map below
            Cx, BB, Bb = bf_cross(fs, Pt)
        # smoothness weight per spatial term: --lam for the mean correction, --lam-hi for the terms that describe its
        # variation over the focal plane (default: the same)
        lt = np.full(NT, a.lam if a.lam_hi is None else a.lam_hi); lt[0] = a.lam
        if a.accel != 'off' and not joint_bf and not a.dump_normal:
            # the same normal equations and regularization, built and solved by fp_accel.py (CPU band form or GPU).
            # fp_accel.solve_normal repeats the regularization terms of the branch below: change both together
            from legacypipe.forward import fp_accel
            CTX['acc'] = (fs, Pt)
            # few processes here and in the accumulation: with this much data in the parent, starting a process costs
            # more than the work it would save
            npi_ = min(a.nproc, 16)
            chunks_ = [c for c in np.array_split(np.arange(len(fs)), 4 * npi_) if len(c)]
            with _Workers(npi_) as P:
                res_ = [r_ for part_ in P.map(_acc_inputs, chunks_) for r_ in part_]
            for s_, r_ in zip(fs, res_):
                if r_[0] is not None: s_['_coo'] = (s_['A'],) + r_[0]      # kept until the operator is rebuilt
            D_ = dict(a_row=np.concatenate([s_['_coo'][1] for s_ in fs]), a_col=np.concatenate([s_['_coo'][2] for s_ in fs]),
                      a_val=np.concatenate([s_['_coo'][3] for s_ in fs]), a_start=np.concatenate([[0], np.cumsum([len(s_['_coo'][1]) for s_ in fs])]),
                      w=np.array([r_[1] for r_ in res_]), r=np.array([r_[2] for r_ in res_]),
                      f=np.array([s_['f'] for s_ in fs]), ft=np.array([s_['ft'] for s_ in fs]), reg=REG, lt=lt,
                      ridge_abs=np.array([reg_ridge(t_) for t_ in range(NT)]), outside=(TAPER <= 0), u=TAPER * APW,
                      cen=CEN, mu_cen=a.mu_center)
            del res_
            t1 = time.time()
            dt_ = 'float32' if (a.accel == 'torch' and a.accel_device == 'mps') else 'float64'   # Apple GPUs: single precision only
            pq_, tm_ = fp_accel.solve_normal(D_, fp_accel.backend(a.accel, a.accel_device, dt_), batch=a.batch,
                                             solve_on='cpu' if dt_ == 'float32' else 'same', verbose=False, procs=min(a.nacc, 8))
            pp = pq_.ravel(); del D_, pq_
            print('    accumulate %.0f s, assemble %.0f s, solve %.0f s  (fp_accel %s: inputs %.1f, prepare %.1f, accumulate %.1f s)' %
                  (t1 - t0 + tm_['prepare'] + tm_['accumulate'], tm_['assemble'], tm_['solve'], a.accel, t1 - t0, tm_['prepare'], tm_['accumulate']), flush=True)
        else:
            CTX['acc'] = (fs, Pt)
            edges = np.linspace(0, NP, a.nacc + 1).astype(int)
            with get_context('fork').Pool(a.nacc, initializer=_pool_threads, initargs=(a.nacc,)) as P:
                parts = P.map(_accumulate, [(edges[k], edges[k + 1]) for k in range(a.nacc)])
            t1 = time.time()
            ATA4 = np.empty((NT, NT, NP, NP)); ATb = np.empty((NT, NP))
            for k, q in enumerate(parts):
                r0, r1 = edges[k], edges[k + 1]
                ATA4[:, :, r0:r1, :] = q[0].reshape(NT, NT, r1 - r0, NP); ATb[:, r0:r1] = q[1]
            tot = parts[0][2]
            del parts
            Big = ATA4.transpose(0, 2, 1, 3).reshape(NT * NP, NT * NP)
            del ATA4
            # smoothness penalty per spatial term: --lam for the mean correction, --lam-hi for the terms that describe
            # its variation over the focal plane (default: the same); plus a small ridge
            Big += np.kron(np.diag(lt * tot / NP), REG) + 1e-8 * tot / NP * np.eye(NT * NP)
            for t_ in range(NT):
                sl_ = slice(t_ * NP, (t_ + 1) * NP)
                # prior toward the analytic profile beyond the core (--reg-mean, --reg-var); nodes outside the aperture
                # have no effect on the model and are held at zero
                Big[sl_, sl_][np.diag_indices(NP)] += reg_ridge(t_) + (TAPER <= 0) * 1e3 * tot / NP
                if t_ > 0:
                    # the terms describing variation over the field add no flux inside the normalization aperture: their
                    # (tapered) sums there are held at zero, so the PSF integrates to the same value at every field point
                    Big[sl_, sl_] += 1e2 * tot / NP * np.outer(TAPER * APW, TAPER * APW)
                # zero first moment (E and N) of every term: a shift of the PSF belongs to astrometry
                Big[sl_, sl_] += a.mu_center * tot / NP * (np.outer(CEN[0], CEN[0]) + np.outer(CEN[1], CEN[1]))
            t2 = time.time()
            import scipy.linalg as sla
            if joint_bf:
                # [Big C; C^T BB] [p; amp] = [ATb; Bb]: Cholesky of Big with 1 + 2 ng right-hand sides, then the Schur complement
                ng = len(CTX['bf_amp'])
                X = sla.cho_solve(sla.cho_factor(Big, overwrite_a=True, check_finite=False),
                                  np.column_stack([ATb.ravel(), Cx]), check_finite=False); del Big
                BBf = np.zeros((2 * ng, 2 * ng))
                for g_ in range(ng): BBf[2 * g_:2 * g_ + 2, 2 * g_:2 * g_ + 2] = BB[g_]
                Sc = BBf - Cx.T @ X[:, 1:]; rhs = Bb.ravel() - Cx.T @ X[:, 0]
                if a.bf_mode == 'ccd':
                    # weak prior (100% of the default value) so that CCDs with few bright stars stay finite
                    a0 = np.tile(CTX.get('bf_prior', BF_DEFAULT), ng); Sc = Sc + np.diag(1. / a0 ** 2); rhs = rhs + 1. / a0
                amp = np.linalg.solve(Sc, rhs); err = np.sqrt(np.abs(np.diag(np.linalg.inv(Sc))))
                pp = X[:, 0] - X[:, 1:] @ amp
                CTX['bf_amp'] = amp.reshape(ng, 2); CTX['bf_err'] = err.reshape(ng, 2)
                for s_ in stars:
                    s_['bf'] = CTX['bf_amp'][s_['bfg'], 0] * s_['bf_s'] + CTX['bf_amp'][s_['bfg'], 1] * s_['bf_p']; s_['d'] = s_['d0'] - s_['bf']
                am = np.median(CTX['bf_amp'], axis=0); em = np.median(CTX['bf_err'], axis=0)
                print('    brighter-fatter amplitudes (joint, %i group%s): median serial %.3e (+- %.1e), parallel %.3e (+- %.1e) pixel per electron' %
                      (ng, '' if ng == 1 else 's', am[0], em[0], am[1], em[1]), flush=True)
            else:
                if Big.shape[0] > 30000:
                    # scipy.linalg.solve fails with 'Memory error' at this size (45375 unknowns for LSSTCam, 95 GB of 488 GB in use):
                    # LAPACK Cholesky directly, in place on the Fortran-ordered view of the symmetric matrix
                    from scipy.linalg import lapack as _lp
                    c_, info_ = _lp.dpotrf(Big.T, lower=1, overwrite_a=1, clean=0)
                    if info_ != 0: raise RuntimeError('Cholesky of the normal matrix failed (info %d)' % info_)
                    pp, info_ = _lp.dpotrs(c_, ATb.ravel(), lower=1); del c_
                    if info_ != 0: raise RuntimeError('Cholesky solve failed (info %d)' % info_)
                else:
                    pp = sla.solve(Big, ATb.ravel(), assume_a='pos', overwrite_a=True, check_finite=False)
                del Big
            print('    accumulate %.0f s, assemble %.0f s, solve %.0f s' % (t1 - t0, t2 - t1, time.time() - t2), flush=True)
        if a.dump_normal:
            t_solve_ = time.time() - t2; rows_, cols_, vals_, st_ = [], [], [], [0]; wv_, rv_ = [], []
            for s in fs:
                m0u_ = unit_model(s, None); sg_ = sgrid(s); m0_ = m0u_ if sg_ is None else m0u_ + s['A'] @ sg_
                A_ = s['A'].tocoo()
                rows_.append(A_.row.astype(np.int32)); cols_.append(A_.col.astype(np.int32)); vals_.append(A_.data.astype(np.float64)); st_.append(st_[-1] + A_.nnz)
                wv_.append(fit_weights(s, unit_model(s, Pt))); rv_.append(s['d'] - s['sky'] - s['f'] * m0_)
            np.savez(a.dump_normal, a_row=np.concatenate(rows_), a_col=np.concatenate(cols_), a_val=np.concatenate(vals_), a_start=np.array(st_, np.int64),
                     w=np.array(wv_), r=np.array(rv_), f=np.array([s['f'] for s in fs]), ft=np.array([s['ft'] for s in fs]),
                     reg=REG, lt=lt, ridge_abs=np.array([reg_ridge(t_) for t_ in range(NT)]), outside=(TAPER <= 0), u=TAPER * APW,
                     p_ref=pp, tot=tot, t_ref=np.array([t1 - t0, t2 - t1, t_solve_]),
                     meta=np.array([a.expnum, NT, NP, NG, n * n, a.nacc, a.nproc, len(fs)], np.int64))
            print('dump: %i stars, %i operator elements, written to %s; stopping' % (len(fs), st_[-1], a.dump_normal), flush=True)
            sys.exit(0)
        Pt = pp.reshape(NT, NP)
        if a.wing_grid:
            fit_wing(stars, fs, Pt)
        # normalization: the PSF at the field center, analytic profile plus correction (sum of the tapered grid values
        # x (grid step / pixel)^2), integrates to 1 within RNORM of the star position (over the whole sky if RNORM = 0)
        Sn = psf_sums(Pt[0], CTX['ana'], CTX['W'] if a.wing_grid else None)['norm'] / (1. - CTX.get('oenc', 0.))      # the fixed outer light keeps its share
        if a.wing_grid:
            CTX['W'] = CTX['W'] / Sn
        Pt /= Sn; CTX['ana'] = CTX['ana'][:5] + (CTX['ana'][5] / Sn,) + CTX['ana'][6:]
        g0 = TAPER * Pt[0]; a0_ = ana_profile(0., CTX['ana'])
        print('    correction: %.2f%% of the flux; at the center %+.1f%% of the analytic peak; first moment E %+.1f N %+.1f mas (of the whole PSF)' %
              (100 * g0.sum() * (GSA / PIX) ** 2, 100 * g0[NP // 2] / a0_, 1e3 * (cE @ g0) * (GSA / PIX) ** 2, 1e3 * (cN @ g0) * (GSA / PIX) ** 2), flush=True)
        for s in stars:
            s['ma'] = s['ma'] / Sn
            if 'mw' in s: s['mw'] = s['mw'] / Sn
            m = unit_model(s, Pt)
            c = fit_flux_sky(s['d'], s['w'], m); s['f'], s['sky'] = c
            if a.model_var:
                s['w'] = np.where(s['w_cp'] > 0, 1. / (s['vb'] + max(c[0], 0.) * np.clip(m, 0., None) / CTX['evar'].get(s['ccd'], CTX['evar'][None])), 0.)
                c = fit_flux_sky(s['d'], s['w'], m); s['f'], s['sky'] = c
            s['rchi'] = np.sum(s['w'] * (s['d'] - c[0] * m - c[1]) ** 2) / max(np.sum(s['w'] > 0) - 2, 1)
        if a.ccd_static and a.ccd_static_fit:
            # one amplitude for the exposure: Gauss-Newton step on the fitting stars' residuals (linear in the amplitude)
            num_ = den_ = 0.
            for s in fs:
                if not s['f'] > 0: continue
                m_ = unit_model(s, Pt); v_ = s['f'] * (s['A'] @ (s['cs'] @ CTX['sbasis'])); w_ = fit_weights(s, m_)
                num_ += np.sum(w_ * v_ * (s['d'] - s['sky'] - s['f'] * m_)); den_ += np.sum(w_ * v_ ** 2)
            if den_ > 0:
                CTX['sstat'] = float(CTX['sstat'] + num_ / den_)
                print('    static per-CCD term: amplitude %.3f (step %+.3f, +- %.3f)' % (CTX['sstat'], num_ / den_, 1. / np.sqrt(den_)), flush=True)
                for s in stars:
                    c = fit_flux_sky(s['d'], s['w'], unit_model(s, Pt)); s['f'], s['sky'] = c
                    s['rchi'] = np.sum(s['w'] * (s['d'] - c[0] * unit_model(s, Pt) - c[1]) ** 2) / max(np.sum(s['w'] > 0) - 2, 1)
        beta_conv = True
        if a.cw_fit and var == 'chrom':
            # PSF width versus wavelength: the model is linear in beta, so one least-squares step on the fitting stars' residuals
            num_ = den_ = 0.
            for s in fs:
                if not s['f'] > 0: continue
                m_ = unit_model(s, Pt); v_ = s['f'] * (s['A'] @ bpattern(s)); w_ = fit_weights(s, m_)
                num_ += np.sum(w_ * v_ * (s['d'] - s['sky'] - s['f'] * m_)); den_ += np.sum(w_ * v_ ** 2)
            if den_ > 0:
                st_ = num_ / den_; b_old_ = CTX['beta_w']
                CTX['beta_w'] = float(np.clip(b_old_ + st_, -1., 2.)); CTX['beta_err'] = float(1. / np.sqrt(den_)); beta_conv = abs(CTX['beta_w'] - b_old_) < 0.02
                print('    width versus wavelength: beta %.3f (step %+.3f, +- %.3f)' % (CTX['beta_w'], CTX['beta_w'] - b_old_, CTX['beta_err']), flush=True)
                for s in stars:
                    m_ = unit_model(s, Pt); c = fit_flux_sky(s['d'], s['w'], m_); s['f'], s['sky'] = c
                    s['rchi'] = np.sum(s['w'] * (s['d'] - c[0] * m_ - c[1]) ** 2) / max(np.sum(s['w'] > 0) - 2, 1)
        if a.clip > 0:
            # reject fitting stars whose reduced chi2 is far above that of stars of the same magnitude
            fz = [s for s in fitset if s['f'] > 0 and not s.get('bad', False)]
            gm = np.array([s['g'] for s in fz]); rc = np.array([s['rchi'] for s in fz])
            bins = np.floor(gm * 2) / 2
            med = {b_: np.median(rc[bins == b_]) for b_ in np.unique(bins)}
            before = {id(s) for s in fz if s.get('clipped', False)}
            for s, b_, r_ in zip(fz, bins, rc):
                s['clipped'] = bool(r_ > a.clip * med[b_])
            after = {id(s) for s in fz if s['clipped']}
            print('    clipped %i of %i fitting stars (reduced chi2 > %.1f x median at their magnitude); %i newly clipped, %i restored' %
                  (len(after), len(fz), a.clip, len(after - before), len(before - after)), flush=True)
            converged = it > 0 and len(after ^ before) <= max(2, 2e-4 * len(fz))
            ctot = float(np.sum([s['rchi'] for s in fz if not s['clipped']]))
            if it > 0 and ctot_prev > 0:
                print('    summed reduced chi2 of the unclipped fitting stars changed by %+.3f%%' % (100 * (ctot / ctot_prev - 1)), flush=True)
            ctot_prev = ctot
        if a.bf:
            fit_bf(stars, Pt)
            for s in stars:
                c = fit_flux_sky(s['d'], s['w'], unit_model(s, Pt)); s['f'], s['sky'] = c
        print('  %s iteration %i  %.0f s' % (tag, it, time.time() - t0), flush=True)
        if a.clip > 0 and converged and wing_conv and beta_conv:
            print('  %s: rejection%s unchanged, iterations stop' % (tag, '' if a.no_wing_refit else ' and wings'), flush=True)
            break
    if mom:
        update_moment_map(stars, fitset, Pt, tag)
        for s in stars:
            c = fit_flux_sky(s['d'], s['w'], unit_model(s, Pt)); s['f'], s['sky'] = c
    for s in stars:
        m = unit_model(s, Pt) * s['f'] + s['sky']
        s['chi2_' + tag] = np.sum(s['w'] * (s['d'] - m) ** 2)
        s['mod_' + tag] = m.astype(np.float32); s['skyfit_' + tag] = s['sky']
        del s['A']; s.pop('_coo', None)
        if 'B' in s: del s['B']
    # free-centroid refits (flux, sky, 2-D offset) of every star, in parallel
    tf = time.time()
    CTX['free'] = (stars, Pt, var)
    chunks = np.array_split(np.arange(len(stars)), a.nproc)
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(_free_fit, [c for c in chunks if len(c)])
    for idx, rr in zip([c for c in chunks if len(c)], res):
        for i, r_ in zip(idx, rr):
            s = stars[i]
            s['chi2free_' + tag], s['dx_' + tag], s['dy_' + tag], s['modfree_' + tag], s['skyfree_' + tag] = r_
    print('    free-centroid refits %.0f s' % (time.time() - tf), flush=True)
    return Pt

def _ccdmap_solve(args):
    """One CCD: its own small-scale PSF map (and, for degree 1, the map's gradients across the CCD), fitted to the
    fitting stars' residuals from everything else in the model.  The prior is a Gaussian per node of width
    WIDTH x the analytic profile about zero, so the map is the part of the residual the stars of this CCD agree on,
    shrunk toward the focal-plane model where they are few or faint.  Same smoothness penalty and taper as the
    focal-plane terms, and no flux added inside the normalization aperture."""
    import scipy.linalg as sla
    idx, width = args
    stars, Pt = CTX['cm']
    nct = len(stars[idx[0]]['ct'])
    M = np.zeros((nct * NP, nct * NP)); v = np.zeros(nct * NP); tot = 0.
    for i in idx:
        s = stars[i]
        mu = unit_model(s, Pt)
        w = fit_weights(s, mu)
        Aw = s['A'].multiply(np.sqrt(w)[:, None]).tocsr() * s['f']
        r = (s['d'] - s['sky'] - s['f'] * (mu - s['A'] @ s['Pc'])) * np.sqrt(w)
        AtA = (Aw.T @ Aw).toarray(); Atb = Aw.T @ r
        if nct == 1:
            M += AtA; v += Atb
        else:
            M += np.kron(np.outer(s['ct'], s['ct']), AtA); v += np.kron(s['ct'], Atb)
        tot += np.sum(w * s['f'] ** 2)
    rid = 1. / (width * ana_profile(GR ** 2, CTX['ana'])) ** 2
    for k_ in range(nct):
        sl_ = slice(k_ * NP, (k_ + 1) * NP)
        M[sl_, sl_] += a.lam * tot / NP * REG + 1e-8 * tot / NP * np.eye(NP) + 1e2 * tot / NP * np.outer(TAPER * APW, TAPER * APW)
        M[sl_, sl_][np.diag_indices(NP)] += rid + (TAPER <= 0) * 1e3 * tot / NP
    pc = sla.solve(M, v, assume_a='pos', overwrite_a=True, check_finite=False)
    return pc.reshape(nct, NP)

def _ccdmom_solve(args):
    """One CCD: instead of a free map, three second moments (sxx, syy, sxy) of a small extra kernel, and for degree 1
    their gradients across the CCD: the map is restricted to (sxx Pxx + syy Pyy)/2 + sxy Pxy.  3 or 9 numbers per CCD,
    fitted to the residuals of the CCD's fitting stars; no prior.  Returned as a map (nct, NP), like _ccdmap_solve."""
    idx, _ = args
    stars, Pt = CTX['cm']; Bm = CTX['mbasis']
    nct = len(stars[idx[0]]['ct']); M = np.zeros((3 * nct, 3 * nct)); v = np.zeros(3 * nct)
    for i in idx:
        s = stars[i]
        mu = unit_model(s, Pt); w = fit_weights(s, mu)
        V = (s['A'] @ Bm.T) * s['f']                                   # (pixels, 3)
        D = np.hstack([c_ * V for c_ in s['ct']])                      # (pixels, 3 nct), term-major
        r = s['d'] - s['sky'] - s['f'] * (mu - s['A'] @ s['Pc'])
        M += D.T @ (D * w[:, None]); v += D.T @ (w * r)
    M[np.diag_indices(3 * nct)] += 1e-10 * np.trace(M) / (3 * nct)
    c = np.linalg.solve(M, v).reshape(nct, 3)
    return c @ Bm

def fit_ccd_maps(stars, fitset, Pt, specs):
    """Test (--ccd-map): per-CCD small-scale PSF maps on top of the final focal-plane model, which stays fixed.
    For each setting (degree, prior width): solve per CCD, refit fluxes, repeat; then every star's chi^2 with its
    position fixed and refitted.  Returns {tag: {ccd: (nct, NP) map}}.  Stars are left as they were (no per-CCD map)."""
    from multiprocessing import get_context
    tb = time.time()
    CTX['ops'] = (stars, 'chrom', Pt)
    chunks = [c for c in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c)]
    with _Workers(a.nproc) as P:
        for idx, res in zip(chunks, P.imap(_build_ops, chunks)):
            for i, (A_, ma_, f_, sky_, B_, mw_) in zip(idx, res):
                stars[i]['A'] = A_; stars[i]['ma'] = ma_; stars[i]['f'] = f_; stars[i]['sky'] = sky_
                if B_ is not None: stars[i]['B'] = B_; stars[i]['mw'] = mw_
    print('per-CCD maps: operators built %.0f s' % (time.time() - tb), flush=True)
    fid = {id(s) for s in fitset if s['f'] > 0 and not s.get('clipped', False) and not s.get('bad', False)}
    byccd = {}
    for i, s in enumerate(stars):
        if id(s) in fid: byccd.setdefault(s['ccd'], []).append(i)
    names = sorted(byccd); a0_ = ana_profile(0., CTX['ana']); out = {}; tags = []
    # second derivatives of the final PSF for the moment form (kept apart from the basis of --ccd-static)
    sb_ = CTX.get('sbasis'); tb_ = CTX.get('tbasis'); set_static_basis(Pt); CTX['mbasis'] = CTX['sbasis']; CTX['sbasis'] = sb_; CTX['tbasis'] = tb_
    f0 = {id(s): (s['f'], s['sky']) for s in stars}
    def rchi_sum():
        return float(np.sum([np.sum(fit_weights(s, unit_model(s, Pt)) * (s['d'] - s['sky'] - s['f'] * unit_model(s, Pt)) ** 2) for s in stars if id(s) in fid]))
    for k_, (deg_, width) in enumerate(specs):
        tag = 'ccdmap%i' % k_; tags.append(tag); t1 = time.time()
        for s in stars:
            s['f'], s['sky'] = f0[id(s)]
            s['Pc'] = np.zeros(NP); s['ct'] = np.array([1.] if deg_ == 0 else [1., s['xc'], s['yc']])
        c0 = rchi_sum()
        for it in range(a.ccd_map_iter):
            CTX['cm'] = (stars, Pt)
            with get_context('fork').Pool(min(a.nproc, len(names)), initializer=_pool_threads, initargs=(min(a.nproc, len(names)),)) as P:
                res = P.map(_ccdmom_solve if width < 0 else _ccdmap_solve, [(byccd[c], width) for c in names])
            PC = dict(zip(names, res))
            for s in stars:
                if s['ccd'] in PC: s['Pc'] = s['ct'] @ PC[s['ccd']]
                c = fit_flux_sky(s['d'], s['w'], unit_model(s, Pt)); s['f'], s['sky'] = c
            pk = np.array([np.abs(TAPER * PC[c][0]).max() / a0_ for c in names])
            fl = np.array([(TAPER * APW * PC[c][0]).sum() * (GSA / PIX) ** 2 for c in names])
            print('  %s (degree %i, prior width %.3f x analytic; negative = second moments only) iteration %i: weighted chi2 of the fitting stars %+.3f%% from the focal-plane model; '
                  'largest node per CCD, median %.2f%% max %.2f%% of the analytic peak; flux inside the normalization radius rms %.1e' %
                  (tag, deg_, width, it, 100 * (rchi_sum() / c0 - 1), 100 * np.median(pk), 100 * pk.max(), fl.std()), flush=True)
        for s in stars:
            m = unit_model(s, Pt) * s['f'] + s['sky']
            s['chi2_' + tag] = np.sum(s['w'] * (s['d'] - m) ** 2); s['mod_' + tag] = m.astype(np.float32); s['skyfit_' + tag] = s['sky']
        CTX['free'] = (stars, Pt, 'chrom')
        ch2 = [c for c in np.array_split(np.arange(len(stars)), a.nproc) if len(c)]
        with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
            res = P.map(_free_fit, ch2)
        for idx, rr in zip(ch2, res):
            for i, r_ in zip(idx, rr):
                s = stars[i]
                s['chi2free_' + tag], s['dx_' + tag], s['dy_' + tag], s['modfree_' + tag], s['skyfree_' + tag] = r_
        out[tag] = (deg_, width, PC)
        print('  %s done %.0f s' % (tag, time.time() - t1), flush=True)
    for s in stars:
        s['f'], s['sky'] = f0[id(s)]
        for k_ in ('A', 'B', 'Pc', 'ct'):
            if k_ in s: del s[k_]
    CTX['ccdmap_tags'] = tags
    return out

def adopt_centers(stars, tag):
    """Non-Gaia stars have no external position: adopt the center fitted at this stage (a shift from the position
    their model was last built at).  Stars whose fit ran away or failed are flagged and left out of the fit."""
    n_ = nb = 0; sh = []
    for s in stars:
        if s['half'] < 2: continue
        dx, dy = s['dx_' + tag], s['dy_' + tag]
        tx = s.get('dxtot', 0.) + dx; ty = s.get('dytot', 0.) + dy
        if not (np.isfinite(dx) and np.isfinite(dy) and abs(tx) < 1.0 and abs(ty) < 1.0 and s['f'] > 0):
            s['bad'] = True; nb += 1; continue
        s['fx'] += dx; s['fy'] += dy; s['fx0'], s['fy0'] = s['fx'], s['fy']; s['dxtot'], s['dytot'] = tx, ty
        n_ += 1; sh.append((dx, dy))
    if n_:
        sh = np.array(sh) * PIX * 1e3
        print('non-Gaia stars: centers adopted from the %s stage for %i (shift rms %.0f, %.0f mas in x, y); %i flagged' %
              (tag, n_, sh[:, 0].std(), sh[:, 1].std(), nb), flush=True)

def _affine(k, g1, g2):
    return np.array([[1 + k + g1, g2], [g2, 1 + k - g1]])

def _ccd_weights(stars_c, Pt):
    """Fit weights (same as the global PSF fit, model-error term included) at the undistorted model, held fixed
    while a CCD's terms are fitted."""
    return [fit_weights(s, star_model(s, 'chrom', Pt, J=s['J0'])) for s in stars_c]

def _ccd_chi2(stars_c, Pt, prm, W):
    Ai = np.linalg.inv(_affine(*prm)); tot = 0.
    for s, w in zip(stars_c, W):
        m = star_model(s, 'chrom', Pt, J=Ai @ s['J0'])
        c = fit_flux_sky(s['d'], s['w'], m); r = s['d'] - c[0] * m - c[1]
        tot += np.sum(w * r ** 2)
    return tot

def _local_prm(s, p):
    """(kappa, gamma1, gamma2) at a star from the CCD's parameters: 3 constants, or 9 with linear terms in the
    star's position on the CCD (u, v in -0.5..0.5)."""
    p = np.asarray(p)
    if len(p) == 3: return p
    return p[0:3] + p[3:6] * s['uccd'] + p[6:9] * s['vccd']

def _fit_one_ccd_lin(args):
    """Gauss-Newton fit of the 9 linear per-CCD terms; star fluxes and sky refitted at each step."""
    ccd, idx = args
    stars, Pt = CTX['aff']
    sc_ = [stars[i] for i in idx]
    p = np.zeros(9); h = 0.002
    W = _ccd_weights(sc_, Pt)
    def chi2_and_jac(p, need_jac=True):
        M = np.zeros((9, 9)); v = np.zeros(9); tot = 0.
        for s, w in zip(sc_, W):
            q = _local_prm(s, p)
            m = star_model(s, 'chrom', Pt, J=np.linalg.inv(_affine(*q)) @ s['J0'])
            c = fit_flux_sky(s['d'], s['w'], m); r = s['d'] - c[0] * m - c[1]
            tot += np.sum(w * r ** 2)
            if not need_jac: continue
            D = np.zeros((len(m), 3))
            for j in range(3):
                e = np.zeros(3); e[j] = h
                D[:, j] = (star_model(s, 'chrom', Pt, J=np.linalg.inv(_affine(*(q + e))) @ s['J0']) - m) / h * c[0]
            basis = np.array([1., s['uccd'], s['vccd']])
            Jm = np.hstack([D * b for b in basis])                    # (npix, 9) in the order const, x, y
            Jw = Jm * w[:, None]
            M += Jm.T @ Jw; v += Jw.T @ r
        return tot, M, v
    ip = np.zeros(9); ip[3:] = 1. / a.ccd_lin_prior ** 2          # prior: gradients toward zero
    def tot(p):
        c, M, v = chi2_and_jac(p)
        return c + np.sum(ip * p ** 2), M + np.diag(ip), v - ip * p
    c0, M, v = tot(p)
    for it in range(4):
        step = np.linalg.solve(M + np.diag(np.maximum(np.diag(M), 1e-12) * 0.05), v)
        step = np.clip(step, -0.03, 0.03)
        c1, M1, v1 = tot(p + step)
        if c1 < c0: p, c0, M, v = p + step, c1, M1, v1
        else: break
    return ccd, p, c0

def _fit_one_ccd(args):
    ccd, idx = args
    stars, Pt = CTX['aff']
    sc_ = [stars[i] for i in idx]
    p = np.zeros(3); h = 0.003
    W = _ccd_weights(sc_, Pt)
    c0 = _ccd_chi2(sc_, Pt, p, W)
    for it in range(4):
        g = np.zeros(3); H = np.zeros((3, 3)); cs = {}
        for j in range(3):
            e = np.zeros(3); e[j] = h
            cs[(j, 1)] = _ccd_chi2(sc_, Pt, p + e, W); cs[(j, -1)] = _ccd_chi2(sc_, Pt, p - e, W)
            g[j] = (cs[(j, 1)] - cs[(j, -1)]) / (2 * h); H[j, j] = (cs[(j, 1)] - 2 * c0 + cs[(j, -1)]) / h ** 2
        H = H + np.diag(np.maximum(np.diag(H), 1e-6) * 0.1)
        step = -np.linalg.solve(np.diag(np.diag(H)), g)
        step = np.clip(step, -0.03, 0.03)
        c1 = _ccd_chi2(sc_, Pt, p + step, W)
        if c1 < c0: p, c0 = p + step, c1
        else: break
    return ccd, p, c0

def project_ccd_terms(stars, prm, sel):
    """Split the per-CCD size and shape terms into a smooth focal-plane part and CCD steps, so that the two are
    not degenerate: evaluate kappa, gamma1, gamma2 at the stars, fit a polynomial in (xi, eta) with the same
    terms as the PSF field variation, and subtract its per-CCD projection (constant, or constant + linear in u, v)
    from each CCD's terms.  Returns the per-CCD steps, the polynomial coefficients C (NT, 3) and the rms fraction
    of the terms that was smooth.  The model applies both: (kappa, gamma1, gamma2) = ft @ C + CCD step."""
    st = [s for s in stars if sel(s) and s['ccd'] in prm]
    F = np.array([s['ft'] for s in st]); Q = np.array([_local_prm(s, prm[s['ccd']]) for s in st])
    C = np.linalg.lstsq(F, Q, rcond=None)[0]; S = F @ C                  # smooth part at each star, (n, 3)
    out = {}; nlin = len(next(iter(prm.values()))); cc = np.array([s['ccd'] for s in st])
    for c in prm:
        t = cc == c
        B = np.ones((t.sum(), 1)) if nlin == 3 else np.array([[1., s['uccd'], s['vccd']] for s, k in zip(st, t) if k])
        b = np.linalg.lstsq(B, S[t], rcond=None)[0]                        # (1 or 3, 3)
        out[c] = np.asarray(prm[c]) - b.ravel()                            # order const(3), x(3), y(3)
    frac = np.std(S, axis=0) / np.maximum(np.std(Q, axis=0), 1e-12)
    return out, C, frac

def _ccd_fit_sel(stars, Pt, sel, report=False):
    by = {}
    for i, s in enumerate(stars):
        if sel(s): by.setdefault(s['ccd'], []).append(i)
    CTX['aff'] = (stars, Pt)
    from multiprocessing import get_context
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(_fit_one_ccd_lin if a.ccd_lin else _fit_one_ccd, [(c, ix) for c, ix in by.items() if len(ix) >= (20 if a.ccd_lin else 10)])
    prm = {c: p for c, p, _ in res}; C = None
    if not a.no_ccd_project and len(prm) >= 20:
        prm, C, frac = project_ccd_terms(stars, prm, sel)
        if report:
            print('per-CCD terms: smooth focal-plane part split off (rms fraction kappa %.2f, gamma1 %.2f, gamma2 %.2f)' % tuple(frac), flush=True)
    return prm, C

def fit_ccd_affine(stars, Pt):
    """Per-CCD size and shape terms from the Gaia fitting stars; as a check, the same fit from two random halves
    of those stars (CCD steps that are real agree between the halves)."""
    ta = time.time()
    good = lambda s: s['half'] == 0 and s['f'] > 0 and not s.get('clipped', False)
    prm, C = _ccd_fit_sel(stars, Pt, good, report=True)
    pA, _ = _ccd_fit_sel(stars, Pt, lambda s: good(s) and s['sub'] == 0)
    pB, _ = _ccd_fit_sel(stars, Pt, lambda s: good(s) and s['sub'] == 1)
    cs = sorted(set(pA) & set(pB))
    if len(cs) >= 10:
        A_ = np.array([pA[c] for c in cs]); B_ = np.array([pB[c] for c in cs])
        r = [np.corrcoef(A_[:, j], B_[:, j])[0, 1] for j in range(A_.shape[1])]
        CTX['affine_split_half'] = r
        print('split-half correlation of per-CCD terms (two halves of the fitting stars, %i CCDs): ' % len(cs) +
              '; '.join('%s %.2f %.2f %.2f' % ((lab,) + tuple(r[k:k + 3])) for lab, k in (('const', 0), ('x', 3), ('y', 6)) if k < len(r)), flush=True)
    nz = 9 if a.ccd_lin else 3
    for s in stars:
        p = _local_prm(s, prm.get(s['ccd'], np.zeros(nz))) + (s['ft'] @ C if C is not None else 0.)
        s['aff'] = p; s['J'] = np.linalg.inv(_affine(*p)) @ s['J0']
    CTX['affine_params'] = prm; CTX['affine_smooth'] = C
    ks = np.array([p[:3] for p in prm.values()])
    if a.ccd_lin:
        kl = np.array([p[3:] for p in prm.values()])
        print('per-CCD gradients across each CCD (end to end): kappa x %.4f y %.4f, e1 x %.4f y %.4f, e2 x %.4f y %.4f (rms)' %
              tuple(np.std(kl, axis=0)[[0, 3, 1, 4, 2, 5]]), flush=True)
    print('per-CCD steps (size kappa, e1, e2): rms %.4f %.4f %.4f; range kappa %.4f..%.4f  (%.0f s)' %
          (*np.std(ks, axis=0), ks[:, 0].min(), ks[:, 0].max(), time.time() - ta), flush=True)

GP_RK = 0.30; GP_BIN = 20. / 3600.      # [deg] radius of the kernel, bin of the measured correlation function
def gp_kernel(xy, v):
    """Kernel for --astro-map gp: the two-dimensional correlation function of v at separations (dE, dN) within GP_RK,
    binned, with the zero-lag bin taken from its neighbors (so that it holds no measurement noise), apodized, and
    made positive definite by clipping negative power.  Returns (K, nb): K[nb + iy, nb + ix]."""
    from scipy.spatial import cKDTree
    nb = int(np.ceil(GP_RK / GP_BIN)); n_ = 2 * nb + 1
    pr = cKDTree(xy).query_pairs(GP_RK, output_type='ndarray')
    d = xy[pr[:, 1]] - xy[pr[:, 0]]; pv = v[pr[:, 0]] * v[pr[:, 1]]
    ix = np.round(d[:, 0] / GP_BIN).astype(int) + nb; iy = np.round(d[:, 1] / GP_BIN).astype(int) + nb
    S = np.zeros((n_, n_)); N = np.zeros((n_, n_))
    np.add.at(S, (iy, ix), pv); np.add.at(N, (iy, ix), 1.); np.add.at(S, (2 * nb - iy, 2 * nb - ix), pv); np.add.at(N, (2 * nb - iy, 2 * nb - ix), 1.)
    C = np.where(N > 0, S / np.maximum(N, 1), 0.)
    C[nb, nb] = np.mean([C[nb, nb - 1], C[nb, nb + 1], C[nb - 1, nb], C[nb + 1, nb]])
    ax = (np.arange(n_) - nb) * GP_BIN; r = np.hypot(*np.meshgrid(ax, ax))
    C *= np.where(r < GP_RK, 0.5 * (1 + np.cos(np.pi * r / GP_RK)), 0.)
    F = np.clip(np.fft.fft2(np.fft.ifftshift(C)).real, 0., None)
    return np.fft.fftshift(np.fft.ifft2(F).real), nb
def gp_kval(K, nb, dx, dy):
    fx = dx / GP_BIN + nb; fy = dy / GP_BIN + nb; n_ = K.shape[0]
    ok = (fx >= 0) & (fx < n_ - 1) & (fy >= 0) & (fy < n_ - 1)
    i = np.clip(np.floor(fx).astype(int), 0, n_ - 2); j = np.clip(np.floor(fy).astype(int), 0, n_ - 2); tx = fx - i; ty = fy - j
    return np.where(ok, (1 - ty) * ((1 - tx) * K[j, i] + tx * K[j, i + 1]) + ty * ((1 - tx) * K[j + 1, i] + tx * K[j + 1, i + 1]), 0.)

def gp_iso_kernel(xy, v):
    """Kernel for --astro-map gp --gp-kernel iso: A exp(-(r/L)^g), positive definite for g <= 2, fitted to the radial
    correlation function of v (clipped at 4 robust sigma) out to GP_RK, in bins weighted by their number of pairs.
    Returns (A [mas^2], L [deg], g).  The zero lag is the fitted A, so scatter that is not shared with neighbors at the
    separations sampled (centroid noise, structure finer than the star spacing) goes to the noise term."""
    sg = 1.4826 * np.median(np.abs(v - np.median(v))); vc = np.clip(v - np.median(v), -4 * sg, 4 * sg); xm = xy * 60.; rmax = GP_RK * 60.
    pr = cKDTree(xm).query_pairs(rmax, output_type='ndarray')
    if len(pr) < 200: return 0., 1. / 60., 1.
    r = np.hypot(*(xm[pr[:, 0]] - xm[pr[:, 1]]).T); pv = vc[pr[:, 0]] * vc[pr[:, 1]]
    ed = np.concatenate([[0.], np.geomspace(0.15, rmax, 24)]); ib = np.digitize(r, ed) - 1; nbn = len(ed) - 1
    cnt = np.bincount(ib, minlength=nbn)[:nbn].astype(float); sm = np.bincount(ib, weights=pv, minlength=nbn)[:nbn]; sr = np.bincount(ib, weights=r, minlength=nbn)[:nbn]
    ok = cnt >= 30
    if ok.sum() < 4: return 0., 1. / 60., 1.
    xi_ = sm[ok] / cnt[ok]; rr = sr[ok] / cnt[ok]; w = cnt[ok]; best = (np.inf, 0., 1., 1.)
    for L in np.geomspace(0.3, 40., 36):
        for g in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            f = np.exp(-(rr / L) ** g); A = min(max(np.sum(w * xi_ * f) / np.sum(w * f * f), 0.), sg * sg); c2 = np.sum(w * (xi_ - A * f) ** 2)          # A: never more than the total variance
            if c2 < best[0]: best = (c2, A, L, g)
    return best[1], best[2] / 60., best[3]

def gp_iso2_kernel(xy, v):
    """Kernel for --gp-kernel iso2: A1 exp(-(r/L1)^g) + A2 exp(-(r/L2)^2) with L2 >= 1.5 L1, fitted as in gp_iso_kernel.
    Returns (A1 [mas^2], L1 [deg], g, A2 [mas^2], L2 [deg])."""
    sg = 1.4826 * np.median(np.abs(v - np.median(v))); vc = np.clip(v - np.median(v), -4 * sg, 4 * sg); xm = xy * 60.; rmax = GP_RK * 60.
    pr = cKDTree(xm).query_pairs(rmax, output_type='ndarray')
    if len(pr) < 200: return 0., 1. / 60., 1., 0., 5. / 60.
    r = np.hypot(*(xm[pr[:, 0]] - xm[pr[:, 1]]).T); pv = vc[pr[:, 0]] * vc[pr[:, 1]]
    ed = np.concatenate([[0.], np.geomspace(0.15, rmax, 24)]); ib = np.digitize(r, ed) - 1; nbn = len(ed) - 1
    cnt = np.bincount(ib, minlength=nbn)[:nbn].astype(float); sm = np.bincount(ib, weights=pv, minlength=nbn)[:nbn]; sr = np.bincount(ib, weights=r, minlength=nbn)[:nbn]
    ok = cnt >= 30
    if ok.sum() < 5: return 0., 1. / 60., 1., 0., 5. / 60.
    xi_ = sm[ok] / cnt[ok]; rr = sr[ok] / cnt[ok]; w = cnt[ok]; best = (np.inf, 0., 1., 1., 0., 5.)
    for L2 in np.geomspace(2., 40., 14):
        f2 = np.exp(-(rr / L2) ** 2)
        for L1 in np.geomspace(0.2, 3., 12):
            if L2 < 1.5 * L1: continue
            for g in (0.5, 1.0, 1.5):
                f1 = np.exp(-(rr / L1) ** g); m11, m12, m22 = np.sum(w * f1 * f1), np.sum(w * f1 * f2), np.sum(w * f2 * f2); b1, b2 = np.sum(w * xi_ * f1), np.sum(w * xi_ * f2)
                A1, A2 = np.linalg.solve(np.array([[m11, m12], [m12, m22]]), np.array([b1, b2]))
                if A1 < 0: A1, A2 = 0., max(b2 / m22, 0.)
                if A2 < 0: A1, A2 = max(b1 / m11, 0.), 0.
                c2 = np.sum(w * (xi_ - A1 * f1 - A2 * f2) ** 2)
                if c2 < best[0]: best = (c2, A1, L1, g, A2, L2)
    return best[1], best[2] / 60., best[3], best[4], best[5] / 60.

CCDAST_MIN = 10        # Gaia fitting stars a CCD needs for its own astrometric term
CCDAST_U = 0.1         # [deg] unit of the position relative to the CCD center in the per-CCD linear term
def ccd_astro_fit(res, ci, uv, sel, nccd):
    """--ccd-astro affine, one axis.  Per CCD: least squares of res [mas] on (1, u, v) over the stars sel of that CCD (u, v:
    position relative to the CCD center in units of CCDAST_U; residuals clipped at 5 robust sigma about the CCD median).
    The coefficients are then shrunk toward zero: each keeps the fraction t2 / (t2 + its variance) of its value, with t2
    the variance of that coefficient over the CCDs beyond their errors (robust), so that terms within the noise are not
    applied; a coefficient more than 5 sigma from zero is kept whole (a CCD whose WCS is off).
    Returns the applied coefficients (nccd, 3), t2 (3), and the raw coefficients and their variances."""
    C = np.zeros((nccd, 3)); V = np.full((nccd, 3), np.inf)
    for c in range(nccd):
        q = sel & (ci == c)
        if q.sum() < CCDAST_MIN: continue
        md = np.median(res[q]); rs = max(1.4826 * np.median(np.abs(res[q] - md)), 0.1); y = md + np.clip(res[q] - md, -5 * rs, 5 * rs)
        D = np.c_[np.ones(q.sum()), uv[q]]
        try: Ni = np.linalg.inv(D.T @ D)
        except np.linalg.LinAlgError: continue
        C[c] = Ni @ (D.T @ y); r = y - D @ C[c]; V[c] = np.sum(r ** 2) / max(q.sum() - 3, 1) * np.diag(Ni)
    ok = np.isfinite(V[:, 0]); out = np.zeros((nccd, 3)); t2 = np.zeros(3)
    for j in range(3):
        if ok.sum() >= 5:
            sd = 1.4826 * np.median(np.abs(C[ok, j] - np.median(C[ok, j]))); t2[j] = max(sd ** 2 - np.median(V[ok, j]), 0.)
        with np.errstate(invalid='ignore', divide='ignore'):
            z = np.abs(C[:, j]) / np.sqrt(t2[j] + V[:, j]); sh = np.where(z > 5., 1., t2[j] / (t2[j] + V[:, j]))
        out[ok, j] = (C[:, j] * sh)[ok]
    return out, t2, C, V

def a_pix(J): return float(np.sqrt(abs(np.linalg.det(J))))         # pixel scale [arcsec] of a WCS Jacobian

def apply_gp_map(stars, tag, nfold=5):
    """--astro-map gp.  Training stars: the Gaia fitting stars brighter than --map-gmax in Gaia G (DECam: than 19.5 in the band, as for the mean map).  Their offsets,
    less a cubic polynomial over the field, define the kernel and are interpolated to every Gaia star: to the training
    stars themselves from the other four fifths (so no star sees its own offset), to all others from all of them."""
    import scipy.linalg as sla
    A = [s for s in stars if s['half'] == 0 and (s['g'] < 19.5 if a.map_gmax is None else s['gmag_gaia'] < a.map_gmax) and np.isfinite(s['dx_' + tag]) and np.isfinite(s['dy_' + tag])]
    off = np.array([s['J0'] @ [s['dx_' + tag], s['dy_' + tag]] for s in A]) * 1000.          # mas (E, N)
    # outliers are judged against the stars of the same CCD, not against the field: an exposure can have a distortion of 0.3 arcsec in one corner, and all stars of a CCD there are then
    # far from the median of the field, and badly fitted (clipped) because their positions are wrong (before 2026-12-24 such CCDs lost all their stars and got no correction)
    cA = np.array([s['ccd'] for s in A]); cl = np.array([bool(s.get('clipped', False)) for s in A]); ok = np.zeros(len(A), bool); loc = np.zeros_like(off); far = []; pix = 1000. * a_pix(A[0]['J0'])
    # the scatter that opens the limit beyond 0.4 pixel is that of the 15 brightest stars of the CCD: a real distortion shows in them too, while the noise of faint stars (u band: 0.1 arcsec) does not count
    for c_ in np.unique(cA):
        q = np.flatnonzero(cA == c_); m_ = np.median(off[q], axis=0); b_ = q[np.argsort([A[i_]['g'] for i_ in q])[:15]]; w_ = 1.4826 * np.median(np.abs(off[b_] - m_), axis=0); lim = np.clip(5. * w_, 0.4 * pix, 2. * pix) if len(q) >= 8 else np.full(2, 0.4 * pix)
        if len(q) < 8: m_ = np.zeros(2)
        loc[q] = m_; ok[q] = np.all(np.abs(off[q] - m_) < lim, axis=1) & (~cl[q] if cl[q].mean() < 0.4 else True)
        if np.hypot(*m_) > 0.4 * pix: far.append('%s %.0f %.0f' % (c_, *m_))
    if far: print('CCDs whose stars are more than 0.4 pixel from the positions so far [mas E, N]: %s' % '; '.join(far), flush=True)
    A = [s for s, o_ in zip(A, ok) if o_]; off = off[ok]; loc = loc[ok]; n_ = len(A)
    xy = np.array([[s['xi'], s['eta']] for s in A]); g = np.array([s['g'] for s in A])
    poly = lambda x, y: np.array([x ** i * y ** j for i in range(4) for j in range(4 - i)]).T
    PA = poly(xy[:, 0], xy[:, 1])
    G = [s for s in stars if s['half'] < 2]; ida = {id(s): i for i, s in enumerate(A)}
    xg = np.array([[s['xi'], s['eta']] for s in G]); PG = poly(xg[:, 0], xg[:, 1])
    ina = np.array([ida.get(id(s), -1) for s in G]); rest = ina < 0
    fold = np.argsort(np.argsort((xy[:, 0] * 7919.13 + xy[:, 1] * 104729.7) % 1.)) * nfold // n_
    cu, cj_ = np.unique([s['ccd'] for s in A], return_inverse=True)
    def ccdm(v_, q_):                                          # median of the CCD (8 stars or more, else 0) for each star of the selection q_
        j_ = cj_[q_]; m_ = np.zeros(len(cu))
        for i_ in range(len(cu)):
            w_ = v_[j_ == i_]
            if len(w_) >= 8: m_[i_] = np.median(w_)
        return m_[j_]
    if a.gp_kernel == 'ellipse':
        from legacypipe.forward import fp_turb
        at, pt, par, nn = fp_turb.make_map(xy * 60., off, -2.5 * np.log10(np.maximum([s['f'] for s in A], 1e-3)), cA[ok]); pred = np.zeros((len(G), 2)); pred[~rest] = pt[ina[~rest]]          # stars of the map: from all others
        cG = np.array([s['ccd'] for s in G])
        for c_ in np.unique(cG[rest]): q_ = rest & (cG == c_); pred[q_] = at(xg[q_] * 60., c_)
        if at.free: print('CCDs that do not fit the static model, with free offset, linear terms and a smooth surface [mas E, N]: %s' % '; '.join('%s %.0f %.0f' % (c_, *at.ccd[c_][1][:, 0]) for c_ in at.free), flush=True)
        for s in stars:
            if s['half'] >= 2: s['map_mas'] = np.zeros(2)
        for s, mm in zip(G, pred): s['map_mas'] = mm; dpix = np.linalg.solve(s['J0'], mm / 1000.); s['fx'] = s['fx0'] + dpix[0]; s['fy'] = s['fy0'] + dpix[1]
        CTX['gp_cards'] = fp_turb.cards(par); c_ = {k_: v_ for k_, v_, _ in CTX['gp_cards']}; CTX['gp_info'] = (c_['GPAMPE'], c_['GPAMPN'], c_['GPLENE'], c_['GPLENN']); CTX['amap'] = ('ellipse', at); CTX['amap_ids'] = {id(s) for s in A}; CTX['ccdast'] = {}
        print('astrometric map by Gaussian process from %i stars (used: %i E, %i N). E: %s. N: %s. rms correction %.1f mas (E) %.1f mas (N)' % (n_, nn[0], nn[1], *[fp_turb.describe(t_) if np.isfinite(t_[0]) else 'too few stars, cubic only' for t_ in par], *np.std(pred, axis=0)), flush=True)
        return
    pred = np.zeros((len(G), 2)); info = []; kpar = []; kpar2 = []; gpsol = []
    CA = a.ccd_astro == 'affine'; CTX['ccdast'] = {}
    if CA:
        cn_ = sorted({s['ccd'] for s in A}); cix = {c_: i for i, c_ in enumerate(cn_)}; ci = np.array([cix[s['ccd']] for s in A])
        cen = np.array([xy[ci == i].mean(axis=0) for i in range(len(cn_))]); uv = (xy - cen[ci]) / CCDAST_U; DA = np.c_[np.ones(n_), uv]
        gi = np.array([cix.get(s['ccd'], -1) for s in G]); gj = np.maximum(gi, 0); DG = np.c_[np.ones(len(G)), (xg - cen[gj]) / CCDAST_U] * (gi >= 0)[:, None]
        cstore = []
    for k in range(2):
        c = np.linalg.lstsq(PA, off[:, k], rcond=None)[0]; res = off[:, k] - PA @ c
        if CA:          # per-CCD offset and linear term on what the field polynomial leaves; the kernel and the map see the rest
            cc, t2_, craw, cvar = ccd_astro_fit(res, ci, uv, np.ones(n_, bool), len(cn_)); res = res - np.sum(DA * cc[ci], axis=1); cstore.append((cc, t2_, craw, cvar))
        if a.gp_kernel == 'iso':
            A_, L_, g_ = gp_iso_kernel(xy, res); k0 = A_; rs_ = 1.4826 * np.median(np.abs(res - np.median(res)))
            kfun = lambda dx, dy, A_=A_, L_=L_, g_=g_: A_ * np.exp(-(np.hypot(dx, dy) / L_) ** g_); kfun.par = (0., 1., 1., A_, L_, g_)
            wins = lambda v_, q_=slice(None), rs_=rs_: ccdm(v_, q_) + np.clip(v_ - ccdm(v_, q_), -5 * rs_, 5 * rs_)          # outliers (from the median of their CCD) do not drive the interpolation
            kpar.append((np.sqrt(A_), L_ * 60., g_))
        elif a.gp_kernel == 'iso2':
            A1_, L1_, g_, A2_, L2_ = gp_iso2_kernel(xy, res); k0 = A1_ + A2_; rs_ = 1.4826 * np.median(np.abs(res - np.median(res)))
            kfun = lambda dx, dy, A1_=A1_, L1_=L1_, g_=g_, A2_=A2_, L2_=L2_: A1_ * np.exp(-(np.hypot(dx, dy) / L1_) ** g_) + A2_ * np.exp(-(np.hypot(dx, dy) / L2_) ** 2); kfun.par = (A1_, L1_, g_, A2_, L2_, 2.)
            wins = lambda v_, q_=slice(None), rs_=rs_: ccdm(v_, q_) + np.clip(v_ - ccdm(v_, q_), -5 * rs_, 5 * rs_)
            kpar.append((np.sqrt(A2_), L2_ * 60., 2.)); kpar2.append((np.sqrt(A1_), L1_ * 60., g_))
        else:
            K, nb = gp_kernel(xy, res); k0 = K[nb, nb]; kfun = lambda dx, dy, K=K, nb=nb: gp_kval(K, nb, dx, dy); wins = lambda v_, q_=slice(None): v_
        gb = np.floor(g * 2) / 2; nv = np.zeros(n_)
        for b_ in np.unique(gb):
            q_ = gb == b_; nv[q_] = max((1.4826 * np.median(np.abs(res[q_] - np.median(res[q_])))) ** 2 - k0, 1.)
        Kaa = kfun(xy[:, 0][:, None] - xy[:, 0][None, :], xy[:, 1][:, None] - xy[:, 1][None, :])
        # stars outside the training set: from all training stars
        al = sla.solve(Kaa + np.diag(nv), wins(res), assume_a='pos', check_finite=False)
        gpsol.append((c, al, kfun))
        if rest.any():
            Kra = kfun(xg[rest, 0][:, None] - xy[:, 0][None, :], xg[rest, 1][:, None] - xy[:, 1][None, :])
            pred[rest, k] = PG[rest] @ c + Kra @ al
            if CA: pred[rest, k] += np.sum(DG * cc[gj], axis=1)[rest]
        # training stars: each fifth from the others, polynomial refitted without it
        pa = np.zeros(n_)
        for f in range(nfold):
            tr = fold != f; te = ~tr
            cf = np.linalg.lstsq(PA[tr], off[tr, k], rcond=None)[0]; rf = off[:, k] - PA @ cf
            ctf = np.sum(DA * ccd_astro_fit(rf, ci, uv, tr, len(cn_))[0][ci], axis=1) if CA else np.zeros(n_)      # per-CCD terms without this fifth
            af = sla.solve(Kaa[np.ix_(tr, tr)] + np.diag(nv[tr]), wins((rf - ctf)[tr], tr), assume_a='pos', check_finite=False)
            pa[te] = PA[te] @ cf + ctf[te] + Kaa[np.ix_(te, tr)] @ af
        pred[~rest, k] = pa[ina[~rest]]
        info.append((np.sqrt(max(k0, 0.)), np.sqrt(np.median(nv)), np.std(PA @ c)))
    for s in stars:
        if s['half'] >= 2: s['map_mas'] = np.zeros(2)
    nmap = 0
    for s, mm in zip(G, pred):
        s['map_mas'] = mm
        dpix = np.linalg.solve(s['J0'], mm / 1000.)
        s['fx'] = s['fx0'] + dpix[0]; s['fy'] = s['fy0'] + dpix[1]; nmap += 1
    print('astrometric map by Gaussian process from %i stars: turbulence rms from the kernel %.1f mas (E) %.1f mas (N); median position noise %.1f, %.1f mas; '
          'polynomial rms %.1f, %.1f mas; rms correction %.1f mas (E) %.1f mas (N)' %
          (n_, info[0][0], info[1][0], info[0][1], info[1][1], info[0][2], info[1][2], *np.std(pred, axis=0)), flush=True)
    CTX['gp_info'] = (info[0][0], info[1][0], kpar[0][1] if kpar else 0., kpar[1][1] if kpar else 0.)
    CTX['amap'] = ('gp', xy, gpsol); CTX['amap_ids'] = {id(s) for s in A}
    if CA:
        CTX['ccdast'] = {c_: (cen[i], np.array([cstore[0][0][i], cstore[1][0][i]])) for i, c_ in enumerate(cn_)}
        ap = np.array([[cstore[k][0][:, 0] for k in range(2)]]).reshape(2, -1); nfit = int(np.isfinite(cstore[0][3][:, 0]).sum())
        whole = []
        for i, c_ in enumerate(cn_):
            zz = max(np.abs(cstore[k][2][i, j]) / np.sqrt(cstore[k][1][j] + cstore[k][3][i, j]) for k in range(2) for j in range(3))
            if np.isfinite(zz) and zz > 5.: whole.append('%s (offset %+.1f %+.1f mas, largest term %.0f sigma)' % (c_, cstore[0][2][i, 0], cstore[1][2][i, 0], zz))
        print('per-CCD astrometric terms (offset and linear), %i of %i CCDs with %i or more stars: scatter over CCDs beyond the errors, offset %.2f (E) %.2f (N) mas, '
              'slopes %.2f, %.2f (E) %.2f, %.2f (N) mas per %.1f deg; applied offsets rms %.2f (E) %.2f (N) mas; kept whole (> 5 sigma): %s' %
              (nfit, len(cn_), CCDAST_MIN, np.sqrt(cstore[0][1][0]), np.sqrt(cstore[1][1][0]), np.sqrt(cstore[0][1][1]), np.sqrt(cstore[0][1][2]), np.sqrt(cstore[1][1][1]), np.sqrt(cstore[1][1][2]),
               CCDAST_U, np.std(ap[0]), np.std(ap[1]), '; '.join(whole[:8]) + (' and %i more' % (len(whole) - 8) if len(whole) > 8 else '') if whole else 'none'), flush=True)
    if kpar2: print('    short component A1 exp(-(r/L1)^g): E amplitude %.1f mas, L1 %.2f arcmin, g %.1f; N amplitude %.1f mas, L1 %.2f arcmin, g %.1f; the long component follows' % (*kpar2[0], *kpar2[1]), flush=True)
    if kpar: print('    fitted kernel A exp(-(r/L)^g): E amplitude %.1f mas, L %.1f arcmin, g %.2f; N amplitude %.1f mas, L %.1f arcmin, g %.2f' % (*kpar[0], *kpar[1]), flush=True)

def apply_turbulence_map(stars, tag, sigma_arcmin=1.0):
    from scipy.spatial import cKDTree
    if a.astro_map == 'gp':
        return apply_gp_map(stars, tag)
    A = [s for s in stars if s['half'] == 0 and s['g'] < 19.5 and abs(s['dx_' + tag]) < 0.4 and abs(s['dy_' + tag]) < 0.4
         and not s.get('clipped', False)]
    xy = np.array([[s['xi'], s['eta']] for s in A]) * 60.          # arcmin
    if a.astro_sigma: sigma_arcmin = float(a.astro_sigma)
    else:           # about 4 map stars under the kernel, between 1 and 3 arcmin (a DECam CCD covers 160.7 arcmin^2)
        dens = len(A) / (160.7 * len({s['ccd'] for s in stars})); sigma_arcmin = float(np.clip(np.sqrt(4. / (2. * np.pi * dens)), 1., 3.))
    CTX['ast_sigma'] = sigma_arcmin
    off = np.array([s['J0'] @ [s['dx_' + tag], s['dy_' + tag]] for s in A]) * 1000.   # mas (E, N); J0 = WCS Jacobian
    w = np.array([1.0 if s['g'] < 18 else 0.5 for s in A])
    kd = cKDTree(xy); w0 = 0.5          # prior weight toward zero (2.0 before 2026-12-13 shrank the map too much)
    # optional smooth per-exposure astrometric polynomial (same field terms as the PSF), fitted first;
    # the Gaussian map then smooths what is left
    if a.astpoly:
        Fp = np.array([s['ft'] for s in A]); sw = np.sqrt(w)
        cpoly = np.linalg.lstsq(Fp * sw[:, None], off * sw[:, None], rcond=None)[0]     # (NT, 2)
        off = off - Fp @ cpoly
        pp = np.array([s['ft'] for s in stars]) @ cpoly
        print('astrometric polynomial: rms %.1f mas (E) %.1f mas (N) over all stars' % tuple(np.std(pp, axis=0)), flush=True)
    else:
        cpoly = None
    nmap = 0
    for s in stars:
        if s['half'] >= 2:          # non-Gaia stars: their fitted centers already contain the local offset
            s['map_mas'] = np.zeros(2); continue
        q = np.array([s['xi'], s['eta']]) * 60.
        idx = kd.query_ball_point(q, 3 * sigma_arcmin)
        if s['half'] == 0:
            idx = [i for i in idx if A[i] is not s]       # leave-one-out for the fitting stars
        base = s['ft'] @ cpoly if cpoly is not None else np.zeros(2)
        if not idx:
            mm = base
        else:
            d2 = np.sum((xy[idx] - q) ** 2, axis=1)
            k = w[idx] * np.exp(-0.5 * d2 / sigma_arcmin ** 2)
            mm = base + (k[:, None] * off[idx]).sum(axis=0) / (k.sum() + w0)
        s['map_mas'] = mm
        dpix = np.linalg.solve(s['J0'], mm / 1000.)
        s['fx'] = s['fx0'] + dpix[0]; s['fy'] = s['fy0'] + dpix[1]; nmap += 1
    CTX['amap'] = ('mean', xy, w, off, sigma_arcmin, w0, cpoly); CTX['amap_ids'] = {id(s) for s in A}
    mm = np.array([s['map_mas'] for s in stars])
    print('turbulence map from %i half-A stars, Gaussian sigma %.2f arcmin: rms correction %.1f mas (E) %.1f mas (N)' % (len(A), sigma_arcmin, *np.std(mm, axis=0)), flush=True)

def _bf_of(s, u, f, sky):
    """Brighter-fatter term [nanomaggy] of a star with unit model u, flux f and fitted sky, for the amplitudes of its group."""
    cv = s['eper'] * s['gain']; se = np.maximum(u * f, 0).reshape(n, n) * cv
    Is, Ip = bf_response(se, se + s['skye'] + max(sky, 0) * cv); am = CTX['bf_amp'][s['bfg']]
    return ((am[0] * Is + am[1] * Ip) / cv).ravel()

def _final_models(idx):
    stars, Pt = CTX['fin']; out = []
    for i in idx:
        s = stars[i]; u = star_model(s, 'chrom', Pt)
        if not np.all(np.isfinite(u)) or not np.isfinite(s.get('f', np.nan)):
            out.append(None); continue
        b = np.zeros(n * n)
        if a.bf:
            c = fit_flux_sky(s['d0'] - _bf_of(s, u, s['f'], s['sky']), s['w'], u)        # flux with the brighter-fatter term of the old flux
            b = _bf_of(s, u, c[0], c[1]) if c[0] > 0 else b
        else:
            c = fit_flux_sky(s['d'], s['w'], u)
        out.append((u, c, b))
    return out

def _smooth_grid(c_):
    g_ = CTX['geo'][c_]; xi_, eta_ = g_['node_xi'].ravel(), g_['node_eta'].ravel()
    return (fp_terms(xi_, eta_, a.deg).T @ CTX['apoly'] + astro_map_at(xi_, eta_, c_)).T.reshape(2, *g_['node_xi'].shape)

def shared_change(stars, gmax=18.):
    """How far the fitted positions of the bright Gaia stars [mas, rms per coordinate] have moved together with those of their neighbors at 1 to 6 arcmin between the PSF with
    which the turbulence map was made (dx_affine) and the last one (map + dx_affmap).  What single stars move by themselves is noise and cannot enter a map."""
    from scipy.spatial import cKDTree
    A = [s for s in stars if s['half'] < 2 and s['gmag_gaia'] < gmax and not s.get('clipped', False) and np.isfinite([s['dx_affine'], s['dy_affine'], s['dx_affmap'], s['dy_affmap']]).all()]
    if len(A) < 200: return 0.
    d = np.array([s['map_mas'] + s['J0'] @ [s['dx_affmap'] - s['dx_affine'], s['dy_affmap'] - s['dy_affine']] * 1000. for s in A]); d = d - np.median(d, axis=0); lim = 5. * 1.4826 * np.median(np.abs(d), axis=0) + 1e-6; d = np.clip(d, -lim, lim)
    xy = np.array([[s['xi'], s['eta']] for s in A]) * 60.; p_ = cKDTree(xy).query_pairs(6., output_type='ndarray'); p_ = p_[np.hypot(*(xy[p_[:, 0]] - xy[p_[:, 1]]).T) > 1.]
    return float(np.sqrt(max(np.mean(d[p_[:, 0]] * d[p_[:, 1]]), 0.))) if len(p_) > 100 else 0.

def final_pass(stars, Pt, tag):
    """The model of the final state, as the calibration files describe it.  The stage that just ended built its model images
    before its last re-centering and its last updates of the moment map and of the brighter-fatter term.  Here (1) the
    second-derivative basis is taken from the final PSF; (2) the smooth moment map and the smooth position correction
    (zero point, polynomial, turbulence map) are put on the grids that go into the files, and every star outside their
    training sets takes its value by interpolating the grids, exactly as a renderer will (the training stars keep their
    leave-one-out and five-fold values); (3) unit model, brighter-fatter term, flux, chi^2 and the position-refitted model
    of every star are recomputed.  For the stars outside the training sets the files then reproduce the model to rounding."""
    from multiprocessing import get_context
    tfp = time.time(); set_static_basis(Pt); nm_ = ns_ = 0
    CTX['mom_image'] = moment_map_image(step=0.5, half=(2 * fp_lsst.FP_HALF_ARCMIN if INSTR == 'lsst' else 138)) if (a.mom_map and CTX.get('mom_store') is not None) else None
    if CTX['mom_image'] is not None:
        img, stp, _ = CTX['mom_image']; nh = img.shape[-1] // 2; ids = CTX.get('mom_ids', set())
        for s in stars:
            if id(s) in ids: continue
            co = [[s['eta'] * 60. / stp + nh], [s['xi'] * 60. / stp + nh]]
            s['cm'] = np.array([map_coordinates(p, co, order=1, mode='constant')[0] for p in img]); nm_ += 1
    apoly = CTX['astpoly'] + np.outer(np.eye(NT)[0], CTX['astro_zp']); CTX['smooth_grid'] = {}
    t_ = [tfp, time.time()]; CTX['apoly'] = apoly; cc_ = sorted(CTX['geo'])
    with _Workers(a.nproc) as P: CTX['smooth_grid'] = dict(zip(cc_, P.map(_smooth_grid, cc_, chunksize=1)))
    t_.append(time.time())
    ids = CTX.get('amap_ids', set())
    for s in stars:
        if s['half'] >= 2 or id(s) in ids or s['ccd'] not in CTX['smooth_grid']: continue      # Gaia stars outside the map's training set
        co = [[(s['iyf'] + s['fyp']) / ASTEP], [(s['ixf'] + s['fxp']) / ASTEP]]
        sm = np.array([map_coordinates(p, co, order=1, mode='nearest')[0] for p in CTX['smooth_grid'][s['ccd']]])      # [mas] East, North
        dp = np.linalg.solve(s['J0'], sm / 1000.); s['fx'] = s['fxp'] + dp[0]; s['fy'] = s['fyp'] + dp[1]
        s['map_mas'] = sm - s['ft'] @ apoly; ns_ += 1
    t_.append(time.time()); CTX['fin'] = (stars, Pt); chunks = [c for c in np.array_split(np.arange(len(stars)), 4 * a.nproc) if len(c)]
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(_final_models, chunks)
    for idx, rr in zip(chunks, res):
        for i, r_ in zip(idx, rr):
            if r_ is None: continue
            s = stars[i]; u, c, b = r_; s['f'], s['sky'] = c; s['ufin'] = u
            if a.bf: s['bf'] = b; s['d'] = s['d0'] - b
            m = u * s['f'] + s['sky']
            s['chi2_' + tag] = np.sum(s['w'] * (s['d'] - m) ** 2); s['mod_' + tag] = m; s['skyfit_' + tag] = s['sky']
    t_.append(time.time()); CTX['free'] = (stars, Pt, 'chrom'); chunks = [c for c in np.array_split(np.arange(len(stars)), a.nproc) if len(c)]
    with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
        res = P.map(_free_fit, chunks)
    for idx, rr in zip(chunks, res):
        for i, r_ in zip(idx, rr):
            s = stars[i]; s['chi2free_' + tag], s['dx_' + tag], s['dy_' + tag], s['modfree_' + tag], s['skyfree_' + tag] = r_
    print('final pass: moment map from its grid for %i stars, position from the smooth-correction grid for %i Gaia stars; models, fluxes, chi2 and '
          'position-refitted models recomputed from the final state (%.0f s: moment image %.0f, position grids %.0f, stars on the grids %.0f, models %.0f, refits %.0f)' % (nm_, ns_, time.time() - tfp, *np.diff(t_ + [time.time()])), flush=True)

def mean_psf_weights(s, Pt):
    """Fraction of the star's flux in each stamp pixel for the mean PSF of the exposure: the analytic profile plus the
    field-center term of the small-scale PSF map (no per-CCD term), at the star's position and with its SED kernel.
    These are the pixel weights of the flux-weighted chi^2."""
    p = ana_render(s['fx'], s['fy'], s['J0'], s['wk'], s['dE'], s['dN'], CTX['ana'], s.get('sk2'))
    if 'mo' in s: p = p + s['mo']
    if Pt is not None: p = p + render(s['fx'], s['fy'], s['J0'], s['wk'], s['dE'], s['dN'], peff(s, Pt[0]))
    return np.maximum(p, 0.)

def chi2_weighted(s, p, d, m, free):
    """Flux-weighted reduced chi^2 of one star, for tabulation:  sum_i p_i w_i (d_i - m_i)^2 / sum_i p_i (1 - h_i)
    over the unmasked pixels, with p_i from mean_psf_weights.  h_i is the leverage of pixel i in the fit of the star's
    own parameters (the flux; the sky if it is fitted; with free=True also the two position shifts, taken from the
    image gradient of the model), so that a correct model with correct noise gives 1.  Once the stamp holds the PSF
    the value does not depend on the stamp size, because the outer pixels carry little weight.  Nothing minimizes
    this quantity: the fit minimizes the ordinary chi^2."""
    w = s['w']; ok = w > 0
    if not np.any(ok) or not np.all(np.isfinite(m)): return np.nan
    cols = [m]
    if free:
        gy_, gx_ = np.gradient(m.reshape(n, n).astype(float)); cols += [gx_.ravel(), gy_.ravel()]
    if SKYFIT: cols.append(np.ones_like(m))
    A = np.array(cols, float).T[ok] * np.sqrt(w[ok])[:, None]
    h = np.einsum('ij,jk,ik->i', A, np.linalg.pinv(A.T @ A), A)
    den = np.sum(p[ok] * (1. - h))
    return float(np.sum(p[ok] * w[ok] * (d - m)[ok] ** 2) / den) if den > 0 else np.nan

def _kernel(s, var):
    if var == 'achro':
        return CTX['achro_kernel']
    return s['wk'], s['dE'], s['dN']

def _free_fit(idx):
    stars, Pt, var = CTX['free']
    out = []
    for i in idx:
        s = stars[i]
        dx = dy = 0.
        sw = np.sqrt(s['w'])
        for it in range(4):
            m0, mx, my = star_model(s, var, Pt, fx=s['fx'] + dx, fy=s['fy'] + dy, grad=True)
            A = np.vstack([m0, np.ones_like(m0), mx, my] if SKYFIT else [m0, mx, my]).T * sw[:, None]
            if not np.all(np.isfinite(A)): break
            try: c, *_ = np.linalg.lstsq(A, s['d'] * sw, rcond=None)
            except np.linalg.LinAlgError: break
            if not SKYFIT: c = np.array([c[0], 0., c[1], c[2]])
            if not c[0] > 0: break
            ddx, ddy = np.clip(c[2] / c[0], -0.5, 0.5), np.clip(c[3] / c[0], -0.5, 0.5)
            dx += ddx; dy += ddy
            if abs(ddx) < 1e-3 and abs(ddy) < 1e-3: break
        m0 = star_model(s, var, Pt, fx=s['fx'] + dx, fy=s['fy'] + dy)
        if not np.all(np.isfinite(m0)):
            dx = dy = 0.; m0 = star_model(s, var, Pt)
        c = fit_flux_sky(s['d'], s['w'], np.nan_to_num(m0))
        m = m0 * c[0] + c[1]
        out.append((np.sum(s['w'] * (s['d'] - m) ** 2), dx, dy, m.astype(np.float32), c[1]))
    return out

def _psfex_free(idx):
    """PSFEx with its position refitted, for a like-for-like comparison with our position-free model: the PSFEx
    stamp of each star is shifted by a fitted sub-pixel offset (cubic interpolation), with flux and sky."""
    stars, key_ = CTX['pxf']; out = []
    for i in idx:
        s = stars[i]; d = s.get('d0', s['d']); w = s['w']; sw = np.sqrt(w)
        m0 = s[key_].reshape(n, n); dx = dy = 0.
        for it in range(4):
            m = ndshift(m0, (dy, dx), order=3, mode='nearest'); gy_, gx_ = np.gradient(m)
            A = np.vstack([m.ravel(), np.ones(n * n), -gx_.ravel(), -gy_.ravel()] if SKYFIT else [m.ravel(), -gx_.ravel(), -gy_.ravel()]).T * sw[:, None]
            try: c = np.linalg.lstsq(A, d * sw, rcond=None)[0]
            except np.linalg.LinAlgError: break
            if not SKYFIT: c = np.array([c[0], 0., c[1], c[2]])
            if not c[0] > 0: break
            ddx, ddy = np.clip(c[2] / c[0], -0.5, 0.5), np.clip(c[3] / c[0], -0.5, 0.5); dx += ddx; dy += ddy
            if abs(ddx) < 1e-3 and abs(ddy) < 1e-3: break
        m = ndshift(m0, (dy, dx), order=3, mode='nearest').ravel()
        c = fit_flux_sky(d, w, m)
        out.append((m * c[0] + c[1]).astype(np.float32))
    return out

if __name__ == '__main__':
    t0 = time.time()
    band, stars = load_stars(a.expnum)
    # in dense fields a random subset of the stars is enough for the fit; the rest join the held-out stars
    for hf, hto, cap in ((0, 1, a.max_fit), (3, 2, a.max_faint)):
        g_ = sorted([s for s in stars if s['half'] == hf], key=lambda s: (s['h01'] * 7919.) % 1.)
        for s in g_[cap:]: s['half'] = hto
    nh = {h_: sum(1 for s in stars if s['half'] == h_) for h_ in range(4)}
    print('%i band %s: %i stars on %i CCDs (%.0f s): Gaia %i in the fit + %i held out; non-Gaia %i in the fit + %i held out; '
          'Gaia sources (G < 20) per CCD %.0f; spatial terms %i, grid %i^2, stamps %i^2' %
          (a.expnum, band, len(stars), len(set(s['ccd'] for s in stars)), time.time() - t0, nh[0], nh[1], nh[3], nh[2],
           CTX['ngaia_ccd'], NT, NG, n), flush=True)
    a.model_var = a.model_var or (INSTR == 'lsst' and band == 'u')          # few electrons per pixel: weights that contain the noise of the pixel itself pull the map low by about 1 electron
    if a.model_var:
        edge_ = ((np.abs(PX) >= R - 1) | (np.abs(PY) >= R - 1)).ravel()
        for s in stars:
            s['w_cp'] = s['w'].copy(); e_ = edge_ & (s['w'] > 0)
            s['vb'] = float(np.median(1. / s['w'][e_])) if e_.sum() > 10 else float(np.median(1. / s['w'][s['w'] > 0]))
        if INSTR == 'lsst':          # electrons per nanomaggy from the slope of the image variance against the flux, pixels of the brighter stars of each CCD
            ev_ = {}
            for s in sorted(stars, key=lambda s: -float(np.max(s['d'])))[:len(stars) // 3]:
                k_ = s['w_cp'] > 0; ev_.setdefault(s['ccd'], []).append((np.sum(s['d'][k_] ** 2), np.sum((1. / s['w_cp'][k_] - s['vb']) * s['d'][k_])))
            CTX['evar'] = {c_: float(np.sum([x[0] for x in v_]) / np.sum([x[1] for x in v_])) for c_, v_ in ev_.items() if len(v_) >= 5}
        else: CTX['evar'] = {s['ccd']: float(s['gain'] * s['eper']) for s in stars}
        CTX['evar'][None] = float(np.median(list(CTX['evar'].values())))
        print('model variance: background variance per star from the stamp edge; source term = model flux / electrons per nanomaggy, median %.1f, %.1f to %.1f over the CCDs' %
              (CTX['evar'][None], min(CTX['evar'].values()), max(CTX['evar'].values())), flush=True)
    if a.ccd_terms == 'static' and not a.ccd_static:
        a.ccd_static = fppaths.static(INSTR, 'ccdstatic', 'ccdbroad-%s.fits' % band)
        if not os.path.exists(a.ccd_static):
            sys.exit('no static per-CCD table %s: build it with ccd_static.py, or run with --ccd-terms none' % a.ccd_static)
    CTX['sstat'] = 1.0 if a.ccd_static else 0.0; CTX['sbasis'] = None
    if a.ccd_static:
        St_ = fitsio.read(a.ccd_static, ext='CCDSTATIC')
        tab_ = {str(r_['CCDNAME']).strip(): np.array([[r_['%s_%s' % (m_, k_)] for m_ in ('SXX', 'SYY', 'SXY')] for k_ in ('C', 'DX', 'DY')]) for r_ in St_}
        nmiss_ = 0
        for s in stars:
            c_ = tab_.get(str(s['ccd']).strip())
            if c_ is None: s['cs'] = np.zeros(3); nmiss_ += 1
            else: s['cs'] = c_[0] + s['xc'] * c_[1] + s['yc'] * c_[2]
        cs_ = np.array([s['cs'] for s in stars])
        print('static per-CCD core term from %s: isotropic moment at the stars rms %.4f arcsec^2; %i stars on CCDs not in the table; amplitude %s' %
              (os.path.basename(a.ccd_static), (0.5 * (cs_[:, 0] + cs_[:, 1])).std(), nmiss_, 'fitted' if a.ccd_static_fit else 'fixed at 1'), flush=True)
    fit_gaia = [s for s in stars if s['half'] == 0]
    fit_all = fit_gaia + ([] if a.no_faint else [s for s in stars if s['half'] == 3])
    # ---- brighter-fatter set-up: amplitude groups (one per CCD, or one for the exposure) and starting amplitudes
    names = sorted(set(s['ccd'] for s in stars))
    gi_ccd = {c: k_ for k_, c in enumerate(names)}
    if a.bf_mode in ('fit', 'ccd'):
        # one pair for the exposure; in ccd mode the groups become the CCDs only after the per-CCD size and shape
        # terms are in place (a free amplitude per CCD would otherwise absorb each CCD's PSF size difference)
        CTX['bf_names'] = ['ALL']; gi = {c: 0 for c in names}
    else:
        CTX['bf_names'] = names; gi = gi_ccd
    amp = np.tile(np.array(BF_DEFAULT), (len(CTX['bf_names']), 1)); CTX['bf_src'] = 'default'
    bflib = a.bf_lib or fppaths.static(INSTR, 'bf', 'bf-amplitudes.fits')
    if a.bf_mode == 'fixed' and os.path.exists(bflib):
        Bl = fitsio.read(bflib, ext='BF_AMP')
        if not np.any(np.char.strip(Bl['BAND'].astype(str)) == band):
            raise RuntimeError('no brighter-fatter amplitudes for band %s in %s' % (band, bflib))
        Bl = Bl[np.char.strip(Bl['BAND'].astype(str)) == band]         # amplitudes depend on the filter (weaker in z)
        lib_ = {str(c).strip(): (float(x_), float(y_)) for c, x_, y_ in zip(Bl['CCDNAME'], Bl['A_SER'], Bl['A_PAR'])}
        mean_ = np.median(np.array(list(lib_.values())), axis=0)
        amp = np.array([lib_.get(c, tuple(mean_)) for c in names]); CTX['bf_src'] = fppaths.relpath(bflib)
    CTX['bf_amp'] = amp; CTX['bf_err'] = np.zeros_like(amp)
    for s in stars:
        s['bfg'] = gi[s['ccd']]
    if a.bf:
        CTX['bfk'] = bf_kernels(a.bf_r0)
        for s in stars:
            s['d0'] = s['d'].copy(); s['bf'] = np.zeros_like(s['d'])
        print('brighter-fatter: mode %s, amplitudes from %s (mean serial %.2e, parallel %.2e pixel per electron)' %
              (a.bf_mode, CTX['bf_src'], amp[:, 0].mean(), amp[:, 1].mean()), flush=True)
    tz = np.array([s['tanz'] for s in stars]); th = np.median([s['tanz_hdr'] for s in stars])
    q_ = np.rad2deg(np.array([s['pa'] for s in stars]))
    print('refraction geometry per star: tan z %.4f..%.4f (median %.4f; header ZD at the boresight gives %.4f), parallactic angle %.1f..%.1f deg'
          % (tz.min(), tz.max(), np.median(tz), th, q_.min(), q_.max()), flush=True)
    if abs(np.median(tz) - th) > 0.02 * max(th, 0.3):
        print('WARNING: tan z from the header HA disagrees with the header ZD by more than 2%', flush=True)
    srcs = np.array([s['sedsrc'] for s in stars])
    print('SED sources: both colors %i, one color %i, BP-RP %i, reference %i; with the Gaia spectrum %i of %i Gaia stars' % (*((srcs % 10 == k_).sum() for k_ in (3, 2, 1, 0)), (srcs >= 10).sum(), sum(s.get('sid', 0) > 10 ** 6 for s in stars)), flush=True)
    psfs = {}
    for s in stars:
        s['J0'] = s['J'].copy(); s['fx0'], s['fy0'] = s['fx'], s['fy']; s['fxp'], s['fyp'] = s['fx'], s['fy']      # fxp, fyp: predicted position (WCS + static map)
    # ---- (0) analytic profile, core plus wings, from the brightest fitting Gaia stars
    fo_ = a.outer
    if fo_ == 'auto':
        from legacypipe.forward import fp_outer
        fo_ = fp_outer.outer_file(INSTR, band) if INSTR == 'lsst' else 'none'; fo_ = fo_ if fo_ != 'none' and os.path.exists(fo_) else 'none'
    if fo_ != 'none':
        from legacypipe.forward import fp_outer
        CTX['outer'] = fp_outer.Outer(fo_); sk_ = fppaths.find_product(fppaths.run_dir('lsstcam', a.calib_run), 'sky', a.expnum) if INSTR == 'lsst' and a.calib_run else None; hp_ = CTX['hprior'] = fp_outer.halo_prior(CTX['outer'], a.expnum, band, sk_)
        if hp_ is not None: print('light of clouds from', sk_ or 'the table of the exposures', flush=True)
        if hp_ is not None: CTX['hterms'] = tuple(hp_['x'][1:]); CTX['outer'].exp = hp_['terms'](*CTX['hterms']); print('halo of the exposure from raw frames (%d stars): wing %.4f r^(-11/3), gray part %.2f, cloud %.4f' % (hp_['nstar'], hp_['x'][0], 1 + hp_['x'][1], hp_['x'][2]), flush=True)
        set_outer(stars)
    wp_ = a.wing_prof
    if wp_ == 'auto': wp_ = os.path.join(fppaths.root('FORWARD_WORK_DIR'), 'lsstcam', 'outer', 'wingprof', 'wingprof-%d.ecsv' % a.expnum) if INSTR == 'lsst' else 'none'; wp_ = wp_ if os.path.exists(wp_) else 'none'
    if wp_ != 'none':
        from astropy.table import Table
        CTX['wingprof'] = Table.read(wp_); print('wing fraction from the bright stars of', wp_, flush=True)
        if CTX.get('outer') is not None and 'SPKAMP' in CTX['wingprof'].meta: CTX['outer'].spk = tuple(float(CTX['wingprof'].meta[k_]) for k_ in ('SPKAMP', 'SPKSLOPE')); CTX['outer'].kern = tuple(float(CTX['wingprof'].meta[k_]) for k_ in ('FWHM', 'BETA')); print('spikes of the visit: strength %.3f, slope %+.3f' % CTX['outer'].spk, flush=True); set_outer(stars)
    fit_analytic(fit_gaia, band)
    set_outer(stars)                                       # again, with the fitted core
    # The center of the analytic profile is the mean offset of the stars from their predicted positions: it is the
    # astrometric zero point of the exposure, not part of the PSF.  Move every star by it and center the profile.
    zp_ = np.array(CTX['ana'][6:8]); CTX['astro_zp'] = zp_ * 1000.
    for s in stars:
        dp_ = np.linalg.solve(s['J0'], zp_); s['fx'] += dp_[0]; s['fy'] += dp_[1]; s['fx0'], s['fy0'] = s['fx'], s['fy']
    CTX['ana'] = CTX['ana'][:6] + (0., 0.)
    print('astrometric zero point of the exposure (from the center of the analytic profile): %+.1f mas E, %+.1f mas N; applied to all stars' % tuple(CTX['astro_zp']), flush=True)
    if a.beta is not None:
        set_width_kernels(stars, band)
    CTX['astpoly'] = np.zeros((NT, 2)); CTX['beta_w'] = float(a.cw_value); CTX['beta_err'] = 0.
    if a.cw_on: set_chrom_width(stars, fit_gaia, band)
    RC_ = a.center_mode == 'recenter'; MM_ = a.mom_map
    if a.no_achro:
        psfs['achro'] = None
        for s in stars:
            s['chi2_achro'] = np.nan; s['chi2free_achro'] = np.nan
    else:
        psfs['achro'] = fit_variant(stars, 'achro', fit_gaia)
    # ---- (1) small-scale PSF map from the Gaia fitting stars, positions fixed
    psfs['chrom'] = fit_variant(stars, 'chrom', fit_gaia)
    if RC_: psfs['chrom'] = recenter(stars, psfs['chrom'], 'chrom')
    if a.only_chrom:
        # astrometric-map tests: the chromatic stage and its free-centroid offsets only
        for tg in ('affine', 'affmap'):
            psfs[tg] = psfs['chrom']
            for s in stars:
                for k_ in ('chi2_', 'chi2free_'): s[k_ + tg] = np.nan
                s['dx_' + tg], s['dy_' + tg] = s['dx_chrom'], s['dy_chrom']
                s['mod_' + tg], s['modfree_' + tg], s['skyfit_' + tg] = s['mod_chrom'], s['modfree_chrom'], s['skyfit_chrom']
    else:
        # ---- (2) centers of the non-Gaia stars; per-CCD size and shape terms; refit with the fainter stars included
        adopt_centers(stars, 'chrom')
        if a.ccd_terms == 'stretch': fit_ccd_affine(stars, psfs['chrom'])
        if a.bf_mode == 'ccd':
            CTX['bf_prior'] = tuple(CTX['bf_amp'][0]); CTX['bf_names'] = names
            CTX['bf_amp'] = np.tile(CTX['bf_amp'][0], (len(names), 1)); CTX['bf_err'] = np.zeros_like(CTX['bf_amp'])
            for s in stars: s['bfg'] = gi_ccd[s['ccd']]
            print('brighter-fatter: amplitudes per CCD from here on, starting from the exposure values %.3e %.3e' % CTX['bf_prior'], flush=True)
        psfs['affine'] = fit_variant(stars, 'chrom', fit_all, tag='affine', Pt0=psfs['chrom'], niter=a.niter_warm, mom=MM_)
        if RC_: psfs['affine'] = recenter(stars, psfs['affine'], 'affine')
        # ---- (3) per-exposure astrometric map from the Gaia fitting stars' refitted offsets, applied to Gaia stars; refit
        adopt_centers(stars, 'affine')
        apply_turbulence_map(stars, tag='affine')
        if a.moderr is None and INSTR == 'lsst':
            f_, nf_, _ = psf_error(stars, 'affine', 'free')         # positions refitted: they are better in the stage that follows
            if np.isfinite(f_): CTX['moderr'] = float(np.clip(f_, .008, .06))
            print('error of the PSF model per pixel (%d held-out stars): %.4f of the light, used in the weights from here on: %.4f' % (nf_, f_, CTX['moderr']), flush=True)
        psfs['affmap'] = fit_variant(stars, 'chrom', fit_all, tag='affmap', Pt0=psfs['affine'], niter=a.niter_warm, mom=MM_)
        if RC_: psfs['affmap'] = recenter(stars, psfs['affmap'], 'affmap')
        # the PSF was made at the positions of the map, and the map with the PSF before it: do the positions change with the new PSF?
        CTX['mapround'] = (0, 0.)
        for rd_ in range(a.map_rounds + 1 if a.astro_map == 'gp' else 0):
            sh_ = shared_change(stars); CTX['mapround'] = (rd_, sh_)
            print('positions with the last PSF less those that made the map: neighbors (1 to 6 arcmin) share %.2f mas rms per coordinate after round %d%s' % (sh_, rd_ + 1, '' if sh_ > a.map_tol and rd_ < a.map_rounds else '; no further round'), flush=True)
            if not (sh_ > a.map_tol and rd_ < a.map_rounds): break
            adopt_centers(stars, 'affmap')
            for s in stars:
                if s['half'] < 2: d_ = np.linalg.solve(s['J0'], s['map_mas'] / 1000.); s['dx_affine'], s['dy_affine'] = s['dx_affmap'] + d_[0], s['dy_affmap'] + d_[1]
            apply_turbulence_map(stars, tag='affine')
            psfs['affmap'] = fit_variant(stars, 'chrom', fit_all, tag='affmap', Pt0=psfs['affmap'], niter=a.niter_warm, mom=MM_)
            if RC_: psfs['affmap'] = recenter(stars, psfs['affmap'], 'affmap')
        set_outer(stars); final_pass(stars, psfs['affmap'], 'affmap')
        if a.shape_map and INSTR == 'lsst':
            e0_ = psf_error(stars, 'affmap'); fit_shape(stars, fit_all, psfs['affmap']); final_pass(stars, psfs['affmap'], 'affmap'); e1_ = psf_error(stars, 'affmap')
            print('error of the PSF model per pixel on held-out stars without and with the map of the shape: %.4f %.4f' % (e0_[0], e1_[0]), flush=True); CTX['ferr0'] = e0_[0]
    ftag = 'chrom' if a.only_chrom else 'affmap'
    ccdmaps = {}
    if a.ccd_map and not a.only_chrom:
        specs_ = [((int(v_[1:]), -1.) if v_.startswith('m') else (int(v_.split(':')[0]), float(v_.split(':')[1]))) for v_ in a.ccd_map.split(',')]
        ccdmaps = fit_ccd_maps(stars, fit_all, psfs['affmap'], specs_)
    # ---- PSFEx on the same stamps: position fixed, and position refitted (like-for-like with our free-position fit)
    from multiprocessing import get_context
    chunks = [c for c in np.array_split(np.arange(len(stars)), a.nproc) if len(c)]
    PXT = ['psfex%i' % (k_ + 2) for k_ in range(len(a.psfex_file.split(',')))] if a.psfex_file else []
    for px_ in ['psfex'] + PXT:
        if stars[0]['m_' + px_] is None:                  # no reference PSF: NaN in its columns
            nan_ = np.full(n * n, np.nan, np.float32)
            for s in stars: s['chi2_' + px_] = s['chi2free_' + px_] = s['skyfit_' + px_] = s['flux_' + px_] = np.nan; s['mod_' + px_] = s['modfree_' + px_] = nan_
            continue
        for s in stars:
            c = fit_flux_sky(s.get('d0', s['d']), s['w'], s['m_' + px_])
            m = s['m_' + px_] * c[0] + c[1]
            s['chi2_' + px_] = np.sum(s['w'] * (s.get('d0', s['d']) - m) ** 2); s['mod_' + px_] = m.astype(np.float32); s['skyfit_' + px_] = c[1]
            if px_ == 'psfex': s['flux_psfex'] = float(c[0] * s.get('psfex_sum', 1.))     # as DR11 measures it: model of unit sum over its stamp
        CTX['pxf'] = (stars, 'm_' + px_)
        with get_context('fork').Pool(a.nproc, initializer=_pool_threads, initargs=(a.nproc,)) as P:
            res = P.map(_psfex_free, chunks)
        for idx, rr in zip(chunks, res):
            for i_, m_ in zip(idx, rr):
                s = stars[i_]; s['modfree_' + px_] = m_
                s['chi2free_' + px_] = np.sum(s['w'] * (s.get('d0', s['d']) - m_) ** 2)
    # ---- chi^2 inside RIN pixels of the star (the core aperture), in addition to the whole stamp
    for s in stars:
        zin = (np.hypot(PX - s['fx'], PY - s['fy']).ravel() <= RIN) & (s['w'] > 0); wz = s['w'] * zin
        s['dofin'] = int(zin.sum()) - 2
        s['chi2in_ours'] = np.sum(wz * (s['d'] - s['mod_' + ftag]) ** 2); s['chi2infree_ours'] = np.sum(wz * (s['d'] - s['modfree_' + ftag]) ** 2)
        d0_ = s.get('d0', s['d'])
        s['chi2in_psfex'] = np.sum(wz * (d0_ - s['mod_psfex']) ** 2); s['chi2infree_psfex'] = np.sum(wz * (d0_ - s['modfree_psfex']) ** 2)
        for px_ in PXT:
            s['chi2in_' + px_] = np.sum(wz * (d0_ - s['mod_' + px_]) ** 2); s['chi2infree_' + px_] = np.sum(wz * (d0_ - s['modfree_' + px_]) ** 2)
        for tg_ in CTX.get('ccdmap_tags', []):
            s['chi2in_' + tg_] = np.sum(wz * (s['d'] - s['mod_' + tg_]) ** 2); s['chi2infree_' + tg_] = np.sum(wz * (s['d'] - s['modfree_' + tg_]) ** 2)
        # flux-weighted reduced chi^2 (tabulation only): pixels weighted by the exposure's mean PSF at the star
        p_ = mean_psf_weights(s, psfs[ftag]); okp_ = s['w'] > 0
        s['neff'] = float(np.sum(p_[okp_]) ** 2 / max(np.sum(p_[okp_] ** 2), 1e-30))
        s['chi2w_ours'] = chi2_weighted(s, p_, s['d'], s['mod_' + ftag], False); s['chi2wfree_ours'] = chi2_weighted(s, p_, s['d'], s['modfree_' + ftag], True)
        for tg_ in ['psfex'] + PXT:
            s['chi2w_' + tg_] = chi2_weighted(s, p_, d0_, s['mod_' + tg_], False); s['chi2wfree_' + tg_] = chi2_weighted(s, p_, d0_, s['modfree_' + tg_], True)
        for tg_ in CTX.get('ccdmap_tags', []):
            s['chi2w_' + tg_] = chi2_weighted(s, p_, s['d'], s['mod_' + tg_], False); s['chi2wfree_' + tg_] = chi2_weighted(s, p_, s['d'], s['modfree_' + tg_], True)
    # ---- core diagnostics, to tell brighter-fatter (charge moves outward and is conserved; follows the CCD) from a
    #      non-linearity error (charge is lost where the pixel value is high; follows the amplifier and the sky level):
    #      residual of the central 3 x 3 pixels and of the ring 1.5-4.5 pixels around them, as fractions of the model flux
    #      in the central 3 x 3; the brighter-fatter term of the model in the same unit; pixel values in ADU; CCD position
    C3_ = ((np.abs(PX) <= 1) & (np.abs(PY) <= 1)).ravel(); RG_ = ((np.hypot(PX, PY) > 1.5) & (np.hypot(PX, PY) <= 4.5)).ravel()
    for s in stars:
        ok_ = s['w'] > 0; c_ = C3_ & ok_; r_ = RG_ & ok_
        src_ = s['mod_' + ftag] - s['skyfit_' + ftag]; srcf_ = s['modfree_' + ftag] - s['skyfree_' + ftag]
        nrm_ = np.sum(src_[C3_]); full_ = c_.sum() == 9 and nrm_ > 0
        s['core_res'] = float(np.sum((s['d'] - s['mod_' + ftag])[c_]) / nrm_) if full_ else np.nan
        s['corefree_res'] = float(np.sum((s['d'] - s['modfree_' + ftag])[c_]) / max(np.sum(srcf_[C3_]), 1e-30)) if full_ else np.nan
        s['ring_res'] = float(np.sum((s['d'] - s['mod_' + ftag])[r_]) / nrm_) if full_ and r_.sum() == RG_.sum() else np.nan
        s['ringfree_res'] = float(np.sum((s['d'] - s['modfree_' + ftag])[r_]) / max(np.sum(srcf_[C3_]), 1e-30)) if full_ and r_.sum() == RG_.sum() else np.nan
        s['core_bf'] = float(np.sum(s['bf'][C3_]) / nrm_) if (a.bf and full_) else np.nan
        s['peak_adu'] = float(np.max(s.get('d0', s['d'])[C3_]) * s['eper'] + s['skye'] / s['gain'])
        s['sky_adu'] = float(s['skye'] / s['gain'])
        s['xpix'] = float(s['xc'] * 1024. + 1023.5); s['ypix'] = float(s['yc'] * 2048. + 2047.5)
    # ---- noise: the CP weights include sky, read and source Poisson noise (checked: the variance at star
    #      centers exceeds the stamp-edge variance by 1.04-1.09 x model / (eper x 4)).  The variance of the residuals
    #      beyond that is measured on held-out Gaia stars, final stage, positions fixed as in the fit, stars clipped
    #      as in the fit, and described as (C_MOD x model)^2: the fractional PSF-model error per pixel.
    ev = [s for s in stars if s['half'] == 1 and s['f'] > 0]
    rc = np.array([s['chi2_' + ftag] / max(np.sum(s['w'] > 0) - 2, 1) for s in ev]); gb = np.floor(np.array([s['g'] for s in ev]) * 2) / 2
    medb = {b_: np.median(rc[gb == b_]) for b_ in np.unique(gb)}
    ev = [s for s, r_, b_ in zip(ev, rc, gb) if a.clip <= 0 or r_ <= a.clip * medb[b_]]
    msrc = np.concatenate([s['mod_' + ftag] - s['skyfit_' + ftag] for s in ev])
    exc = np.concatenate([(s['d'] - s['mod_' + ftag]) ** 2 - 1. / np.maximum(s['w'], 1e-30) for s in ev])
    okp = np.concatenate([s['w'] > 0 for s in ev]) & (msrc > 0)
    msrc, exc = msrc[okp], exc[okp]
    c_mod = float(np.sqrt(max(np.sum(exc * msrc ** 2) / np.sum(msrc ** 4), 0.)))
    ferr = psf_error(stars, ftag); fw_ = max(QFWHM, .5) / PIX; CTX['ferr'] = dict(FERR=ferr[0], FERRPOS=psf_error(stars, ftag, 'free')[0], FERRNO=CTX.get('ferr0', np.nan), FERR04=psf_error(stars, ftag, '', 0., .4 * fw_)[0], FERR08=psf_error(stars, ftag, '', .4 * fw_, .8 * fw_)[0], FERR15=psf_error(stars, ftag, '', .8 * fw_, 1.5 * fw_)[0], FERRN=ferr[1], FERR3S=ferr[2])
    print('error of the PSF model per pixel, held-out stars: ' + ', '.join('%s %.4f' % k_ for k_ in CTX['ferr'].items()), flush=True)
    edges = np.percentile(msrc, np.linspace(0, 100, 41))
    mb, vb, nb = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        t = (msrc >= lo) & (msrc < hi)
        if t.sum() > 100: mb.append(np.mean(msrc[t])); vb.append(np.mean(exc[t])); nb.append(t.sum())
    mb, vb, nb = map(np.array, (mb, vb, nb))
    b_shot = np.median([s['eper'] for s in stars])
    print('noise: residual variance beyond the CP weights ~ (%.4f x model)^2 on held-out stars; fit weights used %.4f  [zeropoint %.0f ADU/nmgy]'
          % (c_mod, CTX['moderr'], b_shot), flush=True)
    for s in stars:
        J = s['J0'] * 1000.
        s['dra_free'], s['ddec_free'] = J @ [s['dx_affine'], s['dy_affine']]
        s['dra_chrom'], s['ddec_chrom'] = J @ [s['dx_chrom'], s['dy_chrom']]
        s['dra_fit'], s['ddec_fit'] = J @ [s.get('dxtot', 0.), s.get('dytot', 0.)]
        s['map_e'], s['map_n'] = s.get('map_mas', np.zeros(2))
        s['ast_e'], s['ast_n'] = [float(v_) for v_ in (s['ft'] @ CTX['astpoly'] + CTX['astro_zp'])]
        s['mom_xx'], s['mom_yy'], s['mom_xy'] = [float(v_) for v_ in s.get('cm', np.zeros(3))]
        s['aff_k'], s['aff_g1'], s['aff_g2'] = s.get('aff', np.zeros(3))
        s['clipped'] = bool(s.get('clipped', False)); s['bad'] = bool(s.get('bad', False)); s['nmask'] = int(s.get('nmask', 0))
        # RAW: pixel area.  The model is evaluated in sky coordinates and multiplied by the nominal pixel area, so on the
        # pixels it sums to (nominal area) / (true area of the star's pixels).  CP images have star flats applied, which
        # make a star's summed counts independent of the pixel area, so the flux for a PSF that sums to 1 on the pixels
        # is the fitted amplitude divided by (true area / nominal area).  Raw images will need the opposite convention.
        s['pixarea'] = float(abs(np.linalg.det(s['J0'])) / PIX ** 2)
        s['flux_sky'] = float(s.get('f', np.nan)); s['flux'] = s['flux_sky'] / s['pixarea']; s['sky'] = float(s.get('sky', np.nan)); s['sky_wide'] = float(s.get('sky_wide', np.nan)); s['nsky_wide'] = int(s.get('nsky_wide', 0))
    cols_ = ['expnum', 'ccd', 'sid', 'g', 'gmag_gaia', 'gr', 'xi', 'eta', 'half', 'sub', 'airmass', 'eper',
             'chi2_psfex', 'chi2free_psfex', 'chi2_achro', 'chi2_chrom', 'chi2_affine', 'chi2_affmap',
             'chi2free_achro', 'chi2free_chrom', 'chi2free_affine', 'chi2free_affmap',
             'chi2in_ours', 'chi2infree_ours', 'chi2in_psfex', 'chi2infree_psfex', 'dofin',
             'chi2w_ours', 'chi2wfree_ours', 'chi2w_psfex', 'chi2wfree_psfex', 'neff',
             'dra_free', 'ddec_free', 'dra_fit', 'ddec_fit', 'map_e', 'map_n', 'ast_e', 'ast_n', 'mom_xx', 'mom_yy', 'mom_xy', 'aff_k', 'aff_g1', 'aff_g2', 'sedsrc',
             'dra_chrom', 'ddec_chrom', 'clipped', 'bad', 'nmask', 'flux', 'flux_sky', 'pixarea', 'flux_psfex', 'sky', 'sky_wide', 'nsky_wide',
             'ra', 'dec', 'rz', 'gz', 'bprp', 'xmod', 'ymod']
    for s in stars:
        s['xmod'] = float(s['ixf'] + s['fx']); s['ymod'] = float(s['iyf'] + s['fy'])
    from legacypipe.forward import fpio; import datetime
    for k_, u_, d_ in (('core_res', '', 'residual in central 3x3 px / model flux there, position fixed'),
                       ('corefree_res', '', 'the same, position refitted'),
                       ('ring_res', '', 'residual 1.5-4.5 px from center / model flux in central 3x3, fixed'),
                       ('ringfree_res', '', 'the same, position refitted'),
                       ('core_bf', '', 'brighter-fatter term in central 3x3 / model flux there'),
                       ('peak_adu', 'adu', 'highest pixel value in central 3x3, sky included'),
                       ('sky_adu', 'adu', 'sky level per pixel (header AVSKY)'),
                       ('xpix', 'pixel', 'CCD x of the star, 0-indexed (amplifiers split at 1024)'),
                       ('ypix', 'pixel', 'CCD y of the star, 0-indexed'),
                       ('ra', 'deg', 'RA at the exposure epoch (Gaia: proper motion, parallax applied)'),
                       ('dec', 'deg', 'Dec at the exposure epoch'),
                       ('rz', 'mag', 'r-z used for the SED (NaN: not available at S/N 3)'),
                       ('gz', 'mag', 'g-z, used for the SED only when g-r and r-z are missing'),
                       ('bprp', 'mag', 'Gaia BP-RP, used for the SED only without a DECam color'),
                       ('xmod', 'pixel', 'CCD x of the model star, 0-indexed, all corrections applied'),
                       ('ymod', 'pixel', 'CCD y of the model star, 0-indexed, all corrections applied')):
        cols_.append(k_); fpio.STAR_UNITS[k_] = u_; fpio.STAR_DESC[k_] = d_[:68]
    xtags_ = PXT + list(CTX.get('ccdmap_tags', []))
    for tg_ in xtags_:
        what_ = ('PSFEx file %i of PSFEXFIL' % (int(tg_[5:]) - 1) if tg_.startswith('psfex') else
                 'final model plus per-CCD map, setting %s (HDU %s of -ccdmap.fits)' % (tg_[6:], tg_.upper()))
        for k_, d_ in (('chi2_', 'chi^2 over the stamp, %s, position fixed'), ('chi2free_', 'chi^2 over the stamp, %s, position refitted'),
                       ('chi2in_', 'chi^2 within RIN pixels, %s, position fixed'), ('chi2infree_', 'chi^2 within RIN pixels, %s, position refitted'),
                       ('chi2w_', 'flux-weighted reduced chi^2, %s, position fixed'), ('chi2wfree_', 'flux-weighted reduced chi^2, %s, position refitted')):
            cols_.append(k_ + tg_); fpio.STAR_UNITS[k_ + tg_] = ''; fpio.STAR_DESC[k_ + tg_] = (d_ % what_)[:68]
    T = {k: np.array([s[k] for s in stars]) for k in cols_}
    T['dof'] = np.array([np.sum(s['w'] > 0) - 2 for s in stars])
    ana = CTX['ana']
    Pfin_ = next(psfs[k_] for k_ in ('affmap', 'affine', 'chrom') if psfs.get(k_) is not None)
    sums_ = psf_sums(Pfin_[0], ana, CTX['W'] if a.wing_grid else None)
    if CTX.get('outer') is not None:          # add the fixed outer light (sky: out to 60 arcsec; the box and the stamp: at the field center, sensor types averaged)
        O_ = CTX['outer']; t_ = [None] if not O_.polar else [next(c for c, v in O_.type.items() if v == ty) for ty in O_.polar]
        def box_(h_, st_):
            x_ = np.arange(-h_, h_ + 1e-6, st_); X_, Y_ = np.meshgrid(x_, x_); return float(np.mean([np.sum(outer_window(np.hypot(X_, Y_)) * O_.density(X_, Y_, 0., ana[0], ana[1], X_, Y_, c_)) * st_ ** 2 for c_ in t_])) + CTX.get('oedge', 0.) / PIX ** 2 * float(np.sum(outer_window(np.hypot(X_, Y_)) * (np.maximum(np.hypot(X_, Y_), 2.) / 4.) ** -7.) * st_ ** 2)
        sums_['norm'] += CTX['oenc']; sums_['b63'] += box_(31.5 * PIX, 0.1); sums_['stamp'] += box_((R + .5) * PIX, 0.1); sums_['sky'] += box_(60., 0.25)
    print('PSF normalization: 1 within %.2f arcsec; integral within it %.5f, over the whole sky %.4f, over 63 x 63 pixels %.4f, over the stamp %.4f' %
          (RNORM, sums_['norm'], sums_['sky'], sums_['b63'], sums_['stamp']), flush=True)
    hdr = dict(GAIADR=(fppaths.gaia_release(), 'Gaia release of the reference stars'), INSTRUME=('LSSTCam' if INSTR == 'lsst' else 'DECam', 'camera'), RUWEMAX=(RUWE_MAX, 'Gaia stars used: RUWE below this'), IPDFMAX=(IPD_MULTI_MAX, '[%] Gaia stars used: ipd_frac_multi_peak at most this'), EXPNUM=(a.expnum, 'exposure number (LSSTCam: visit)'), BAND=(band, 'filter'), LREF=(LREF[band], '[nm] reference wavelength'),
               ANA_FWHM=(ana[0], '[arcsec] analytic core FWHM'), ANA_BETA=(ana[1], 'analytic core Moffat index'),
               ANA_FW=(ana[2], 'fraction of the analytic flux in the wing profile'), ANA_AW=(ana[3], '[arcsec] wing Moffat scale'),
               ANA_BW=(ana[4], 'wing Moffat index (wings fall as r^(-2 ANA_BW))'),
               ANA_CE=(ana[6], '[arcsec] center of the analytic profile, East'), ANA_CN=(ana[7], '[arcsec] center of the analytic profile, North'),
               REFGR=(REFCOL[0], '[mag] g-r of the reference star defining the PSF center'), REFRZ=(REFCOL[1], '[mag] r-z of the same'),
               REFSHIFT=(float(np.median([np.hypot(s['refE'], s['refN']) for s in stars])), '[mas] median displacement of the reference star from LREF'), ANA_NORM=(ana[5], 'integral of the analytic profile over the whole sky'),
               SKYWIDE=(a.wide_radii, '[pixel] inner radius, box half-size of the wide local sky'),
               SKYMODEL=(not a.no_sky_model, 'legacypipe sky model subtracted by the image reader'),
               CCDCUTS=(not a.ignore_ccd_cuts, 'only CCDs with DR11 ccd_cuts = 0 were used'),
               WINGFIT=(not a.no_wing_refit, 'wing fraction and index refitted outside the aperture after every solve'),
               STATMAP=(bool(a.static_map), 'static astrometric map (CCD coordinates) added to Gaia positions'),
               STATAMP=(a.static_amp if a.static_map else 0., 'factor applied to the static astrometric map'),
               SUBNEIGH=(bool(a.subtract_neighbors), 'DR11 Tractor models of other sources subtracted from the stamps'),
               SKYMODE=(a.sky_mode, 'sky under each star: fit, model (none) or wide (measured at 10.5-21 arcsec)'),
               NORMRAD=(RNORM, '[arcsec] the PSF integrates to 1 within this radius of the star (0 = whole sky)'),
               ENC_NORM=(sums_['norm'], 'integral of the PSF within NORMRAD, field center (1 by construction)'),
               ENC_SKY=(sums_['sky'], 'integral of the PSF over the whole sky (extrapolated wings)'),
               ENC_B63=(sums_['b63'], 'sum of the PSF over 63 x 63 pixels (the DR11 PSFEx stamp)'),
               ENC_STMP=(sums_['stamp'], 'sum of the PSF over the fitted stamp'),
               WINGPROF=(CTX.get('wingprof') is not None, 'wing fraction from the bright stars of the visit'),
               OUTER=(CTX.get('outer') is not None, 'fixed outer light added outside the small-scale map'), OUTERF=(fppaths.relpath(os.path.abspath(CTX['outer'].fn)) if CTX.get('outer') is not None else 'none', 'file of the filter it was copied from (fp_outer.embed)'),
               OUTFWHM=(float(CTX['outer'].kern[0]) if CTX.get('outer') is not None and CTX['outer'].kern else 0., '[arcsec] core of the visit for the convolution of OUTERF (0: ANA_FWHM)'), OUTBETA=(float(CTX['outer'].kern[1]) if CTX.get('outer') is not None and CTX['outer'].kern else 0., 'its Moffat beta (0: ANA_BETA)'),
               SPKAMP=(float(CTX['outer'].spk[0]) if CTX.get('outer') is not None else 1., 'strength of the diffraction spikes / that of OUTERF, 9 arcsec from the star'), SPKSLOPE=(float(CTX['outer'].spk[1]) if CTX.get('outer') is not None else 0., 'it goes as (distance / 9 arcsec)^SPKSLOPE'),
               **({} if CTX.get('hprior') is None else dict(**__import__('legacypipe.forward.fp_outer', fromlist=['x']).header_keys(CTX['hprior'], *CTX['hterms']), HALOWING=(CTX.get('hwing', (0., 0.))[0], 'wing: light = HALOWING r^(-11/3) [1/arcsec2]'), HALOWRAW=(float(CTX['hprior']['x'][0]), 'the same from the raw frames alone'))),
               OUTEDGE=(float(CTX.get('oedge', 0.)), '[1/pixel] edge of the core: added OUTEDGE (r / 4 arcsec)^-7'),
               OUTQ0=(float(CTX.get('outq0', 0.)), '[deg] position angle of telescope up at the boresight'), OUTRA=(float(next(iter(CTX['geo'].values()))['rb']), '[deg] boresight'), OUTDEC=(float(next(iter(CTX['geo'].values()))['db']), '[deg] boresight'),
               RCORE=(RCORE, '[arcsec] radius of the small-scale PSF map'),
               MAPRULE=(MAPRULE, 'small-scale PSF map and stamps: seeing rule, or fixed / set by hand'),
               QFWHM=(float(QFWHM), '[arcsec] quick FWHM of the mean star image used by the seeing rule (0: not used)'),
               GRIDSTEP=(float(GSA), '[arcsec] node spacing of the small-scale PSF map'),
               WINGGRID=(bool(a.wing_grid), 'coarse two-dimensional wing correction (HDU WING)'), TAPERW=(a.taper, '[arcsec] taper width at its edge'),
               STAMPR=(R, '[pixel] stamp half-size'), RIN=(RIN, '[pixel] radius of the inner chi2 zone'),
               NGAIACCD=(CTX['ngaia_ccd'], 'mean Gaia sources (G < 20) per CCD'),
               HOLDOUT=(a.holdout, 'fraction of stars held out'), FOLD=(a.fold, 'which held-out fraction'),
               NFAINT=(0 if a.no_faint else nh[3], 'non-Gaia stars used in the fit (centers fitted)'),
               REGMEAN=(-1. if a.reg_mean is None else a.reg_mean, 'prior width, mean correction (x analytic; -1 none)'),
               REGVAR=(-1. if a.reg_var is None else a.reg_var, 'prior width, field-variation terms (-1 none)'),
               REGRT=(a.reg_rt, 'prior release radius in units of ANA_FWHM'),
               BETA=(-1. if a.beta is None else a.beta, 'seeing FWHM ~ lambda^-BETA broadening (-1: none)'),
               SIGATM=(CTX.get('sig_atm', -1.), '[arcsec] atmospheric width from the fitted PSF (-1: unused)'),
               DEG=(a.deg, 'polynomial degree of the field variation'), LAM=(a.lam, 'smoothness penalty weight'),
               LAMHI=(a.lam if a.lam_hi is None else a.lam_hi, 'smoothness penalty weight, non-constant spatial terms'),
               MODERR=(CTX['moderr'], 'fractional PSF-model error per pixel in the weights'),
               C_MOD=(c_mod, 'as FERR, weighted by light^4 (older measure)'),
               **{k_: (float(v_) if np.isfinite(v_) else -1., t_) for (k_, v_), t_ in zip(CTX['ferr'].items(), ('error of the PSF model per pixel / light in it', 'the same, position of each star refitted', 'the same without HDU SHAPE_MAP', 'FERR within 0.4 FWHM', 'FERR at 0.4 to 0.8 FWHM', 'FERR at 0.8 to 1.5 FWHM', 'held-out stars used for FERR', 'share of the light beyond 3 sigma'))},
               NCCD=(len(set(s['ccd'] for s in stars)), 'CCDs with stars'),
               TANZ=(float(np.median([s['tanz'] for s in stars])), 'median tan(zenith distance) of the stars'),
               CENTER=(False, 'zero-first-moment rule applied'), OPTICS=(bool(a.optics), 'batoid optics folded in'),
               LATCOLOR=('raytrace' if (a.lat_raytrace or (a.optics and a.optics_lat == 'table')) else 'law', 'lateral color: ray-traced table or fitted law (LATLAW)'),
               LATSCALE=(a.lat_scale, 'factor applied to the ray-traced lateral color'),
               ASTPOLY=(bool(a.astpoly), 'astrometric polynomial before the map'), NITER=(a.niter, 'maximum iterations, first stage'),
               NSTAR=(len(stars), 'star stamps'), NFIT=(len(fit_all), 'stars used in the fit'),
               EPER=(float(b_shot), '[adu/nanomaggy] median zeropoint conversion'), DATE=(datetime.date.today().isoformat(), 'written'),
               CODE=('fp_psf6.py', 'fitter, legacypipe.forward'), CONTAM=(not a.no_contam, 'neighbors masked, blends rejected'),
               CLIP=(a.clip, 'reduced-chi2 rejection factor (0 = off)'),
               BF=(bool(a.bf), 'brighter-fatter in the model'), BFMODE=(a.bf_mode, 'amplitudes: fixed, fit, ccd or off'),
               BF_SER=(float(np.mean(CTX['bf_amp'][:, 0])) if a.bf else 0., '[pixel/electron] mean serial boundary-shift amplitude'),
               BF_PAR=(float(np.mean(CTX['bf_amp'][:, 1])) if a.bf else 0., '[pixel/electron] mean parallel boundary-shift amplitude'),
               BF_R0=(a.bf_r0, '[pixel] kernel softening'),
               ASTROMAP=(a.astro_map, 'astrometric map: mean (weighted mean) or gp (Gaussian process)'),
               GPKERN=(a.gp_kernel if a.astro_map == 'gp' else 'none', 'kernel of the Gaussian-process astrometric map'),
               GPAMPE=(float(CTX.get('gp_info', (0., 0., 0., 0.))[0]), '[mas] kernel amplitude, East'), GPAMPN=(float(CTX.get('gp_info', (0., 0., 0., 0.))[1]), '[mas] kernel amplitude, North'),
               GPLENE=(float(CTX.get('gp_info', (0., 0., 0., 0.))[2]), '[arcmin] fitted kernel length, East'), GPLENN=(float(CTX.get('gp_info', (0., 0., 0., 0.))[3]), '[arcmin] fitted kernel length, North'),
               ASTSIG=(float(CTX.get('ast_sigma', 0.)), '[arcmin] kernel width of the mean astrometric map (0: not used)'),
               STATFILE=(os.path.basename(a.static_map) if a.static_map else 'none', 'static astrometric map file'),
               MODELVAR=(bool(a.model_var), 'source variance from the model (not the CP weights)'),
               CCDSTAT=(os.path.basename(a.ccd_static) if a.ccd_static else '', 'table of the static per-CCD term'),
               CCDTERMS=(a.ccd_terms, 'per-CCD term: static table, none, or stretch fitted per exposure'),
               MUCENTER=(a.mu_center, 'weight of the zero-first-moment penalty on the small-scale PSF map'),
               AST_ZPE=(float(CTX['astro_zp'][0] + CTX['astpoly'][0, 0]), '[mas] position offset applied at the field center, East'),
               AST_ZPN=(float(CTX['astro_zp'][1] + CTX['astpoly'][0, 1]), '[mas] position offset applied at the field center, North'),
               ANA_ZPE=(float(CTX['astro_zp'][0]), '[mas] part of AST_ZPE from the center of the analytic profile'),
               ANA_ZPN=(float(CTX['astro_zp'][1]), '[mas] part of AST_ZPN from the center of the analytic profile'),
               MAPROUND=(CTX.get('mapround', (0, 0.))[0], 'further rounds of turbulence map and PSF'), MAPSHARE=(CTX.get('mapround', (0, 0.))[1], '[mas] shared position change after the last round'),
               CENMODE=(a.center_mode, 'recenter: PSF first moment moved into positions (HDU TERMS)'),
               MOMMAP=(bool(a.mom_map and CTX.get('mom_store') is not None), 'smooth map of second moments fitted (HDU MOMENT_MAP)'),
               MOMSIG=(float(CTX['mom_store'][3]) if CTX.get('mom_store') is not None else 0., '[arcmin] Gaussian width of the smooth moment map'),
               CHROMW=(a.chrom_width, 'PSF width versus wavelength, first order: fit, off or value'),
               BETAW=(float(CTX.get('beta_w', 0.)), 'exponent used, FWHM ~ lambda^-BETAW (0: none)'),
               BETAWERR=(float(CTX.get('beta_err', 0.)), 'formal error of BETAW when fitted'),
               SIGATMW=(float(CTX.get('sig_atm', -1.)), '[arcsec] atmospheric width used with BETAW'),
               WINGIDXF=(bool(a.wing_index_fixed), 'wing index held at its value for the filter'),
               SSTAT=(CTX['sstat'], 'amplitude applied to the static per-CCD term (0: none)'),
               LATLAW=('coef' if a.lat_coef else a.lat_law, 'lateral color law: xp, rho5, or coef (set by hand)'),
               LATL1=(CTX['lat'][0], '[mas/nm/deg] lateral color, term in rho'), LATL3=(CTX['lat'][1], '[mas/nm/deg^3] term in rho^3'),
               LATL5=(CTX['lat'][2], '[mas/nm/deg^5] term in rho^5'),
               PSFEXFIL=(','.join(os.path.basename(f_) for f_ in a.psfex_file.split(',')) if a.psfex_file else '', 'further PSFEx files scored (columns *_psfex2, ...)'),
               CCDMAP=(a.ccd_map or '', 'per-CCD map test settings DEG:WIDTH (columns *_ccdmapK)'))
    cwm_ = CTX.get('cw_med', np.zeros(3))
    hdr.update(CW_Q0=(float(cwm_[0]), 'median over stars of Q = <-2 ln(lambda/LREF)>, removed'),
               CW_CE0=(float(cwm_[1]), '[arcsec] median of Cov(q, displacement East), removed'),
               CW_CN0=(float(cwm_[2]), '[arcsec] median of Cov(q, displacement North), removed'),
               PIXSCALE=(PIX, '[arcsec] nominal pixel'), BF_HALF=(BFK, '[pixel] half-size of the brighter-fatter kernels'))
    fpio.write_stars(outfile('stars'), T, header=hdr)
    terms = [(i, j) for i in range(a.deg + 1) for j in range(a.deg + 1 - i)]
    fpio.write_psf_model(outfile('psf'),
                         {k_: (None if v_ is None else (v_ * TAPER).reshape(NT, NG, NG)) for k_, v_ in psfs.items() if k_ in ('chrom', 'affmap')},
                         terms, GSA, RGA, hdr, CTX.get('affine_params', {}), (mb, vb, nb, b_shot, c_mod),
                         smooth=CTX.get('affine_smooth'), shape=(CTX['shbasis'] * TAPER, *CTX['shape_image']) if CTX.get('shape_image') is not None else None,
                         astpoly=(CTX['astpoly'] + np.outer(np.eye(NT)[0], CTX['astro_zp'])) if a.center_mode != 'penalty' else None,
                         mommap=(CTX['mom_image'] if CTX.get('mom_image') is not None else moment_map_image(step=0.5, half=(2 * fp_lsst.FP_HALF_ARCMIN if INSTR == 'lsst' else 138))) if a.mom_map else None,
                         ccds=([g_ for g_ in sorted(CTX['geo'])], [CTX['geo'][g_] for g_ in sorted(CTX['geo'])]),
                         ccdstatic=(CTX['sstat'] * np.array([tab_[c_] for c_ in sorted(tab_)]), sorted(tab_)) if a.ccd_static else None,
                         bfamp=(CTX['bf_names'], CTX['bf_amp'], CTX['bf_err']) if a.bf else None,
                         wing=((TAPERW * CTX['W']).reshape(NGW, NGW), GSW) if a.wing_grid else None)
    # ---- astrometry file: everything needed to go from (RA, Dec) at the epoch to the pixel position of the model star
    tg_ = time.time(); gn_ = sorted(CTX['geo']); G0_ = CTX['geo'][gn_[0]]
    apoly_ = CTX['astpoly'] + np.outer(np.eye(NT)[0], CTX['astro_zp'])            # (NT, 2) [mas]; term 0 holds the zero point
    smooth_ = []
    for c_ in gn_:
        g_ = CTX['geo'][c_]; xi_, eta_ = g_['node_xi'].ravel(), g_['node_eta'].ravel()
        if c_ in CTX.get('smooth_grid', {}): smooth_.append(CTX['smooth_grid'][c_]); continue
        v_ = fp_terms(xi_, eta_, a.deg).T @ apoly_ + astro_map_at(xi_, eta_, c_)
        smooth_.append(v_.T.reshape(2, *g_['node_xi'].shape))
    ahdr = dict(GAIADR=(fppaths.gaia_release(), 'Gaia release of the reference stars'), INSTRUME=('LSSTCam' if INSTR == 'lsst' else 'DECam', 'camera'), EXPNUM=(a.expnum, 'exposure number (LSSTCam: visit)'), BAND=(band, 'filter'), MJD=(float(G0_['mjd']), 'mid-exposure'),
                RA_BORE=(float(G0_['rb']), '[deg] tangent point of (xi, eta): the boresight'), DEC_BORE=(float(G0_['db']), '[deg] tangent point'),
                HA_BORE=(float(G0_['ha_b']), '[deg] RA(zenith) - RA_BORE, mid-exposure, ICRS'), ZENDEC=(float(G0_['zlat']), '[deg] ICRS Dec of the zenith'), SITELAT=(SITE_LAT, '[deg] latitude of the telescope'),
                PRESSURE=(float(G0_['pressure']), '[hPa] header PRESSURE'), OUTTEMP=(float(G0_['outtemp']), '[C] header OUTTEMP'),
                REFSCALE=(float(G0_['sc']), 'refraction scale (PRESSURE/1013.25) (288.15/(OUTTEMP+273.15))'),
                LREF=(LREF[band], '[nm] reference wavelength'), REFGR=(REFCOL[0], '[mag] g-r of the reference star'), REFRZ=(REFCOL[1], '[mag] r-z of the reference star'),
                LATL1=(CTX['lat'][0], '[mas/nm/deg] lateral color, term in rho'), LATL3=(CTX['lat'][1], '[mas/nm/deg^3] term in rho^3'),
                LATL5=(CTX['lat'][2], '[mas/nm/deg^5] term in rho^5'),
                STATAMP=(a.static_amp if a.static_map else 0., 'factor applied to the static astrometric map (0: none)'),
                NODESTEP=(ASTEP, '[pixel] node spacing of SMOOTH and REFRACT'), WCSDEG=(WDEG, 'degree of the polynomials of HDU WCS'),
                WCSSCALE=(WSCALE, '[deg] scale of the polynomial variables'),
                WCSRES=(max(CTX['geo'][c_]['wres'] for c_ in gn_), '[pixel] largest residual of the polynomials from the WCS'),
                ASTROMAP=(a.astro_map, 'per-exposure map in SMOOTH: gp or mean'), GPKERN=(a.gp_kernel if a.astro_map == 'gp' else 'none', 'kernel of the Gaussian process'),
                MAPGMAX=(a.map_gmax if a.map_gmax is not None else 19.5, '[mag] faint limit of the map stars, ' + ('Gaia G' if a.map_gmax is not None else 'band of the exposure')),
                BPRP_ZP=(BPRP_ZP, '[mag] added to the library BP-RP (AB) to match Gaia BP-RP'),
                PIXSCALE=(PIX, '[arcsec] nominal pixel'), DATE=(datetime.date.today().isoformat(), 'written'), CODE=('fp_psf6.py', 'fitter, legacypipe.forward'))
    ell_ = CTX.get('amap') is not None and CTX['amap'][0] == 'ellipse'; ahdr['CCDAST'] = ('joint' if ell_ else a.ccd_astro, 'terms per CCD in SMOOTH: off, affine, joint (HDU CCDASTRO)')
    for k_, v_, t_ in CTX.get('gp_cards', []): ahdr[k_] = (v_, t_)
    if INSTR == 'lsst' or a.wcs == 'own':
        from legacypipe.forward import fp_wcs
        sol_ = CTX.get('solution') or fp_wcs.find_solution(INSTR, a.expnum, a.calib_run); solh_ = fp_wcs.solution_hdus(sol_)
        ahdr['ASTROMV'] = (3, 'format: PSF fitter, with our exposure solution (EXPSOL)'); ahdr['WCSFROM'] = ('static model', 'HDU WCS is ours, no pipeline WCS')
    fpio.write_astrom(outfile('astrom'), ahdr, gn_, [CTX['geo'][c_] for c_ in gn_], smooth_, WDEG,
                      files=[('static_map', fppaths.relpath(a.static_map) if a.static_map else 'none'), ('star_library', fppaths.relpath(starlib_file(band))),
                             ('psf', fppaths.relpath(os.path.abspath(outfile('psf'))))])
    if INSTR == 'lsst' or a.wcs == 'own': fp_wcs.append_solution(outfile('astrom'), solh_)
    if ell_:
        from legacypipe.forward import fp_turb; from astropy.io import fits as fits_
        with fits_.open(outfile('astrom'), mode='append') as F_: F_.append(fp_turb.terms_hdu(CTX['amap'][1]))
    if CTX.get('outer') is not None and CTX['outer'].joint: __import__('legacypipe.forward.fp_outer', fromlist=['x']).embed(outfile('psf'), CTX['outer'])          # the PSF file holds the whole PSF
    provenance.output(*[outfile(k_) for k_ in ('stars', 'psf', 'astrom')])
    for k_ in ('stars', 'psf', 'astrom'): provenance.stamp(outfile(k_))
    print('astrometry file written: %i CCDs, smooth correction rms %.1f mas (E) %.1f mas (N) over the nodes (%.0f s)' %
          (len(gn_), np.concatenate([v_[0].ravel() for v_ in smooth_]).std(), np.concatenate([v_[1].ravel() for v_ in smooth_]).std(), time.time() - tg_), flush=True)
    if ccdmaps:
        with fitsio.FITS(outfile('ccdmap'), 'rw', clobber=True) as F_:
            F_.write(None, header=fpio._hdr(dict(EXPNUM=(a.expnum, 'DECam exposure'), BAND=(band, 'filter'), CCDMAP=(a.ccd_map, 'settings DEG:WIDTH, one HDU each'),
                                                 GRIDSTEP=(float(GSA), '[arcsec] node spacing'), RCORE=(RCORE, '[arcsec] radius of the small-scale PSF map'))))
            fpio._comments(F_[0], ['Test output of fp_psf6.py --ccd-map: per-CCD additions to the small-scale PSF map of the -psf.fits file '
                                   '(HDU PSF_AFFMAP), fitted to the residuals of the fitting stars of each CCD. Each image HDU is '
                                   '[CCD, term, N, E] on the same grid as PSF_AFFMAP, already tapered, in fraction of flux per '
                                   '0.262-arcsec pixel; term 0 is the map at the CCD center, terms 1 and 2 (degree 1 only) its change '
                                   'per unit (x - 1023.5)/1024 and (y - 2047.5)/2048. HDU CCDS names the CCDs in order.'])
            for tg_, (deg_, width_, PC_) in ccdmaps.items():
                nm_ = sorted(PC_)
                F_.write(np.array([(PC_[c_] * TAPER).reshape(-1, NG, NG) for c_ in nm_], np.float32), extname=tg_.upper(),
                         header=fpio._hdr(dict(BUNIT=('', 'fraction of flux per 0.262-arcsec pixel'), DEGREE=(deg_, 'degree within the CCD'),
                                               WIDTH=(width_, 'prior width in units of the analytic profile'))))
            F_.write([np.array(nm_)], names=['CCDNAME'], extname='CCDS')
        provenance.stamp(outfile('ccdmap'))
    if a.save_stamps:
        sel = [s for s in stars if s['half'] == 1 and s['g'] < 19]
        cols = dict(sid=np.array([s['sid'] for s in sel]), ccd=np.array([s['ccd'] for s in sel]),
                    g=np.array([s['g'] for s in sel]), gr=np.array([s['gr'] for s in sel]),
                    xi=np.array([s['xi'] for s in sel]), eta=np.array([s['eta'] for s in sel]),
                    flux=np.array([s['f'] for s in sel]), sky=np.array([s['skyfit_' + ftag] for s in sel]),
                    sky_wide=np.array([s.get('sky_wide', np.nan) for s in sel]),
                    fx=np.array([s['fx'] for s in sel]), fy=np.array([s['fy'] for s in sel]),
                    jac=np.array([s['J'].ravel() for s in sel]),
                    dx_free=np.array([s['dx_' + ftag] for s in sel]), dy_free=np.array([s['dy_' + ftag] for s in sel]),
                    data=np.array([s.get('d0', s['d']) for s in sel], np.float32), invvar=np.array([s['w'] for s in sel], np.float32),
                    model=np.array([s['mod_' + ftag] + s.get('bf', 0.) for s in sel], np.float32),
                    model_free=np.array([s['modfree_' + ftag] + s.get('bf', 0.) for s in sel], np.float32),
                    model_psfex=np.array([s['mod_psfex'] for s in sel], np.float32),
                    model_psfex_free=np.array([s['modfree_psfex'] for s in sel], np.float32))
        # validation of a renderer (render_check2.py): the model in double precision and every per-star input of it
        cols['model_final'] = np.array([s['mod_' + ftag] + s.get('bf', 0.) for s in sel], np.float64)
        cols['unit_final'] = np.array([s.get('ufin', np.full(n * n, np.nan)) for s in sel], np.float64)
        cols['cm'] = np.array([s.get('cm', np.zeros(3)) for s in sel], np.float64); cols['cs'] = np.array([s.get('cs', np.zeros(3)) for s in sel], np.float64)
        cols['cb'] = np.array([s.get('cb', np.zeros(3)) for s in sel], np.float64)
        cols['dE'] = np.array([s['dE'] for s in sel], np.float64); cols['dN'] = np.array([s['dN'] for s in sel], np.float64); cols['wk'] = np.array([s['wk'] for s in sel], np.float64)
        cols['ixf'] = np.array([s['ixf'] for s in sel]); cols['iyf'] = np.array([s['iyf'] for s in sel])
        units = dict(g='mag', gr='mag', xi='deg', eta='deg', flux='nanomaggy', sky='nanomaggy', sky_wide='nanomaggy', fx='pixel', fy='pixel', jac='arcsec/pixel',
                     dx_free='pixel', dy_free='pixel', data='nanomaggy', invvar='nanomaggy-2', model='nanomaggy', model_free='nanomaggy',
                     model_psfex='nanomaggy', model_psfex_free='nanomaggy')
        desc = dict(sid='Gaia source_id (release: header GAIADR)', ccd='CCD name', g='magnitude in the exposure band', gr='g-r used for the SED',
                    xi='focal-plane offset East', eta='focal-plane offset North', flux='fitted flux, final stage',
                    sky='fitted sky per pixel, final stage (0 unless SKYMODE is fit)',
                    sky_wide='sky per pixel measured 10.5-21 arcsec from the star (already subtracted from data if SKYMODE is wide)', fx='star center minus the stamp center pixel, x', fy='the same, y',
                    jac='WCS Jacobian [dE/dx, dE/dy, dN/dx, dN/dy] at the star',
                    dx_free='refitted position offset in x', dy_free='refitted position offset in y',
                    data='%ix%i stamp, row-major (y, x), CCD pixel orientation' % (n, n), invvar='CP inverse variance (0 = masked)',
                    model='model, position fixed (final stage)', model_free='model, position refitted (final stage)',
                    model_psfex='DR11 PSFEx model at the same fixed position', model_psfex_free='DR11 PSFEx model, position refitted')
        fpio.write_table(outfile('stamps'), 'STAMPS', cols, units, desc, header=hdr, clobber=True,
                         comments=['Held-out Gaia stars (G < 19): data, weights and models of the final fit stage, for '
                                   'residual analysis. Each stamp is %ix%i pixels flattened row-major (y then x).' % (n, n)])
    # ---- summary.  Columns: PSFEx with position fixed and refitted; ours after each stage, position fixed; ours, position refitted.
    ks = ['chi2_psfex', 'chi2free_psfex', 'chi2_chrom', 'chi2_affine', 'chi2_affmap', 'chi2free_affmap']
    print('reduced chi2 (CP weights), whole %ix%i stamp:  psfex  psfex-free | chrom  affine  affmap | free' % (n, n))
    mbins = [('all', np.ones(len(T['g']), bool)), ('mag<18', T['g'] < 18), ('18-20', (T['g'] >= 18) & (T['g'] < 20)),
             ('20-21', (T['g'] >= 20) & (T['g'] < 21)), ('21-22', T['g'] >= 21)]
    good = (T['dof'] > 0) & ~T['bad']
    for lab, sel in [('Gaia held-out', T['half'] == 1), ('Gaia fitted', (T['half'] == 0) & ~T['clipped']),
                     ('non-Gaia held-out', T['half'] == 2), ('non-Gaia fitted', (T['half'] == 3) & ~T['clipped'])]:
        for mlab, ms in mbins:
            q = sel & ms & good
            if q.sum() < 10: continue
            d = np.sum(T['dof'][q])
            print('%-17s %-6s N %5i | ' % (lab, mlab, q.sum()) + '  '.join('%5.2f' % (np.sum(T[k][q]) / d) for k in ks), flush=True)
    # The means above are dominated by a few percent of stars with very large chi2 (cosmic rays, streaks, halos of
    # bright stars and blends that the masks miss).  Robust version: stars above CLIP x the median of their 0.5-mag
    # bin (judged on the final fixed-position model) are left out of every column; and the two radial zones.
    hb = (T['half'] == 1) & good
    rfin = T['chi2_' + ftag] / np.maximum(T['dof'], 1); gbin = np.floor(T['g'] * 2) / 2
    medg = {b_: np.median(rfin[hb & (gbin == b_)]) for b_ in np.unique(gbin[hb])}
    keep_ = hb & np.array([r_ <= max(a.clip, 3.) * medg.get(b_, np.inf) for r_, b_ in zip(rfin, gbin)])
    print('held-out Gaia stars with outliers removed: whole stamp (same columns) || inside %.1f px: psfex psfex-free ours ours-free || outside: the same' % RIN)
    kin = ['chi2in_psfex', 'chi2infree_psfex', 'chi2in_ours', 'chi2infree_ours']; kall = ['chi2_psfex', 'chi2free_psfex', 'chi2_' + ftag, 'chi2free_' + ftag]
    for mlab, ms in [('mag<17', T['g'] < 17), ('17-18', (T['g'] >= 17) & (T['g'] < 18)), ('mag<18', T['g'] < 18), ('18-19', (T['g'] >= 18) & (T['g'] < 19)),
                     ('19-20', (T['g'] >= 19) & (T['g'] < 20)), ('20-21', (T['g'] >= 20) & (T['g'] < 21))]:
        q = keep_ & ms; qa = hb & ms
        if q.sum() < 5: continue
        d = np.sum(T['dof'][q]); din = np.sum(T['dofin'][q]); dout = d - din
        print('  clipped  %-6s N %5i of %5i | ' % (mlab, q.sum(), qa.sum()) + '  '.join('%5.2f' % (np.sum(T[k][q]) / d) for k in ks) +
              ' || ' + '  '.join('%5.2f' % (np.sum(T[k][q]) / din) for k in kin) +
              ' || ' + '  '.join('%5.2f' % ((np.sum(T[k][q]) - np.sum(T[k2][q])) / max(dout, 1)) for k, k2 in zip(kall, kin)), flush=True)
    print('flux-weighted reduced chi2 (pixels weighted by the mean PSF; does not depend on the stamp size; 1 for a correct model), held-out Gaia stars, median, position fixed (refitted):')
    for mlab, ms in [('mag<17', T['g'] < 17), ('17-18', (T['g'] >= 17) & (T['g'] < 18)), ('mag<18', T['g'] < 18), ('18-19', (T['g'] >= 18) & (T['g'] < 19)), ('19-20', (T['g'] >= 19) & (T['g'] < 20))]:
        q = hb & ms & np.isfinite(T['chi2w_ours']) & (np.isfinite(T['chi2w_psfex']) | (stars[0]['m_psfex'] is None))
        if q.sum() < 5: continue
        print('  weighted %-6s N %5i | psfex %5.2f (%5.2f) | ours %5.2f (%5.2f) | effective pixels %.0f' % (mlab, q.sum(), np.median(T['chi2w_psfex'][q]), np.median(T['chi2wfree_psfex'][q]),
              np.median(T['chi2w_ours'][q]), np.median(T['chi2wfree_ours'][q]), np.median(T['neff'][q])), flush=True)
    if xtags_:
        print('held-out Gaia stars, outliers removed, median reduced chi2, position fixed (refitted); inside %.1f px the same:' % RIN)
        for mlab, ms in [('mag<17', T['g'] < 17), ('17-18', (T['g'] >= 17) & (T['g'] < 18)), ('18-19', (T['g'] >= 18) & (T['g'] < 19)), ('19-20', (T['g'] >= 19) & (T['g'] < 20))]:
            q = keep_ & ms
            if q.sum() < 5: continue
            line = '  %-6s N %5i' % (mlab, q.sum())
            for tg_ in ['psfex'] + PXT + [ftag] + list(CTX.get('ccdmap_tags', [])):
                ki_ = 'ours' if tg_ == ftag else tg_
                line += ' | %s %.2f (%.2f) in %.2f (%.2f)' % (tg_, np.median(T['chi2_' + tg_][q] / T['dof'][q]), np.median(T['chi2free_' + tg_][q] / T['dof'][q]),
                                                              np.median(T['chi2in_' + ki_][q] / T['dofin'][q]), np.median(T['chi2infree_' + ki_][q] / T['dofin'][q]))
            print(line, flush=True)
    print('done %.0f s' % (time.time() - t0))
