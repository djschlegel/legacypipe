'''
legacypipe.forward: forward model of the images for Tractor fits, in place of PsfEx and the per-CCD astrometry.

Per exposure it builds, and legacypipe then reads, a chromatic PSF over the whole focal plane, the astrometry on top of the
image WCS (Gaia at the epoch of the exposure, refraction and lateral color at each source) and the image calibration
(where the pixels are, flux scale, noise).  One code and one set of file formats for every camera; DECam (Community
Pipeline images) and Rubin LSSTCam (visit images) so far.

Directories come only from environment variables, with a fixed layout below them (fppaths.py):
    FORWARD_DATA_DIR, FORWARD_CALIB_DIR, FORWARD_CP_DIR, FORWARD_REFCAT_DIR, FORWARD_WORK_DIR
and legacypipe uses the calibrations of the runs named by LEGACYPIPE_FORWARD_RUN (fpcalib.py), e.g. "decam=dr11-v1".

Modules (run the scripts as  python -m legacypipe.forward.<name>):
  layout and formats   fppaths (directories), fpio (reading and writing the calibration files)
  fit                  fp_psf6 (PSF and astrometry of one exposure), fp_accel (its normal equations on CPU or GPU),
                       fp_lsst and rubin_svi (Rubin visit images as input),
                       fp_wcs (the WCS of every CCD from our static model and exposure solution; LSSTCam uses no other)
  use                  fprender (model stars from the files; numpy, scipy, fitsio only), fpcalib (the files as legacypipe /
                       Tractor PSF, WCS correction and image calibration); the camera classes are legacypipe.decam, legacypipe.lsstcam
  image calibration    fp_imcal_lsst, fp_imcal_decam (imcal files), rubin_wcsmap (Rubin's full WCS as a map; for
                       checks only since 2026-12-22, no fit reads it),
                       fp_wingadd (wing of an LSSTCam exposure from its bright stars; after the PSF fit, before imcal)
  data quality         visit_check (tests of LSSTCam visits when they are downloaded), bad_images (lists of what is not used),
                       stray_light (search for streaks of stray light in LSSTCam visits), pixel_masks (our bit masks)
  static inputs        make_starlib, make_starlib_lsst (star SED libraries), bf_combine (brighter-fatter amplitudes),
                       ccd_static (per-CCD broadening), optics_table and decam_optics (lateral color)
  bookkeeping          fp_index (index of a run), fp_promote (copy an exposure's files between runs)
  checks               fp_testvec and spec_check (the formats, from their description alone), cmp_accel (CPU against GPU),
                       test_fpcalib (DECam through legacypipe), lsst_tim_test (LSSTCam through legacypipe)
'''
