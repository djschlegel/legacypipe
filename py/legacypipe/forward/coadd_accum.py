"""Compiled sums for coadds, outlier masks and detection maps (coadd_accum.c, in the library of cpu_one_source.py).  Every function returns False when the
library is not there or an array has another type than it expects; the caller then does the sums in numpy."""
import ctypes, numpy as np
from legacypipe.forward import cpu_one_source as c1

def _lib():
    L = c1.LIB
    return L if L is not None and hasattr(L, 'accum_coadd') else None

def _args(spec):
    """ctypes arguments from (array or None, dtype) pairs, or None if one has another type or is not contiguous"""
    o = []
    for a, t in spec:
        if a is None: o.append(None); continue
        a = np.asarray(a)
        if a.dtype != t or not a.flags.c_contiguous: return None
        o.append(a.ctypes.data_as(ctypes.c_void_p))
    return o
i2, f4, u1, f8 = np.int16, np.float32, np.uint8, np.float64; _l, _i, _f = ctypes.c_long, ctypes.c_int, ctypes.c_float

def blur(Yo, Xo, im, wt, coimg, cow, nimgs, minimg, maximg, minwt, maxwt, minidx, maxidx, idx):
    L = _lib(); i4 = np.int32
    if L is None or not hasattr(L, 'accum_blur_idx'): return False
    a = _args([(Yo, i2), (Xo, i2), (im, f4), (wt, f4), (coimg, f4), (cow, f4), (nimgs, i2), (minimg, f4), (maximg, f4), (minwt, f4), (maxwt, f4), (minidx, i4), (maxidx, i4)])
    if a is None: return False
    L.accum_blur_idx(_l(len(Yo)), _i(coimg.shape[1]), *a, _i(idx)); return True

def detection(Yo, Xo, im, iv, sat, det, div, satmap, nmap, satmax):
    L = _lib()
    if L is None or not satmap.flags.c_contiguous: return False
    v = lambda x: None if x is None else x.view(u1) if x.dtype == bool else x
    a = _args([(Yo, i2), (Xo, i2), (im, f4), (iv, f4), (v(sat), u1), (det, f4), (div, f4), (v(satmap), u1), (nmap, u1)])
    if a is None: return False
    L.accum_det(_l(len(Yo)), _i(det.shape[1]), *a, _i(satmax)); return True

def coadd(C, tim, itim, Yo, Xo, iv, im, mo, bmo, dq, mjd_args, DQ_BITS):
    """The sums of coadds.Coadd.accumulate for one image (all but the PSF image and the list of callback data)"""
    L = _lib()
    if L is None: return False
    g = lambda on, n: getattr(C, n) if on else None
    bright = int(DQ_BITS['satur']); ok = bright | int(DQ_BITS['interp']); X = C.xy or C.allmasks; mj = mjd_args if C.xy and mjd_args is not None else (None, None, None); uw = C.unweighted
    if (C.mods and mo is not None and not uw) or (C.blobmods and (bmo is None or not uw)): return False
    m_ = C.mods and mo is not None; b_ = C.blobmods; iv1 = 1. / tim.sig1 ** 2
    ps = iv1 * tim.psfnorm ** 2 / tim.wcs.pixel_scale() ** 2 if C.psfsize else 0.; dp = (tim.psfnorm / tim.sig1) ** 2 if C.detmaps else 0.; dg = (tim.galnorm / tim.sig1) ** 2 if C.detmaps else 0.
    a = _args([(Yo, i2), (Xo, i2), (iv, f4), (im, f4), (mo if m_ else None, f4), (bmo if b_ else None, f4), (dq, i2)])
    b = _args([(C.cowimg, f4), (C.cow, f4), (g(uw, 'coimg'), f4), (g(uw, 'con'), i2), (g(X or C.anymasks, 'ormask'), i2), (g(X or C.anymasks, 'andmask'), i2), (g(X, 'nobs'), i2)])
    c = _args([(None if mj[0] is None else np.asarray(mj[0], f8), f8), (mj[1], i2), (mj[2], i2), (g(C.nsatur, 'satmap'), i2), (g(C.psfsize, 'psfsizemap'), f4), (g(C.psfsize, 'flatcow'), f4)])
    d = _args([(g(C.detmaps, 'psfdetiv'), f4), (g(C.detmaps, 'galdetiv'), f4), (g(C.ngood, 'congood'), i2), (g(m_, 'comod'), f4), (g(m_, 'cowmod'), f4), (g(m_, 'cochi2'), f4), (g(b_, 'coblobmod'), f4), (g(b_, 'cowblobmod'), f4), (g(C.do_max, 'maximg'), f4)])
    if None in (a, b, c, d) or not im.flags.writeable: return False
    sv = C.satur_val
    L.accum_coadd(_l(len(Yo)), _i(C.cow.shape[1]), *a, _i(bright), _i(ok), _i(int(sv is not None)), _f(0. if sv is None else sv), _i(bright), *b, _i(itim), *c, _f(ps), _f(iv1), d[0], _f(dp), d[1], _f(dg), *d[2:])
    return True
