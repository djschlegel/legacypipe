"""Static astrometric model of a camera and filter (layer 1): pixel position on a CCD to focal-plane position [arcsec].
Reads the final static file $FORWARD_CALIB_DIR/<camera>/static/distortion/distortion-<band>.fits in either form:
  FORM = tpv (fp_distort_tpv.py):    f = q + G(q) + DPOLY_c(u, v) + MAP      DPOLY_c: exponents of u, v in HDU CCDTERMS (files before 2026-12-23 hold it in MAP)
  FORM = joint (fp_distort_joint.py): f = q + DPOLY_c(u, v) + G(q) + RADIAL + EDGE + MAP
with, for a pixel position (x, y) counted from 0 at the center of the first pixel:
  q       = 3600 CD (p - CRPIX)                 CD [deg/pixel] and CRPIX of the CCD (HDU CCDS)
  DPOLY_c = DPOLYX/Y . (1, u, v, u^2, u v, v^2)   u = (x - XC) / XS, v = (y - YC) / YS (header)          [arcsec]
  G(q)    = sum_k (GX, GY)[k] (qx/RSCALE)^I[k] (qy/RSCALE)^J[k]       HDU FUNCTION, the same for every CCD   [arcsec]
  RADIAL  = DR(r) (q - RCEN) / r, r = |q - RCEN|: DR [mas] linear in the table R [arcsec], last value held outside
  EDGE    = EDGECOL[:, floor((x + 0.5) / EDGEBIN)] + EDGEROW[:, floor((y + 0.5) / EDGEBIN)]            [mas], the same for every CCD
  MAP     = bilinear in the bin centers ((k + 0.5) BINNING) of MAP[ccd, axis, ybin, xbin] [mas], held outside the outer centers
moved() gives what is added for one exposure where the file has it (DECam): the CCDs moved at some dates, by an affine change per CCD
in the interval between two such dates (HDU CCDINTERVAL) and an offset per CCD and night (HDU CCDNIGHT).  The color terms are not included."""
import numpy as np
from astropy.io import fits

class StaticModel(object):
    def __init__(self, fn):
        F = fits.open(fn); h = F[0].header; self.h = h; self.form = h.get('FORM', 'tpv'); C = F['CCDS'].data; self.names = [s.strip() for s in C['CCDNAME']]; self.used = np.asarray(C['USED'], bool)
        self.crpix = np.stack([C['CRPIX1'], C['CRPIX2']], 1).astype(float); self.cd = np.asarray(C['CD'], float).reshape(-1, 2, 2); self.ix = dict((n, i) for i, n in enumerate(self.names))
        G = F['FUNCTION'].data; self.gi, self.gj = np.asarray(G['I']), np.asarray(G['J']); self.g = np.stack([G['GX'], G['GY']], 1).astype(float); self.rs = float(h['RSCALE'])
        self.map = F['MAP'].data.astype(float); self.nb = int(h['BINNING']); self.quad = None; self.rad = None; self.edge = None; self.dpoly = None
        if 'CCDTERMS' in F: self.dpoly = np.stack([C['DPOLYX'], C['DPOLYY']], 1).astype(float); self.dterms = [(int(i), int(j)) for i, j in zip(F['CCDTERMS'].data['I'], F['CCDTERMS'].data['J'])]
        if self.form == 'joint':
            self.quad = np.stack([C['DPOLYX'], C['DPOLYY']], 1).astype(float); R = F['RADIAL'].data; self.rad = (np.asarray(R['R'], float), np.asarray(R['DR'], float), np.array([h['RCENX'], h['RCENY']], float))
            self.edge = (F['EDGECOL'].data.astype(float), F['EDGEROW'].data.astype(float), int(h['EDGEBIN']))
        self.ivl = F['CCDINTERVAL'].data.astype(float) if 'CCDINTERVAL' in F else None; self.nights = np.asarray(F['NIGHTS'].data['NIGHT'], int) if 'CCDNIGHT' in F else None
        self.nightoff = F['CCDNIGHT'].data.astype(float) if 'CCDNIGHT' in F else None

    def q(self, c, x, y):
        c = self.ix[c] if isinstance(c, str) else c; d = np.stack([np.asarray(x, float) - self.crpix[c, 0], np.asarray(y, float) - self.crpix[c, 1]], -1); return 3600. * d @ self.cd[c].T

    def mapval(self, c, x, y):
        c = self.ix[c] if isinstance(c, str) else c; M = self.map[c]; nby, nbx = M.shape[1:]; tx = np.clip(np.asarray(x, float) / self.nb - 0.5, 0., nbx - 1.); ty = np.clip(np.asarray(y, float) / self.nb - 0.5, 0., nby - 1.)
        ix = np.minimum(tx.astype(int), nbx - 2); iy = np.minimum(ty.astype(int), nby - 2); fx = tx - ix; fy = ty - iy
        return np.stack([(M[a, iy, ix] * (1 - fx) + M[a, iy, ix + 1] * fx) * (1 - fy) + (M[a, iy + 1, ix] * (1 - fx) + M[a, iy + 1, ix + 1] * fx) * fy for a in (0, 1)], -1)

    def focal(self, c, x, y, usemap=True, useedge=True):
        """focal-plane position [arcsec], shape (..., 2), of pixel positions on CCD c (name or row of CCDS)"""
        c = self.ix[c] if isinstance(c, str) else c; x = np.asarray(x, float); y = np.asarray(y, float); q = self.q(c, x, y); a, b = q[..., 0] / self.rs, q[..., 1] / self.rs
        f = q + sum(self.g[k] * (a ** i * b ** j)[..., None] for k, (i, j) in enumerate(zip(self.gi, self.gj)))
        if self.form == 'joint':
            u = (x - self.h['XC']) / self.h['XS']; v = (y - self.h['YC']) / self.h['YS']; f = f + np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1) @ self.quad[c].T
            R, DR, cen = self.rad; d = q - cen; r = np.hypot(d[..., 0], d[..., 1]); f = f + 1e-3 * (np.interp(r, R, DR) / np.maximum(r, 1e-6))[..., None] * d
            if useedge: f = f + self.edgeval(x, y)
        if self.dpoly is not None:
            u = (x - self.h['XC']) / self.h['XS']; v = (y - self.h['YC']) / self.h['YS']; f = f + np.stack([u ** i * v ** j for i, j in self.dterms], -1) @ self.dpoly[c].T
        if usemap: f = f + 1e-3 * self.mapval(c, x, y)
        return f

    def edgeval(self, x, y):
        """the edge profiles [arcsec], shape (..., 2), at 0-indexed pixels (joint form; the same for every CCD)"""
        EC, ER, eb = self.edge; kc = np.clip(np.floor((np.asarray(x, float) + 0.5) / eb).astype(int), 0, EC.shape[1] - 1); kr = np.clip(np.floor((np.asarray(y, float) + 0.5) / eb).astype(int), 0, ER.shape[1] - 1); return 1e-3 * np.moveaxis(EC[:, kc] + ER[:, kr], 0, -1)

    def moved(self, c, x, y, interval, night):
        """shift [arcsec], shape (..., 2), of CCD c from the static model in row `interval` of INTERVALS and in the night floor(MJD - 0.7) = `night`; zero without such HDUs"""
        c = self.ix[c] if isinstance(c, str) else c; x = np.asarray(x, float); y = np.asarray(y, float); d = np.zeros(x.shape + (2,))
        if self.ivl is not None and 0 <= interval < len(self.ivl):
            u = (x - self.h['XC']) / self.h['XS']; v = (y - self.h['YC']) / self.h['YS']; d += np.stack([np.ones_like(u), u, v], -1) @ self.ivl[interval, c, :6].reshape(2, 3).T
        if self.nights is not None:
            k = np.flatnonzero(self.nights == night)
            if len(k): d += self.nightoff[k[0], c, :2]
        return 1e-3 * d
