"""Static astrometric model of a camera and filter (layer 1): pixel position on a CCD to focal-plane position [arcsec].
Reads the final static file $FORWARD_CALIB_DIR/<camera>/static/distortion/distortion-<band>.fits in either form:
  FORM = tpv (fp_distort_tpv.py):    f = q + G(q) + MAP
  FORM = joint (fp_distort_joint.py): f = q + DPOLY_c(u, v) + G(q) + RADIAL + EDGE + MAP
with, for a pixel position (x, y) counted from 0 at the center of the first pixel:
  q       = 3600 CD (p - CRPIX)                 CD [deg/pixel] and CRPIX of the CCD (HDU CCDS)
  DPOLY_c = DPOLYX/Y . (1, u, v, u^2, u v, v^2)   u = (x - XC) / XS, v = (y - YC) / YS (header)          [arcsec]
  G(q)    = sum_k (GX, GY)[k] (qx/RSCALE)^I[k] (qy/RSCALE)^J[k]       HDU FUNCTION, the same for every CCD   [arcsec]
  RADIAL  = DR(r) (q - RCEN) / r, r = |q - RCEN|: DR [mas] linear in the table R [arcsec], last value held outside
  EDGE    = EDGECOL[:, floor((x + 0.5) / EDGEBIN)] + EDGEROW[:, floor((y + 0.5) / EDGEBIN)]            [mas], the same for every CCD
  MAP     = bilinear in the bin centers ((k + 0.5) BINNING) of MAP[ccd, axis, ybin, xbin] [mas], held outside the outer centers
The color terms, and the terms per interval and night of each CCD, are not included here."""
import numpy as np
from astropy.io import fits

class StaticModel(object):
    def __init__(self, fn):
        F = fits.open(fn); h = F[0].header; self.h = h; self.form = h.get('FORM', 'tpv'); C = F['CCDS'].data; self.names = [s.strip() for s in C['CCDNAME']]; self.used = np.asarray(C['USED'], bool)
        self.crpix = np.stack([C['CRPIX1'], C['CRPIX2']], 1).astype(float); self.cd = np.asarray(C['CD'], float).reshape(-1, 2, 2); self.ix = dict((n, i) for i, n in enumerate(self.names))
        G = F['FUNCTION'].data; self.gi, self.gj = np.asarray(G['I']), np.asarray(G['J']); self.g = np.stack([G['GX'], G['GY']], 1).astype(float); self.rs = float(h['RSCALE'])
        self.map = F['MAP'].data.astype(float); self.nb = int(h['BINNING']); self.quad = None; self.rad = None; self.edge = None
        if self.form == 'joint':
            self.quad = np.stack([C['DPOLYX'], C['DPOLYY']], 1).astype(float); R = F['RADIAL'].data; self.rad = (np.asarray(R['R'], float), np.asarray(R['DR'], float), np.array([h['RCENX'], h['RCENY']], float))
            self.edge = (F['EDGECOL'].data.astype(float), F['EDGEROW'].data.astype(float), int(h['EDGEBIN']))

    def q(self, c, x, y):
        c = self.ix[c] if isinstance(c, str) else c; d = np.stack([np.asarray(x, float) - self.crpix[c, 0], np.asarray(y, float) - self.crpix[c, 1]], -1); return 3600. * d @ self.cd[c].T

    def mapval(self, c, x, y):
        c = self.ix[c] if isinstance(c, str) else c; M = self.map[c]; nby, nbx = M.shape[1:]; tx = np.clip(np.asarray(x, float) / self.nb - 0.5, 0., nbx - 1.); ty = np.clip(np.asarray(y, float) / self.nb - 0.5, 0., nby - 1.)
        ix = np.minimum(tx.astype(int), nbx - 2); iy = np.minimum(ty.astype(int), nby - 2); fx = tx - ix; fy = ty - iy
        return np.stack([(M[a, iy, ix] * (1 - fx) + M[a, iy, ix + 1] * fx) * (1 - fy) + (M[a, iy + 1, ix] * (1 - fx) + M[a, iy + 1, ix + 1] * fx) * fy for a in (0, 1)], -1)

    def focal(self, c, x, y, usemap=True):
        """focal-plane position [arcsec], shape (..., 2), of pixel positions on CCD c (name or row of CCDS)"""
        c = self.ix[c] if isinstance(c, str) else c; x = np.asarray(x, float); y = np.asarray(y, float); q = self.q(c, x, y); a, b = q[..., 0] / self.rs, q[..., 1] / self.rs
        f = q + sum(self.g[k] * (a ** i * b ** j)[..., None] for k, (i, j) in enumerate(zip(self.gi, self.gj)))
        if self.form == 'joint':
            u = (x - self.h['XC']) / self.h['XS']; v = (y - self.h['YC']) / self.h['YS']; f = f + np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1) @ self.quad[c].T
            R, DR, cen = self.rad; d = q - cen; r = np.hypot(d[..., 0], d[..., 1]); f = f + 1e-3 * (np.interp(r, R, DR) / np.maximum(r, 1e-6))[..., None] * d
            EC, ER, eb = self.edge; kc = np.clip(np.floor((x + 0.5) / eb).astype(int), 0, EC.shape[1] - 1); kr = np.clip(np.floor((y + 0.5) / eb).astype(int), 0, ER.shape[1] - 1); f = f + 1e-3 * (EC[:, kc] + ER[:, kr]).T if x.ndim == 1 else f + 1e-3 * np.moveaxis(EC[:, kc] + ER[:, kr], 0, -1)
        if usemap: f = f + 1e-3 * self.mapval(c, x, y)
        return f
