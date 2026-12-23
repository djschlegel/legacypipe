"""Rubin DP2 visit_image (single-visit image) read from scratch with fitsio, json and numpy only: the PSF (PIFF pixel grid)
and the WCS (TAN-SIP header), with no LSST software.  Functions used by rubin_check.py and rubin_gaia.py.

PSF.  HDU 'PSF/PIFF/INTERP/SOLUTION', column q, TDIM (15, 625): q[k, t] in numpy.  The PSF at a star at detector pixel
(x, y) (0-indexed, LSST convention: FITS pixel minus 1) is a 25 x 25 grid at the native pixel scale,
    G[j, i] = sum_t q[25 j + i, t] x^a(t) y^b(t),   (a, b) = (0,0), (0,1), .. (0,4), (1,0), .. (4,0)  (a + b <= 4),
i along x, j along y, center at (i, j) = (12, 12), divided by its sum (unit flux).  It already includes the pixel.
The value in image pixel (px, py) of a star at (xs, ys) is
    sum_ij G[j, i] L(px - xs - (i - 12)) L(py - ys - (j - 12)),
L the Lanczos kernel of order 11, L(t) = sinc(t) sinc(t / 11) for |t| < 11, with galsim's flux-conserving factor
(1 + 2 K1 (1 - cos 2 pi t)), K1 = L~(1) (see lanczos()).
WCS.  IMAGE header, TAN-SIP: u = x + 1 - CRPIX1, v = y + 1 - CRPIX2; U = u + sum A_pq u^p v^q, V = v + sum B_pq u^p v^q;
(xi, eta) [deg] = PC (U, V); gnomonic deprojection about (CRVAL1, CRVAL2)."""
import json, io, numpy as np

# Mask planes of a Rubin visit image whose pixels get zero weight (inverse variance 0) everywhere: the PSF fitter (fp_lsst.py), the
# stamps of the bright stars (fp_outer_stamps.py), the brick reader (legacypipe/lsstcam.py) and the REJECT column that fp_imcal_lsst.py
# writes into the image-calibration file.  Kept: DETECTION_EDGE, DETECTED, NOT_DEBLENDED, PARTLY_VIGNETTED and SPIKE.  SPIKE marks the
# diffraction spikes of bright stars and a disc of 3 arcsec (radius) around the stars themselves (G brighter than 13.5 to 15, by
# filter).  Its pixels are good: their light follows the PSF as in unmarked stars.  Without them Tractor
# drops the bright stars.  The PSF fitter leaves out a fitting star whose center lies on such a pixel (fp_psf6.on_spike).
REJECT_PLANES = ('BAD', 'SATURATED', 'INTERPOLATED', 'COSMIC_RAY', 'SUSPECT', 'NO_DATA', 'VIGNETTED', 'UNMASKED_NAN',
                 'ITL_DIP', 'CROSSTALK')
N_L = 11
def _sinc(t): return np.sinc(t)
def lanczos(t, k1=None):
    t = np.asarray(t, float); out = np.where(np.abs(t) < N_L, _sinc(t) * _sinc(t / N_L), 0.)
    if k1 is None: k1 = K1
    return out * (1. + 2. * k1 * (1. - np.cos(2. * np.pi * t)))
def _k1():
    # 1 - (sum over integer shifts of the plain kernel at offset 1/2) ... determined so that the kernel sums to 1 to first order:
    # Fourier transform of the plain kernel at frequency 1 cycle/pixel
    t = np.linspace(-N_L, N_L, 200001); f = _sinc(t) * _sinc(t / N_L)
    g_ = f * np.cos(2 * np.pi * t); return float(np.sum(0.5 * (g_[1:] + g_[:-1])) * (t[1] - t[0]))
K1 = _k1()

def _json_of(col):
    J = col[0]; J = J.tobytes() if hasattr(J, 'tobytes') else J
    return json.loads(J.decode() if isinstance(J, bytes) else J)

def _end_of_header(buf, start=0):
    """Byte offset just past the FITS header that starts at `start` (headers are 2880-byte blocks of 80-byte cards)."""
    i = start
    while i + 80 <= len(buf):
        if buf[i:i + 8] == b'END     ': return ((i + 80 - start + 2879) // 2880) * 2880 + start
        i += 80
    raise ValueError('header not complete in the bytes read')

def read_meta(f, offset=0, nhead=2880 * 48):
    """(primary header, IMAGE header, JSON tree) of a visit_image file that starts at byte `offset` of the open file f
    (a loose file, or a member of a stored zip), reading only the two headers and the JSON HDU, whose address the
    primary header gives (JSONADDR, JSONSIZE).  Uses astropy."""
    from astropy.io import fits
    f.seek(offset); buf = f.read(nhead); e0 = _end_of_header(buf); e1 = _end_of_header(buf, e0)
    h0 = fits.Header.fromstring(buf[:e0].decode('latin1')); h = fits.Header.fromstring(buf[e0:e1].decode('latin1'))
    f.seek(offset + int(h0['JSONADDR'])); jb = f.read(int(h0['JSONSIZE']))
    return h0, h, _json_of(fits.BinTableHDU.fromstring(jb).data['JSON'])

class SVI(object):
    """One visit_image file: SVI(fn) reads a loose file with fitsio; SVI(data=bytes) reads the bytes of the file (for
    example a member of a per-visit zip) with astropy; SVI(parts=(h0, h, meta)) takes what read_meta() returns (WCS and
    metadata only, no PSF and no pixels)."""
    def __init__(self, fn=None, pixels=True, data=None, parts=None):
        self.fn = fn; self.q = None
        if parts is not None:
            self.h0, self.h, self.meta = parts
        elif data is not None:
            from astropy.io import fits
            with fits.open(io.BytesIO(data)) as F:
                self.h0 = F[0].header; self.h = F['IMAGE'].header; self.meta = _json_of(F['JSON'].data['JSON'])
                self.q = np.array(F['PSF/PIFF/INTERP/SOLUTION'].data['q'][0], float)
                if pixels:
                    self.img = np.asarray(F['IMAGE'].data, float); self.var = np.asarray(F['VARIANCE'].data, float); self.mask = np.asarray(F['MASK'].data)
        else:
            import fitsio
            F = fitsio.FITS(fn)
            self.meta = _json_of(F['JSON'].read()['JSON'])
            self.q = F['PSF/PIFF/INTERP/SOLUTION'].read()['q'][0].astype(float)          # (625, 15)
            self.h0 = F[0].read_header(); self.h = F['IMAGE'].read_header()
            if pixels:
                self.img = F['IMAGE'].read().astype(float); self.var = F['VARIANCE'].read().astype(float); self.mask = F['MASK'].read()
        h = self.h
        m = self.meta['psf']['piff']['objects']['piff']['structs']
        self.size = int(m['model']['size']); self.scale = float(m['model']['scale']); self.order = int(m['interp']['order'][0])
        self.crpix = (h['CRPIX1'], h['CRPIX2']); self.crval = (h['CRVAL1'], h['CRVAL2'])
        self.pc = np.array([[h['PC1_1'], h['PC1_2']], [h['PC2_1'], h['PC2_2']]]) * np.array([[h['CDELT1']], [h['CDELT2']]])
        na = int(h['A_ORDER']); self.A = np.zeros((na + 1, na + 1)); self.B = np.zeros((na + 1, na + 1))
        for p in range(na + 1):
            for q_ in range(na + 1 - p):
                self.A[p, q_] = h.get('A_%d_%d' % (p, q_), 0.) or 0.; self.B[p, q_] = h.get('B_%d_%d' % (p, q_), 0.) or 0.
        self.planes = [p['name'] for p in self.meta['mask']['planes']]
        self.terms = [(a, b) for a in range(self.order + 1) for b in range(self.order + 1) if a + b <= self.order]
    # ---- PSF
    def psf_grid(self, x, y):
        b = np.array([x ** a_ * y ** b_ for a_, b_ in self.terms]); G = (self.q @ b).reshape(self.size, self.size)
        return G / G.sum()
    def psf_stamp(self, G, xs, ys, cx, cy, half):
        """Unit-flux star at (xs, ys) on the (2 half + 1)^2 stamp centered on pixel (cx, cy)."""
        c = self.size // 2; g = np.arange(self.size) - c; p = np.arange(-half, half + 1)
        Lx = lanczos(cx + p[:, None] - xs - g[None, :]); Ly = lanczos(cy + p[:, None] - ys - g[None, :])
        return Ly @ G @ Lx.T
    # ---- WCS (TAN-SIP header)
    def pix2sky(self, x, y):
        u = np.asarray(x, float) + 1. - self.crpix[0]; v = np.asarray(y, float) + 1. - self.crpix[1]
        f = sum(self.A[p, q_] * u ** p * v ** q_ for p in range(self.A.shape[0]) for q_ in range(self.A.shape[0] - p) if self.A[p, q_])
        g = sum(self.B[p, q_] * u ** p * v ** q_ for p in range(self.B.shape[0]) for q_ in range(self.B.shape[0] - p) if self.B[p, q_])
        U, V = u + f, v + g
        xi = np.deg2rad(self.pc[0, 0] * U + self.pc[0, 1] * V); eta = np.deg2rad(self.pc[1, 0] * U + self.pc[1, 1] * V)
        a0, d0 = np.deg2rad(self.crval); den = np.cos(d0) - eta * np.sin(d0)
        ra = a0 + np.arctan2(xi, den); dec = np.arctan(np.cos(ra - a0) * (np.sin(d0) + eta * np.cos(d0)) / den)
        return np.rad2deg(ra), np.rad2deg(dec)
    def sky2pix(self, ra, dec, niter=6):
        """Inverse by Newton iteration on pix2sky (the header's AP/BP terms are not needed)."""
        ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
        x = np.full(ra.shape, self.crpix[0] - 1.); y = np.full(ra.shape, self.crpix[1] - 1.); cd = np.cos(np.deg2rad(dec))
        for _ in range(niter):
            r0, d0 = self.pix2sky(x, y); r1, d1 = self.pix2sky(x + 1, y); r2, d2 = self.pix2sky(x, y + 1)
            a11 = (r1 - r0) * cd; a12 = (r2 - r0) * cd; a21 = d1 - d0; a22 = d2 - d0; det = a11 * a22 - a12 * a21
            e = ((ra - r0 + 180.) % 360. - 180.) * cd; n = dec - d0
            x = x + (a22 * e - a12 * n) / det; y = y + (-a21 * e + a11 * n) / det
        return x, y
    def jacobian(self, x, y):
        """[[dE/dx, dE/dy], [dN/dx, dN/dy]] arcsec/pixel at (x, y)."""
        r0, d0 = self.pix2sky(x - .5, y); r1, d1 = self.pix2sky(x + .5, y); r2, d2 = self.pix2sky(x, y - .5); r3, d3 = self.pix2sky(x, y + .5)
        c = np.cos(np.deg2rad(0.5 * (d0 + d1)))
        return np.array([[(r1 - r0) * c, (r3 - r2) * c], [d1 - d0, d3 - d2]]) * 3600.
