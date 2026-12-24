"""The PSF beyond its core that is fixed to the telescope and the detectors: scattered light, diffraction spikes, light spread inside the sensors.

One file per filter ($FORWARD_CALIB_DIR/<camera>/static/psfouter/outer-<band>.fits), nothing in it depends on the exposure:
  HALO     R [arcsec], S [1/arcsec^2]: light scattered evenly around the star, on top of the wing of the atmosphere; between rows S R^2.7 is linear in
           log R; constant inside the first row, a power law (header SLOPE) beyond the last one.
           Header CONV = T: S (and POLAR) is the light as it would be without seeing; it is convolved with the core of the exposure, as measured on its stars (Moffat FWHM,
           BETA, cut at 6 arcsec radius).  Inside the first row it then goes on as r^-2 down to 1 arcsec and is constant within (a convention: only
           the part beyond the small-scale map is used, and the tables are fitted with the same rule)
  SPIKES   image, L [1/arcsec] (P, T): light per arcsec of length along an arm, T [arcsec] from the star (TNODES), for a star whose field position in the frame
           of the telescope has the component P [deg] along the arm (PNODES, absolute value).  ANGLE1..4: the arms, counted from x_t towards
           y_t.  Across an arm the light has the profile of the core of the exposure projected on a line (Moffat FWHM, BETA; closed form),
           widened by W0 [arcsec] and by ALPHA x T.  The strength differs from visit to visit, by up to a factor of 3 (much less between neighboring visits):
           L is that of the median visit and is multiplied by SPKAMP (T / 9 arcsec)^SPKSLOPE, T limited to 3.5 .. 35 arcsec there, two numbers measured on
           the bright stars of the visit (spike_strength) and kept in its PSF file
  POLAR_<TYPE>   (only where the sensors spread light: y band) [1/arcsec^2] on R x PHI, PHI = 0 .. 90 deg from the pixel rows (x axis of the detector), the
           same in the four quadrants; it replaces HALO.  TYPE is the sensor type (header SENSORS of CCDTYPE)
  TELPOLAR what is left, the same in every exposure: [1/arcsec^2] on R x angle from x_t towards y_t (every DTHETA deg), added; zero beyond the last row
  FIELD    RHO [deg], F (or F_<TYPE> per sensor type): the light outside the small-scale map, atmosphere wing and scattered light alike but not the spikes, is
           F(rho) times the value the other tables and the wing of the exposure give, rho the distance from the boresight; its mean over the stars is 1
  CCDTYPE  sensor type of every CCD
  GAIAFLUX C0..C3: 2.5 log10(flux [nanomaggy] within 3.5 arcsec) + G = polynomial in BP-RP (clipped to BPRPMIN, BPRPMAX)
All values are fractions of the light within 3.5 arcsec radius, the normalization of the PSF files.
Frame of the telescope: y_t points to the zenith at the boresight and is carried over the field straight in the tangent plane (fp_outer_stamps.up_pa),
x_t = E cos q - N sin q, y_t = E sin q + N cos q, q the position angle of y_t at the star.
What changes from exposure to exposure is not here but in the PSF file of the exposure: the core, one wing of the atmosphere, falling as r^(-11/3), its edge to the
core (OUTEDGE), the strength and slope of the spikes (SPKAMP, SPKSLOPE) and the core used for the convolutions (OUTFWHM, OUTBETA)."""
import os, numpy as np, fitsio
PIX = 0.2
def _loglog(r, R, V, slope):
    r = np.maximum(r, R[0]); l = np.log(r); y = np.interp(l, np.log(R), np.log(np.maximum(V, 1e-30))); out = np.exp(y)
    return np.where(r > R[-1], V[-1] * (r / R[-1]) ** slope, out)
def lsf(x, fwhm, beta, w2=0.):
    """Moffat profile projected on a line, unit integral [1/arcsec]; w2: variance [arcsec^2] added to its width (alpha^2 + 2 w2)."""
    from math import lgamma
    a2 = (fwhm / 2. / np.sqrt(2. ** (1. / beta) - 1.)) ** 2 + 2. * w2
    return np.exp(lgamma(beta - .5) - lgamma(beta - 1.)) / np.sqrt(np.pi * a2) * (1. + x ** 2 / a2) ** (.5 - beta)
class Outer(object):
    def __init__(self, fn):
        F = fitsio.FITS(fn); self.fn = fn; h = F['HALO'].read_header(); self.R, self.S = [F['HALO'].read()[k].astype(float) for k in ('R', 'S')]; self.slope = float(h['SLOPE'])
        hs = F['SPIKES'].read_header(); self.L = F['SPIKES'].read().astype(float); self.T, self.P = [np.array([float(t) for t in str(hs[k]).split(',')]) for k in ('TNODES', 'PNODES')]; self.ang = [float(hs['ANGLE%d' % (k + 1)]) for k in range(4)]
        self.w0, self.al, self.lslope = float(hs['W0']), float(hs['ALPHA']), float(hs['SLOPE'])
        ext = [e.get_extname() for e in F]; self.type = {str(r['CCDNAME']).strip(): str(r['TYPE']).strip() for r in F['CCDTYPE'].read()}; self.polar = {}
        for e in ext:
            if e.startswith('POLAR_'): h_ = F[e].read_header(); self.polar[e[6:]] = (F[e].read().astype(float), np.array([float(t) for t in str(h_['RNODES']).split(',')]), np.array([float(t) for t in str(h_['PNODES']).split(',')]), float(h_['SLOPE']))
        self.conv = bool(h.get('CONV', False)); self._cv = {}
        self.kern = None             # (FWHM, BETA) of the core of the visit, measured on its stars (OUTFWHM, OUTBETA); None: that given to density()
        self.spk = (1., 0.)          # strength and slope of the spikes of the visit (SPKAMP, SPKSLOPE)
        self.fld = None
        if 'FIELD' in ext: t_ = F['FIELD'].read(); self.fld = (t_['RHO'].astype(float), {n[2:]: t_[n].astype(float) for n in t_.dtype.names if n != 'RHO'})
        self.tel = None
        if 'TELPOLAR' in ext: h_ = F['TELPOLAR'].read_header(); self.tel = (F['TELPOLAR'].read().astype(float), np.array([float(t) for t in str(h_['RNODES']).split(',')]), float(h_['DTHETA']))
        g = F['GAIAFLUX'].read()[0] if 'GAIAFLUX' in ext else None; self.gaia = None if g is None else ([float(g['C%d' % k]) for k in range(4)], float(g['BPRPMIN']), float(g['BPRPMAX']))
    def field_factor(self, rho, ccd=None):
        """Strength of the light outside the core at rho [deg] from the boresight, relative to its mean over the field (HDU FIELD); 1 without the table."""
        if self.fld is None: return 1.
        x, F = self.fld; k = self.type.get(str(ccd).strip(), ''); return float(np.interp(rho, x, F[k] if k in F else np.mean([F[i] for i in F], 0)))
    def _inner(self, r, R0):
        return np.where(r < R0, (np.maximum(r, 1.) / R0) ** -2., 1.)
    def ratio(self, fwhm, beta, typ=None):
        """HALO: r and convolved light times r^2.7 (to 22 arcsec).  POLAR_<typ>: convolved over unconvolved light, function of (dx, dy) in the detector frame;
        1 beyond 22 arcsec."""
        key = (round(float(fwhm), 3), round(float(beta), 2), typ)
        if key not in self._cv and typ is not None:
            # 0.5 MB for every exposure and detector type: in a runbrick job one copy for all processes (shared.py)
            from scipy.interpolate import RegularGridInterpolator; from legacypipe.forward import shared
            a = np.arange(-130, 131) * 0.2; g = shared.arrays('outer-%s-%.3f-%.2f-%s' % ((self.fn,) + key), lambda: dict(g=self._ratio(key, typ)))['g']
            self._cv[key] = RegularGridInterpolator((a, a), g, bounds_error=False, fill_value=1.)
        elif key not in self._cv: self._cv[key] = self._ratio(key, typ)
        return self._cv[key]
    def _ratio(self, key, typ):
        a = np.arange(-130, 131) * 0.2; X, Y = np.meshgrid(a, a); r = np.hypot(X, Y); a2 = (key[0] / 2.) ** 2 / (2. ** (1. / key[1]) - 1.); K = (1. + r ** 2 / a2) ** -key[1]; K[r > 6.] = 0.
        s = (self.halo(r) if typ is None else self.polar_at(X, Y, np.maximum(r, 1e-3), typ)) * self._inner(r, self.R[0]); f = lambda M: np.fft.rfft2(np.fft.ifftshift(M)); n = s.shape
        c = np.fft.irfft2(np.fft.rfft2(s) * f(K / K.sum()), n)
        if typ is None:            # HALO may pass through zero: the convolved profile itself, not a ratio
            q = r.ravel() < 22.; i = np.rint(r / 0.1).astype(int).ravel()[q]; m = np.bincount(i); o = m > 0; x = np.bincount(i, weights=r.ravel()[q])[o] / m[o]
            return x, np.bincount(i, weights=c.ravel()[q])[o] / m[o] * np.maximum(x, .1) ** 2.7
        g = np.where((np.abs(s) > 1e-3 * np.abs(s).max() * (np.maximum(r, 1.) / 1.) ** -4.), c / np.where(s == 0, 1., s), 1.); g = np.clip(g, 0.5, 2.); w = np.clip((22. - r) / 4., 0., 1.); return 1. + w * (g - 1.)
    def halo_conv(self, r, fwhm, beta):
        v = self.halo(r)
        if not self.conv: return v
        x, g = self.ratio(fwhm, beta); r = np.asarray(r, float); w = np.clip((22. - r) / 4., 0., 1.); return w * np.interp(r, x, g) / np.maximum(r, .1) ** 2.7 + (1. - w) * v
    def polar_conv(self, dx, dy, r, typ, fwhm, beta):
        v = self.polar_at(dx, dy, r, typ)
        if not self.conv: return v
        # dx, dy may be in any unit: only their direction is used
        d = np.maximum(np.hypot(dx, dy), 1e-9); return v * self.ratio(fwhm, beta, typ)(np.stack([np.asarray(dy) / d * r, np.asarray(dx) / d * r], -1))
    def halo(self, r):
        # linear in log r of S r^2.7, so that S may pass through zero (it is what the wing of the atmosphere, r^(-11/3), does not describe)
        r = np.maximum(r, self.R[0]); v = np.interp(np.log(r), np.log(self.R), self.S * self.R ** 2.7) * r ** -2.7
        return np.where(r > self.R[-1], self.S[-1] * (r / self.R[-1]) ** self.slope, v)
    def spikes(self, xt, yt, fwhm, beta, field=None):
        """field: (tx, ty) [deg], position in the field in the frame of the telescope.  The strength of an arm depends on the component of the field
        position along it (the vanes have depth: off axis they look wider); None: 0.5 deg, a typical value."""
        out = np.zeros(np.shape(xt)); lt = np.log(self.T)
        for k in range(4):
            c, s = np.cos(np.deg2rad(self.ang[k])), np.sin(np.deg2rad(self.ang[k])); t = xt * c + yt * s; q = t > 0; tr = (-xt * s + yt * c)[q]; tq = t[q]; par = 0.5 if field is None else abs(field[0] * c + field[1] * s)
            lg = np.array([np.interp(par, self.P, np.log(self.L[:, n])) for n in range(len(self.T))]); m = np.abs(tr) < 6. + .1 * tq; tm = np.maximum(tq[m], self.T[0])
            v = np.zeros(len(tq)); v[m] = np.where(tm > self.T[-1], np.exp(lg[-1]) * (tm / self.T[-1]) ** self.lslope, np.exp(np.interp(np.log(tm), lt, lg))) * lsf(tr[m], fwhm, beta, self.w0 ** 2 + (self.al * tq[m]) ** 2) * self.spk[0] * (np.clip(tq[m], 3.5, 35.) / 9.) ** self.spk[1]; out[q] += v
        return out
    def polar_at(self, dx, dy, r, typ):
        M, Rn, Pn, sl = self.polar[typ]; ph = np.rad2deg(np.arctan2(np.abs(dy), np.abs(dx))); l = np.log(np.clip(r, Rn[0], Rn[-1])); n = np.log(Rn)
        j = np.clip(np.searchsorted(n, l, side='right') - 1, 0, len(n) - 2); t = (l - n[j]) / (n[j + 1] - n[j]); i = np.clip(np.searchsorted(Pn, ph, side='right') - 1, 0, len(Pn) - 2); u = (ph - Pn[i]) / (Pn[i + 1] - Pn[i])
        G = np.log(np.maximum(M, 1e-30)); v = np.exp((1 - t) * ((1 - u) * G[j, i] + u * G[j, i + 1]) + t * ((1 - u) * G[j + 1, i] + u * G[j + 1, i + 1])); return np.where(r > Rn[-1], v * (r / Rn[-1]) ** sl, v)
    def tel_at(self, xt, yt, r):
        M, Rn, dt = self.tel; nt = M.shape[1]; l = np.log(np.clip(r, Rn[0], Rn[-1])); n = np.log(Rn); j = np.clip(np.searchsorted(n, l, side='right') - 1, 0, len(n) - 2); t = (l - n[j]) / (n[j + 1] - n[j])
        a = (np.rad2deg(np.arctan2(yt, xt)) % 360.) / dt; i = np.floor(a).astype(int); u = a - i; i %= nt; k = (i + 1) % nt; g = np.clip((1.12 * Rn[-1] - r) / (.24 * Rn[-1]), 0., 1.)
        return g * ((1 - t) * ((1 - u) * M[j, i] + u * M[j, k]) + t * ((1 - u) * M[j + 1, i] + u * M[j + 1, k]))
    def density(self, dE, dN, q, fwhm, beta, dx=None, dy=None, ccd=None, field=None, fac=1.):
        """[1/arcsec^2] at sky offsets (dE, dN) [arcsec]; q: position angle [deg] of y_t at the star; dx, dy: the same offsets along the pixel rows and columns
        [any unit], needed with ccd (name) where the sensors spread light; field: (tx, ty) [deg] of the star in the frame of the telescope (spikes);
        fac: factor on everything but the spikes (field_factor)."""
        if self.kern is not None: fwhm, beta = self.kern
        dE = np.asarray(dE, float); dN = np.asarray(dN, float); r = np.hypot(dE, dN); c, s = np.cos(np.deg2rad(q)), np.sin(np.deg2rad(q)); ty = self.type.get(str(ccd).strip())
        v = self.polar_conv(dx, dy, r, ty, fwhm, beta) if (ty in self.polar and dx is not None) else self.halo_conv(r, fwhm, beta); xt = dE * c - dN * s; yt = dE * s + dN * c
        v = fac * v + self.spikes(xt, yt, fwhm, beta, field); return v if self.tel is None else v + fac * self.tel_at(xt, yt, r)
    def gaia_flux(self, G, bprp):
        """Flux [nanomaggy] within 3.5 arcsec predicted from Gaia G and BP-RP (median color where BP-RP is missing)."""
        c, a, b = self.gaia; k = np.clip(np.where(np.isfinite(bprp) & (np.asarray(bprp) != 0), bprp, .5 * (a + b)), a, b); return 10. ** (0.4 * (c[0] + c[1] * k + c[2] * k ** 2 + c[3] * k ** 3 - np.asarray(G, float)))
def field_tel(xi, eta, q0):
    """(tx, ty) [deg]: tangent-plane position (xi East, eta North) in the frame of the telescope, q0 the position angle of up at the boresight."""
    c, s = np.cos(np.deg2rad(q0)), np.sin(np.deg2rad(q0)); return xi * c - eta * s, xi * s + eta * c
def outer_file(instr, band):
    from legacypipe.forward import fppaths
    return fppaths.static(instr, 'psfouter', 'outer-%s.fits' % band)
def boresight_up(ha_deg, dec_deg, lat_deg):
    """Position angle [deg] of the zenith at the boresight."""
    h, d, p = np.deg2rad([ha_deg, dec_deg, lat_deg]); return float(np.rad2deg(np.arctan2(np.sin(h), np.tan(p) * np.cos(d) - np.sin(d) * np.cos(h))))

def gaia_poly(D):
    """Flux within 3.5 arcsec of every star of a stamp file predicted from G and BP-RP, by a polynomial fitted to the unsaturated stars of the visit.
    In u the flux at a given color depends on the metallicity and so on the magnitude (bright stars are 5 to 14% fainter than the faint ones predict): there
    the measured flux is taken where the star is not saturated, and a term linear in G is added for the others."""
    if str(D['band']) == 'u':
        ok = np.isfinite(D['f35']) & (D['f35'] > 0) & np.isfinite(D['bp_rp']); y = 2.5 * np.log10(D['f35'][ok]) + D['g'][ok]; c = D['bp_rp'][ok]; M = lambda c, g: np.c_[np.ones(len(c)), c, c ** 2, c ** 3, g - 14.]; k = np.ones(len(y), bool); A = M(c, D['g'][ok])
        for _ in range(6): p = np.linalg.lstsq(A[k], y[k], rcond=None)[0]; r = y - A @ p; k = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[k]))
        cc = np.clip(np.where(np.isfinite(D['bp_rp']), D['bp_rp'], np.median(c)), *np.percentile(c, [1, 99])); f = 10 ** (0.4 * (M(cc, D['g']) @ p - D['g'])); b = np.isfinite(D['f35']) & (np.abs(2.5 * np.log10(np.maximum(D['f35'], 1e-9) / f)) < .5); return np.where(b, D['f35'], f)
    ok = np.isfinite(D['f35']) & (D['f35'] > 0) & (D['g'] > 15.9) & np.isfinite(D['bp_rp']); y = 2.5 * np.log10(D['f35'][ok]) + D['g'][ok]; c = D['bp_rp'][ok]; k = np.ones(len(y), bool)
    for _ in range(5): p = np.polyfit(c[k], y[k], 3); r = y - np.polyval(p, c); k = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[k]))
    cc = np.clip(np.where(np.isfinite(D['bp_rp']), D['bp_rp'], np.median(c)), *np.percentile(c, [1, 99])); return 10 ** (0.4 * (np.polyval(p, cc) - D['g']))
def core_moffat(co, r):
    """FWHM [arcsec] and beta of the Moffat profile that fits the stack co [per 0.2 arcsec pixel] inside 2.2 arcsec radius."""
    from scipy.optimize import least_squares
    q = np.isfinite(co) & (r < 2.2)
    def res(p):
        a2 = (p[0] / 2) ** 2 / (2 ** (1 / p[1]) - 1); return 1e3 * (p[2] * PIX ** 2 * (p[1] - 1) / np.pi / a2 * (1 + r[q] ** 2 / a2) ** -p[1] - co[q])
    p = least_squares(res, [.9, 3.5, 1.], bounds=([.4, 1.8, .5], [4., 8., 1.6])).x; return p[0], p[1]
def spike_strength(D, f, outer, fw, be):
    """(SPKAMP, SPKSLOPE, scatter) of a visit: light along the arms of the bright stars (G 8.5 to 13.6) over that of the static file, both as the mean in a
    window across the arm less that of the strips on either side, 4 to 32 arcsec from the star (y: from 13 arcsec, u: from 5)."""
    TB = np.array([3., 4, 5, 6.5, 8.5, 11, 14, 18, 23, 30, 40]); tc = np.sqrt(TB[1:] * TB[:-1]); ARM = (45, 135, 225, 315); PB = np.array([0, .15, .4, .7, 1.05, 1.8]); pc = (.08, .27, .55, .87, 1.3); band = str(D['band'])
    GR = dict(c=np.meshgrid(*[(np.arange(241) - 120) * .5] * 2), f=np.meshgrid(*[(np.arange(97) - 48) * .25] * 2)); W = {}
    for g_, (X, Y) in GR.items():
        for k, t in enumerate(ARM):
            c, s = np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t)); al = X * c + Y * s; tr = np.abs(-X * s + Y * c); wd = np.maximum(1.75, .03 * al + 1.25)
            for j in range(len(TB) - 1): a = (al >= TB[j]) & (al < TB[j + 1]); W[g_, k, j] = np.flatnonzero((a & (tr < wd)).ravel()), np.flatnonzero((a & (tr > wd + .75) & (tr < wd + 2.25)).ravel()), 2 * wd[a & (tr < .3)].mean()
    def base(g_, I, lo):                       # the round part: medians of rings off the spikes, median star
        X, Y = GR[g_]; r = np.hypot(X, Y); ln = np.min([np.abs(-X * np.sin(np.deg2rad(t)) + Y * np.cos(np.deg2rad(t))) for t in (45, 135)], 0); m = np.nanmedian(I, 0); e = np.geomspace(lo, r.max(), 60 if g_ == 'c' else 40); rc = np.sqrt(e[1:] * e[:-1])
        v = np.array([np.nanmedian(m[q]) if (q := (r >= a) & (r < b) & (ln > np.minimum(2.5, .45 * a))).any() else np.nan for a, b in zip(e, e[1:])]); o = np.isfinite(v); return (np.interp(np.log(np.maximum(r, lo)), np.log(rc[o]), (v * rc ** 3)[o]) / np.maximum(r, lo) ** 3).ravel()
    w = D['wide']; iw = np.cumsum(w) - 1; sg = (D['g'] < 13.6) & (D['g'] > 8.5); bf = base('f', D['fine'][sg] / f[sg][:, None, None], 2.); bc = base('c', D['coarse'][sg[w]] / f[w][sg[w]][:, None, None], 6.); V = []; P = []
    for i in np.flatnonzero(sg):
        I = dict(f=D['fine'][i].ravel() / f[i] - bf, c=D['coarse'][iw[i]].ravel() / f[i] - bc if w[i] else None)
        for k, t in enumerate(ARM):
            v = np.full(len(tc), np.nan)
            for j in range(len(tc)):
                g_ = 'f' if TB[j + 1] <= 11 else 'c'; a, b, wd = W[g_, k, j]
                if I[g_] is None: continue
                x, y = I[g_][a], I[g_][b]; ox, oy = np.isfinite(x), np.isfinite(y)
                if ox.mean() > .8 and oy.mean() > .7: v[j] = (x[ox].mean() - y[oy].mean()) * wd
            V.append(v); P.append(abs(D['tx'][i] * np.cos(np.deg2rad(t)) + D['ty'][i] * np.sin(np.deg2rad(t))))
    V = np.array(V); P = np.array(P); old = outer.spk; outer.spk = (1., 0.); Q = []
    for i, p in enumerate(pc):
        M = {g_: PIX ** 2 * outer.spikes(X, Y, fw, be, (p * np.sqrt(2), 0.)).ravel() for g_, (X, Y) in GR.items()}; m = [(M[g_][W[g_, 0, j][0]].mean() - M[g_][W[g_, 0, j][1]].mean()) * W[g_, 0, j][2] for j in range(len(tc)) for g_ in ['f' if TB[j + 1] <= 11 else 'c']]
        q = (P >= PB[i]) & (P < PB[i + 1]); n = np.isfinite(V[q]).sum(0); Q.append(np.where(n >= 8, np.nanmedian(V[q], 0) / m, np.nan) if q.any() else np.full(len(tc), np.nan))
    outer.spk = old; q = np.nanmedian(Q, 0); k = (tc > dict(y=13., u=5.).get(band, 4.)) & (tc < 32) & (q > .05); e = .12 if band in 'uy' else .06; x = np.log(tc[k] / 9.); A = np.r_[np.c_[np.ones(k.sum()), x] / e, np.diag([1 / .6, 1 / (.15 if band == 'y' else .3)])]
    p = np.linalg.lstsq(A, np.r_[np.log(q[k]) / e, 0, 0], rcond=None)[0]; return float(np.exp(p[0])), float(p[1]), float(np.std(np.log(q[k]) - p[0] - p[1] * x)) if k.sum() > 2 else 9.
def wing_profile(stampfile, outer):
    """Mean light around the bright stars of a visit (G 11 to 14.8, stamps of fp_outer_stamps.py) less the fixed outer light, per 0.2 arcsec pixel and unit
    flux, in rings 0.25 arcsec wide from 2.5 to 11 arcsec, the diffraction spikes left out: columns R [arcsec], V, E (error), LIGHT (before
    the fixed part was taken off).  It fixes the one wing parameter of a visit (fp_psf6 --wing-prof)."""
    from astropy.table import Table
    D = dict(np.load(stampfile)); f = gaia_poly(D); g = D['g']; w = D['wide']; n = D['fine'].shape[1]; b = (np.arange(n) - n // 2) * 0.25; X, Y = np.meshgrid(b, b); r = np.hypot(X, Y)
    a = (np.arange(241) - 120) * .5; ra = np.hypot(*np.meshgrid(a, a)); sky = np.full(len(g), np.nan); sky[w] = [np.nanmedian(c[(ra > 50) & (ra < 60)]) for c in D['coarse']]; ty = np.array([outer.type.get(str(c).strip(), '') for c in D['ccd']]); S = []; L = []; N = []
    lines = np.min([np.abs(-X * np.sin(np.deg2rad(t)) + Y * np.cos(np.deg2rad(t))) for t in (45, 135)], 0)
    co = np.nanmedian((D['fine'] / f[:, None, None])[(g > 15.9) & (g < 17.3)], 0); fw, be = core_moffat(co, r); outer.kern = None; sk = spike_strength(D, f, outer, fw, be); outer.spk = sk[:2]
    for t in sorted(set(ty)):
        k = (ty == t) & (g > 11.) & (g < 14.8) & (~w | np.isfinite(sky))
        if k.sum() < 15: continue
        C = (D['fine'][k] - np.where(w[k], np.nan_to_num(sky[k]), 0.)[:, None, None]) / f[k][:, None, None]; m = np.nanmedian(C, 0); e = 1.25 * 1.4826 * np.nanmedian(np.abs(C - m), 0) / np.sqrt(np.maximum(np.isfinite(C).sum(0), 1))
        th = np.deg2rad(np.median(D['camrot'][k])); O = PIX ** 2 * outer.density(X, Y, 0., fw, be, X * np.cos(th) + Y * np.sin(th), -X * np.sin(th) + Y * np.cos(th), str(D['ccd'][k][0])); S.append((m - O, e, m)); N.append(k.sum())
    rows = []; N = np.array(N, float)
    for lo in np.arange(2.5, 11., 0.25):
        # each bin is carried to the middle of its ring: the light falls about as r^-4.5
        q = (r >= lo) & (r < lo + 0.25) & (lines > 1.5); u = (r[q] / (lo + 0.125)) ** 4.5; v = [np.nanmean(x[0][q] * u) for x in S]; l = [np.nanmean(x[2][q] * u) for x in S]; e = [np.sqrt(np.nansum(x[1][q] ** 2)) / max(np.isfinite(x[1][q]).sum(), 1) for x in S]
        rows.append((lo + 0.125, np.sum(N * v) / N.sum(), np.hypot(np.sqrt(np.sum((N * e) ** 2)) / N.sum(), 0.03 * abs(np.sum(N * l) / N.sum())), np.sum(N * l) / N.sum()))
    T = Table(rows=rows, names=['R', 'V', 'E', 'LIGHT']); T['R'].unit = 'arcsec'; T.meta.update(FWHM=round(float(fw), 3), BETA=round(float(be), 2), SPKAMP=round(sk[0], 4), SPKSLOPE=round(sk[1], 4), SPKSCAT=round(sk[2], 3), VISIT=int(D['visit']), BAND=str(D['band']), NSTAR=int(N.sum()), OUTER=os.path.basename(outer.fn), CONTENTS='light per 0.2 x 0.2 arcsec pixel over the light within 3.5 arcsec radius'); return T
if __name__ == '__main__':          # python -m legacypipe.forward.fp_outer STAMPDIR OUTDIR VISIT ...: wing profiles
    import sys
    os.makedirs(sys.argv[2], exist_ok=True); outs = {}
    for v in sys.argv[3:]:
        fn = '%s/stamps-%s.npz' % (sys.argv[1], v); b_ = str(np.load(fn)['band']); outs.setdefault(b_, Outer(outer_file('lsst', b_))); T = wing_profile(fn, outs[b_]); T.write('%s/wingprof-%s.ecsv' % (sys.argv[2], v), overwrite=True)
        print(v, b_, 'spikes %.2f %+.2f (%.3f)' % (T.meta['SPKAMP'], T.meta['SPKSLOPE'], T.meta['SPKSCAT']), 'stars %d; light not in the fixed part [1e-6 per pixel]:' % T.meta['NSTAR'], ' '.join('%.2f:%.2f(%.0f%%)' % (x['R'], 1e6 * x['V'], 100 * x['V'] / x['LIGHT']) for x in T[::4]))
