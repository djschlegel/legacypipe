"""The PSF beyond its core that is fixed to the telescope and the detectors: scattered light, diffraction spikes, light spread inside the sensors.

One file per filter ($FORWARD_CALIB_DIR/<camera>/static/psfouter-v4/outer-<band>.fits), nothing in it depends on the exposure.  The PSF fitter copies these HDUs into the
PSF file of every exposure (embed), because the wing, the gray part and the cloud light fitted there are what is left over this table and are valid with it only; the
PSF file is then complete, and the file of the filter is read by the fitter alone (class Outer reads either):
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
  ARMS     (since 2026-12-30; where present with ARMPCA it replaces SPIKES) image E (c, arm, P, T) [1/arcsec]: the light per arcsec of the length of each of the four arms is
           sum_c b_c E_c(arm, P, T) F(Q), P [deg] the component of the field position along the arm, with its sign, Q the one across it (QNODES, QFACT); between the nodes E T^2 is linear in log T and in P.
           The light of an arm at 5-15 arcsec falls by a factor of 1.5 (visits with weak spikes) to 3 from P = 0 to 1.5 deg, and the four arms change from visit to visit by themselves; five numbers per visit
           follow this, measured on its bright stars: HDU ARMPCA of its PSF file, column B (fp_arms.py).  The arms start a little beside the center of the core of the star (0.05-0.2 arcsec; the two follow different
           parts of the optics): the displacement [arcsec], linear in the field position, is in the header of ARMPCA (DX0 + DXX tx + DXY ty, DY0 + DYX tx + DYY ty; frame of the telescope, tx, ty in deg).  ARMPRIOR (static file only): their mean and inverse covariance over the visits
  POLAR_<TYPE>   (only where the sensors spread light: y band) [1/arcsec^2] on R x PHI, PHI = 0 .. 90 deg from the pixel rows (x axis of the detector), the
           same in the four quadrants; it replaces HALO.  TYPE is the sensor type (header SENSORS of CCDTYPE)
  TELPOLAR what is left, the same in every exposure: [1/arcsec^2] on R x angle from x_t towards y_t (every DTHETA deg), added; zero beyond the last row
  FIELD    RHO [deg], F (or F_<TYPE> per sensor type): the light outside the small-scale map, atmosphere wing and scattered light alike but not the spikes, is
           F(rho) times the value the other tables and the wing of the exposure give, rho the distance from the boresight; its mean over the stars is 1
  FIELDR   image F (radius, rho, sensor type), RNODES [arcsec], RHONODES [deg], header TYPE1, TYPE2: the same as FIELD but a function of radius too (linear in
           log R and in rho); it replaces FIELD where present
  COLORR   image C (radius, color, sensor type), RNODES [arcsec], CNODES (Gaia BP-RP): the light outside the small-scale map is also multiplied by C; 1 at
           BP-RP 0.8; stars without a color get 1
  HALO_OTHER   (only where the sensors spread light: y band) R, S as in HALO: what a star throws on the CCDs that it does not lie on.  Light spread inside a sensor
           stays in that sensor, so this is the light of the mirrors and the atmosphere alone (measured on 123 visits: 1.0 times the halo of z); it replaces HALO, POLAR and the factors there
  EDGE     RHO [deg], F: factor on the whole halo of a star outside the field (rho from the boresight): its beam no longer reaches the mirrors completely.  Measured from 1.72 to 1.9 deg, beyond that a guess
  SILICON  (y band) light that passes the sensor once, is turned aside at its far side and is absorbed at another place.  How much of it there is depends steeply on the
           wavelength, so on the spectrum of the star: at a place that is reached by a path of s um through the silicon it goes as K(lambda, s) = T / (1 - T) alpha exp(-s alpha), T = exp(-THICK alpha),
           alpha(lambda) [1/um] the absorption (columns LAMBDA [nm], ALPHA, for the temperature TEMP); 1 - T because the photon weights of a spectrum count detected photons.  Nothing is assumed about how much light the far side sends back:
           the amount and its distribution over the sensor are POLAR - HALO_OTHER, as measured, for a star of the spectrum in columns REFLAM, REFW (photon weights of 12 bins; BP-RP 0.8).
           For another spectrum that part is multiplied by G = <K> / <K>_ref; COLORR (that of z) then holds only for the light of the mirrors, HALO_OTHER, but for B stars (below BP-RP 0.15, fully at -0.05) for all light
  PATH_<TYPE>  effective path s [um] on R x PHI (as POLAR), fitted to the colors of bright stars: 1 to 1.7 times the distance from the star on ITL sensors, along the rows to 80 arcsec
           (4 mm); on e2v sensors less than the distance beyond 25 arcsec, so that there most of this light went outside of the silicon
  BEAM     RHO [deg], SINE: mean direction sine of the rays that reach the focal plane at the distance RHO from the field center (ray trace); they travel towards the center: s = -SINE x
           (field position) / RHO.  The far side of a sensor turns light aside by a certain change of its sideways momentum (direction sine x index, the same inside and outside of the
           silicon, 1.0 where light starts to be trapped, 3.55 = index of cold silicon where it runs along the sensor), so the whole pattern moves with s:
           S(R, phi; s) = S0(R, phi') (q'/Q)^-g, q' = Q (cos phi, sin phi) - s, phi' its angle, g = GX cos^2 phi' + GY sin^2 phi'
  BEAM_<TYPE>  log S0 on R x PHI (RNODES, PNODES), Q, GX, GY per ring (header, comma lists), fitted to stacks of bright stars per CCD; BEAMAV_<TYPE>: log of the mean of S over the CCDs of
           the type, on R x PHI (0 to 90 deg, every degree): POLAR - HALO_OTHER is multiplied by S over that mean
  SILCOLOR G on path (PATHS) x Gaia BP-RP (COLORS): for stars without a spectrum at hand, the halos of bright stars
  CCDTYPE  sensor type of every CCD
  GAIACOL  C (Gaia BP-RP), DM: the same quantity as the polynomial of GAIAFLUX, 2.5 log10(flux [nanomaggy]) + G, as a table from -0.3 to 3, from Gaia spectra of
           bright stars; it replaces the polynomial where present (which stops at BP-RP 0.6, and is wrong by up to 0.7 mag for hot stars)
  GAIAFLUX C0..C3: 2.5 log10(flux [nanomaggy] within 3.5 arcsec) + G = polynomial in BP-RP (clipped to BPRPMIN, BPRPMAX)
The table of the exposures (halo-exposures.fits in the same directory, one row for every exposure) holds the two parts of the light far from the star
that change with the weather and with the dust on the optics; added to all of the above, complete beyond 14 arcsec:
  GRAY     strength of the gray part (light falling as r^-2.1, the same in every filter) over its mean, which HALO contains: (GRAY - 1) x GRAY40 (r / 40)^GRAYPOW
  CLOUD    light scattered by thin cloud within 300 arcsec over the light of the star; profile (1 + (r / x0)^2)^-CLDN, x0 = CLDX0 x wavelength x CLDSIZE
The PSF file of an exposure holds the same terms, with the constants of their shapes (header_keys: GRAYAMP, GRAY40, GRAYPOW, CLDAMP, CLDX0, CLDN, HALOR0, HALOR1); they replace the row, and the table is then not read: the PSF fit solves them together with its wing (halo_prior), so that the wing of the
PSF and the halo are one profile from 2.5 arcsec to the last row of HALO.  WING and the covariances of the table are what that fit takes from the raw frames.  The roughness of the mirrors, the largest part of HALO, is fixed.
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
SHIFT_KEYS = (('DX0', 'DXX', 'DXY'), ('DY0', 'DYX', 'DYY'))      # header of ARMPCA: displacement of the spikes
class Outer(object):
    def __init__(self, fn):
        F = fitsio.FITS(fn); self.fn = fn; h = F['HALO'].read_header(); self.R, self.S = [F['HALO'].read()[k].astype(float) for k in ('R', 'S')]; ok = np.isfinite(self.S); self.R, self.S = self.R[ok], self.S[ok]; self.slope = float(h['SLOPE'])
        hs = F['SPIKES'].read_header(); self.L = F['SPIKES'].read().astype(float); self.T, self.P = [np.array([float(t) for t in str(hs[k]).split(',')]) for k in ('TNODES', 'PNODES')]; self.ang = [float(hs['ANGLE%d' % (k + 1)]) for k in range(4)]
        self.w0, self.al, self.lslope = float(hs['W0']), float(hs['ALPHA']), float(hs['SLOPE'])
        ext = [e.get_extname() for e in F]; self.arms = None; self.armb = F['ARMPCA'].read()['B'].astype(float) if 'ARMPCA' in ext else None
        if 'ARMS' in ext: ha = F['ARMS'].read_header(); nod = lambda k: np.array([float(t) for t in str(ha[k]).split(',')]); self.arms = dict(E=F['ARMS'].read().astype(float), P=nod('PNODES'), T=nod('TNODES'), QN=nod('QNODES'), QF=nod('QFACT'), ang=[float(ha['ANGLE%d' % (k + 1)]) for k in range(4)], w0=float(ha['W0']), al=float(ha['ALPHA']))
        if self.arms is not None and self.armb is not None: hb = F['ARMPCA'].read_header(); self.arms['shift'] = np.array([[float(hb.get(k, 0.)) for k in q] for q in SHIFT_KEYS])
        self.type = {str(r['CCDNAME']).strip(): str(r['TYPE']).strip() for r in F['CCDTYPE'].read()}; self.polar = {}
        for e in ext:
            if e.startswith('POLAR_'): h_ = F[e].read_header(); m_ = F[e].read().astype(float); ok = np.isfinite(m_).all(1); self.polar[e[6:]] = (m_[ok], np.array([float(t) for t in str(h_['RNODES']).split(',')])[ok], np.array([float(t) for t in str(h_['PNODES']).split(',')]), float(h_['SLOPE']))
        self.conv = bool(h.get('CONV', False)); self._cv = {}
        self.kern = None             # (FWHM, BETA) of the core of the visit, measured on its stars (OUTFWHM, OUTBETA); None: that given to density()
        self.spk = (1., 0.)          # strength and slope of the spikes of the visit (SPKAMP, SPKSLOPE)
        self.spikeless = False       # True: density() leaves the spikes out, whichever way they are described (SPIKES or ARMS)
        self.exp = None              # what changes with the exposure: (gray, power, cloud, x0, n, RIN0, RIN1), exposure_terms()
        self.fld = None
        if 'FIELD' in ext: t_ = F['FIELD'].read(); self.fld = (t_['RHO'].astype(float), {n[2:]: t_[n].astype(float) for n in t_.dtype.names if n != 'RHO'})
        self.fldr = self.colr = None
        for e_, k_ in (('FIELDR', 'fldr'), ('COLORR', 'colr')):
            if e_ in ext:
                h_ = F[e_].read_header(); nod = lambda k: np.array([float(t) for t in str(h_[k]).split(',')])
                setattr(self, k_, (F[e_].read().astype(float), nod('RNODES'), nod('RHONODES' if e_ == 'FIELDR' else 'CNODES'), [str(h_['TYPE1']).strip(), str(h_['TYPE2']).strip()]))
        self.other = None
        if 'HALO_OTHER' in ext: t_ = F['HALO_OTHER'].read(); self.other = (t_['R'].astype(float), t_['S'].astype(float), float(F['HALO_OTHER'].read_header()['SLOPE']))
        self.sil = None
        if 'SILICON' in ext:
            t_ = F['SILICON'].read(); h_ = F['SILICON'].read_header(); nod = lambda h, k: np.array([float(t) for t in str(h[k]).split(',')]); hc = F['SILCOLOR'].read_header(); u = t_['REFW'] > 0
            self.sil = dict(lam=t_['LAMBDA'].astype(float), la=np.log(t_['ALPHA'].astype(float)), thick=float(h_['THICK']), s=nod(hc, 'PATHS'), c=nod(hc, 'COLORS'), G=F['SILCOLOR'].read().astype(float), path={})
            for e in ext:
                if e.startswith('PATH_'): hp = F[e].read_header(); self.sil['path'][e[5:]] = (F[e].read().astype(float), nod(hp, 'RNODES'), nod(hp, 'PNODES'))
            self.sil['ref'] = t_['REFW'][u].astype(float) @ self._silk(t_['REFLAM'][u].astype(float)) / t_['REFW'][u].sum()
        self.beam = None
        if 'BEAM' in ext:
            t_ = F['BEAM'].read(); self.beam = dict(rho=t_['RHO'].astype(float), s=t_['SINE'].astype(float), typ={})
            for e in ext:
                if e.startswith('BEAM_'): h_ = F[e].read_header(); nod = lambda k: np.array([float(t) for t in str(h_[k]).split(',')]); self.beam['typ'][e[5:]] = (F[e].read().astype(float), nod('RNODES'), nod('PNODES'), nod('Q'), nod('GX'), nod('GY'), F['BEAMAV_' + e[5:]].read().astype(float))
        self.edge_t = None
        if 'EDGE' in ext: t_ = F['EDGE'].read(); self.edge_t = (t_['RHO'].astype(float), t_['F'].astype(float))
        self.joint = bool(h.get('JOINT', False))          # made for one fit of the wing, the gray part and the cloud light per exposure (halo_prior)
        self.rmax = float(h.get('RMAX', 60.))             # [arcsec] radius to which the light was measured
        self.tel = None
        if 'TELPOLAR' in ext: h_ = F['TELPOLAR'].read_header(); self.tel = (F['TELPOLAR'].read().astype(float), np.array([float(t) for t in str(h_['RNODES']).split(',')]), float(h_['DTHETA']))
        t_ = F['GAIACOL'].read() if 'GAIACOL' in ext else None; self.gcol = None if t_ is None else (t_['C'].astype(float), t_['DM'].astype(float))
        g = F['GAIAFLUX'].read()[0] if 'GAIAFLUX' in ext else None; self.gaia = None if g is None else ([float(g['C%d' % k]) for k in range(4)], float(g['BPRPMIN']), float(g['BPRPMAX']))
    def field_factor(self, rho, ccd=None):
        """Strength of the light outside the core at rho [deg] from the boresight, relative to its mean over the field (HDU FIELD); 1 without the table."""
        if self.fld is None: return 1.
        x, F = self.fld; k = self.type.get(str(ccd).strip(), ''); return float(np.interp(rho, x, F[k] if k in F else np.mean([F[i] for i in F], 0)))
    def edge(self, rho):
        """Factor on the halo of a star at rho [deg] from the boresight that is there because the telescope cuts its beam (HDU EDGE)."""
        return 1. if self.edge_t is None else float(np.interp(rho, *self.edge_t))
    def halo_other(self, r):
        """HALO_OTHER at r [arcsec]."""
        R, S, sl = self.other; r = np.maximum(r, R[0]); v = np.interp(np.log(r), np.log(R), S * R ** 2.7) * r ** -2.7; return np.where(r > R[-1], S[-1] * (r / R[-1]) ** sl, v)
    def beam_sine(self, field, q, dE, dN, dx, dy):
        """Mean direction sine of the beam (along the rows, along the columns) at the field position field [deg, telescope frame]; the turn from sky to pixels is taken from the
        offsets themselves."""
        rho = np.hypot(*field)
        if rho < 1e-6: return 0., 0.
        c, s = np.cos(np.deg2rad(q)), np.sin(np.deg2rad(q)); e = np.array([field[0] * c + field[1] * s, -field[0] * s + field[1] * c]) / rho; k = slice(None, None, max(1, np.size(dE) // 200))
        A = np.stack([np.ravel(dE)[k], np.ravel(dN)[k]], 1); M = A.T @ A
        if not np.linalg.det(M) > 1e-6 * np.trace(M) ** 2: return 0., 0.
        v = np.linalg.solve(M, A.T @ np.stack([np.ravel(dx)[k], np.ravel(dy)[k]], 1)).T @ e; v = -np.interp(rho, self.beam['rho'], self.beam['s']) * v / np.hypot(*v); return float(v[0]), float(v[1])
    def beam_ratio(self, dx, dy, r, typ, s):
        """Light spread in the sensor for the beam direction s over its mean over the field (HDUs BEAM_<TYPE>, BEAMAV_<TYPE>)."""
        L, Rn, Pn, Q, gx, gy, A = self.beam['typ'][typ]; dx = np.asarray(dx, float); dy = np.asarray(dy, float); d = np.maximum(np.hypot(dx, dy), 1e-9); cp, sp = dx / d, dy / d; ph = np.rad2deg(np.arctan2(np.abs(sp), np.abs(cp)))
        n = np.log(Rn); l = np.clip(np.log(np.maximum(r, 1e-3)), n[0], n[-1]); out = np.zeros(np.shape(d)); nd = np.arange(A.shape[1], dtype=float)
        for k in range(len(Rn)):
            w = np.interp(l, n, np.eye(len(n))[k])
            if not np.any(w > 0): continue
            a, b = Q[k] * cp - s[0], Q[k] * sp - s[1]; p = np.arctan2(np.abs(b), np.abs(a)); c2 = np.cos(p) ** 2
            out += w * (np.interp(np.rad2deg(p), Pn, L[k]) - .5 * (gx[k] * c2 + gy[k] * (1. - c2)) * np.log((a * a + b * b) / Q[k] ** 2) - np.interp(ph, nd, A[k]))
        return np.exp(np.clip(out, -2., 2.))
    def _silk(self, lam):
        """K(lambda, s) on wavelengths [nm] x path nodes."""
        a = np.exp(np.interp(lam, self.sil['lam'], self.sil['la']))[:, None]; return a * np.exp(-self.sil['s'] * a) / np.expm1(self.sil['thick'] * a)
    def silicon(self, dx, dy, r, typ, sed=None, bprp=None):
        """G (HDU SILICON) at offsets (dx, dy) [any unit] and radius r [arcsec] in a sensor of this type; sed: (photon weights, wavelengths [nm]), else from the color bprp, else 1."""
        d = self.sil
        if sed is not None and np.sum(sed[0]) > 0: w = np.asarray(sed[0], float); u = w > 0; g = w[u] @ self._silk(np.asarray(sed[1], float)[u]) / w[u].sum() / d['ref']
        elif bprp is not None and np.isfinite(bprp): g = np.array([np.interp(bprp, d['c'], x) for x in d['G']])
        else: return 1.
        M, Rn, Pn = d['path'][typ]; ph = np.rad2deg(np.arctan2(np.abs(dy), np.abs(dx))); l = np.log(np.clip(r, Rn[0], Rn[-1])); n = np.log(Rn)
        j = np.clip(np.searchsorted(n, l, side='right') - 1, 0, len(n) - 2); t = (l - n[j]) / (n[j + 1] - n[j]); i = np.clip(np.searchsorted(Pn, ph, side='right') - 1, 0, len(Pn) - 2); u = (ph - Pn[i]) / (Pn[i + 1] - Pn[i])
        s = (1 - t) * ((1 - u) * M[j, i] + u * M[j, i + 1]) + t * ((1 - u) * M[j + 1, i] + u * M[j + 1, i + 1]); return np.interp(s, d['s'], g)
    def _table(self, tab, ccd, x, r):
        M, rn, xn, ty = tab; k = self.type.get(str(ccd).strip(), ''); m = M[ty.index(k)] if k in ty else M.mean(0); x = np.clip(x, xn[0], xn[-1])
        return np.interp(np.log(np.clip(r, rn[0], rn[-1])), np.log(rn), np.array([np.interp(x, xn, m[:, j]) for j in range(len(rn))]))
    def factor(self, r, rho, ccd=None, bprp=None):
        """Strength of the light outside the core at radius r [arcsec] (array) of a star at rho [deg] from the boresight with Gaia color bprp, relative to HALO and
        the other tables: FIELDR (else FIELD) times COLORR."""
        f = self._table(self.fldr, ccd, rho, r) if self.fldr is not None else self.field_factor(rho, ccd)
        return f if self.colr is None or self.sil is not None or bprp is None or not np.isfinite(bprp) else f * self._table(self.colr, ccd, bprp, r)
    def exposure_light(self, r):
        """[1/arcsec^2] gray part above or below its mean, and light scattered by cloud."""
        return Outer.light_of(self.exp)(r)
    @staticmethod
    def light_of(exp):
        g, p, c, x0, n, r0, r1 = exp
        def light(r):
            r = np.maximum(np.asarray(r, float), 1.); return np.clip((r - r0) / (r1 - r0), 0., 1.) * (g * (r / 40.) ** p + c * (1. + (r / x0) ** 2) ** -n)
        return light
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
        if self.spikeless: return np.zeros(np.shape(xt))
        if self.arms is not None and self.armb is not None and field is not None: return self.arm_light(xt, yt, fwhm, beta, field, self.armb)
        out = np.zeros(np.shape(xt)); lt = np.log(self.T)
        for k in range(4):
            c, s = np.cos(np.deg2rad(self.ang[k])), np.sin(np.deg2rad(self.ang[k])); t = xt * c + yt * s; q = t > 0; tr = (-xt * s + yt * c)[q]; tq = t[q]; par = 0.5 if field is None else abs(field[0] * c + field[1] * s)
            lg = np.array([np.interp(par, self.P, np.log(self.L[:, n])) for n in range(len(self.T))]); m = np.abs(tr) < 6. + .1 * tq; tm = np.maximum(tq[m], self.T[0])
            v = np.zeros(len(tq)); v[m] = np.where(tm > self.T[-1], np.exp(lg[-1]) * (tm / self.T[-1]) ** self.lslope, np.exp(np.interp(np.log(tm), lt, lg))) * lsf(tr[m], fwhm, beta, self.w0 ** 2 + (self.al * tq[m]) ** 2) * self.spk[0] * (np.clip(tq[m], 3.5, 35.) / 9.) ** self.spk[1]; out[q] += v
        return out
    def arm_strength(self, b, field):
        """S T^2 [arcsec] of the four arms at the nodes of T: (arm, T node), for a star at the field position (tx, ty) [deg] in the frame of the telescope and the strengths b."""
        a = self.arms; an = np.deg2rad(a['ang']); p = field[0] * np.cos(an) + field[1] * np.sin(an); q = np.abs(-field[0] * np.sin(an) + field[1] * np.cos(an)); j = np.clip(np.searchsorted(a['P'], p, side='right') - 1, 0, len(a['P']) - 2); t = np.clip((p - a['P'][j]) / (a['P'][j + 1] - a['P'][j]), 0., 1.); k = np.arange(4)
        return np.tensordot(b, a['E'][:, k, j] * (1. - t)[None, :, None] + a['E'][:, k, j + 1] * t[None, :, None], axes=1) * np.interp(q, a['QN'], a['QF'])[:, None] * a['T'] ** 2
    def arm_light(self, xt, yt, fwhm, beta, field, b):
        """[1/arcsec^2] at the offsets (xt, yt) [arcsec] in the frame of the telescope: the arms with the strengths b (HDU ARMS)."""
        a = self.arms; S = np.maximum(self.arm_strength(b, field), 0.); lt = np.log(a['T']); out = np.zeros(np.shape(xt))
        if a.get('shift') is not None: d = a['shift'] @ np.array([1., field[0], field[1]]); xt, yt = xt - d[0], yt - d[1]
        for k in range(4):
            c, s = np.cos(np.deg2rad(a['ang'][k])), np.sin(np.deg2rad(a['ang'][k])); t = xt * c + yt * s; q = t > 0; tr = (-xt * s + yt * c)[q]; tq = t[q]; m = np.abs(tr) < 6. + .1 * tq; tm = np.maximum(tq[m], 1.5); v = np.zeros(len(tq))
            v[m] = np.interp(np.log(tm), lt, S[k]) / tm ** 2 * np.where(tm > a['T'][-1], (tm / a['T'][-1]) ** (self.lslope + 2.), 1.) * lsf(tr[m], fwhm, beta, a['w0'] ** 2 + (a['al'] * tq[m]) ** 2); out[q] += v
        return out
    def polar_at(self, dx, dy, r, typ):
        M, Rn, Pn, sl = self.polar[typ]; ph = np.rad2deg(np.arctan2(np.abs(dy), np.abs(dx))); l = np.log(np.clip(r, Rn[0], Rn[-1])); n = np.log(Rn)
        j = np.clip(np.searchsorted(n, l, side='right') - 1, 0, len(n) - 2); t = (l - n[j]) / (n[j + 1] - n[j]); i = np.clip(np.searchsorted(Pn, ph, side='right') - 1, 0, len(Pn) - 2); u = (ph - Pn[i]) / (Pn[i + 1] - Pn[i])
        G = np.log(np.maximum(M, 1e-30)); v = np.exp((1 - t) * ((1 - u) * G[j, i] + u * G[j, i + 1]) + t * ((1 - u) * G[j + 1, i] + u * G[j + 1, i + 1])); return np.where(r > Rn[-1], v * (r / Rn[-1]) ** sl, v)
    def tel_at(self, xt, yt, r):
        M, Rn, dt = self.tel; nt = M.shape[1]; l = np.log(np.clip(r, Rn[0], Rn[-1])); n = np.log(Rn); j = np.clip(np.searchsorted(n, l, side='right') - 1, 0, len(n) - 2); t = (l - n[j]) / (n[j + 1] - n[j])
        a = (np.rad2deg(np.arctan2(yt, xt)) % 360.) / dt; i = np.floor(a).astype(int); u = a - i; i %= nt; k = (i + 1) % nt; g = np.clip((1.12 * Rn[-1] - r) / (.24 * Rn[-1]), 0., 1.)
        return g * ((1 - t) * ((1 - u) * M[j, i] + u * M[j, k]) + t * ((1 - u) * M[j + 1, i] + u * M[j + 1, k]))
    def density(self, dE, dN, q, fwhm, beta, dx=None, dy=None, ccd=None, field=None, fac=1., own=True, sed=None, bprp=None):
        """[1/arcsec^2] at sky offsets (dE, dN) [arcsec]; q: position angle [deg] of y_t at the star; dx, dy: the same offsets along the pixel rows and columns
        [any unit], needed with ccd (name) where the sensors spread light; field: (tx, ty) [deg] of the star in the frame of the telescope (spikes);
        fac: factor on everything but the spikes (field_factor); own: the star lies on this CCD (HALO_OTHER); sed, bprp: spectrum and color of the star (SILICON)."""
        if self.kern is not None: fwhm, beta = self.kern
        dE = np.asarray(dE, float); dN = np.asarray(dN, float); r = np.hypot(dE, dN); c, s = np.cos(np.deg2rad(q)), np.sin(np.deg2rad(q)); ty = self.type.get(str(ccd).strip())
        v = self.halo_other(r) if (not own and self.other is not None) else self.polar_conv(dx, dy, r, ty, fwhm, beta) if (ty in self.polar and dx is not None) else self.halo_conv(r, fwhm, beta); xt = dE * c - dN * s; yt = dE * s + dN * c
        if self.sil is not None:
            m = self.halo_other(r)
            if own and ty in self.polar and dx is not None:
                b = 1. if self.beam is None or field is None else self.beam_ratio(dx, dy, r, ty, self.beam_sine(field, q, dE, dN, dx, dy)); v = v + np.maximum(v - m, 0.) * (b * self.silicon(dx, dy, r, ty, sed, bprp) - 1.)
            if self.colr is not None and bprp is not None and np.isfinite(bprp): h = min(max((.15 - bprp) / .2, 0.), 1.); v = v + (h * v + (1. - h) * m) * (self._table(self.colr, ccd, bprp, r) - 1.)         # B stars have more light far out in z, and by the same factor in y
        v = fac * v + self.spikes(xt, yt, fwhm, beta, field)
        if self.exp is not None: v = v + self.exposure_light(r)
        return v if self.tel is None else v + fac * self.tel_at(xt, yt, r)
    def gaia_flux(self, G, bprp):
        """Flux [nanomaggy] within 3.5 arcsec predicted from Gaia G and BP-RP (median color where BP-RP is missing)."""
        if self.gcol is not None:
            k = np.where(np.isfinite(bprp) & (np.asarray(bprp) != 0), bprp, .9); return 10. ** (0.4 * (np.interp(k, *self.gcol) - np.asarray(G, float)))
        c, a, b = self.gaia; k = np.clip(np.where(np.isfinite(bprp) & (np.asarray(bprp) != 0), bprp, .5 * (a + b)), a, b); return 10. ** (0.4 * (c[0] + c[1] * k + c[2] * k ** 2 + c[3] * k ** 3 - np.asarray(G, float)))
def field_tel(xi, eta, q0):
    """(tx, ty) [deg]: tangent-plane position (xi East, eta North) in the frame of the telescope, q0 the position angle of up at the boresight."""
    c, s = np.cos(np.deg2rad(q0)), np.sin(np.deg2rad(q0)); return xi * c - eta * s, xi * s + eta * c
_EXP = {}
def exposure_terms(fn, expnum, band, gray=None, cloud=None, size=None):
    """Outer.exp of an exposure from the table fn (halo-exposures.fits), or from the values given; None where the exposure is not in the table."""
    if fn not in _EXP:
        T, h = fitsio.read(fn, ext='EXPOSURES', header=True); _EXP[fn] = ({int(e): (float(a), float(b), float(c)) for e, a, b, c in zip(T['EXPNUM'], T['GRAY'], T['CLOUD'], T['CLDSIZE'])}, dict(h))
    rows, h = _EXP[fn]; v = rows.get(int(expnum)) if gray is None else (gray, cloud or 0., size or 1.)
    if v is None: return None
    x0 = float(h['CLDX0']) * float(h['LAM_' + band.upper()]) * v[2]; n = float(h['CLDN']); area = cloud_area(x0, n)
    return (v[0] - 1.) * float(h['GRAY40']), float(h['GRAYPOW']), v[1] / area, x0, n, float(h['RIN0']), float(h['RIN1'])
def halo_prior(outer, expnum, band, sky=None):
    """What the raw frames and the exposures around say about the light beyond the core of an exposure, for the joint fit with the rings of its own bright stars (fp_psf6): dict with x = (wing A, light = A r^(-11/3);
    gray part g, in units of the mean one, less 1; cloud c, light within 300 arcsec), cov (3 x 3), and per unit of g and c the light [1/arcsec^2] as functions gray(r), cloud(r); terms(g, c) gives Outer.exp.
    sky: sky file of the exposure (fp_sky.py), whose light of clouds replaces that of the table: far from the stars it is told from the sky by the fit of the whole field, near them it is not.
    None without a table (halo-exposures.fits) or for outer files that were not made for it (header key JOINT of HALO)."""
    fn = exposure_table(outer)
    if fn is None or not outer.joint: return None
    T, h = fitsio.read(fn, ext='EXPOSURES', header=True); i = np.flatnonzero(T['EXPNUM'] == int(expnum))
    if len(i) == 0 or 'COVGW' not in T.dtype.names: return None
    t = T[i[0]]; e = [float(t[k]) for k in ('WINGERR', 'GRAYERR', 'CLOUDERR')]; cov = np.diag(np.square(e)); cov[0, 1] = cov[1, 0] = t['COVGW']; cov[0, 2] = cov[2, 0] = t['COVCW']; cov[1, 2] = cov[2, 1] = t['COVCG']
    cov[0, 0] += (.03 * float(t['WING'])) ** 2                    # agreement of the two kinds of data over 222 visits
    sz = float(t['CLDSIZE']); c0 = float(t['CLOUD'])
    if sky is not None:
        k = fitsio.read_header(sky); c = float(k['CLDAMP'])
        if c > 0: sz = float(k['CLDX0']) / (float(h['CLDX0']) * float(h['LAM_' + band.upper()]))
        cov[2, :] = cov[:, 2] = 0.; cov[2, 2] = (max(.05 * c, .001)) ** 2; c0 = c
        cov[1, 1] = max(cov[1, 1], .1 ** 2)          # the gray part is that of the night (dust): it changes little from visit to visit and must not make up for an uneven cloud
    terms = lambda g, c: exposure_terms(fn, expnum, band, 1. + g, c, sz); a, b = Outer.light_of(terms(1., 0.)), Outer.light_of(terms(0., 1.))
    return dict(x=np.array([float(t['WING']), float(t['GRAY']) - 1., c0]), cov=cov, gray=a, cloud=b, terms=terms, size=sz, nstar=int(t['NSTAR']))
def cloud_area(x0, n):
    """Integral of the cloud profile (1 + (r / x0)^2)^-n within 300 arcsec [arcsec^2]."""
    return np.pi * x0 ** 2 / (n - 1.) * (1. - (1. + (300. / x0) ** 2) ** (1. - n))
def header_keys(prior, g, c):
    """Keys of the PSF file that hold the part of the halo that belongs to the exposure, shape constants included (exposure_light_of reads them back)."""
    t = prior['terms'](1., 1.); return dict(GRAYAMP=(1. + g, 'gray part of the halo / its mean, which is in OUTERF'), GRAY40=(t[0], '[1/arcsec2] mean gray part at 40 arcsec'), GRAYPOW=(t[1], 'gray part: power of the radius'),
        CLDAMP=(c, 'light scattered by cloud within 300 arcsec'), CLDX0=(t[3], '[arcsec] cloud profile (1 + (r / CLDX0)^2)^-CLDN'), CLDN=(t[4], 'its power'), HALOR0=(t[5], '[arcsec] both terms are zero inside this radius'), HALOR1=(t[6], '[arcsec] and complete outside this one'))
HDU_TEXT = dict(ARMS='diffraction spikes, arm by arm: patterns shared by all exposures (strengths: ARMPCA)', HALO='light scattered evenly around the star; the same for every exposure', SPIKES='diffraction spikes; the same for every exposure', POLAR_E2V='light spread inside e2v sensors, with HALO; replaces HALO there', POLAR_ITL='light spread inside ITL sensors, with HALO; replaces HALO there',
    CCDTYPE='sensor type of every CCD', SILICON='light spread in the sensor: absorption of silicon, reference spectrum', PATH_ITL='effective path through the silicon', PATH_E2V='effective path through the silicon', BEAM='mean direction of the rays over the field', BEAM_ITL='light spread in the sensor against the direction of the rays', BEAM_E2V='light spread in the sensor against the direction of the rays', BEAMAV_ITL='its mean over the CCDs', BEAMAV_E2V='its mean over the CCDs', SILCOLOR='factor on the light spread in the sensor: path, Gaia BP-RP', HALO_OTHER='what a star throws on the CCDs that it does not lie on; replaces HALO and POLAR there', EDGE='factor on the halo of a star outside the field', TELPOLAR='uneven light fixed to the telescope, added', FIELDR='factor on the light outside the core: distance from the boresight, radius', COLORR='factor on the light outside the core: Gaia BP-RP, radius', FIELD='factor on the light outside the core: distance from the boresight',
    GAIACOL='flux from Gaia G and BP-RP', GAIAFLUX='flux from Gaia G and BP-RP, polynomial')
def embed(psf_fn, outer, ext_prefix=''):
    """Copy the HDUs of the outer file behind Outer object outer into the PSF file psf_fn (tables that others replace are left out).  HALO gets two columns more, for people: GRAY and CLOUD, the light of this exposure
    to be added to S (computed from the header keys, which are what the code uses).  Does nothing if HALO is there already."""
    with fitsio.FITS(psf_fn, 'rw') as P, fitsio.FITS(outer.fn) as F:
        if 'HALO' in [e.get_extname() for e in P]: return
        names = [e.get_extname() for e in F[1:]]
        for e in F[1:]:
            n = e.get_extname()
            if n in ('ARMPRIOR', 'ARMEXPS') or (n == 'FIELD' and 'FIELDR' in names) or (n == 'GAIAFLUX' and 'GAIACOL' in names): continue
            h = e.read_header(); hd = [dict(name=c['name'], value=c['value'], comment=c.get('comment', '')) for c in h.records() if c['name'] and not c['name'].startswith(('TTYPE', 'TFORM', 'TUNIT', 'TDIM', 'NAXIS')) and c['name'] not in ('XTENSION', 'BITPIX', 'PCOUNT', 'GCOUNT', 'TFIELDS', 'EXTNAME', 'CHECKSUM', 'DATASUM', 'COMMENT', 'HISTORY', 'CONTINUE', 'SIMPLE', 'EXTEND', 'BSCALE', 'BZERO')]
            hd.append(dict(name='CONTENTS', value=HDU_TEXT.get(n, 'light beyond the core')))
            if e.get_exttype() == 'IMAGE_HDU': P.write(e.read(), extname=n, header=hd); continue
            d = e.read(); cols = [d[c] for c in d.dtype.names]; nm = list(d.dtype.names); un = [str(h.get('TUNIT%d' % (i + 1), '')).strip() for i in range(len(nm))]
            if n == 'HALO' and outer.exp is not None:
                g, p, c, x0, k, r0, r1 = outer.exp; cols += [Outer.light_of((g, p, 0., x0, k, r0, r1))(d['R']), Outer.light_of((0., p, c, x0, k, r0, r1))(d['R'])]; nm += ['GRAY', 'CLOUD']; un += ['1/arcsec2', '1/arcsec2']
            P.write(cols, names=nm, units=un, extname=n, header=hd)
def exposure_table(outer):
    d = os.path.dirname(os.path.abspath(outer.fn)); fn = [f for f in (os.path.join(d, 'halo-exposures.fits'), os.path.join(os.path.dirname(os.path.dirname(d)), 'halo', 'halo-exposures.fits')) if os.path.exists(f)]
    return fn[0] if fn else None
def exposure_light_of(outer, psf_fn, band, h):
    """Outer.exp of the exposure of a PSF file with header h: from its keys GRAYAMP, CLDAMP, CLDSIZE, else from the table <camera>/halo/halo-exposures.fits next to
    the static directory of the outer file (or the table in the directory of the outer file itself).  Only with outer files that go beyond 60 arcsec: the older ones were not measured with it."""
    import re
    if outer.rmax <= 60.: return None
    if 'GRAYAMP' in h and 'GRAY40' in h:          # everything in the PSF file itself: no table is read
        g, c, x0, n = [float(h[k]) for k in ('GRAYAMP', 'CLDAMP', 'CLDX0', 'CLDN')]; return (g - 1.) * float(h['GRAY40']), float(h['GRAYPOW']), c / cloud_area(x0, n), x0, n, float(h['HALOR0']), float(h['HALOR1'])
    fn = exposure_table(outer)
    if fn is None: return None
    m = re.search(r'psf-(\d+)\.fits', os.path.basename(psf_fn)); g = h.get('GRAYAMP')
    if g is None and not m: return None
    return exposure_terms(fn, int(m.group(1)) if m else 0, band, *((float(g), float(h.get('CLDAMP', 0.)), float(h.get('CLDSIZE', 1.))) if g is not None else ()))
def outer_file(instr, band):
    from legacypipe.forward import fppaths
    # LSSTCam: the newest tables (from raw frames, to 700 arcsec, with halo-exposures.fits beside them; psfouter-v4, 2026-12-28: in y the light spread inside the sensor follows the
    # spectrum of the star and the direction of the beam; the other filters as in psfouter-v3) where they are; PSF files hold the light they were made with or name their own file
    for d in ('psfouter-v4', 'psfouter-v3', 'psfouter'):
        fn = fppaths.static(instr, d, 'outer-%s.fits' % band)
        if os.path.exists(fn): break
    return fn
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
