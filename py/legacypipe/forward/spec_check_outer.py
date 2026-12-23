"""Independent implementation of the Data-model tab for LSSTCam files (steps A1-E with the fixed outer light, SED from a Gaia BP/RP spectrum), written from the
description only: fitsio and numpy, FITS/IDL index order, nothing imported from the renderer for the model itself.  Compared with fprender.py.
usage: python -m legacypipe.forward.spec_check_outer RUN VISIT CCD X Y [GAIA_SOURCE_ID]"""
import sys, os, math, numpy as np, fitsio
run, visit, ccd, X0, Y0 = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]); sid = int(sys.argv[6]) if len(sys.argv) > 6 else None
root = os.environ['FORWARD_CALIB_DIR']; night = str(visit)[:8]; f_ = lambda k: '%s/lsstcam/%s/%s/%s/%s-%d.fits' % (root, run, k, night, k, visit); psf_fn, ast_fn = f_('psf'), f_('astrom')
from legacypipe.forward import fprender
cal = fprender.Calib(psf_fn, astrom_fn=ast_fn); _, _, ra, dec, _ = cal.pixel_geometry(ccd, X0, Y0); gr, rz = 0.65, 0.25        # only the sky position of a pixel is taken from the renderer
idl = lambda fn, ext: fitsio.read(fn, ext=ext).T.copy(); ah, ph = fitsio.read_header(ast_fn), fitsio.read_header(psf_fn); d2r = np.pi / 180.; band = str(ph['BAND']).strip()
files = {str(r['ROLE']).strip(): root + '/' + str(r['PATH']).strip() for r in fitsio.read(ast_fn, ext='FILES')}
# A1
def gn(ra, dec, a0, d0):
    a, d, a0, d0 = ra * d2r, dec * d2r, a0 * d2r, d0 * d2r; cc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return np.cos(d) * np.sin(a - a0) / cc / d2r, (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cc / d2r
B0 = (ah['RA_BORE'], ah['DEC_BORE']); xi, eta = gn(ra, dec, *B0)
# A2-A6
W = fitsio.read(ast_fn, ext='WCS'); k = [i for i in range(len(W)) if W['CCDNAME'][i].strip() == ccd][0]; w = W[k]; T = fitsio.read(ast_fn, ext='WCS_TERMS'); I, Jx = T['I'], T['J']; s = ah['WCSSCALE']
def poly(xi, eta): u, v = (xi - w['XI0']) / s, (eta - w['ETA0']) / s; t = u ** I * v ** Jx; return w['CX'] @ t, w['CY'] @ t
def Dm(xi, eta): u, v = (xi - w['XI0']) / s, (eta - w['ETA0']) / s; du = np.where(I > 0, I * u ** np.maximum(I - 1, 0) * v ** Jx, 0) / s; dv = np.where(Jx > 0, Jx * u ** I * v ** np.maximum(Jx - 1, 0), 0) / s; return np.array([[w['CX'] @ du, w['CX'] @ dv], [w['CY'] @ du, w['CY'] @ dv]])
def bilin(A, fx, fy, clamp=True):
    nx, ny = A.shape
    if clamp: fx = min(max(fx, 0.), nx - 1.); fy = min(max(fy, 0.), ny - 1.)
    elif fx < 0 or fy < 0 or fx > nx - 1 or fy > ny - 1: return 0.
    i, j = min(int(fx), nx - 2), min(int(fy), ny - 2); a, b = fx - i, fy - j; return A[i, j] * (1 - a) * (1 - b) + A[i + 1, j] * a * (1 - b) + A[i, j + 1] * (1 - a) * b + A[i + 1, j + 1] * a * b
xw, yw = poly(xi, eta); e_ = '%s-%s' % (ccd, band); SM = idl(files['static_map'], e_); b = fitsio.read_header(files['static_map'], ext=e_)['BINNING']; fx, fy = (xw - (b - 1) / 2.) / b, (yw - (b - 1) / 2.) / b
sx, sy = ah['STATAMP'] * bilin(SM[0], fx, fy), ah['STATAMP'] * bilin(SM[1], fx, fy); xp, yp = xw + sx, yw + sy; q_ = np.array([xi, eta]) + np.linalg.solve(Dm(xi, eta), [sx, sy]); D = Dm(*q_); dd = 2e-4; c = np.cos(dec * d2r)
B = np.array([np.subtract(gn(ra + dd / c, dec, *B0), gn(ra - dd / c, dec, *B0)), np.subtract(gn(ra, dec + dd, *B0), gn(ra, dec - dd, *B0))]).T / (2 * dd); J = 3600. * np.linalg.inv(D @ B)
S_, R_ = idl(ast_fn, 'SMOOTH'), idl(ast_fn, 'REFRACT'); st = ah['NODESTEP']; m = [bilin(S_[:, :, q, k], xp / st, yp / st) for q in (0, 1)]; dp = np.linalg.solve(J, np.array(m) / 1000.); x, y = xp + dp[0], yp + dp[1]
# B
L = fitsio.read(files['star_library'], ext='TEMPLATES'); n1f = lambda lam: 1e-8 * (8342.13 + 2406030. / (130 - (1000. / lam) ** 2) + 15997. / (38.9 - (1000. / lam) ** 2))
def sed(a, b): i5 = np.argsort(np.hypot(L['GR'] - a, L['RZ'] - b))[:5]; Wt, Lm = L['WEIGHT'][i5], L['LAMBDA'][i5]; return Wt.mean(0), (Wt * Lm).sum(0) / np.maximum(Wt.sum(0), 1e-30)
wk, lk = sed(gr, rz); wr, lr = sed(ph['REFGR'], ph['REFRZ']); mode = 'colors'; xpr = None
if sid is not None:
    fn = '%s/gaia/xpsed/xpsed-%05d.fits' % (os.environ['FORWARD_DATA_DIR'], sid // 2 ** 49); G = fitsio.read(fn, ext='SPECTRA'); g_ = G[G['SOURCE_ID'] == sid][0]; F, E = g_['FLUX'].astype(float), g_['FLUX_ERROR'].astype(float); xpr = (F, E)
    bf = files['star_library'].replace('starlib-lsst', 'xpbins-lsst'); bh = fitsio.read_header(bf, ext='BINS'); mode = str(bh.get('MODE', 'DIRECT')).strip()
    if mode == 'DIRECT':
        Bk = fitsio.read(bf, ext='BINS'); tot = (Bk @ F).sum(); xk = Bk @ F / tot; rk = bh['REFSCALE'] * n1f(np.where(lk > 100, lk, 600.)) * 180 / np.pi * 3.6e6; cc = xk @ rk; sg = np.sqrt(sum((E[j] * ((rk - cc) @ Bk[:, j])) ** 2 for j in range(len(F)))) / tot
        g = bh['SIG0'] ** 2 / (bh['SIG0'] ** 2 + sg ** 2); wk = np.maximum(wk + g * (xk - wk), 0.)
    else:
        A_ = fitsio.read(bf, ext='BINMAP'); hb = fitsio.read_header(bf, ext='BINMAP'); Tt = fitsio.read(bf, ext='TEMPLATES').astype(float); Sl = fitsio.read(bf, ext='SLOPE'); db = A_ @ F; mm = db.mean(); db = db / mm; v = (A_ ** 2) @ (E ** 2) / mm ** 2 + (hb['FLOOR'] * db) ** 2
        chi = np.empty(len(Tt))
        for i in range(len(Tt)):            # least squares in (a, q) with the prior as one more equation
            M = np.r_[np.c_[Tt[i], Sl * Tt[i]] / np.sqrt(v)[:, None], [[0., 1. / hb['SIGSLOPE']]]]; r = np.r_[db / np.sqrt(v), 0.]; p = np.linalg.lstsq(M, r, rcond=None)[0]; chi[i] = np.sum((r - M @ p) ** 2)
        if chi.min() / (len(db) - 2) < hb['CHIMAX']: P = np.exp(-.5 * (chi - chi.min())); P /= P.sum(); wk = P @ L['WEIGHT']; lk = P @ (L['WEIGHT'] * L['LAMBDA']) / np.maximum(wk, 1e-30)
        else: mode = 'colors (no template fits)'
# C
tE, tN = [bilin(R_[:, :, q, k], xw / st, yw / st) for q in (0, 1)]; rho2 = xi ** 2 + eta ** 2; RR = 180 / np.pi * 3.6e6; LR = ah['LREF']; Lt = ah['LATL1'] + ah['LATL3'] * rho2 + ah['LATL5'] * rho2 ** 2
dE = lambda l: ah['REFSCALE'] * (n1f(l) - n1f(LR)) * RR * tE + Lt * (l - LR) * xi; dN = lambda l: ah['REFSCALE'] * (n1f(l) - n1f(LR)) * RR * tN + Lt * (l - LR) * eta; u_ = lambda f: np.where(wk > 0, f(np.where(lk > 100, lk, 600.)), 0.); ur = lambda f: np.sum(wr[wr > 0] * f(lr[wr > 0])) / wr.sum()
DE, DN = (u_(dE) - ur(dE)) / 1000., (u_(dN) - ur(dN)) / 1000.; m3 = np.zeros(3); LE = LN = 0.
if ph['MOMMAP']: MM = idl(psf_fn, 'MOMENT_MAP'); mh = fitsio.read_header(psf_fn, ext='MOMENT_MAP'); m3 = np.array([bilin(MM[:, :, q], 60 * xi / mh['CDELT1'] + mh['CRPIX1'] - 1, 60 * eta / mh['CDELT2'] + mh['CRPIX2'] - 1, False) for q in range(3)])
if str(ph['CHROMW']).strip() != 'off': wh = wk / wk.sum(); q = np.where(wk > 0, -2 * np.log(np.where(lk > 100, lk, 600.) / LR), 0.); Q = wh @ q; bs = ph['BETAW'] * ph['SIGATMW'] ** 2; m3[:2] += bs * (Q - ph['CW_Q0']); LE = -bs * (wh @ ((q - Q) * (DE - wh @ DE)) - ph['CW_CE0']); LN = -bs * (wh @ ((q - Q) * (DN - wh @ DN)) - ph['CW_CN0'])
# D1, D4
pix = ph['PIXSCALE']; be, bb, F_, aw, nrm = ph['ANA_BETA'], ph['ANA_BW'], ph['ANA_FW'], ph['ANA_AW'], ph['ANA_NORM']; a = ph['ANA_FWHM'] / (2 * np.sqrt(2 ** (1 / be) - 1)); c1 = nrm * pix ** 2 * (1 - F_) * (be - 1) / (np.pi * a * a); c2 = nrm * pix ** 2 * F_ * (bb - 1) / (np.pi * aw * aw)
A = lambda r2: c1 * (1 + r2 / a ** 2) ** (-be) + c2 * (1 + r2 / aw ** 2) ** (-bb)
def K(t): t = abs(t); return 1.5 * t ** 3 - 2.5 * t ** 2 + 1 if t < 1 else (-0.5 * t ** 3 + 2.5 * t ** 2 - 4 * t + 2 if t < 2 else 0.)
Mp = idl(psf_fn, 'PSF_AFFMAP'); TT = fitsio.read(psf_fn, ext='TERMS'); h = ph['GRIDSTEP']; ng = Mp.shape[0]; c0 = ng // 2; M = sum((xi / 1.1) ** TT['I'][t] * (eta / 1.1) ** TT['J'][t] * Mp[:, :, t] for t in range(len(TT))); ea = (np.arange(ng) - c0) * h; rr = np.hypot(ea[:, None], ea[None]); P0 = A(rr ** 2) + Mp[:, :, 0]
def dx(g): o = np.empty_like(g); o[1:-1] = (g[2:] - g[:-2]) / (2 * h); o[0] = (g[1] - g[0]) / h; o[-1] = (g[-1] - g[-2]) / h; return o
dy = lambda g: dx(g.T).T; PEE, PNN, PEN = dx(dx(P0)), dy(dy(P0)), dy(dx(P0)); La = (PEE + PNN) / 2; rc, tw = ph['RCORE'], ph['TAPERW']; tap = lambda r: np.where(r <= rc - tw, 1., np.where(r >= rc, 0., .5 * (1 + np.cos(np.pi * (r - rc + tw) / tw))))
G = M + tap(rr) * (m3[0] * PEE / 2 + m3[1] * PNN / 2 + m3[2] * PEN + LE * dx(La) + LN * dy(La))
def Gt(uE, uN):
    gE, gN = uE / h + c0, uN / h + c0; o = 0.
    for i in range(math.floor(gE) - 1, math.floor(gE) + 3):
        for j in range(math.floor(gN) - 1, math.floor(gN) + 3):
            if 0 <= i < ng and 0 <= j < ng: o += G[i, j] * K(gE - i) * K(gN - j)
    return o
# fixed outer light, steps 1-7
Of = root + '/' + str(ph['OUTERF']).strip(); q0 = ph['OUTQ0'] * d2r; OB = (ph['OUTRA'], ph['OUTDEC']); xo, eo = gn(ra, dec, *OB); tx, ty = xo * np.cos(q0) - eo * np.sin(q0), xo * np.sin(q0) + eo * np.cos(q0); rho = np.hypot(tx, ty)
ee = 1e-3; o0 = np.array(gn(ra, dec, *OB)); Mv = np.c_[np.array(gn(ra + ee / c, dec, *OB)) - o0, np.array(gn(ra, dec + ee, *OB)) - o0]; vv = np.linalg.solve(Mv, [np.sin(q0), np.cos(q0)]); qs = np.arctan2(vv[0], vv[1])
ty_ = {str(r['CCDNAME']).strip(): str(r['TYPE']).strip() for r in fitsio.read(Of, ext='CCDTYPE')}[ccd]; HA = fitsio.read(Of, ext='HALO'); hh = fitsio.read_header(Of, ext='HALO'); names = [e.get_extname() for e in fitsio.FITS(Of)]; fw, bt = ph['OUTFWHM'], ph['OUTBETA']; ac2 = (fw / 2) ** 2 / (2 ** (1 / bt) - 1); pol = ('POLAR_' + ty_) in names; nod = lambda hd, k_: np.array([float(t) for t in str(hd[k_]).split(',')])
def halo(r):
    R, Sv = HA['R'].astype(float), HA['S'].astype(float); rq = np.maximum(r, R[0]); v = np.interp(np.log(rq), np.log(R), Sv * R ** 2.7) * rq ** -2.7; v = np.where(r > R[-1], Sv[-1] * (r / R[-1]) ** hh['SLOPE'], v); return np.where(r < R[0], v * (np.maximum(r, 1.) / R[0]) ** -2., v)
if pol: PM = idl(Of, 'POLAR_' + ty_); hp = fitsio.read_header(Of, ext='POLAR_' + ty_); PR, PP = nod(hp, 'RNODES'), nod(hp, 'PNODES')
def polar(px, py, r):
    ph_ = np.arctan2(abs(py), abs(px)) / d2r; l = np.log(np.clip(r, PR[0], PR[-1])); j = np.clip(np.searchsorted(np.log(PR), l, 'right') - 1, 0, len(PR) - 2); i = np.clip(np.searchsorted(PP, ph_, 'right') - 1, 0, len(PP) - 2); t = (l - np.log(PR[j])) / np.log(PR[j + 1] / PR[j]); u = (ph_ - PP[i]) / (PP[i + 1] - PP[i]); g = np.log(PM)
    v = np.exp((1 - t) * ((1 - u) * g[i, j] + u * g[i + 1, j]) + t * ((1 - u) * g[i, j + 1] + u * g[i + 1, j + 1])); v = np.where(r > PR[-1], v * (r / PR[-1]) ** hp['SLOPE'], v); return np.where(r < PR[0], v * (np.maximum(r, 1.) / PR[0]) ** -2., v)
def conv_at(fun, X, Y):                  # direct integral of the light without seeing times the core, instead of the grid of the reference code
    st_ = .1; g = np.arange(-6., 6.01, st_); U, V = np.meshgrid(g, g, indexing='ij'); r = np.hypot(U, V); Kc = np.where(r <= 6., (1 + r ** 2 / ac2) ** -bt, 0.); Kc /= Kc.sum(); return np.sum(Kc * fun(X - U, Y - V))
def H(sE, sN, px, py):
    r = np.hypot(sE, sN)
    if pol: d = max(np.hypot(px, py), 1e-9); a1, a2 = px / d * r, py / d * r; f = lambda a, b: polar(a, b, np.hypot(a, b))
    else: a1, a2 = sE, sN; f = lambda a, b: halo(np.hypot(a, b))
    return conv_at(f, a1, a2) if hh.get('CONV', False) else f(a1, a2)
Lsp = idl(Of, 'SPIKES'); hs = fitsio.read_header(Of, ext='SPIKES'); TN, PN = nod(hs, 'TNODES'), nod(hs, 'PNODES'); TE = idl(Of, 'TELPOLAR'); ht = fitsio.read_header(Of, ext='TELPOLAR'); RN = nod(ht, 'RNODES')
def spikes(X, Y):
    o = 0.
    for kk in range(1, 5):
        an = hs['ANGLE%d' % kk] * d2r; t = X * np.cos(an) + Y * np.sin(an); u = -X * np.sin(an) + Y * np.cos(an)
        if t <= 0 or abs(u) >= 6. + .1 * t: continue
        p = min(max(abs(tx * np.cos(an) + ty * np.sin(an)), PN[0]), PN[-1]); lt = [np.interp(p, PN, np.log(Lsp[n, :])) for n in range(len(TN))]; tq = max(t, TN[0]); v = np.exp(np.interp(np.log(tq), np.log(TN), lt)) if tq <= TN[-1] else np.exp(lt[-1]) * (tq / TN[-1]) ** hs['SLOPE']
        a2 = ac2 + 2 * (hs['W0'] ** 2 + (hs['ALPHA'] * t) ** 2); o += v * ph['SPKAMP'] * (min(max(t, 3.5), 35.) / 9.) ** ph['SPKSLOPE'] * math.gamma(bt - .5) / (math.gamma(bt - 1) * np.sqrt(np.pi * a2)) * (1 + u * u / a2) ** (.5 - bt)
    return o
def tel(X, Y, r): na = TE.shape[0]; l = np.log(min(max(r, RN[0]), RN[-1])); j = min(max(int(np.searchsorted(np.log(RN), l, 'right')) - 1, 0), len(RN) - 2); t = (l - np.log(RN[j])) / np.log(RN[j + 1] / RN[j]); an = (np.arctan2(Y, X) / d2r % 360.) / ht['DTHETA']; i = int(an); u = an - i; i %= na; i2 = (i + 1) % na; fade = min(max((1.12 * RN[-1] - r) / (.24 * RN[-1]), 0.), 1.); return fade * ((1 - t) * ((1 - u) * TE[i, j] + u * TE[i2, j]) + t * ((1 - u) * TE[i, j + 1] + u * TE[i2, j + 1]))
FT = fitsio.read(Of, ext='FIELD'); cn = 'F_' + ty_ if 'F_' + ty_ in FT.dtype.names else 'F_ALL'; Ff = np.interp(rho, FT['RHO'], FT[cn])
def outer(sE, sN, px, py):
    r = np.hypot(sE, sN); wt = 1. - float(tap(r))
    if wt <= 0: return 0.
    X, Y = sE * np.cos(qs) - sN * np.sin(qs), sE * np.sin(qs) + sN * np.cos(qs); return wt * ((Ff * (H(sE, sN, px, py) + tel(X, Y, r)) + spikes(X, Y)) * pix ** 2 + (Ff - 1) * A(r * r) + ph['OUTEDGE'] * (r / 4.) ** -7)
# E
ix, iy = round(x), round(y)
def U(p, q):
    ox, oy = p - (x - ix), q - (y - iy); sE, sN = J[0, 0] * ox + J[0, 1] * oy, J[1, 0] * ox + J[1, 1] * oy; v = 0.
    for kk in range(len(wk)):
        if wk[kk] > 0: uE, uN = sE - DE[kk], sN - DN[kk]; v += wk[kk] * (A((uE - ph['ANA_CE']) ** 2 + (uN - ph['ANA_CN']) ** 2) + Gt(uE, uN))
    return v + wk.sum() * outer(sE, sN, ox, oy)
# comparison
sr = cal.sed_xp(cal.sed(gr, rz), xpr); cal.sed = lambda *a_, **k_: sr; r = cal.render(ccd, ra, dec, 1., gr=gr, rz=rz, half=20, bf=False)['unit']; pk = r.max()
print('%s %d %s %s (%s), SED from %s: position differs by %.1e pixel, SED weights by %.1e, wavelengths by %.1e nm' % (run, visit, band, ccd, ty_, mode, np.hypot(x - cal.locate(ccd, ra, dec)['x'], y - cal.locate(ccd, ra, dec)['y']), np.abs(sr[0] - wk).max(), np.abs((sr[1] - lk)[wk > 1e-6]).max()))
for nm, pts in (('core, r < 2 arcsec', [(p, q) for p in range(-9, 10, 3) for q in range(-9, 10, 3) if np.hypot(p, q) * pix < 2.]), ('beyond 2.5 arcsec', [(p, q) for p in range(-20, 21, 4) for q in range(-20, 21, 5) if np.hypot(p, q) * pix > 2.6])):
    d = np.array([(U(p, q), r[q + 20, p + 20]) for p, q in pts]); print('   %-20s %3d pixels: largest difference %.1e of the peak, %.2f%% of the value there (median %.2f%%)' % (nm, len(d), np.abs(d[:, 0] - d[:, 1]).max() / pk, 100 * np.abs(d[:, 0] / d[:, 1] - 1).max(), 100 * np.median(np.abs(d[:, 0] / d[:, 1] - 1))))
