"""Independent implementation of the Data-model tab (steps A1-F), from the written description only, using fitsio and
numpy with explicit loops in the FITS/IDL index convention; compares with the test-value file.
usage: python -m legacypipe.forward.spec_check PSF ASTROM STARLIB STATIC TESTVEC.txt CCD"""
import sys, numpy as np, fitsio
psf_fn, ast_fn, lib_fn, sta_fn, tv_fn, ccd = sys.argv[1:7]
tv = {}
for l in open(tv_fn):
    if l.startswith('#'): continue
    s = l.split(); tv[s[0]] = float(s[1])
def idl(fn, ext):           # image in FITS/IDL index order
    return fitsio.read(fn, ext=ext).T.copy()
ah = fitsio.read_header(ast_fn); ph = fitsio.read_header(psf_fn)
ra, dec, gr, rz, flux = tv['RA'], tv['DEC'], tv['GR'], tv['RZ'], tv['FLUX']
d2r = np.pi / 180
# A1
a0, d0 = ah['RA_BORE'] * d2r, ah['DEC_BORE'] * d2r
def gnom(ra, dec):
    a, d = ra * d2r, dec * d2r; cc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    return np.cos(d) * np.sin(a - a0) / cc / d2r, (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cc / d2r
xi, eta = gnom(ra, dec)
# A2
W = fitsio.read(ast_fn, ext='WCS'); k = [i for i in range(len(W)) if W['CCDNAME'][i].strip() == ccd][0]; w = W[k]
T = fitsio.read(ast_fn, ext='WCS_TERMS'); I, Jx = T['I'], T['J']; s = ah['WCSSCALE']
def poly(xi, eta):
    u, v = (xi - w['XI0']) / s, (eta - w['ETA0']) / s
    return sum(w['CX'][t] * u ** I[t] * v ** Jx[t] for t in range(len(I))), sum(w['CY'][t] * u ** I[t] * v ** Jx[t] for t in range(len(I)))
def Dmat(xi, eta):
    u, v = (xi - w['XI0']) / s, (eta - w['ETA0']) / s
    du = [I[t] * u ** max(I[t] - 1, 0) * v ** Jx[t] / s if I[t] > 0 else 0. for t in range(len(I))]
    dv = [Jx[t] * u ** I[t] * v ** max(Jx[t] - 1, 0) / s if Jx[t] > 0 else 0. for t in range(len(I))]
    return np.array([[np.dot(w['CX'], du), np.dot(w['CX'], dv)], [np.dot(w['CY'], du), np.dot(w['CY'], dv)]])
xw, yw = poly(xi, eta)
def bilin(A, fx, fy, clamp=True):   # A[ix, iy] (IDL order)
    nx, ny = A.shape
    if clamp: fx = min(max(fx, 0.), nx - 1.); fy = min(max(fy, 0.), ny - 1.)
    elif fx < 0 or fy < 0 or fx > nx - 1 or fy > ny - 1: return 0.
    i0 = min(int(np.floor(fx)), nx - 2); j0 = min(int(np.floor(fy)), ny - 2); tx = fx - i0; ty = fy - j0
    return (A[i0, j0] * (1 - tx) * (1 - ty) + A[i0 + 1, j0] * tx * (1 - ty) + A[i0, j0 + 1] * (1 - tx) * ty + A[i0 + 1, j0 + 1] * tx * ty)
# A3
SM = idl(sta_fn, '%s-%s' % (ccd, ah['BAND'].strip())); b = fitsio.read_header(sta_fn, ext='%s-%s' % (ccd, ah['BAND'].strip()))['BINNING']
fx, fy = (xw - (b - 1) / 2.) / b, (yw - (b - 1) / 2.) / b
sx = ah['STATAMP'] * bilin(SM[0], fx, fy); sy = ah['STATAMP'] * bilin(SM[1], fx, fy); xp, yp = xw + sx, yw + sy
# A4
D = Dmat(xi, eta); xa, ea = np.array([xi, eta]) + np.linalg.solve(D, [sx, sy]); D = Dmat(xa, ea)
dd = 2e-4; c = np.cos(dec * d2r)
e1, e0 = gnom(ra + dd / c, dec), gnom(ra - dd / c, dec); n1, n0 = gnom(ra, dec + dd), gnom(ra, dec - dd)
B = np.array([[e1[0] - e0[0], n1[0] - n0[0]], [e1[1] - e0[1], n1[1] - n0[1]]]) / (2 * dd)
J = 3600. * np.linalg.inv(D @ B)
# A5-A6
SMO = idl(ast_fn, 'SMOOTH'); REF = idl(ast_fn, 'REFRACT'); step = ah['NODESTEP']
mE, mN = bilin(SMO[:, :, 0, k], xp / step, yp / step), bilin(SMO[:, :, 1, k], xp / step, yp / step)
dp = np.linalg.solve(J, [mE / 1000., mN / 1000.]); x, y = xp + dp[0], yp + dp[1]
# B
L = fitsio.read(lib_fn, ext='TEMPLATES')
def sed(g1, g2):
    i5 = np.argsort(np.hypot(L['GR'] - g1, L['RZ'] - g2))[:5]; Wt = L['WEIGHT'][i5]; Lm = L['LAMBDA'][i5]
    return Wt.mean(0), (Wt * Lm).sum(0) / Wt.sum(0)
wk, lk = sed(gr, rz); wr, lr = sed(ph['REFGR'], ph['REFRZ'])
# C1
n1f = lambda lam: 1e-8 * (8342.13 + 2406030. / (130 - (1000. / lam) ** 2) + 15997. / (38.9 - (1000. / lam) ** 2))
tE, tN = bilin(REF[:, :, 0, k], xw / step, yw / step), bilin(REF[:, :, 1, k], xw / step, yw / step)
rho2 = xi ** 2 + eta ** 2; R = 180 / np.pi * 3.6e6; LR = ah['LREF']; L1, L3, L5 = ah['LATL1'], ah['LATL3'], ah['LATL5']
dEf = lambda lam: ah['REFSCALE'] * (n1f(lam) - n1f(LR)) * R * tE + (L1 + L3 * rho2 + L5 * rho2 ** 2) * (lam - LR) * xi
dNf = lambda lam: ah['REFSCALE'] * (n1f(lam) - n1f(LR)) * R * tN + (L1 + L3 * rho2 + L5 * rho2 ** 2) * (lam - LR) * eta
DE = (dEf(lk) - np.sum(wr * dEf(lr)) / wr.sum()) / 1000.; DN = (dNf(lk) - np.sum(wr * dNf(lr)) / wr.sum()) / 1000.
# C2
CS = fitsio.read(psf_fn, ext='CCD_STATIC'); r_ = CS[[i for i in range(len(CS)) if CS['CCDNAME'][i].strip() == ccd][0]]
m = np.array([r_[q + '_C'] + (xp - 1023.5) / 1024 * r_[q + '_DX'] + (yp - 2047.5) / 2048 * r_[q + '_DY'] for q in ('SXX', 'SYY', 'SXY')])
MM = idl(psf_fn, 'MOMENT_MAP'); mh = fitsio.read_header(psf_fn, ext='MOMENT_MAP')
fi, fj = 60 * xi / mh['CDELT1'] + mh['CRPIX1'] - 1, 60 * eta / mh['CDELT2'] + mh['CRPIX2'] - 1
m = m + np.array([bilin(MM[:, :, q], fi, fj, clamp=False) for q in range(3)])
wh = wk / wk.sum(); q = -2 * np.log(lk / LR); Q = wh @ q
CE = wh @ ((q - Q) * (DE - wh @ DE)); CN = wh @ ((q - Q) * (DN - wh @ DN)); sig2 = ph['SIGATMW'] ** 2; bw = ph['BETAW']
m[0] += bw * sig2 * (Q - ph['CW_Q0']); m[1] += bw * sig2 * (Q - ph['CW_Q0']); LE = -bw * sig2 * (CE - ph['CW_CE0']); LN = -bw * sig2 * (CN - ph['CW_CN0'])
# D1
p = ph['PIXSCALE']; be, bb, F, aw, nrm = ph['ANA_BETA'], ph['ANA_BW'], ph['ANA_FW'], ph['ANA_AW'], ph['ANA_NORM']
a = ph['ANA_FWHM'] / (2 * np.sqrt(2 ** (1 / be) - 1)); c1 = nrm * p * p * (1 - F) * (be - 1) / (np.pi * a * a); c2 = nrm * p * p * F * (bb - 1) / (np.pi * aw * aw)
A = lambda r2: c1 * (1 + r2 / a ** 2) ** (-be) + c2 * (1 + r2 / aw ** 2) ** (-bb)
# D2-D3
def K(t):
    t = abs(t); return 1.5 * t ** 3 - 2.5 * t ** 2 + 1 if t < 1 else (-0.5 * t ** 3 + 2.5 * t ** 2 - 4 * t + 2 if t < 2 else 0.)
def rad(Tb, dl, r):
    n = len(Tb); re = (n - 1) * dl
    if r > re: return Tb[-1] * re ** 2 / r ** 2
    tau = r / dl; j0 = int(np.floor(tau)); return sum(Tb[min(max(j, 0), n - 1)] * K(tau - j) for j in range(j0 - 1, j0 + 3))
WM = bool(ph.get('WINGPCA', False))          # wing maps (step D5): WING and WINGQ are then not used
WG = fitsio.read(psf_fn, ext='WING'); wst = fitsio.read_header(psf_fn, ext='WING')['RSTEP']
WQ = fitsio.read(psf_fn, ext='WINGQ'); qst = fitsio.read_header(psf_fn, ext='WINGQ')['RSTEP']
qc = WQ['QC0'] + WQ['QCXI'] * xi + WQ['QCETA'] * eta; qs = WQ['QS0'] + WQ['QSXI'] * xi + WQ['QSETA'] * eta
def Qd(E, N):
    r2 = max(E * E + N * N, 1e-12); r = np.sqrt(r2); return rad(qc, qst, r) * (E * E - N * N) / r2 + rad(qs, qst, r) * 2 * E * N / r2
# D4
Mp = idl(psf_fn, 'PSF_AFFMAP'); TT = fitsio.read(psf_fn, ext='TERMS'); h = ph['GRIDSTEP']; ng = Mp.shape[0]; c0 = ng // 2
f = [(xi / 1.1) ** TT['I'][t] * (eta / 1.1) ** TT['J'][t] for t in range(len(TT))]
M = sum(f[t] * Mp[:, :, t] for t in range(len(TT)))
ea = (np.arange(ng) - c0) * h; rr = np.sqrt(ea[:, None] ** 2 + ea[None, :] ** 2)
P = A(rr ** 2) + Mp[:, :, 0]
def dE_(g):
    o = np.empty_like(g); o[1:-1] = (g[2:] - g[:-2]) / (2 * h); o[0] = (g[1] - g[0]) / h; o[-1] = (g[-1] - g[-2]) / h; return o
dN_ = lambda g: dE_(g.T).T
PE, PN = dE_(P), dN_(P); PEE, PNN, PEN = dE_(PE), dN_(PN), dN_(PE); Lam = (PEE + PNN) / 2
rc, tw = ph['RCORE'], ph['TAPERW']; Tp = np.where(rr <= rc - tw, 1., np.where(rr >= rc, 0., 0.5 * (1 + np.cos(np.pi * (rr - rc + tw) / tw))))
G = M + Tp * (m[0] * PEE / 2 + m[1] * PNN / 2 + m[2] * PEN + LE * dE_(Lam) + LN * dN_(Lam))
def Gt(uE, uN):
    gE, gN = (uE + c0 * h) / h, (uN + c0 * h) / h; s_ = 0.
    for ai in range(int(np.floor(gE)) - 1, int(np.floor(gE)) + 3):
        if ai < 0 or ai >= ng: continue
        for bi in range(int(np.floor(gN)) - 1, int(np.floor(gN)) + 3):
            if 0 <= bi < ng: s_ += G[ai, bi] * K(gE - ai) * K(gN - bi)
    return s_
# D5
if WM:
    import os
    PC = fitsio.read(psf_fn, ext='WINGPCA'); pch = fitsio.read_header(psf_fn, ext='WINGPCA'); bf_ = os.path.join(os.environ['FORWARD_CALIB_DIR'], str(pch['BASISFN']).strip())
    UU = idl(bf_, 'U'); g_ = fitsio.read_header(bf_, ext='U')['CDELT1']; nu = UU.shape[0]; cu = nu // 2; kh = pch['KHALF']
    Uc = sum((PC['C0'][k] + PC['CXI'][k] * xi + PC['CETA'][k] * eta) * UU[:, :, k] for k in range(len(PC)))
    Kc = np.zeros((2 * kh + 1, 2 * kh + 1))
    for i in range(-kh, kh + 1):
        for j in range(-kh, kh + 1):
            for kk in range(len(wk)):
                if wk[kk] > 0:
                    uE, uN = i * g_ - DE[kk], j * g_ - DN[kk]; Kc[i + kh, j + kh] += wk[kk] * (A((uE - ph['ANA_CE']) ** 2 + (uN - ph['ANA_CN']) ** 2) + Gt(uE, uN))
    Kc /= Kc.sum(); O = np.zeros((63, 63))
    for i in range(-kh, kh + 1):
        for j in range(-kh, kh + 1): O += Kc[i + kh, j + kh] * Uc[cu - 31 - i:cu + 32 - i, cu - 31 - j:cu + 32 - j]
# position angle of the second map axis: the direction of increasing eta at the star, by central differences of A1
B_ = np.array([np.subtract(gnom(ra + 1e-4 / np.cos(dec * d2r), dec), gnom(ra - 1e-4 / np.cos(dec * d2r), dec)), np.subtract(gnom(ra, dec + 1e-4), gnom(ra, dec - 1e-4))]).T
vp = np.linalg.solve(B_, [0., 1.]); paf = np.arctan2(vp[0], vp[1]) + (fitsio.read_header(psf_fn, ext='WINGPCA').get('MAPPA', 0.) * d2r if WM else 0.)
def Om(E, N):               # bilinear on the 63 x 63 nodes, 0 outside
    E, N = E * np.cos(paf) - N * np.sin(paf), E * np.sin(paf) + N * np.cos(paf)
    gx, gy = E / g_ + 31, N / g_ + 31; i, j = int(np.floor(gx)), int(np.floor(gy)); u, v = gx - i, gy - j
    if i < 0 or j < 0 or i > 61 or j > 61: return 0.
    return (1 - u) * (1 - v) * O[i, j] + u * (1 - v) * O[i + 1, j] + (1 - u) * v * O[i, j + 1] + u * v * O[i + 1, j + 1]
def Tq(r): return 1. if r <= rc - tw else (0. if r >= rc else 0.5 * (1 + np.cos(np.pi * (r - rc + tw) / tw)))
# E
ix, iy = int(round(x)), int(round(y)); H = 15; U = np.zeros((2 * H + 1, 2 * H + 1)); ce, cn = ph['ANA_CE'], ph['ANA_CN']; ws = wk.sum()
for pp in range(-H, H + 1):
    for qq in range(-H, H + 1):
        ox, oy = pp - (x - ix), qq - (y - iy); sE = J[0, 0] * ox + J[0, 1] * oy; sN = J[1, 0] * ox + J[1, 1] * oy; v = 0.
        for kk in range(len(wk)):
            if wk[kk] <= 0: continue
            uE, uN = sE - DE[kk], sN - DN[kk]; r2 = (uE - ce) ** 2 + (uN - cn) ** 2
            if WM: qr = np.hypot(sE - (wk @ DE) / ws - ce, sN - (wk @ DN) / ws - cn); v += wk[kk] * (Tq(qr) * A(r2) + Gt(uE, uN))
            else: v += wk[kk] * (A(r2) + rad(WG['DPROF'], wst, np.sqrt(r2)) + Gt(uE, uN))
        if WM: v += ws * (1 - Tq(qr)) * Om(sE - (wk @ DE) / ws - ce, sN - (wk @ DN) / ws - cn)
        else: v += ws * Qd(sE - (wk @ DE) / ws - ce, sN - (wk @ DN) / ws - cn)
        U[pp + H, qq + H] = v
# F
BA = fitsio.read(psf_fn, ext='BF_AMP'); CC = fitsio.read(psf_fn, ext='CCDS')
row = lambda Tb: Tb[[i for i in range(len(Tb)) if Tb['CCDNAME'][i].strip() in (ccd, 'ALL')][0]]
ba, cr = row(BA), row(CC); cv = cr['EPER'] * cr['GAIN']; kb = ph['BF_HALF']; r0 = ph['BF_R0']; Pd = kb + 1; n = 2 * H + 1
Sv = np.maximum(flux * U, 0) * cv; Ev = Sv + cr['SKY_E']
Sp = np.pad(Sv, Pd); Ep = np.pad(Ev, Pd, mode='edge'); N2 = Sp.shape[0]
DR = np.zeros_like(Sp); DT = np.zeros_like(Sp)
for bx in range(-kb, kb + 1):
    for by in range(-kb, kb + 1):
        kr = -(bx + .5) / ((bx + .5) ** 2 + by ** 2 + r0 ** 2) ** 1.5; kt = -(by + .5) / ((by + .5) ** 2 + bx ** 2 + r0 ** 2) ** 1.5
        sh = np.zeros_like(Sp)   # sh[X, Y] = S[X - bx, Y - by]  (IDL order: first index x)
        xs, ys = slice(max(bx, 0), N2 + min(bx, 0)), slice(max(by, 0), N2 + min(by, 0))
        sh[xs, ys] = Sp[max(-bx, 0):N2 - max(bx, 0), max(-by, 0):N2 - max(by, 0)]
        DR += kr * sh; DT += kt * sh
tR = np.zeros_like(Sp); tT = np.zeros_like(Sp)
tR[:-1, :] = DR[:-1, :] * 0.5 * (Ep[:-1, :] + Ep[1:, :]); tT[:, :-1] = DT[:, :-1] * 0.5 * (Ep[:, :-1] + Ep[:, 1:])
Is = tR[1:-1, 1:-1] - tR[:-2, 1:-1]; Ip = tT[1:-1, 1:-1] - tT[1:-1, :-2]
Is, Ip = Is[Pd - 1:Pd - 1 + n, Pd - 1:Pd - 1 + n], Ip[Pd - 1:Pd - 1 + n, Pd - 1:Pd - 1 + n]
BF = (ba['A_SER'] * Is + ba['A_PAR'] * Ip) / cv
mine = dict(XI=xi, ETA=eta, XW=xw, YW=yw, SX=sx, SY=sy, J11=J[0, 0], J12=J[0, 1], J21=J[1, 0], J22=J[1, 1], SMOOTH_E=mE, SMOOTH_N=mN, X=x, Y=y,
            W00=wk[0], LAM11=lk[11], TE=tE, TN=tN, DE00=DE[0], DN11=DN[11], SXX=m[0], SYY=m[1], SXY=m[2], LOPE=LE, LOPN=LN,
            GRID_p3_m2=G[c0 + 3, c0 - 2], SUM31=U.sum())
mine['GRID_+3_-2'] = mine.pop('GRID_p3_m2')
if WM:
    mine['PAF'] = paf / d2r
    for i, j in ((10, 0), (0, 10), (12, 12), (-15, 15), (0, -25)): mine['WMAP_%+d_%+d' % (i, j)] = O[31 + i, 31 + j]
for i in range(-3, 4):
    for j in range(-3, 4):
        mine['U_%+d_%+d' % (i, j)] = U[H + i, H + j]; mine['BF_%+d_%+d' % (i, j)] = BF[H + i, H + j]
worst = 0
for kname, v in mine.items():
    ref = tv[kname]; d = abs(v - ref) / max(abs(ref), 1e-30); worst = max(worst, d)
    if d > 1e-9 or kname in ('X', 'Y', 'SXX', 'U_+0_+0', 'BF_+0_+0', 'SUM31'): print('%-12s spec %.15g  file %.15g  rel %.1e' % (kname, v, ref, d))
print('compared', len(mine), 'values; worst relative difference %.2e' % worst)
