"""Makes legacypipe/data/variable-stars.fits.gz: the brightness of variable stars as a function of time.

One function for all stars, in BP and RP of Gaia:

    m(t) = M + sum over k of [ A_k cos(2 pi F_k (t - T0)) + B_k sin(2 pi F_k (t - T0)) ]        [mag, relative to the mean flux over the years of Gaia DR4; t, T0: MJD]

with the same frequencies F_k in both.  Cepheids, RR Lyrae stars and eclipsing binaries: F_k = k / PERIOD.  Red giants and others: first the period and its harmonics (NMAIN terms), then terms
close to them or of long periods, for slow changes of the amplitude and the phase.  A term is added only if epochs that were left out of the fit are predicted better with it.  Stars for which the
function is not much better than the mean (most semiregular red giants of small amplitude) are not in the file; their brightness is the mean, with their rms as the error.

A row holds for the dates MJD1 to MJD2 of the data it was fitted to.  A star can have several rows: to follow a Mira after Gaia DR4, add rows from new data, and leave the old ones as they are.
How to read the file: fp_starflux.VariableStars.

input:  DIR/epochs/<source_id>.npz     epoch photometry of Gaia DR4: mjd, g, bp, rp, ge, bpe, rpe
        DIR/periods.npz                type and period from the variability tables of Gaia DR4 (vari_cepheid, vari_rrlyrae, vari_eclipsing_binary, vari_long_period_variable)
        DIR/kws/<source_id>.csv        light curves of KWS in V and Ic (Maehara 2014, JAXA-RR-13-010), optional
        DIR/aavso/<source_id>.csv      observations from the AAVSO International Database (visual, V, Ic), optional; columns jd, magnitude, error, band, obstype, fainterthan, observer
        --measured CAMERA=FILE         our own measurements (HDU LIGHTCURVES: SOURCE_ID, MJD, BAND, RATIO, ERROR), optional: the level of a star in every filter
        --stars FILE                   npy table of the variable stars: id, ra, dec; g, bp, rp: gaia_source; Gm, Bm, Rm: mean flux of all epochs [mag]
usage:  python -m legacypipe.forward.make_variable_stars DIR --stars FILE --out FILE.fits.gz [--nproc N]"""
import os, sys, csv, argparse, numpy as np
KMAX = 16                                     # most terms of a row
TYPES = dict(cep='CEP', cep2='CEP', rr='RR', ecl='ECL', lpv='LPV')
def basis(t, F): a = 2. * np.pi * np.outer(t, F); return np.concatenate([np.ones((len(t), 1)), np.cos(a), np.sin(a)], 1)
def solve(t, M, F, ridge, it=4):
    """Coefficients and residuals for every band of M: list of (rows, magnitudes); robust."""
    C = []
    for j, m in M:
        A = basis(t[j], F); P = np.diag(np.r_[1e-6, np.tile(np.broadcast_to(ridge, len(F)), 2)]); w = np.ones(len(m))
        for _ in range(it): c = np.linalg.solve((A * w[:, None]).T @ A + P, (A * w[:, None]).T @ m); r = m - A @ c; w = 1. / (1. + (r / (3. * max(1.4826 * np.median(np.abs(r)), .03))) ** 2)
        C.append((c, r))
    return C
class Sines(object):
    """Fit of one star; o: {band: (mjd, mag)}, P: period [days], periodic: strictly periodic."""
    def __init__(self, o, P, periodic):
        self.b = list(o); t = np.concatenate([o[b][0] for b in self.b]); self.t0 = float(np.round(t.mean())); self.span = t.min(), t.max(); self.T = np.ptp(t); e = np.cumsum([0] + [len(o[b][0]) for b in self.b]); M = [(slice(e[i], e[i + 1]), o[b][1]) for i, b in enumerate(self.b)]; t = t - self.t0
        self.rms = {b: max(float(np.std(o[b][1])), .01) for b in self.b}; self.ridge = 1e-4 if periodic else .5; self.F, self.nmain = self.harmonics(t, M, P) if periodic else self.slow(t, M, P); C = self.coef(t, M, self.F); self.c = {b: C[i] for i, b in enumerate(self.b)}; v = self.cross(t, M, self.F); self.err = {b: max(v[i], .01) for i, b in enumerate(self.b)}
    def coef(self, t, M, F):
        """Coefficients for every band.  A band with far fewer dates follows the other one: its curve is that one times a factor, and a correction."""
        c = [x[0] for x in solve(t, M, F, self.ridge)]; o = self.poor(M); return c if o is None or not len(F) else [self.follow(t, M[i], F, c[1 - i], i) if i == o else c[i] for i in (0, 1)]
    def poor(self, M): n = [len(m) for j, m in M]; return int(np.argmin(n)) if len(n) == 2 and min(n) < .6 * max(n) else None
    def follow(self, t, Mi, F, c, i):
        j, m = Mi; A = basis(t[j], F); p = A[:, 1:] @ c[1:]; f0 = .5 if self.b[i] == 'RP' else 2.; X = np.stack([np.ones(len(m)), p], 1); w = np.ones(len(m)) / .1 ** 2; Q = np.diag([1e-6, 1. / (.4 * f0) ** 2])
        for _ in range(5): x = np.linalg.solve((X * w[:, None]).T @ X + Q, (X * w[:, None]).T @ m + Q @ [0., f0]); r = m - X @ x; w = 1. / (1. + (r / (3. * max(1.4826 * np.median(np.abs(r)), .05))) ** 2) / .1 ** 2
        d = solve(t[j], [(slice(None), r)], F, max(self.ridge, 2.) if np.isscalar(self.ridge) else self.ridge)[0][0]; return np.r_[x[0] + d[0], x[1] * c[1:] + d[1:]]
    def cross(self, t, M, F, block=None):
        """Error (68%) of dates that were left out: in blocks of 30 days, or of twice the usual distance between dates where they are closer."""
        E = []; o = self.poor(M); c = solve(t, M, F, self.ridge) if o is not None and len(F) else None
        for i, (j, m) in enumerate(M):
            tj = t[j]; gap = np.diff(np.unique(np.round(tj))); L = block or (np.clip(2. * np.median(gap), 8., 30.) if len(gap) else 30.); f = (np.floor((tj - t.min()) / L).astype(int) * 7) % 5; r = np.full(len(m), np.nan)
            for k in range(5):
                a = f != k
                if a.all(): continue
                if i == o and c is not None:
                    if a.sum() >= 4: r[~a] = m[~a] - basis(tj[~a], F) @ self.follow(tj, (a, m[a]), F, c[1 - i][0], i)
                elif a.sum() > (2 * len(F) + 4 if np.isscalar(self.ridge) else 3): q = solve(tj[a], [(slice(None), m[a])], F, self.ridge)[0][0]; r[~a] = m[~a] - basis(tj[~a], F) @ q
            g = np.isfinite(r); E.append(np.percentile(np.abs(r[g]), 68) if g.sum() > .5 * len(r) else 9.)
        return E
    def cost(self, t, M, F, W): return sum(np.sum(np.minimum(np.abs(r) * w, 3.)) for (c, r), w in zip(solve(t, M, F, .3 if self.ridge > .1 else 1e-4, it=2), W))
    def harmonics(self, t, M, P):
        W = [1. / .02] * len(M); f = min(1. / P + np.arange(-.4, .401, .02) / self.T, key=lambda f: self.cost(t, M, f * np.arange(1, 5), [w / 13. for w in W])); n = min(len(m) for j, m in M); K = min(range(1, max(2, min(KMAX + 1, n // 5))), key=lambda K: sum(self.cross(t, M, f * np.arange(1, K + 1))) * (1. + .02 * K)); return f * np.arange(1, K + 1), K
    def slow(self, t, M, P):
        W = [1. / np.std(m) for j, m in M]; none = sum(self.cross(t, M, np.zeros(0))); f0 = [1. / P] if np.isfinite(P) and 40. < P < 1000. else list(np.arange(1. / 700., 1. / 40., .1 / self.T)); cost = lambda f: self.cost(t, M, f * np.arange(1, 3), W)
        f = min((x + u / self.T for x in f0 for u in (np.arange(-.9, .91, .05) if len(f0) == 1 else (0.,))), key=cost); f = min(f + np.arange(-.1, .101, .01) / self.T, key=cost); e = [sum(self.cross(t, M, f * np.arange(1, K + 1))) * (1. + .03 * K) for K in range(1, max(5, min(9, max(len(m) for j, m in M) // 5)))]; n = int(np.argmin(e)) + 1; F = list(f * np.arange(1, n + 1)); best = e[n - 1], F
        if best[0] > .95 * none: return np.zeros(0), 0
        for d in (1. / self.T, .6 / self.T):          # slow changes: terms beside the period
            for add in ([f - d, f + d], [d], [d, f - d, f + d], [f - d, f + d, 2. * f - d, 2. * f + d], [f - 2. * d, f - d, f + d, f + 2. * d]):
                if n + len(add) > KMAX: continue
                x = sum(self.cross(t, M, np.array(F + add)))
                if x < .95 * best[0]: best = x, F + add
        return np.array(best[1]), n
NOISE, CHANGES = .12, (0., .06, .12, .25, .5)          # [mag] scatter of a date; scatter of the cycles about the mean one, over the rms of the star: the values tried
class Cycle(Sines):
    """Fit of a span of dates: the mean cycle of the star (the main terms of the fit to all dates) and a smooth correction, sines with the periods 1.25 T / k for the length T of the span, or that of a cycle if it is longer.
    Where there are no dates, it returns to the mean cycle."""
    def __init__(self, o, whole, change=None):
        self.b = list(o); t = np.concatenate([o[b][0] for b in self.b]); self.t0 = float(np.round(t.mean())); self.span = t.min(), t.max(); self.T = np.ptp(t); e = np.cumsum([0] + [len(o[b][0]) for b in self.b]); n = min(whole.nmain, 6); f = whole.F[:n]; mean = {}
        for b in whole.c:          # the mean cycle, from the time zero of this fit
            c = whole.c[b]; k = len(whole.F); A, B = c[1:n + 1], c[k + 1:k + n + 1]; p = 2. * np.pi * f * (self.t0 - whole.t0); mean[b] = np.r_[c[0], A * np.cos(p) + B * np.sin(p), B * np.cos(p) - A * np.sin(p)]
        t = t - self.t0; M = [(slice(e[i], e[i + 1]), o[b][1] - basis(t[e[i]:e[i + 1]], f) @ mean[b]) for i, b in enumerate(self.b)]; self.rms = {b: max(float(np.std(o[b][1])), .01) for b in self.b}; F = np.arange(1, KMAX - n + 1) / (1.25 * max(self.T, 1. / f[0])); F = F[F < 1. / 40.]; best = np.inf, None
        for x in (CHANGES if change is None else (change,)):
            self.ridge = (NOISE * (1. + (F / (1.5 * f[0])) ** 2) / max(x * max(whole.rms.values()), 1e-3)) ** 2; q = sum(self.cross(t, M, F)) + .25 * sum(self.cross(t, M, F, 60.))
            if q < .98 * best[0]: best = q, self.ridge
        self.ridge = best[1]; C = self.coef(t, M, F); v = self.cross(t, M, F); self.err = {b: max(v[i], .01) for i, b in enumerate(self.b)}; self.nmain = n; self.F = np.r_[f, F]; d = {b: C[i] for i, b in enumerate(self.b)}; K = len(F)
        if len(d) == 1 and len(mean) == 2: have = self.b[0]; miss = 'RP' if have == 'BP' else 'BP'; q = .5 if miss == 'RP' else 2.; d[miss] = q * d[have]; self.err[miss] = float(np.hypot(q * self.err[have], .5 * whole.err[miss])); self.rms[miss] = whole.rms[miss]
        self.c = {b: np.r_[mean[b][0] + d[b][0], mean[b][1:n + 1], d[b][1:K + 1], mean[b][n + 1:], d[b][K + 1:]] for b in d}
def nightly(t, m, w): u, i = np.unique(np.round(t / w), return_inverse=True); return np.bincount(i, t) / np.bincount(i), np.array([np.median(m[i == j]) for j in range(len(u))])
def mean_mag(m): return -2.5 * np.log10(np.mean(10. ** (-.4 * np.asarray(m))))
def epochs(fn):
    """Gaia: {band: (mjd, mag - mean)}, or None."""
    if not os.path.exists(fn): return None
    z = np.load(fn); o = {}
    for b in ('bp', 'rp'):
        k = np.isfinite(z[b]) & np.isfinite(z['mjd']) & (z[b + 'e'] < .1)
        if k.sum() < 12: return None
        o[b.upper()] = z['mjd'][k], z[b][k] - mean_mag(z[b][k])
    return o
def onto(T, Y, X, Z, least=10):
    """Straight line from the magnitudes Y at T to those of Gaia, Z at X, from the dates in common: (slope, constant), or None if the relation is not good."""
    i = np.searchsorted(T, X).clip(1, len(T) - 1); gap = T[i] - T[i - 1]; near = np.minimum(np.abs(T[i] - X), np.abs(T[i - 1] - X)); u = ((gap < 30.) | (near < 8.)) & (X > T[0] - 8.) & (X < T[-1] + 8.)
    if u.sum() < least or np.ptp(Z[u]) < .3: return None
    y = np.interp(X[u], T, Y); w = np.ones(u.sum())
    for _ in range(8): A = np.stack([y, np.ones(len(y))], 1); c = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ Z[u]); r = Z[u] - A @ c; s = max(1.4826 * np.median(np.abs(r)), .02); w = 1. / (1. + (r / (2. * s)) ** 2)
    return (float(c[0]), float(c[1])) if s < .35 and .4 < c[0] < 1.8 else None
def kws(fn, gaia):
    """KWS nights on the scale of Gaia: V -> BP, Ic -> RP, from the dates in common; {} if the relation is not good."""
    from datetime import datetime
    if not os.path.exists(fn): return {}
    R = [r for r in csv.reader(open(fn)) if len(r) == 5 and r[0] != 'id' and not r[2].startswith('<')]; day = lambda s: (datetime.strptime(s, '%Y-%m-%d %H:%M:%S') - datetime(1858, 11, 17)).total_seconds() / 86400.; t = np.array([day(r[1]) for r in R]); m = np.array([float(r[2]) for r in R]); e = np.array([float(r[3] or .1) for r in R]); b = np.array([r[4] for r in R]); o = {}
    for q, g in (('V', 'BP'), ('Ic', 'RP')):
        k = (b == q) & (e < .2)
        if k.sum() < 40: continue
        T, Y = nightly(t[k], m[k], .5); c = onto(T, Y, *nightly(*gaia[g], 1.))
        if c: o[g] = T, c[0] * Y + c[1]
    return o
# (slope of the magnitude, constant, slope of BP - RP) of mean relations to BP and RP, for stars without enough dates in common with Gaia
RELATION = {'2': ('BP', .964, .638, -.046), '0': ('BP', .964, .638, -.046), '5': ('RP', .951, .864, -.144)}          # from 205 red giants of KWS; scatter .27 and .18 mag
def aavso(fn, gaia, mean):
    """Observations of the AAVSO on the scale of Gaia, medians of 3 days: V and visual -> BP, Ic -> RP.  mean: mean magnitudes in BP and RP."""
    if not os.path.exists(fn): return {}
    R = [r for r in csv.reader(open(fn)) if len(r) == 7 and r[5] == '0']; o = {}; t = np.array([float(r[0]) - 2400000.5 for r in R]); m = np.array([float(r[1]) for r in R]); b = np.array([r[3] for r in R])
    for q in ('2', '0', '5'):
        k = b == q; g, *rel = RELATION[q]
        if k.sum() < 8: continue
        T, Y = nightly(t[k], m[k], 3.); c = onto(T, Y, *nightly(*gaia[g], 1.)) if len(T) > 9 else None; y = c[0] * Y + c[1] if c else rel[0] * Y + rel[1] + rel[2] * (mean[0] - mean[1]) - mean[0 if g == 'BP' else 1]
        if np.isfinite(y).all(): o.setdefault(g, []).append((T, y))
    return {g: tuple(np.concatenate([x[i] for x in v]) for i in (0, 1)) for g, v in o.items()}
GAIN = .7                                     # a star is in the file if the error of epochs that were left out is below this fraction of its rms, in BP or RP
LATE = 58600., 58900.                         # first date of the data of the second row, and the last date of the first
OLD = 55500.                                  # before this date there is no KWS: observations of the AAVSO around single dates, such as those of the SDSS imaging (1998 to 2009)
def windows(o, gap=60., least=5):
    """Parts of o separated by more than gap days, each with at least `least` dates in one of the bands."""
    a = np.sort(np.concatenate([x[0] for x in o.values()])); cut = np.r_[-np.inf, .5 * (a[1:] + a[:-1])[np.diff(a) > gap], np.inf]; W = [{b: tuple(y[(x[0] > u) & (x[0] <= w)] for y in x) for b, x in o.items()} for u, w in zip(cut[:-1], cut[1:])]; W = [{b: x for b, x in q.items() if len(x[0]) >= least} for q in W]; return [q for q in W if q]
ENOUGH = 8                                    # dates in a cycle for a row of its own
def fits(o, P, per):
    """Fits that together cover the dates of o: one; or the mean cycle and a correction; or a row for every cycle or so, each with its own correction; whichever predicts the dates that were left out best."""
    S = Sines(o, P, per)
    if per or not len(S.F): return [S]
    P = 1. / S.F[0]; t0, t1 = S.span; total = sum(len(o[b][0]) for b in o); worse = lambda R: sum(((o[b][0] >= z.span[0]) & (o[b][0] <= z.span[1])).sum() * z.err[b] / S.err[b] for z in R for b in set(z.c) & set(o)) / total; best = 1., [S]
    if t1 - t0 > .9 * P: C = Cycle(o, S); w = worse([C]) / .95; best = (w, [C]) if w < best[0] else best
    n = int(np.ceil((t1 - t0) / (1.3 * P))); most = max(o, key=lambda b: len(o[b][0]))
    if n > 1 and len(o[most][0]) >= ENOUGH * n:
        a = np.unique(np.concatenate([o[b][0] for b in o])); g = np.diff(a); c = .5 * (a[1:] + a[:-1]); cut = [-np.inf]
        for e in t0 + (t1 - t0) / n * np.arange(1, n): k = np.abs(c - e) < .25 * (t1 - t0) / n; cut.append(float(c[k][np.argmax(g[k])]) if k.any() else e)          # in the longest gap near
        cut.append(np.inf); part = [{b: tuple(x[(o[b][0] > u) & (o[b][0] <= w)] for x in o[b]) for b in o} for u, w in zip(cut[:-1], cut[1:])]; part = [{b: x for b, x in q.items() if len(x[0]) >= 5} for q in part]; part = [q for q in part if q]
        for x in CHANGES[1:]:
            R = [Cycle(q, S, x if max(len(y[0]) for y in q.values()) >= ENOUGH and max(np.ptp(y[0]) for y in q.values()) > 30. else 0.) for q in part]; w = worse(R) / .97
            if w < best[0]: best = w, R
    return best[1]
def other_band(S, one):
    """Fit with BP or RP alone: the other one with the amplitude and the phase of the earlier years."""
    have = 'RP' if 'RP' in S.c else 'BP'; miss = 'BP' if have == 'RP' else 'RP'; z = {b: one.c[b][1] - 1j * one.c[b][1 + len(one.F)] for b in ('BP', 'RP')}; q = z[miss] / z[have]
    if not len(S.F) or not (.2 < abs(q) < 5.): return None
    n = len(S.F); c = S.c[have]; x = (c[1:n + 1] - 1j * c[n + 1:]) * q; S.c[miss] = np.r_[one.c[miss][0] + abs(q) * (c[0] - one.c[have][0]), x.real, -x.imag]; S.err[miss] = float(np.hypot(abs(q) * S.err[have], .5 * one.err[miss])); S.rms[miss] = abs(q) * S.rms[have]; return S
def star(a):
    r, typ, P, d = a; sid = int(r['id']); g = epochs(os.path.join(d, 'epochs', '%d.npz' % sid)); out = []
    if g is None: return out
    col = float(r['Bm'] - r['Rm']) if np.isfinite(r['Bm'] - r['Rm']) else float(r['bp'] - r['rp']); red = np.nan_to_num(col, nan=1.) > 1.5; per = typ in ('CEP', 'RR', 'ECL') and not (red and P > 50.); typ = typ if per or typ == 'LPV' else 'OTHER'; w = 1. if red else .05; K = {} if per else {'KWS': kws(os.path.join(d, 'kws', '%d.csv' % sid), g), 'AAVSO': aavso(os.path.join(d, 'aavso', '%d.csv' % sid), g, (float(r['Bm']), float(r['Rm'])))}
    def row(S, origin, n): out.append(dict(SOURCE_ID=sid, RA=float(r['ra']), DEC=float(r['dec']), G=float(r['Gm']), BP_RP=col, TYPE=typ, PERIOD=1. / S.F[0] if len(S.F) else np.nan, T0=S.t0, NTERM=len(S.F), NMAIN=S.nmain, F=S.F, c=S.c, ERR_BP=S.err['BP'], ERR_RP=S.err['RP'], RMS_BP=S.rms['BP'], RMS_RP=S.rms['RP'], MJD1=S.span[0], MJD2=S.span[1], NDATE=n, ORIGIN=origin))
    good = lambda S: len(S.F) > 0 and any(S.err[b] < GAIN * S.rms[b] for b in S.err); num = lambda o: sum(len(x[0]) for x in o.values())
    def ground(t0, t1, w):        # KWS and AAVSO between two dates
        o = {}; src = []
        for nm, k in K.items():
            for b, x in k.items():
                j = (x[0] > t0) & (x[0] < t1)
                if j.sum() > 5: o.setdefault(b, []).append((x[0][j], x[1][j])); src.append(nm)
        return {b: nightly(*[np.concatenate([y[i] for y in v]) for i in (0, 1)], w) for b, v in o.items()}, [nm for nm in K if nm in src]
    o = {b: nightly(*g[b], w) if not per else g[b] for b in g}; early, src = ground(OLD, LATE[1], 6.); o1 = {b: tuple(np.concatenate([o[b][i], early[b][i]]) if b in early else o[b][i] for i in (0, 1)) for b in o}
    flat = Sines(o1, P, per); one = flat if good(flat) else None; F = fits(o1, P, per) if one else []; F = [other_band(S, one) if len(S.c) == 1 else S for S in F]; F = F if F and all(S is not None and len(S.F) for S in F) else [one]
    if one is None: flat.F, flat.nmain, flat.err = flat.F[:0], 0, dict(flat.rms); flat.c = {b: np.array([np.mean(o1[b][1])]) for b in o1}; F = [flat]          # no function: the mean, so that the star can have a level in every filter
    for S in F: row(S, ', '.join(['Gaia DR4'] + src), sum(((o1[b][0] >= S.span[0]) & (o1[b][0] <= S.span[1])).sum() for b in o1))
    late, src = ground(LATE[0], 1e9, 6.); late = {b: x for b, x in late.items() if len(x[0]) >= 6}; late = late if late and max(len(x[0]) for x in late.values()) >= 12 and max(np.ptp(x[0]) for x in late.values()) > 100. else {}
    if late and one:          # after Gaia DR4
        for S in fits(late, 1. / one.F[0], False):
            n = sum(((late[b][0] >= S.span[0]) & (late[b][0] <= S.span[1])).sum() for b in S.c)
            if len(S.c) == 1: S = other_band(S, one)
            if S is not None and good(S): row(S, ', '.join(src), n)
    old, src = ground(0., OLD, 3.)
    for q in windows(old) if old and one else []:          # the phase of the mean cycle is not known so long before Gaia, so that the correction is large
        S = Cycle(q, one, .5); S.err = {b: min(e, .3 * one.rms[b]) for b, e in S.err.items()}; row(S, ', '.join(src), sum(len(x[0]) for x in q.values()))
    return out
CHANGE = dict(red={'decam': dict(u=(1.1, 0.), g=(0.85, 0.36), r=(0.58, 0.46), i=(0.08, 1.06), z=(-0.23, 1.15), Y=(-.4, 1.4)), 'lsstcam': dict(u=(1.1, 0.), g=(1.05, .05), r=(.72, .25), i=(.14, .87), z=(-.15, 1.15), y=(-.4, 1.4))},
              blue={c: dict(u=(2.2, -1.2), g=(1.3, -.3), r=(.46, .54), i=(0., 1.), z=(-.3, 1.3), **{y: (-.4, 1.4)}) for c, y in (('decam', 'Y'), ('lsstcam', 'y'))})
LEVELS = .12, .15, .15                        # scatter [mag] of the level of a star in all filters alike, and filter by filter; and of a single date of ours
def levels(t, bands, measured):
    """Level of every star in the filters of both cameras, from our own measurements less the function: [(id, camera, band, DM, error, dates)].  measured: {camera: table with SOURCE_ID, MJD, BAND, RATIO, ERROR}."""
    from legacypipe.forward.fp_starflux import VariableStars
    c = lambda x: x.decode().strip() if isinstance(x, bytes) else str(x).strip(); O = {}; out = []; V = {cam: VariableStars.__new__(VariableStars).use(t, bands, cam) for cam in measured}
    for cam, q in measured.items():
        for r in q[(q['RATIO'] > 0) & (q['ERROR'] < .23 * q['RATIO'])]:
            x = V[cam].magnitude(int(r['SOURCE_ID']), c(r['BAND']), float(r['MJD']))
            if x is not None and cam == 'lsstcam' and c(r['BAND']) in ('u', 'g') and x[0] > 1.: continue          # measured up to 2 mag too bright near the minimum of Miras; the cause is not known
            if x is not None and x[1] < .6: O.setdefault(int(r['SOURCE_ID']), {}).setdefault((cam, c(r['BAND']), round(float(r['MJD']) / 30.)), []).append((-2.5 * np.log10(r['RATIO']) - x[0], np.hypot(1.0857 * r['ERROR'] / r['RATIO'], x[1])))
    allb = [(cam, b) for cam, b in dict.fromkeys((c(r['CAMERA']), c(r['BAND'])) for r in bands)]
    for sid, o in sorted(O.items()):
        red_ = np.nan_to_num(t['BP_RP'][np.searchsorted(t['SOURCE_ID'], sid)], nan=1.) > 1.5; f = 1. if red_ else .25; H = np.zeros((len(o), len(allb))); d = np.zeros(len(o)); v = np.zeros(len(o))
        for k, (key, x) in enumerate(o.items()): x = np.array(x); H[k, allb.index(key[:2])] = 1.; d[k] = np.median(x[:, 0]); v[k] = np.median(x[:, 1]) ** 2 + (f * LEVELS[2]) ** 2
        C = (f * LEVELS[0]) ** 2 * np.ones((len(allb),) * 2) + np.diag(np.full(len(allb), (f * LEVELS[1]) ** 2)); G = C @ H.T @ np.linalg.inv(H @ C @ H.T + np.diag(v)); x = G @ d; e = np.sqrt(np.diag(C - G @ H @ C)); nd = H.sum(0)
        out += [(sid, cam, b, x[i], e[i], int(nd[i])) for i, (cam, b) in enumerate(allb)]
    return out
def table(R):
    """HDU STARS."""
    from astropy.table import Table
    R = sorted(R, key=lambda r: (r['SOURCE_ID'], r['MJD1'])); D = {}; deg = dict(SOURCE_ID=np.int64, RA=float, DEC=float, PERIOD=float, T0=float, NTERM=np.int16, NMAIN=np.int16, NDATE=np.int16, TYPE='U5', ORIGIN='U24')
    for k in ('SOURCE_ID', 'RA', 'DEC', 'G', 'BP_RP', 'TYPE', 'ORIGIN', 'MJD1', 'MJD2', 'NDATE', 'PERIOD', 'T0', 'NTERM', 'NMAIN'): D[k] = np.array([r[k] for r in R], deg.get(k, np.float32))
    pad = lambda x: np.r_[x, np.zeros(KMAX - len(x))]; short = lambda x, n: np.round(np.asarray(x) * 2. ** n) / 2. ** n; D['F'] = short([pad(r['F']) for r in R], 32)          # short: fewer bits, for the size of the file
    for b in ('BP', 'RP'):
        D['M_' + b] = np.array([r['c'][b][0] for r in R], np.float32); D['A_' + b] = short([pad(r['c'][b][1:1 + r['NTERM']]) for r in R], 10).astype(np.float32); D['B_' + b] = short([pad(r['c'][b][1 + r['NTERM']:]) for r in R], 10).astype(np.float32)
        for k in ('ERR_', 'RMS_'): D[k + b] = np.array([r[k + b] for r in R], np.float32)
    unit = dict(RA='deg', DEC='deg', G='mag', BP_RP='mag', MJD1='d', MJD2='d', PERIOD='d', T0='d', F='1/d'); unit.update({k: 'mag' for k in D if k[:2] in ('M_', 'A_', 'B_') or k[:4] in ('ERR_', 'RMS_')});
    return Table(D, units=unit)
def main():
    from multiprocessing import get_context; from astropy.table import Table; from astropy.io import fits; import gzip, io, time
    p = argparse.ArgumentParser(description='file of the brightness of variable stars as a function of time'); p.add_argument('dir'); p.add_argument('--stars', required=True); p.add_argument('--out', required=True); p.add_argument('--nproc', type=int, default=8); p.add_argument('--ids', help='file with the source_id to take'); p.add_argument('--measured', action='append', default=[], help='CAMERA=FILE: our own measurements'); a = p.parse_args(); v = np.load(a.stars); Z = np.load(os.path.join(a.dir, 'periods.npz'))['a']; per = {}
    for z in Z:
        i = int(z['id'])
        if i not in per or per[i][0] == 'LPV': per[i] = TYPES[str(z['cls'])], float(z['P'])
    if a.ids: v = v[np.isin(v['id'], np.loadtxt(a.ids, dtype=np.int64))]
    J = [(r, *per.get(int(r['id']), ('OTHER', np.nan)), a.dir) for r in v if os.path.exists(os.path.join(a.dir, 'epochs', '%d.npz' % r['id']))]; t0 = time.time()
    B = Table(rows=[(c, b, kind, *ab) for kind in ('red', 'blue') for c in ('decam', 'lsstcam') for b, ab in CHANGE[kind][c].items()], names=('CAMERA', 'BAND', 'KIND', 'C_BP', 'C_RP'), dtype=('U8', 'U2', 'U5', 'f4', 'f4')); import fitsio; ours = {x.split('=')[0]: fitsio.read(x.split('=')[1], ext='LIGHTCURVES') for x in a.measured}; LN = ('SOURCE_ID', 'CAMERA', 'BAND', 'DM', 'DM_ERR', 'NDATE'); LT = (np.int64, 'U8', 'U2', 'f4', 'f4', 'i2')
    with get_context('fork').Pool(a.nproc) as q: R = sum(q.map(star, J, chunksize=8), [])
    T = D = table(R); n = len(R); h = fits.table_to_hdu(T); h.name = 'STARS'; hb = fits.table_to_hdu(B); hb.name = 'BANDS'; P = fits.PrimaryHDU(); L = levels(np.array(T), np.array(B), ours); L = Table(rows=L or None, names=LN, dtype=LT, units=dict(DM='mag', DM_ERR='mag')); hl = fits.table_to_hdu(L); hl.name = 'LEVELS'; from legacypipe.forward import fp_starflux as F; hr = fits.table_to_hdu(Table(rows=[(c, b, F.REDCOL, x) for c in F.RED for b, x in F.RED[c].items()], names=('CAMERA', 'BAND', 'BP_RP', 'DMAG'), dtype=('U8', 'U2', 'f4', 'f4'), units=dict(BP_RP='mag', DMAG='mag'))); hr.name = 'RED'
    for x in ('Brightness of variable stars as a function of time.', 'In BP and RP (b), relative to the mean flux over the years of Gaia DR4:', '  m_b(t) = M_b + sum_k [ A_b[k] cos(2 pi F[k] (t - T0)) + B_b[k] sin(2 pi F[k] (t - T0)) ]', '  t, T0: MJD [days]; k = 1 to NTERM; magnitudes, so negative is brighter.', 'In a filter of a camera (HDU BANDS): m = C_BP m_BP + C_RP m_RP + DM + DMAG,', '  DM (HDU LEVELS): level of the star in this filter from our own measurements, with', '  its error DM_ERR; 0 for a star that is not there. NDATE: months with measurements.', '  DMAG (HDU RED): mean correction to the magnitude that legacypipe predicts from G', '  and BP - RP, for very red stars: interpolate in BP_RP.', '  m is the magnitude less the one predicted from the mean G, BP and RP.', '  KIND red: BP - RP > 1.5, blue: all other stars.', 'The row of a star to use is the one whose dates MJD1 to MJD2 are nearest to t.', 'ERR_b: error of single dates within MJD1 to MJD2, from epochs left out of the fit.', 'Outside of these dates, the first NMAIN terms fade as exp(-dt / 1800 days), the', '  others as exp(-dt / 200 days), except for TYPE CEP, RR, ECL (strictly periodic).', 'NTERM = 0: no function is much better than the mean of the star; ERR_b is its rms.', 'Data: epoch photometry of Gaia DR4 (ESA); KWS (Maehara 2014, JAXA-RR-13-010);', '  observations from the AAVSO International Database, contributed by observers', '  worldwide.', 'Made by legacypipe/forward/make_variable_stars.py'): P.header['COMMENT'] = x
    b = io.BytesIO(); fits.HDUList([P, h, hb, hl, hr]).writeto(b); open(a.out + '.part', 'wb').write(gzip.compress(b.getvalue(), 9, mtime=0)); os.replace(a.out + '.part', a.out); print(a.out, len(np.unique(L['SOURCE_ID'])), 'stars with levels;', n, 'rows of', len(np.unique(D['SOURCE_ID'])), 'stars of', len(J), {t: int((D['TYPE'] == t).sum()) for t in np.unique(D['TYPE'])}, {t: int((D['ORIGIN'] == t).sum()) for t in np.unique(D['ORIGIN'])}, '%.0f s' % (time.time() - t0), '%.1f MB' % (os.path.getsize(a.out) / 1e6))
if __name__ == '__main__': main()
