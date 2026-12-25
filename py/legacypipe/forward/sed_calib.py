"""Calibration of measured spectra as SEDs: writes specbins-<band>.fits (LSSTCam: specbins-lsst-<band>.fits; format: sed.py) next to the star library.

How well does the SED that the star library gives for the colors of a source agree with its DESI spectrum?  For stars, galaxies and quasars with good spectra
(redshift without a warning, S/N above --snr) in a field, the refraction centroid sum_k W_k n(lambda_k) [mas per tan z] of the spectrum is compared with that of
the color SED: SIG0 is the robust scatter of the difference with the errors of the spectra taken out, per class.  The
scatter between the DESI and Gaia BP/RP spectra of the same stars is printed as a check.  A slope of the flux of the DESI spectra that makes the median difference of the stars zero is measured first (TILT).

The real errors of the spectra come from sources with several: the variance of the centroid of one is SYST^2 + (SCALE s)^2, s its formal error, with SYST and
SCALE for each group of spectra (desi_spectra.group), fitted to the differences of all pairs.

usage: python -m legacypipe.forward.sed_calib CAMERA OUTDIR BANDS [--field RA DEC RADIUS] [--snr 5]        CAMERA lsstcam or decam; default field: COSMOS (150.1 2.2 0.7) [deg]"""
import os, sys, argparse, numpy as np
from legacypipe.forward import provenance, fppaths, fpio, sed, desi_spectra as ds
from legacypipe.forward.sed import MAS, n_air

def passband(camera, band):
    """(wavelength [nm], throughput)"""
    if camera == 'lsstcam':
        from astropy.table import Table
        T = Table.read(fppaths.static('lsst', 'passbands', 'lsstcam_standard_passbands.ecsv')); return np.asarray(T['wavelength'], float), np.asarray(T['throughput_' + band], float)
    from speclite import filters
    f = filters.load_filter('decam2014-' + band); return np.asarray(f.wavelength, float) / 10., np.asarray(f.response, float)

def sample(ra, dec, radius, snrmin, nmax=2500):
    """DESI spectra of a field: list of (SpectrumSED, g-r, r-z, ref_id)"""
    import healpy as hp
    P = hp.query_disc(ds.NSIDE, hp.ang2vec(ra, dec, lonlat=True), np.radians(radius), inclusive=True, nest=True); C = {'STAR': [], 'GALAXY': [], 'QSO': []}; rng = np.random.default_rng(1); seen = set()
    for p in P:
        for sv in ds.SURVEYS:
            for pr in ds.PROGRAMS:
                A = ds.targets(ds.root(), p, sv, pr)
                if A is None: continue
                T = A['T']; k = np.flatnonzero((A['snr'] > snrmin) & (T['FLUX_G'] > 0) & (T['FLUX_R'] > 0) & (T['FLUX_Z'] > 0)); k = np.array([j for j in k if int(T['TARGETID'][j]) not in seen], int)
                if not len(k): continue
                cl, z, zw = ds.read_classes(A['fn'].replace('/coadd-', '/redrock-'), T['TARGETID'][k]); w = zw == 0; k, cl, z = k[w], cl[w], z[w]
                sel = np.sort(np.concatenate([rng.permutation(np.flatnonzero(cl == c))[:400] for c in C]).astype(int))
                if not len(sel): continue
                f, e = ds.read_spectra(A['fn'], A['row'][k[sel]])
                for q, i in enumerate(sel):
                    t = T[k[i]]; seen.add(int(t['TARGETID'])); C[cl[i]].append((sed.SpectrumSED(('desi', int(t['TARGETID']), sv, pr), 'desi', cl[i], ds.WAVE0, ds.DWAVE, f[q], e[q], dict(z=float(z[i]), snr=float(A['snr'][k[i]])), ds.group(sv, pr)),
                                                                                    -2.5 * np.log10(t['FLUX_G'] / t['FLUX_R']), -2.5 * np.log10(t['FLUX_R'] / t['FLUX_Z']), int(t['REF_ID']), float(t['TARGET_RA']), float(t['TARGET_DEC'])))
    return dict((c, [v[i] for i in rng.permutation(len(v))[:nmax]]) for c, v in C.items())

def repeats(ra, dec, radius, snrmin):
    """[list of SpectrumSED of one target] for the targets with several spectra"""
    import healpy as hp
    S = {}
    for p in hp.query_disc(ds.NSIDE, hp.ang2vec(ra, dec, lonlat=True), np.radians(radius), inclusive=True, nest=True):
        B = [(A, np.flatnonzero(A['snr'] > snrmin)) for A in (ds.targets(ds.root(), p, sv, pr) for sv in ds.SURVEYS for pr in ds.PROGRAMS) if A is not None]; t, n = np.unique(np.concatenate([A['T']['TARGETID'][k] for A, k in B]), return_counts=True) if B else ([], np.zeros(0)); t = np.asarray(t)[n > 1]
        for A, k in B:
            k = k[np.isin(A['T']['TARGETID'][k], t)]
            if not len(k): continue
            f, e = ds.read_spectra(A['fn'], A['row'][k]); cl, z, zw = ds.read_classes(A['fn'].replace('/coadd-', '/redrock-'), A['T']['TARGETID'][k])
            for q, j in enumerate(k):
                if zw[q] == 0: S.setdefault(int(A['T']['TARGETID'][j]), []).append(sed.SpectrumSED(0, 'desi', cl[q], ds.WAVE0, ds.DWAVE, f[q], e[q], None, ds.group(A['survey'], A['program'])))
    return [v for v in S.values() if len(v) > 1]

GROUPS = ('main/dark', 'main/bright', 'main/backup', 'sv/dark', 'sv/bright', 'sv/backup')
def fit_errors(sb, R):
    """[(group, SYST, SCALE, pairs)] from repeated spectra: maximum likelihood with a Student distribution of 4 degrees of freedom, for outliers"""
    from scipy.optimize import minimize
    def c(s):
        r = sb.integrate(s); ok = r['cover'] >= .5; t = r['W'][ok].sum()
        if not t > 0: return None
        L = .5 * (sb.edges[:-1] + sb.edges[1:]); L = np.where((r['W'] > 0) & ok, r['M'] / np.where(r['W'] > 0, r['W'], 1.), L); L = np.clip(L, sb.edges[:-1], sb.edges[1:]); q = (r['W'][ok] @ (n_air(L[ok]) * MAS)) / t
        return q, np.sqrt(np.sum((r['r'] * (r['n'] - q)) ** 2 * r['v'])) / t, GROUPS.index(s.group)
    P = []
    for v in R:
        q = [x for x in map(c, v) if x is not None and np.isfinite(x[0] + x[1])]; P += [(a[0] - b[0], a[1], b[1], a[2], b[2]) for i, a in enumerate(q) for b in q[i + 1:]]
    P = np.array(P); d, sa, sb_, ga, gb = P[:, 0], P[:, 1], P[:, 2], P[:, 3].astype(int), P[:, 4].astype(int); n = np.bincount(np.r_[ga, gb], minlength=len(GROUPS)); m0 = np.median(abs(d))
    def nll(x):
        S, K = np.exp(x[:6]), np.exp(x[6:]); v = S[ga] ** 2 + S[gb] ** 2 + (K[ga] * sa) ** 2 + (K[gb] * sb_) ** 2; return float(np.sum(.5 * np.log(v) + 2.5 * np.log1p(d * d / (4. * v)))) + .5 * np.sum(((x[:6] - np.log(m0 / 2.)) / 1.5) ** 2) + .5 * np.sum((x[6:] / 1.) ** 2)
    x = minimize(nll, np.r_[np.full(6, np.log(m0 / 2.)), np.zeros(6)], method='L-BFGS-B').x; S, K = np.exp(x[:6]), np.exp(x[6:]); return [(g, float(S[i]), float(max(K[i], 1.)), int(n[i])) for i, g in enumerate(GROUPS)]

def centroid(W, L, lib_lam): return float((W @ (n_air(np.where(L > 100., L, lib_lam)) * MAS)) / W.sum())
mad = lambda a: 1.4826 * float(np.median(np.abs(a - np.median(a)))) if len(a) else np.nan

def main():
    p = argparse.ArgumentParser(); p.add_argument('camera'); p.add_argument('outdir'); p.add_argument('bands'); p.add_argument('--field', type=float, nargs=3, default=[150.1, 2.2, 0.7]); p.add_argument('--snr', type=float, default=5.); a = p.parse_args()
    provenance.begin(a); os.umask(0o027); os.makedirs(a.outdir, exist_ok=True); from scipy.spatial import cKDTree; from legacypipe.forward.gaia_xpsed import XpTable, bins_file as xpfile
    C = sample(*a.field, a.snr); R = repeats(*a.field, a.snr); print('%d targets with several spectra' % len(R)); print('spectra: ' + ', '.join('%d %s' % (len(v), c) for c, v in C.items()), flush=True); st = C['STAR']; X = XpTable([s[4] for s in st], [s[5] for s in st]); import fitsio
    xg = fitsio.read(next(os.path.join(sed.os.environ['FORWARD_DATA_DIR'], 'gaia', 'xpsed', 'xpsed-%05d.fits' % q) for q in X.pixels if q not in X.missing), ext='WAVELENGTH').astype(float)
    for b in a.bands:
        lf = fppaths.static('lsst' if a.camera == 'lsstcam' else 'decam', 'starlib', 'starlib-%s%s.fits' % ('lsst-' if a.camera == 'lsstcam' else '', b)); lib = fpio.read_starlib(lf); w, t = passband(a.camera, b); m = t > 0
        out = os.path.join(a.outdir, os.path.basename(lf).replace('starlib', 'specbins')); lo, hi = max(np.flatnonzero(m)[0] - 1, 0), np.flatnonzero(m)[-1] + 2
        def write(E, tilt=0., nref=0., G=(('main/dark', 0., 1., 0),)):
            fpio.write_table(out, 'PASSBAND', dict(WAVE=w[lo:hi], THROUGHPUT=t[lo:hi]), dict(WAVE='nm'), dict(WAVE='wavelength', THROUGHPUT='throughput (relative)'), header=dict(BAND=(b, 'filter'), CAMERA=a.camera), clobber=True)
            fpio.write_table(out, 'BIN_EDGES', dict(EDGE=lib['edges']), dict(EDGE='nm'), dict(EDGE='edges of the wavelength bins, those of the star library'))
            fpio.write_table(out, 'ERRORS', dict(CLASS=np.array([e[0] for e in E]), SIG0=np.array([e[1] for e in E]), OFFSET=np.array([e[2] for e in E]), NSRC=np.array([e[3] for e in E])), dict(SIG0='mas', OFFSET='mas'),
                             dict(CLASS='class of the source', SIG0='per tan z: real scatter of the refraction centroid, spectrum - color SED', OFFSET='per tan z: median of spectrum - color SED (information)', NSRC='spectra compared'),
                             header=dict(KIND=('desi', 'the spectra this was made with'), TILT=(float(tilt), '[1/mas] slope of the correction of their flux: exp(TILT (N - NREF))'), NREF=(float(nref), '[mas] N = (n - 1) in mas')),
                             comments=['Refraction centroid: sum of W n(lambda) over the wavelength bins, for 1013.25 hPa and 15 C. Used by legacypipe.forward.sed.'])
            fpio.write_table(out, 'SPECERR', dict(GROUP=np.array([g[0] for g in G]), SYST=np.array([g[1] for g in G]), SCALE=np.array([g[2] for g in G]), NPAIR=np.array([g[3] for g in G])), dict(SYST='mas'), dict(GROUP='group of spectra', SYST='per tan z: error of the refraction centroid beyond the formal one',
                             SCALE='factor on the formal error', NPAIR='pairs of spectra of the same source with one of this group'), comments=['Variance of the refraction centroid of a spectrum = SYST^2 + (SCALE x formal error)^2.'])
        write([('GALAXY', 1., 0., 0)]); sb = sed.SpecBins(out); nx = n_air(w[m]) * MAS; pq = t[m] * w[m] * np.gradient(w[m]); nref = float((pq @ nx) / pq.sum()); var = float((pq @ (nx - nref) ** 2) / pq.sum()); sb.kind, sb.nref = 'desi', nref; kd = cKDTree(np.c_[lib['gr'], lib['rz']]); E = []
        def compare(s):
            """(spectrum - color SED, error, filled share) of the refraction centroid"""
            i = kd.query([s[1], s[2]], k=5)[1]; W0 = lib['W'][i].mean(0); L0 = (lib['W'][i] * lib['L'][i]).sum(0) / np.maximum(lib['W'][i].sum(0), 1e-30); r = sb.integrate(s[0]); ok = r['cover'] >= .5; big = sb.err; sb.err = {'GALAXY': 1e6}
            (W, L), wt = sb.blend((W0, L0), r, s[0].cls); sb.err = big
            if wt == 0: return np.nan, np.nan, 1.
            q = sb.specerr.get(s[0].group, (0., 1.)); return centroid(W, L, 600.) - centroid(W0, L0, 600.), np.sqrt(q[0] ** 2 + q[1] ** 2 * np.sum((r['r'] * (r['n'] - centroid(W, L, 600.))) ** 2 * r['v']) / max((r['W'] * ok).sum(), 1e-30) ** 2), W[~ok].sum() / W.sum()
        for _ in range(3):                                                # tilt of the DESI spectra
            D = np.array([compare(s)[:2] for s in C['STAR']]); D = D[np.isfinite(D).all(1)]; g = D[:, 1] <= np.percentile(D[:, 1], 50); off = float(np.median(D[g, 0])); sb.tilt -= off / var
        print('%s %s: tilt of the DESI spectra %.5f per mas (%.1f%% over the rms width of the filter)' % (a.camera, b, sb.tilt, 100. * sb.tilt * np.sqrt(var)), flush=True)
        G = fit_errors(sb, R); sb.specerr = dict((g[0], (g[1], g[2])) for g in G); print('   real errors of the spectra (SYST, SCALE, pairs): ' + '; '.join('%s %.1f, %.1f (%d)' % g for g in G), flush=True)
        # DESI against Gaia spectra of the same stars
        dx = []
        for s in st:
            q = X.get(s[3])
            if q is None: continue
            x = sed.SpectrumSED(('gaia', s[3]), 'gaia', 'STAR', xg[0], xg[1] - xg[0], q[0], q[1]); A, B = compare(s), compare((x,) + s[1:])
            if np.isfinite(A[0] + B[0]): dx.append((A[0] - B[0], np.hypot(A[1], B[1]), B[1]))
        dx = np.array(dx) if dx else np.zeros((0, 3)); g = dx[:, 2] < np.percentile(dx[:, 2], 50) if len(dx) else np.zeros(0, bool)
        print('%s %s: DESI - Gaia spectra of %d stars [mas per tan z]: median %.2f, scatter %.2f, errors %.2f' % (a.camera, b, g.sum(), np.median(dx[g, 0]) if g.any() else np.nan, mad(dx[g, 0]) if g.any() else np.nan, np.median(dx[g, 1]) if g.any() else np.nan), flush=True)
        for c in ('STAR', 'GALAXY', 'QSO'):
            D = np.array([compare(s) for s in C[c]]); D = D[np.isfinite(D[:, 0]) & np.isfinite(D[:, 1])] if len(D) else D
            if len(D) < 10: print('   %s: too few' % c); continue
            k = D[:, 1] <= np.percentile(D[:, 1], 50); sg = np.sqrt(max(mad(D[k, 0]) ** 2 - np.median(D[k, 1]) ** 2  , 0.01)); E.append((c, sg, np.median(D[k, 0]), int(k.sum())))
            print('   %-6s %4d spectra: spectrum - color SED: median %.2f, scatter %.2f, error of the spectra %.2f -> SIG0 %.2f; share of the light not covered %.2f' % (c, k.sum(), np.median(D[k, 0]), mad(D[k, 0]), np.median(D[k, 1]), sg, np.median(D[k, 2])), flush=True)
        write(E, sb.tilt, sb.nref, G); provenance.stamp(out)

if __name__ == '__main__': main()
