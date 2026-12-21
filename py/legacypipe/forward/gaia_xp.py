"""Gaia BP/RP (XP) mean spectra of Gaia DR4, read in place from the Parquet files as delivered by ESA.

Files.  $FORWARD_GAIA_DIR/parquet/Spectroscopy/XpContinuousMeanSpectrum/ (or $FORWARD_GAIA_XP_DIR) holds
  data/region=<r>/sector_<s>/XpContinuousMeanSpectrum_<r>_<s>_<n>.parquet     139,567 files, 13,333 sources each
  _MD5SUM.txt                                                                 list of the files (ESA)
One row per source, rows of a file and the files themselves in increasing source_id.  Columns used here:
  source_id                        int64
  bp_coefficients                  51 x float64   coefficients of the BP spectrum on the DR4 basis (cubic B-splines)
  bp_coefficient_errors            51 x float32
  bp_coefficient_correlations      1275 x float32 (off-diagonal elements of the correlation matrix, packed as in the Gaia archive)
  bp_standard_deviation, bp_chi_squared, bp_n_relevant_bases, bp_n_parameters (51)
  rp_...                           the same for RP, with 55 coefficients and 1485 correlations
  spec_proc_flag                   int32
A source can lack BP or RP (the lists are null): its coefficients are NaN here.  The coefficients are in Gaia's internal
system; the conversion to flux versus wavelength needs the calibration that ships with GaiaXPy (>= 3.0 for DR4).

Index.  $FORWARD_GAIA_DIR/index/XpContinuousMeanSpectrum-index.ecsv (or $FORWARD_GAIA_XP_INDEX), written by `index` below:
one row per file, in increasing source_id: file (path below the directory above), source_id_first, source_id_last, nrows.
A source is in the file whose range holds its source_id; the ranges do not overlap.

Sampled spectra (what `sample` writes, and XpStore.sampled returns): FITS, readable without this code:
  HDU 1  SPECTRA     binary table, one row per source: SOURCE_ID (int64); FLUX, FLUX_ERROR (float32 arrays, one value per
                     wavelength) in W m-2 nm-1 at the top of the atmosphere; HAS_BP, HAS_RP (logical); BP_STD, RP_STD
                     (float32: standard deviation of Gaia's fit of each coefficient set)
  HDU 2  WAVELENGTH  image, float32: the wavelengths in nm (vacuum), the same for every row
  header keys of HDU 1: GAIADR; ERRKIND (diagonal: the coefficient correlations were set to zero, which leaves the flux
  unchanged but its error wrong by -20% to +40% depending on the wavelength; full: the correlation matrices were read); XPBASIS, XPTRUNC
  (options given to GaiaXPy)

usage (needs pyarrow; `sample` and XpStore.sampled need GaiaXPy; --cone needs healpy and the catalog in $FORWARD_GAIA_DIR/healpix):
  python -m legacypipe.forward.gaia_xp index [--threads 32] [--xp-dir DIR] [--out FILE]
  python -m legacypipe.forward.gaia_xp sample OUT.fits (--ids FILE | --cone RA DEC RADIUS [--gmax G]) [--step 2] [--full-errors] [--threads 8]
      --ids FILE: text file of source_id, one per line, or a FITS table with a column source_id or SOURCE_ID
      --cone: every catalog source within RADIUS [deg] of RA, DEC [deg] (brighter than G if --gmax is given)"""
import os, sys, time, numpy as np
from multiprocessing.pool import ThreadPool

NBP, NRP = 51, 55
SCALARS = ('bp_standard_deviation', 'rp_standard_deviation', 'bp_chi_squared', 'rp_chi_squared', 'bp_n_relevant_bases', 'rp_n_relevant_bases',
           'bp_n_parameters', 'rp_n_parameters', 'bp_degrees_of_freedom', 'rp_degrees_of_freedom', 'spec_proc_flag')
DEFAULT_WAVE = np.arange(336., 1021., 2.)               # [nm]

def xp_dir():
    d = os.environ.get('FORWARD_GAIA_XP_DIR', '').strip()
    if d: return d.rstrip('/')
    g = os.environ.get('FORWARD_GAIA_DIR', '').strip()
    if not g: raise RuntimeError('set FORWARD_GAIA_DIR (the Gaia release directory) or FORWARD_GAIA_XP_DIR')
    return os.path.join(g.rstrip('/'), 'parquet', 'Spectroscopy', 'XpContinuousMeanSpectrum')

def index_file():
    f = os.environ.get('FORWARD_GAIA_XP_INDEX', '').strip()
    if f: return f
    g = os.environ.get('FORWARD_GAIA_DIR', '').strip()
    if not g: raise RuntimeError('set FORWARD_GAIA_DIR (the Gaia release directory) or FORWARD_GAIA_XP_INDEX')
    return os.path.join(g.rstrip('/'), 'index', 'XpContinuousMeanSpectrum-index.ecsv')

def _fixed(col, width, dtype):
    """A Parquet list column as an (n, width) array; NaN rows where the list is null or has another length."""
    import pyarrow as pa, pyarrow.compute as pc
    a = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col; n = len(a); out = np.full((n, width), np.nan, dtype)
    if n == 0: return out
    ok = np.asarray(pc.fill_null(pc.equal(pc.list_value_length(a), width), False))
    if ok.all(): out[:] = np.asarray(a.flatten()).reshape(n, width)
    elif ok.any(): out[ok] = np.asarray(a.filter(pa.array(ok)).flatten()).reshape(int(ok.sum()), width)
    return out

class XpStore:
    """The XP spectra of one Gaia release on disk.  S = XpStore(); c = S.read(source_ids); s = S.sampled(source_ids)."""
    def __init__(self, root=None, index=None):
        self.root = (root or xp_dir()).rstrip('/'); fn = index or index_file()
        if not os.path.exists(fn): raise RuntimeError('no index of the XP files at %s: python -m legacypipe.forward.gaia_xp index' % fn)
        files, first, last, nrows, self.meta = _read_index(fn)
        self.files = files; self.first = first; self.last = last; self.nrows = nrows; self.index = fn
        if len(first) > 1 and not (np.all(np.diff(first) > 0) and np.all(first[1:] > last[:-1])): raise RuntimeError('index %s: the files overlap in source_id' % fn)

    def locate(self, source_ids):
        """Row of the index (the file) that can hold each source_id; -1 where no file's range holds it."""
        s = np.asarray(source_ids, np.int64); j = np.searchsorted(self.first, s, side='right') - 1
        j[(j < 0) | (s > self.last[np.clip(j, 0, None)])] = -1
        return j

    def _one(self, arg):
        j, ids, corr, scal = arg; import pyarrow.parquet as pq
        pf = pq.ParquetFile(os.path.join(self.root, self.files[j])); sid = pf.read(columns=['source_id']).column(0).to_numpy()
        k = np.clip(np.searchsorted(sid, ids), 0, len(sid) - 1); hit = sid[k] == ids
        if not np.all(np.diff(sid) > 0):                                      # not expected: rows out of order
            o = np.argsort(sid, kind='stable'); kk = np.clip(np.searchsorted(sid[o], ids), 0, len(sid) - 1); hit = sid[o][kk] == ids; k = o[kk]
        r = dict(hit=hit)
        if not hit.any(): return r
        cols = ['bp_coefficients', 'rp_coefficients', 'bp_coefficient_errors', 'rp_coefficient_errors'] + list(scal) + (['bp_coefficient_correlations', 'rp_coefficient_correlations'] if corr else [])
        T = pf.read(columns=cols).take(k[hit])
        r['bp_coefficients'] = _fixed(T['bp_coefficients'], NBP, np.float64); r['rp_coefficients'] = _fixed(T['rp_coefficients'], NRP, np.float64)
        r['bp_coefficient_errors'] = _fixed(T['bp_coefficient_errors'], NBP, np.float32); r['rp_coefficient_errors'] = _fixed(T['rp_coefficient_errors'], NRP, np.float32)
        if corr:
            r['bp_coefficient_correlations'] = _fixed(T['bp_coefficient_correlations'], NBP * (NBP - 1) // 2, np.float32)
            r['rp_coefficient_correlations'] = _fixed(T['rp_coefficient_correlations'], NRP * (NRP - 1) // 2, np.float32)
        for c in scal: r[c] = T[c].to_numpy(zero_copy_only=False)
        return r

    def read(self, source_ids, correlations=False, scalars=SCALARS, threads=8):
        """Coefficients of the sources, in the order given.  Returns a dict of arrays with one row per source_id:
        found (the source has a row), has_bp, has_rp, bp_coefficients (n, 51), rp_coefficients (n, 55), their errors, the
        scalar columns, with correlations=True the two packed correlation arrays, and nfiles (files read).  Rows not found,
        and the band a source lacks, are NaN (integer columns: -1)."""
        s = np.asarray(source_ids, np.int64).ravel(); n = len(s); j = self.locate(s)
        out = dict(source_id=s, found=np.zeros(n, bool), bp_coefficients=np.full((n, NBP), np.nan), rp_coefficients=np.full((n, NRP), np.nan),
                   bp_coefficient_errors=np.full((n, NBP), np.nan, np.float32), rp_coefficient_errors=np.full((n, NRP), np.nan, np.float32))
        if correlations:
            out['bp_coefficient_correlations'] = np.full((n, NBP * (NBP - 1) // 2), np.nan, np.float32); out['rp_coefficient_correlations'] = np.full((n, NRP * (NRP - 1) // 2), np.nan, np.float32)
        ints = [c for c in scalars if '_n_' in c or 'degrees' in c or c == 'spec_proc_flag']
        for c in scalars: out[c] = np.full(n, -1, np.int32) if c in ints else np.full(n, np.nan, np.float32)
        uj = np.unique(j[j >= 0]); jobs = []
        for f in uj:
            w = np.flatnonzero(j == f); o = np.argsort(s[w], kind='stable'); jobs.append((int(f), s[w][o], correlations, tuple(scalars), w[o]))
        def run(a): return a[4], self._one(a[:4])
        if len(jobs) > 1 and threads > 1:
            with ThreadPool(min(threads, len(jobs))) as tp: res = tp.map(run, jobs)
        else: res = [run(a) for a in jobs]
        for w, r in res:
            h = r['hit']; out['found'][w[h]] = True
            for c, v in r.items():
                if c == 'hit': continue
                if v.dtype.kind == 'f' and out[c].dtype.kind == 'i': v = np.where(np.isfinite(v), v, -1)
                out[c][w[h]] = v
        out['has_bp'] = out['found'] & np.isfinite(out['bp_coefficients'][:, 0]); out['has_rp'] = out['found'] & np.isfinite(out['rp_coefficients'][:, 0]); out['nfiles'] = len(uj)
        return out

    def dataframe(self, source_ids, correlations=False, threads=8):
        """(DataFrame for GaiaXPy, dict of XpStore.read) for the sources: one DataFrame row per distinct source that has
        both bands.  Without correlations the correlation columns are zeros (the calibrated flux does not depend on them)."""
        import pandas as pd
        c = self.read(source_ids, correlations=correlations, scalars=('bp_standard_deviation', 'rp_standard_deviation', 'bp_n_parameters', 'rp_n_parameters', 'bp_n_relevant_bases', 'rp_n_relevant_bases'), threads=threads)
        g = np.flatnonzero(c['has_bp'] & c['has_rp']); g1 = g[np.unique(c['source_id'][g], return_index=True)[1]] if len(g) else g
        df = pd.DataFrame({k: c[k][g1] for k in ('source_id', 'bp_n_parameters', 'rp_n_parameters', 'bp_standard_deviation', 'rp_standard_deviation', 'bp_n_relevant_bases', 'rp_n_relevant_bases')})
        for b, m in (('bp', NBP), ('rp', NRP)):
            df[b + '_coefficients'] = list(c[b + '_coefficients'][g1]); df[b + '_coefficient_errors'] = list(c[b + '_coefficient_errors'][g1])
            df[b + '_coefficient_correlations'] = list(c[b + '_coefficient_correlations'][g1]) if correlations else [np.zeros(m * (m - 1) // 2, np.float32)] * len(g1)
        return df, c

    def sampled(self, source_ids, wave=None, full_errors=False, truncation=False, basis_type='basic', threads=8, chunk=20000):
        """Flux-calibrated spectra of the sources, in the order given, from GaiaXPy's external calibration.  Returns a dict:
        source_id, wave [nm] (default 336 to 1020 in steps of 2), flux and flux_error (n, len(wave)) [W m-2 nm-1], found,
        has_bp, has_rp, bp_standard_deviation, rp_standard_deviation, error_kind.  Rows are NaN where the source has no XP
        spectrum or lacks one of the two bands.  full_errors=True reads the correlation matrices (nine times the bytes); the
        flux is the same without them, and its error is then computed with uncorrelated coefficients (off by -20% to +40%)."""
        import warnings
        from gaiaxpy import calibrate
        wave = DEFAULT_WAVE if wave is None else np.asarray(wave, float); s = np.asarray(source_ids, np.int64).ravel(); n = len(s)
        flux = np.full((n, len(wave)), np.nan, np.float32); err = np.full((n, len(wave)), np.nan, np.float32)
        keep = {k: [] for k in ('found', 'has_bp', 'has_rp', 'bp_standard_deviation', 'rp_standard_deviation')}; nfiles = 0
        for i0 in range(0, n, chunk):
            df, c = self.dataframe(s[i0:i0 + chunk], correlations=full_errors, threads=threads)
            for k in keep: keep[k].append(c[k])
            nfiles += c['nfiles']; g = np.flatnonzero(c['has_bp'] & c['has_rp'])
            if len(g) == 0: continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); cal, samp = calibrate(df, sampling=wave, truncation=truncation, basis_type=basis_type, save_file=False, disable_info=True)
            cs = np.asarray(cal['source_id'].values, np.int64); o = np.argsort(cs); kk = o[np.clip(np.searchsorted(cs[o], c['source_id'][g]), 0, len(cs) - 1)]; ok = cs[kk] == c['source_id'][g]
            flux[i0 + g[ok]] = np.vstack(cal['flux'].values)[kk[ok]]; err[i0 + g[ok]] = np.vstack(cal['flux_error'].values)[kk[ok]]
        out = {k: np.concatenate(v) if v else np.zeros(0, bool) for k, v in keep.items()}
        out.update(source_id=s, wave=wave, flux=flux, flux_error=err, error_kind='full' if full_errors else 'diagonal', truncation=bool(truncation), basis_type=basis_type, nfiles=nfiles)
        return out

def write_sampled(fn, S, release=None):
    """Write the result of XpStore.sampled as the FITS file described at the top."""
    import fitsio
    from legacypipe.forward import fppaths
    rel = release or fppaths.gaia_release(); n = len(S['source_id'])
    d = np.zeros(n, dtype=[('SOURCE_ID', 'i8'), ('FLUX', 'f4', (len(S['wave']),)), ('FLUX_ERROR', 'f4', (len(S['wave']),)), ('HAS_BP', '?'), ('HAS_RP', '?'), ('BP_STD', 'f4'), ('RP_STD', 'f4')])
    d['SOURCE_ID'] = S['source_id']; d['FLUX'] = S['flux']; d['FLUX_ERROR'] = S['flux_error']; d['HAS_BP'] = S['has_bp']; d['HAS_RP'] = S['has_rp']; d['BP_STD'] = S['bp_standard_deviation']; d['RP_STD'] = S['rp_standard_deviation']
    hdr = [dict(name='GAIADR', value=rel, comment='Gaia release of the spectra'), dict(name='ERRKIND', value=S['error_kind'], comment='diagonal: coefficient correlations set to 0'),
           dict(name='XPBASIS', value=S['basis_type'], comment='GaiaXPy basis_type'), dict(name='XPTRUNC', value=bool(S['truncation']), comment='GaiaXPy truncation'),
           dict(name='NWAVE', value=len(S['wave']), comment='samples per spectrum: HDU WAVELENGTH'), dict(name='COMMENT', value='FLUX, FLUX_ERROR: W m-2 nm-1 at the wavelengths [nm] of HDU WAVELENGTH; NaN: no spectrum')]
    tmp = fn + '.part'
    if os.path.exists(tmp): os.remove(tmp)
    fitsio.write(tmp, d, extname='SPECTRA', units=['', 'W m-2 nm-1', 'W m-2 nm-1', '', '', '', ''], header=hdr, clobber=True)
    fitsio.write(tmp, np.asarray(S['wave'], np.float32), extname='WAVELENGTH', header=[dict(name='BUNIT', value='nm', comment='vacuum wavelength of each sample')])
    os.replace(tmp, fn)

def read_sampled(fn):
    """(source_id, wave [nm], flux, flux_error [W m-2 nm-1], header) of a file of write_sampled."""
    import fitsio
    with fitsio.FITS(fn) as F: d = F['SPECTRA'].read(); h = F['SPECTRA'].read_header(); w = F['WAVELENGTH'].read()
    return d['SOURCE_ID'], w.astype(float), d['FLUX'], d['FLUX_ERROR'], h

def _read_index(fn):
    files, a, b, n, meta = [], [], [], [], {}
    with open(fn) as f:
        head = False
        for l in f:
            if l.startswith('#'):
                if 'xp_index:' in l: meta['xp_index'] = l.split('xp_index:', 1)[1].strip()
                continue
            if not head: head = True; continue                       # the line of column names
            p = l.split()
            if len(p) == 4: files.append(p[0]); a.append(int(p[1])); b.append(int(p[2])); n.append(int(p[3]))
    return np.array(files), np.array(a, np.int64), np.array(b, np.int64), np.array(n, np.int64), meta

def build_index(root, out, threads=32):
    """Index of the Parquet files (source_id range of each, from the file footers).  The list of files is ESA's _MD5SUM.txt;
    files not on disk yet are left out and counted in the header."""
    import pyarrow.parquet as pq
    L = [l.split()[-1].lstrip('*') for l in open(os.path.join(root, '_MD5SUM.txt')) if l.strip()]; L = [x[2:] if x.startswith('./') else x for x in L]; L = [x for x in L if x.endswith('.parquet')]
    def foot(rel):
        fn = os.path.join(root, rel)
        if not os.path.exists(fn): return None
        md = pq.read_metadata(fn); lo, hi = [], []
        for g in range(md.num_row_groups):
            rg = md.row_group(g); c = [rg.column(i) for i in range(rg.num_columns) if rg.column(i).path_in_schema == 'source_id'][0]; st = c.statistics
            if st is None or not st.has_min_max: lo = None; break
            lo.append(st.min); hi.append(st.max)
        if lo is None: s = pq.ParquetFile(fn).read(columns=['source_id']).column(0).to_numpy(); lo, hi = [s.min()], [s.max()]
        return rel, int(min(lo)), int(max(hi)), int(md.num_rows)
    t0 = time.time()
    with ThreadPool(threads) as tp: R = tp.map(foot, L, chunksize=64)
    miss = sum(r is None for r in R); R = sorted([r for r in R if r is not None], key=lambda r: r[1])
    a = np.array([r[1] for r in R], np.int64); b = np.array([r[2] for r in R], np.int64); disjoint = bool(len(R) < 2 or (np.all(np.diff(a) > 0) and np.all(a[1:] > b[:-1])))
    wd = max(len(r[0]) for r in R) if R else 4; os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out + '.part', 'w') as f:
        f.write('# %%ECSV 1.0\n# ---\n# datatype:\n# - {name: file, datatype: string, description: path below the XpContinuousMeanSpectrum directory}\n'
                '# - {name: source_id_first, datatype: int64, description: smallest source_id of the file}\n# - {name: source_id_last, datatype: int64, description: largest source_id of the file}\n'
                '# - {name: nrows, datatype: int64, description: sources in the file}\n# meta: !!omap\n'
                '# - {xp_index: "files %d of %d listed by ESA, sources %d, ranges disjoint %s, written %s"}\n'
                '# - {comments: ["Gaia XP mean spectra (XpContinuousMeanSpectrum): source_id range of each Parquet file, rows in increasing source_id", "a source is in the file with source_id_first <= source_id <= source_id_last (legacypipe.forward.gaia_xp)"]}\n# schema: astropy-2.0\n'
                % (len(R), len(L), sum(r[3] for r in R), str(disjoint).lower(), time.strftime('%Y-%m-%d')))
        f.write('%-*s %19s %19s %6s\n' % (wd, 'file', 'source_id_first', 'source_id_last', 'nrows'))
        for r in R: f.write('%-*s %19d %19d %6d\n' % (wd, r[0], r[1], r[2], r[3]))
    os.replace(out + '.part', out)
    print('index: %d of %d files (%d not on disk), %d sources, ranges disjoint: %s, %.0f s -> %s' % (len(R), len(L), miss, sum(r[3] for r in R), disjoint, time.time() - t0, out), flush=True)
    return len(R), miss, disjoint

def cone_ids(ra, dec, radius, gmax=None):
    """source_id of the catalog sources ($FORWARD_GAIA_DIR/healpix) within radius [deg] of ra, dec [deg]."""
    import healpy as hp, fitsio
    from legacypipe.forward import fppaths
    v0 = hp.ang2vec(ra, dec, lonlat=True); out = []
    for p in hp.query_disc(32, v0, np.deg2rad(radius), inclusive=True, nest=True):
        G = fitsio.read(fppaths.gaia_healpix(int(p)), columns=['SOURCE_ID', 'RA', 'DEC', 'PHOT_G_MEAN_MAG'])
        ok = hp.ang2vec(G['RA'], G['DEC'], lonlat=True) @ v0 >= np.cos(np.deg2rad(radius))
        if gmax is not None: ok &= (G['PHOT_G_MEAN_MAG'] > 0) & (G['PHOT_G_MEAN_MAG'] < gmax)
        out.append(G['SOURCE_ID'][ok])
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)

def _ids_of(fn):
    if fn.lower().endswith(('.fits', '.fits.gz', '.fits.fz')):
        import fitsio
        F = fitsio.FITS(fn); ext = [e for e in F if e.get_exttype() == 'BINARY_TBL'][0]; c = [n for n in ext.get_colnames() if n.lower() == 'source_id'][0]; return ext.read(columns=[c])[c].astype(np.int64)
    return np.array([int(l.split()[0]) for l in open(fn) if l.strip() and not l.startswith('#')], np.int64)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Gaia XP spectra: index of the Parquet files; sampled spectra of a list of sources')
    sp = p.add_subparsers(dest='cmd', required=True)
    q = sp.add_parser('index'); q.add_argument('--threads', type=int, default=32); q.add_argument('--xp-dir'); q.add_argument('--out')
    q = sp.add_parser('sample'); q.add_argument('out'); q.add_argument('--ids'); q.add_argument('--cone', nargs=3, type=float, metavar=('RA', 'DEC', 'RADIUS')); q.add_argument('--gmax', type=float)
    q.add_argument('--step', type=float, default=2., help='[nm] sampling of 336 to 1020 nm'); q.add_argument('--full-errors', action='store_true'); q.add_argument('--truncation', action='store_true'); q.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    if a.cmd == 'index':
        root = a.xp_dir or xp_dir(); out = a.out or index_file().replace('/dvs_ro/cfs/', '/global/cfs/'); build_index(root, out, a.threads)
    else:
        if (a.ids is None) == (a.cone is None): sys.exit('give --ids FILE or --cone RA DEC RADIUS')
        ids = _ids_of(a.ids) if a.ids else cone_ids(a.cone[0], a.cone[1], a.cone[2], a.gmax); t0 = time.time()
        S = XpStore().sampled(ids, wave=np.arange(336., 1020. + 0.5 * a.step, a.step), full_errors=a.full_errors, truncation=a.truncation, threads=a.threads); write_sampled(a.out, S)
        print('%d sources, %d with an XP row, %d with both bands; %d files read, %.0f s -> %s' % (len(ids), S['found'].sum(), (S['has_bp'] & S['has_rp']).sum(), S['nfiles'], time.time() - t0, a.out))
