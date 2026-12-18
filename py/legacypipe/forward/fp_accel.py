"""Accumulate-and-solve step of the focal-plane PSF fit on CPU or GPU: prototype and benchmark.

The step: for the small-scale PSF map p (NT field terms x NP grid nodes) solve the normal equations
    [ sum_s (ft_s ft_s^T) (x) G_s  +  regularization ] p  =  sum_s ft_s (x) b_s ,
    G_s = f_s^2 A_s^T W_s A_s ,   b_s = f_s A_s^T W_s r_s ,
with A_s the sparse operator of star s (pixels x nodes), W_s its pixel weights, f_s its flux, r_s its residual from
the analytic profile and ft_s its field-polynomial terms.  fp_psf6.py builds the matrix with one dense NP x NP product
per star in 32 processes; that is limited by memory traffic.  Here the same matrix is built in batches of stars:
  1. each star's operator as a small dense block (only the pixels the map touches), weighted;
  2. G for the batch by batched matrix product;
  3. one matrix product adds the batch to the NT(NT+1)/2 distinct blocks of the normal matrix (it is symmetric in
     the field terms);
  4. the blocks are laid out, the regularization added, and the system solved by Cholesky factorization.
Two forms of step 3 (--mode):
  band (default): each star's G has only a few percent of its elements non-zero, because a pixel touches only
     nodes close to each other.  Only node pairs closer than that reach are kept, so the accumulated array is
     NP x (number of neighbor offsets) per block, a few percent of the dense one.  On the CPU with SciPy, G itself is
     made by a sparse product; on a GPU by the dense batched product followed by a gather of the kept elements.
  dense: every element of every block (the first version of this prototype).
The same code runs with NumPy (CPU; always available: the fallback), PyTorch on CPU, an NVIDIA GPU (cuda) or an
Apple GPU (mps), or CuPy on an NVIDIA GPU (CuPy is already in the legacypipe container).  Apple GPUs have no double precision: there the products are made in single precision and the
factorization is done in double precision on the CPU (--solve cpu, automatic for mps).

Input: a file written by  fp_psf6.py --dump-normal FILE.npz  (arrays described in read_dump), or a subset of one
written by --write-subset.  Output: timings per phase, and the difference of the solution from the reference
solution in the file (fp_psf6.py's own) and, with --compare, from the NumPy double-precision solution.

usage:  python fp_accel.py FILE.npz [--backend numpy|torch|cupy] [--device cpu|cuda|mps] [--dtype float64|float32]
                                   [--mode band|dense] [--solve same|cpu] [--batch 64] [--nstars N] [--nterms T]
                                   [--threads K] [--procs P] [--compare]
        python fp_accel.py FILE.npz --write-subset OUT.npz --nstars 300 --nterms 6
"""
import argparse, time, sys
import numpy as np


def read_dump(fn, nstars=None, nterms=None):
    """Arrays of the file.  a_row, a_col, a_val: the operators of all stars as (pixel, node, value) triplets, star s
    owning elements a_start[s]:a_start[s+1]; w, r (stars, pixels): pixel weights [1/nanomaggy^2] and residuals
    [nanomaggy]; f (stars): fluxes [nanomaggy]; ft (stars, NT): field terms; reg (NP, NP) or its triplets:
    smoothness matrix; lt (NT): its weight per term; ridge_abs (NT, NP): prior ridge per node; outside (NP): nodes
    beyond the map radius; u (NP): flux-constraint vector; p_ref: solution of fp_psf6.py; t_ref: its accumulate,
    assemble, solve times [s]; meta: expnum, NT, NP, NG, pixels per stamp, processes used for accumulation and in
    total, stars."""
    Z = np.load(fn)
    D = {k: Z[k] for k in Z.files}
    if 'reg' not in D:
        m = D['meta']; R = np.zeros((int(m[2]), int(m[2]))); R[D['reg_row'], D['reg_col']] = D['reg_val']; D['reg'] = R
    ns = len(D['f']); nt = D['ft'].shape[1]
    nstars = min(nstars or ns, ns); nterms = min(nterms or nt, nt)
    D['full'] = (nstars == ns and nterms == nt)
    e = int(D['a_start'][nstars])
    D.update(a_row=D['a_row'][:e], a_col=D['a_col'][:e], a_val=D['a_val'][:e], a_start=D['a_start'][:nstars + 1],
             w=D['w'][:nstars], r=D['r'][:nstars], f=D['f'][:nstars], ft=D['ft'][:nstars, :nterms],
             lt=D['lt'][:nterms], ridge_abs=D['ridge_abs'][:nterms])
    return D


def write_subset(D, fn):
    rr, cc = np.nonzero(D['reg'])
    out = {k: D[k] for k in ('a_row', 'a_col', 'a_start', 'f', 'ft', 'lt', 'ridge_abs', 'outside', 'u', 'meta', 't_ref')}
    out.update(a_val=D['a_val'].astype(np.float32), w=D['w'].astype(np.float32), r=D['r'].astype(np.float32),
               reg_row=rr.astype(np.int32), reg_col=cc.astype(np.int32), reg_val=D['reg'][rr, cc], p_ref=np.zeros(0), tot=np.zeros(0))
    np.savez_compressed(fn, **out)


class NP_:
    """NumPy backend (CPU, double or single precision)."""
    name = 'numpy'
    def __init__(self, dtype): self.dt = np.dtype(dtype)
    def zeros(self, shape): return np.zeros(shape, self.dt)
    def asarray(self, x): return np.ascontiguousarray(x, self.dt)
    def index(self, x): return np.asarray(x)
    def bmm_tn(self, a, b): return np.matmul(a.transpose(0, 2, 1), b)          # a^T b per batch element
    def take(self, x, idx): return x[:, idx]
    def addmm(self, H, a, b):
        """H += a^T b in place, without a temporary the size of H: BLAS gemm on the transposed (Fortran-ordered) views."""
        try: from scipy.linalg import blas
        except ImportError: blas = None                                          # without SciPy: plain NumPy (slower, same result)
        if blas is not None and H.flags.c_contiguous and a.flags.c_contiguous and b.flags.c_contiguous and H.dtype == a.dtype == b.dtype:
            gemm = blas.dgemm if H.dtype == np.float64 else blas.sgemm
            gemm(1.0, b.T, a.T, beta=1.0, c=H.T, trans_b=1, overwrite_c=1)
        else:
            H += a.T @ b
        return H
    def sync(self): pass
    def to64(self, x): return np.asarray(x, np.float64)
    def to_cpu64(self, x): return np.asarray(x, np.float64)
    def cpu64(self): return NP_('float64')
    single = property(lambda self: self.dt == np.float32)
    def solve(self, M, y):
        try: import scipy.linalg as sla
        except ImportError: return np.linalg.solve(M, y)                         # without SciPy: LU in place of Cholesky
        c = sla.cho_factor(M, lower=True, overwrite_a=True, check_finite=False)
        return sla.cho_solve(c, y, check_finite=False)


def _cupy_cache():
    """CuPy compiles small GPU kernels on first use and keeps them in ~/.cupy.  Where the home directory cannot be
    written (inside the legacypipe container at NERSC), keep them on scratch or in the temporary directory."""
    import os, tempfile
    if 'CUPY_CACHE_DIR' in os.environ: return
    home = os.path.expanduser('~')
    if os.access(home, os.W_OK) and (os.access(os.path.join(home, '.cupy'), os.W_OK) or not os.path.exists(os.path.join(home, '.cupy'))): return
    base = os.environ.get('FORWARD_WORK_DIR') or os.environ.get('SCRATCH') or os.environ.get('PSCRATCH')
    if not (base and os.access(base, os.W_OK)): base = tempfile.gettempdir()
    os.environ['CUPY_CACHE_DIR'] = os.path.join(base, '.cupy', 'kernel_cache')


def _cpu_threads():
    """CPU cores this process may use."""
    import os
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1


class CUPY_:
    """CuPy backend (NVIDIA GPU).  CuPy is in the legacypipe container, so this is the GPU path that needs no extra
    software at NERSC."""
    name = 'cupy'
    def __init__(self, dtype):
        _cupy_cache()
        import cupy
        self.cp = cupy; self.dt = np.dtype(dtype)
    def zeros(self, shape): return self.cp.zeros(shape, self.dt)
    def asarray(self, x): return self.cp.asarray(np.ascontiguousarray(x, self.dt))
    def index(self, x): return self.cp.asarray(np.ascontiguousarray(x, np.int64))
    def bmm_tn(self, a, b): return self.cp.matmul(a.transpose(0, 2, 1), b)
    def take(self, x, idx): return x[:, idx]
    def addmm(self, H, a, b):
        H += a.T @ b
        return H
    def sync(self): self.cp.cuda.Stream.null.synchronize()
    def to64(self, x): return self.cp.asnumpy(x).astype(np.float64)
    def to_cpu64(self, x): return self.cp.asnumpy(x).astype(np.float64)
    def cpu64(self): return NP_('float64')
    single = property(lambda self: self.dt == np.float32)
    def solve(self, M, y):
        from cupyx import lapack
        p = lapack.posv(M, y)                                                    # Cholesky factorization and solve on the GPU
        if not bool(self.cp.isfinite(p).all()): raise np.linalg.LinAlgError('Cholesky factorization failed on the GPU')
        return p


class TORCH_:
    """PyTorch backend: device cpu, cuda (NVIDIA) or mps (Apple)."""
    name = 'torch'
    def __init__(self, dtype, device):
        import torch
        self.t = torch; self.dev = torch.device(device); self.dt = getattr(torch, dtype)
    def zeros(self, shape): return self.t.zeros(shape, dtype=self.dt, device=self.dev)
    def asarray(self, x): return self.t.as_tensor(np.ascontiguousarray(x), dtype=self.dt, device=self.dev)
    def index(self, x): return self.t.as_tensor(np.ascontiguousarray(x), dtype=self.t.long, device=self.dev)
    def bmm_tn(self, a, b): return self.t.bmm(a.transpose(1, 2), b)
    def take(self, x, idx): return x.index_select(1, idx)
    def addmm(self, H, a, b): return H.addmm_(a.t(), b)
    def sync(self):
        if self.dev.type == 'cuda': self.t.cuda.synchronize()
        elif self.dev.type == 'mps': self.t.mps.synchronize()
    def to64(self, x): return x.detach().to('cpu').numpy().astype(np.float64)
    def to_cpu64(self, x): return x.detach().to('cpu').to(self.t.float64)       # device first: an Apple GPU cannot hold float64
    def cpu64(self):
        # PyTorch's own threaded factorization; some environments start PyTorch with one CPU thread
        if self.dev.type != 'cpu' and self.t.get_num_threads() == 1 and _cpu_threads() > 1: self.t.set_num_threads(_cpu_threads())
        return TORCH_('float64', 'cpu')
    single = property(lambda self: self.dt == self.t.float32)
    def solve(self, M, y):
        L = self.t.linalg.cholesky(M)
        return self.t.cholesky_solve(y[:, None], L)[:, 0]


_ACC = {}

def _limit_blas(nthreads):
    """Set the thread count of the OpenBLAS copies loaded in this process (NumPy's and SciPy's), without threadpoolctl.
    Linux only; does nothing elsewhere or when no such library or function is found."""
    import ctypes, os
    try:
        libs = {l.split()[-1] for l in open('/proc/self/maps') if 'openblas' in l.lower() and '.so' in l}
    except OSError:
        return
    for lib in libs:
        try:
            h = ctypes.CDLL(lib)
        except OSError:
            continue
        for name in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads', 'openblas_set_num_threads64_', 'openblas_set_num_threads'):
            if hasattr(h, name):
                getattr(h, name)(int(nthreads)); break


def _acc_call(t):
    """Worker of the multi-process CPU accumulation: runs the closure the parent left in _ACC (inherited by fork), with
    the BLAS threads of this process limited so that the processes together do not use more threads than cores."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        _limit_blas(_ACC['threads']); return _ACC['run'](*t)
    with threadpool_limits(limits=_ACC['threads']): return _ACC['run'](*t)


def solve_normal(D, be, batch=64, solve_on='same', verbose=True, mode='band', procs=1):
    """The whole step with backend be.  Returns (p as float64 NumPy array (NT, NP), dict of timings [s]).
    D: the arrays described in read_dump (p_ref, t_ref, meta, tot are not needed).  procs > 1: the CPU band form with
    SciPy splits the stars over that many processes (fork; each writes its share into shared memory)."""
    ns = len(D['f']); NT = D['ft'].shape[1]; NP = D['reg'].shape[0]; N = NT * NP; NG = int(round(np.sqrt(NP)))
    st = D['a_start']; tm = {}
    t0 = time.time()
    # ---- per-star compressed rows: only pixels with operator elements and non-zero weight carry information
    w = D['w']; sw = np.sqrt(w); f = D['f']
    star_of = np.repeat(np.arange(ns), np.diff(st)); row = D['a_row']
    used = np.zeros(w.shape, bool); used[star_of, row] = True; used &= w > 0
    rank = np.cumsum(used, axis=1) - 1; nmax = int(used.sum(axis=1).max())
    keep = used[star_of, row]
    e_star = star_of[keep]; e_row = rank[star_of, row][keep]; e_col = D['a_col'][keep]
    e_val = (D['a_val'] * (sw * f[:, None])[star_of, row])[keep]                 # f sqrt(w) A
    y = np.zeros((ns, nmax)); y[np.nonzero(used)[0], rank[used]] = (sw * D['r'])[used]      # sqrt(w) r on the same rows
    e_start = np.concatenate([[0], np.cumsum(np.bincount(e_star, minlength=ns))])
    tot = float(np.sum(w * f[:, None] ** 2))
    iu = np.triu_indices(NT); npair = len(iu[0])
    Fp = D['ft'][:, iu[0]] * D['ft'][:, iu[1]]                                    # (stars, pairs)
    sparse = None
    if mode == 'band':
        # reach of one pixel in grid nodes (N and E): the largest spread of the nodes any pixel touches
        key = e_star.astype(np.int64) * nmax + e_row; first = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1])
        jn = e_col // NG; je = e_col % NG
        dN = int((np.maximum.reduceat(jn, first) - np.minimum.reduceat(jn, first)).max()); dE = int((np.maximum.reduceat(je, first) - np.minimum.reduceat(je, first)).max())
        on, oe = np.meshgrid(np.arange(-dN, dN + 1), np.arange(-dE, dE + 1), indexing='ij'); on = on.ravel(); oe = oe.ravel(); nof = len(on)
        ni = np.repeat(np.arange(NP) // NG, nof); ei = np.repeat(np.arange(NP) % NG, nof)
        nj = ni + np.tile(on, NP); ej = ei + np.tile(oe, NP); valid = (nj >= 0) & (nj < NG) & (ej >= 0) & (ej < NG)
        ii = np.repeat(np.arange(NP), nof)[valid]; jj = (nj * NG + ej)[valid]; kk = np.flatnonzero(valid)   # element kk of the band array is node pair (ii, jj)
        ncol = NP * nof
        if be.name == 'numpy':
            try: import scipy.sparse as sparse
            except ImportError: sparse = None
        if sparse is None:
            flat = be.index(ii * NP + jj); kdev = be.index(kk)
    else:
        ncol = NP * NP
    tm['prepare'] = time.time() - t0
    # ---- accumulate
    be.sync(); t0 = time.time()
    def acc_sparse(s_lo, s_hi, H, B):
        """Band-form accumulation of stars [s_lo, s_hi) into H (pairs, band elements) and B (NT, NP), with SciPy."""
        for b0 in range(s_lo, s_hi, batch):
            b1 = min(b0 + batch, s_hi); nb = b1 - b0; sl = slice(e_start[b0], e_start[b1])
            # all G of the batch in one sparse product: block-diagonal operator, columns keyed by (star, node)
            Ab = sparse.csr_matrix((e_val[sl], ((e_star[sl] - b0).astype(np.int64) * nmax + e_row[sl], (e_star[sl] - b0).astype(np.int64) * NP + e_col[sl])), shape=(nb * nmax, nb * NP))
            Gs = (Ab.T @ Ab).tocoo(); bs = Gs.row // NP; gi = Gs.row % NP; gj = Gs.col % NP
            k = gi * nof + (gj // NG - gi // NG + dN) * (2 * dE + 1) + (gj % NG - gi % NG + dE)
            Gp = np.zeros((nb, ncol), be.dt); Gp[bs, k] = Gs.data
            g = np.ascontiguousarray((Ab.T @ y[b0:b1].ravel()).reshape(nb, NP), be.dt)
            be.addmm(H, be.asarray(Fp[b0:b1]), Gp); be.addmm(B, be.asarray(D['ft'][b0:b1]), g)
    procs = max(1, min(int(procs), ns // (4 * batch))) if sparse is not None else 1
    if procs > 1:
        import os, mmap
        from multiprocessing import get_context
        # one share of H per process in anonymous shared memory (zero pages are made by the system as each process
        # first writes them, so nothing is filled or copied by the parent)
        Hs = np.frombuffer(mmap.mmap(-1, procs * npair * ncol * be.dt.itemsize), be.dt).reshape(procs, npair, ncol)
        def run(k, s_lo, s_hi):
            Bk = np.zeros((NT, NP), be.dt); acc_sparse(s_lo, s_hi, Hs[k], Bk); return Bk
        edges = (np.linspace(0, ns, procs + 1) / batch).round().astype(int) * batch; edges[-1] = ns
        _ACC['run'] = run; _ACC['threads'] = max(1, int(os.environ.get('OMP_NUM_THREADS', os.cpu_count() or 1)) // procs)
        with get_context('fork').Pool(procs) as pool:
            Bs = pool.map(_acc_call, [(k, int(edges[k]), int(edges[k + 1])) for k in range(procs)])
        _ACC.clear()
        H = Hs[0].copy()
        for k in range(1, procs): H += Hs[k]
        B = np.sum(Bs, axis=0); del Hs
    else:
        H = be.zeros((npair, ncol)); B = be.zeros((NT, NP))
        if sparse is not None: acc_sparse(0, ns, H, B)
    for b0 in (range(0, ns, batch) if sparse is None else ()):
        # dense batched products (GPU, or CPU without SciPy)
        b1 = min(b0 + batch, ns); nb = b1 - b0; sl = slice(e_start[b0], e_start[b1])
        Ad = be.zeros((nb, nmax, NP))
        Ad[be.index(e_star[sl] - b0), be.index(e_row[sl]), be.index(e_col[sl])] = be.asarray(e_val[sl])
        G = be.bmm_tn(Ad, Ad)                                                    # (nb, NP, NP)
        g = be.bmm_tn(Ad, be.asarray(y[b0:b1])[:, :, None])[:, :, 0]             # (nb, NP)
        if mode == 'band':
            Gp = be.zeros((nb, ncol)); Gp[:, kdev] = be.take(G.reshape(nb, NP * NP), flat)
        else:
            Gp = G.reshape(nb, NP * NP)
        del Ad, G
        H = be.addmm(H, be.asarray(Fp[b0:b1]), Gp)
        B = be.addmm(B, be.asarray(D['ft'][b0:b1]), g)
        del Gp, g
    be.sync(); tm['accumulate'] = time.time() - t0
    # ---- lay out the full matrix, add the regularization (as fp_psf6.py does), and solve
    def assemble_solve(be, H, B):
        t0 = time.time()
        M = be.zeros((N, N))
        if mode == 'band': iid = be.index(ii); jjd = be.index(jj); kkd = be.index(kk)
        for k, (t1, t2) in enumerate(zip(*iu)):
            if mode == 'band':
                blk = be.zeros((NP, NP)); blk[iid, jjd] = H[k][kkd]
            else:
                blk = H[k].reshape(NP, NP)
            M[t1 * NP:(t1 + 1) * NP, t2 * NP:(t2 + 1) * NP] = blk
            if t2 != t1: M[t2 * NP:(t2 + 1) * NP, t1 * NP:(t1 + 1) * NP] = blk
        reg = be.asarray(D['reg']); u = be.asarray(D['u']); outside = be.asarray(D['outside'].astype(float))
        cen = [be.asarray(c_) for c_ in D['cen']] if D.get('cen') is not None else None; mu_cen = float(D.get('mu_cen', 0.))
        for t in range(NT):
            sl = slice(t * NP, (t + 1) * NP)
            M[sl, sl] += float(D['lt'][t]) * tot / NP * reg
            d = be.asarray(D['ridge_abs'][t]) + outside * (1e3 * tot / NP) + 1e-8 * tot / NP
            idx = be.index(np.arange(t * NP, (t + 1) * NP)); M[idx, idx] += d
            if t > 0: M[sl, sl] += (1e2 * tot / NP) * u[:, None] * u[None, :]
            if cen is not None:                          # zero first moment of every term (fp_psf6.py --mu-center)
                for c_ in cen: M[sl, sl] += (mu_cen * tot / NP) * c_[:, None] * c_[None, :]
        be.sync(); t1 = time.time()
        p = be.solve(M, B.reshape(N))
        be.sync()
        return be.to64(p), t1 - t0, time.time() - t1
    note = ''
    if solve_on == 'cpu':
        H = be.to_cpu64(H); B = be.to_cpu64(B); be = be.cpu64()
    try:
        p, tm['assemble'], tm['solve'] = assemble_solve(be, H, B)
    except Exception as err:
        # a matrix laid out in single precision is not positive-definite to rounding error (the small ridge terms are
        # lost): lay it out again and factorize in double precision on the CPU
        if not be.single: raise
        note = '   single-precision factorization failed (%s); matrix laid out and factorized again in double precision on the CPU\n' % str(err).split('(')[0].strip()[:90]
        t0 = time.time(); p, _, _ = assemble_solve(be.cpu64(), be.to_cpu64(H), be.to_cpu64(B)); tm['assemble'] = 0.; tm['solve'] = time.time() - t0
    del H
    p = p.reshape(NT, NP)
    if verbose:
        sys.stdout.write(note)
        print('   %i stars, %i terms x %i nodes = %i unknowns; %i map pixels per star at most; batch %i; %s' % (ns, NT, NP, N, nmax, batch,
              'dense blocks' if mode != 'band' else 'band form: a pixel reaches %i x %i nodes, %.1f%% of each block kept%s' %
              (dN + 1, dE + 1, 100. * len(kk) / NP ** 2, (' (sparse products, %i process%s)' % (procs, '' if procs == 1 else 'es')) if sparse is not None else ' (dense products, gathered)')))
    return p, tm


def model_difference(D, p, q):
    """How far apart two solutions are where it matters: rms over map pixels of the difference of the two models,
    A (ft . dp), as a fraction of the rms of the model of the first, A (ft . p), flux-weighted over stars."""
    ns = len(D['f']); st = D['a_start']; num = den = 0.
    for s in range(0, ns, max(ns // 400, 1)):
        sl = slice(st[s], st[s + 1]); gp = D['ft'][s] @ p; gq = D['ft'][s] @ q
        mp = np.bincount(D['a_row'][sl], D['a_val'][sl] * gp[D['a_col'][sl]]); mq = np.bincount(D['a_row'][sl], D['a_val'][sl] * gq[D['a_col'][sl]])
        num += np.sum((mp - mq) ** 2); den += np.sum(mp ** 2)
    return float(np.sqrt(num / max(den, 1e-300)))


def backend(name, device, dtype):
    if name == 'numpy': return NP_(dtype)
    if name == 'cupy': return CUPY_(dtype)
    return TORCH_(dtype, device)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file'); ap.add_argument('--backend', default='numpy', choices=['numpy', 'torch', 'cupy'])
    ap.add_argument('--device', default='cpu', help='torch device: cpu, cuda or mps (cupy always uses the NVIDIA GPU)')
    ap.add_argument('--dtype', default=None, help='float64 (default; float32 on mps) or float32')
    ap.add_argument('--solve', default=None, choices=['same', 'cpu'], help='where the factorization runs: on the same device, or in double precision on the CPU (default for mps and for float32)')
    ap.add_argument('--mode', default=None, choices=['band', 'dense'], help='band: keep only node pairs within the reach of one pixel (default); dense: all (default for torch on the CPU, where it is faster)')
    ap.add_argument('--batch', type=int, default=64); ap.add_argument('--nstars', type=int, default=None); ap.add_argument('--nterms', type=int, default=None)
    ap.add_argument('--threads', type=int, default=None, help='CPU threads (torch on CPU)')
    ap.add_argument('--procs', type=int, default=1, help='processes for the accumulation (numpy backend with SciPy, band form)')
    ap.add_argument('--compare', action='store_true', help='also solve with NumPy in double precision and report the difference')
    ap.add_argument('--write-subset', default=None)
    a = ap.parse_args()
    if a.mode is None: a.mode = 'dense' if (a.backend == 'torch' and a.device == 'cpu') else 'band'
    D = read_dump(a.file, a.nstars, a.nterms)
    if a.write_subset:
        write_subset(D, a.write_subset); print('wrote', a.write_subset); sys.exit(0)
    dtype = a.dtype or ('float32' if a.device == 'mps' else 'float64')
    solve_on = a.solve or ('cpu' if (a.device == 'mps' or dtype == 'float32') else 'same')
    if a.backend == 'torch':
        import torch
        if a.threads: torch.set_num_threads(a.threads)
        if a.device == 'cuda' and not torch.cuda.is_available(): sys.exit('no CUDA device: use --device cpu or --backend numpy')
        if a.device == 'mps' and not torch.backends.mps.is_available(): sys.exit('no Apple GPU (mps): use --device cpu or --backend numpy')
        what = 'torch %s on %s' % (torch.__version__, a.device) + (' (%s)' % torch.cuda.get_device_name(0) if a.device == 'cuda' else '')
    elif a.backend == 'cupy':
        try:
            _cupy_cache()
            import cupy; name_ = cupy.cuda.Device(0).attributes  # fails without an NVIDIA GPU
        except Exception as err: sys.exit('CuPy cannot use a GPU here (%s): use --backend numpy' % str(err).split('\n')[0][:120])
        a.device = 'cuda'; what = 'cupy %s on an NVIDIA GPU' % cupy.__version__
    else:
        a.device = 'cpu'; what = 'numpy %s' % np.__version__
    m = D['meta']
    print('%s: exposure %i, %s; %s, %s, factorization on %s' % (a.file, m[0], ('whole problem' if len(D['p_ref']) else 'subset file') if D['full'] else 'subset', what, dtype, 'the CPU in double precision' if solve_on == 'cpu' else 'the same device'))
    be = backend(a.backend, a.device, dtype)
    if a.backend != 'numpy' and a.device != 'cpu':                               # first call on a GPU includes start-up: run a tiny one first
        solve_normal(read_dump(a.file, 8, 2), backend(a.backend, a.device, dtype), batch=8, solve_on=solve_on, verbose=False, mode=a.mode)
    p, tm = solve_normal(D, be, batch=a.batch, solve_on=solve_on, mode=a.mode, procs=a.procs)
    print('   time [s]: prepare %.1f, accumulate %.1f, assemble %.1f, solve %.1f; total %.1f' % (tm['prepare'], tm['accumulate'], tm['assemble'], tm['solve'], sum(tm.values())))
    if D['full'] and len(D['p_ref']):
        tr = D['t_ref']
        print('   fp_psf6.py on a CPU node (%i processes): accumulate %.1f, assemble %.1f, solve %.1f; total %.1f s' % (m[5], tr[0], tr[1], tr[2], tr.sum()))
        pr = D['p_ref'].reshape(p.shape)
        print('   against the fp_psf6.py solution: model difference %.1e of the model (rms), largest node difference %.1e of the largest node' %
              (model_difference(D, pr, p), np.abs(p - pr).max() / np.abs(pr).max()))
    if a.compare:
        q, tq = solve_normal(D, NP_('float64'), batch=a.batch, verbose=False, mode='dense')
        print('   NumPy double precision, dense blocks: accumulate %.1f, assemble %.1f, solve %.1f s; model difference %.1e of the model (rms), largest node difference %.1e' %
              (tq['accumulate'], tq['assemble'], tq['solve'], model_difference(D, q, p), np.abs(p - q).max() / np.abs(q).max()))
