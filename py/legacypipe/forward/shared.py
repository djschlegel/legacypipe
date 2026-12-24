"""Calibrations shared by the worker processes of one runbrick job.

Every worker needs the calibrations of all exposures of the brick, 30 MB each for LSSTCam; with 128 workers and 170 visits private copies would
take 700 GB.  Here the first process that needs an array builds it and writes it to a directory in memory (/dev/shm); all others map
that file, so each array is in memory once per node.

  start()             called by runbrick before it makes its workers: creates the directory, names it in $LEGACYPIPE_FORWARD_SHARED (inherited by the
                      workers) and removes it when the job ends
  arrays(key, build)  dict of arrays: from the directory if it is there, else build() (a function without arguments that returns the dict)
  pickled(key, build) the same for any object that can be pickled
Without start() both just return build().
"""
import os, io, atexit, pickle, shutil, tempfile
import numpy as np

ENV = 'LEGACYPIPE_FORWARD_SHARED'
ROOT = '/dev/shm'

def start():
    if os.environ.get(ENV) or not os.access(ROOT, os.W_OK):
        return None
    pid = os.getpid()
    for old in os.listdir(ROOT):          # left behind by a job that was killed
        if old.startswith('legacypipe-') and old.split('-')[1].isdigit() and not os.path.exists('/proc/' + old.split('-')[1]):
            shutil.rmtree(os.path.join(ROOT, old), ignore_errors=True)
    d = tempfile.mkdtemp(prefix='legacypipe-%i-' % pid, dir=ROOT); os.environ[ENV] = d
    def stop():
        if os.getpid() == pid:
            shutil.rmtree(d, ignore_errors=True); os.environ.pop(ENV, None)
    atexit.register(stop)
    return d

def _path(key, ext):
    d = os.environ.get(ENV)
    return None if not d or not os.path.isdir(d) else os.path.join(d, key.replace('/', '_') + ext)

def _write(path, data):
    # complete files only: written under another name, then renamed
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path))
    with os.fdopen(fd, 'wb') as f:
        f.write(data)
    os.rename(tmp, path)

def _npy(a):
    b = io.BytesIO(); np.save(b, np.ascontiguousarray(a)); return b.getvalue()

def arrays(key, build):
    p = _path(key, '.names')
    if p is None:
        return build()
    if not os.path.exists(p):
        try:
            D = build()
            for k, v in D.items():
                _write(_path(key + '.' + k, '.npy'), _npy(v))
            _write(p, '\n'.join(D).encode())
        except OSError:
            return build()          # the memory file system is full
    with open(p) as f:
        names = f.read().split('\n')
    return {k: _load(_path(key + '.' + k, '.npy')) for k in names}

def _load(path):
    # a plain array on the mapped file (memmap objects are slow to index, and each keeps a descriptor open)
    with open(path, 'rb') as f:
        fm = np.lib.format; v = fm.read_magic(f); shape, fortran, dt = (fm.read_array_header_1_0 if v == (1, 0) else fm.read_array_header_2_0)(f); o = f.tell(); n = int(np.prod(shape))
        if fortran or n == 0:
            return np.load(path)
        a = np.frombuffer(_map(f.fileno(), o + n * dt.itemsize, private=True), dtype=dt, count=n, offset=o).reshape(shape)
    a.flags.writeable = False
    return a

def pickled(key, build):
    p = _path(key, '.pickle')
    if p is None:
        return build()
    if not os.path.exists(p):
        o = build()
        try:
            B = []; s = pickle.dumps(o, protocol=5, buffer_callback=lambda b: B.append(b.raw())); L = []; n = 0
            for b in B: L.append((n, b.nbytes)); n += b.nbytes + (-b.nbytes) % 64
            _write(_path(key, '.arrays'), b''.join(bytes(b) + bytes((-b.nbytes) % 64) for b in B)); _write(p, pickle.dumps((s, L), -1))
        except OSError:
            return o
        del o
    with open(p, 'rb') as f:
        s, L = pickle.load(f)
    if not L or L[-1][0] + L[-1][1] == 0:
        return pickle.loads(s, buffers=[b''] * len(L))
    with open(_path(key, '.arrays'), 'rb') as f:              # the arrays of the object stay in the mapped file: one copy for all processes
        m = memoryview(_map(f.fileno(), L[-1][0] + L[-1][1], private=True)).cast('B')
    return pickle.loads(s, buffers=[m[o:o + k] for o, k in L])

# ---------------------------------------------------------------------------------------------------------------------------------------------------
# Images passed between the main process and its workers without copying them through a pipe.
#
# A pool sends every argument and every result as a pickle through one pipe.  A brick with 100 images sends each image (0.2 GB) to the workers in every
# stage, and gets back 0.3 GB of resampled pixels per image: with one process at the other end this takes longer than the work itself.  Arrays from
#   share(a)            (main process) are kept in memory that has no name in a file system (memfd); a worker receives only "process, descriptor" and maps it.
#                       What a worker writes to it stays with the worker, as it did with a pickled copy; what the main process writes reaches later tasks.
#   returns(f, mp)      (the function f as it is given to the pool) are written by the worker to the directory of start(); the main process maps the file and removes it, so the memory is free when the
#                       array is no longer used.
# In a file (stage pickles, checkpoints) such an array is written as an ordinary one.
import ctypes, mmap, time, weakref
from multiprocessing.reduction import ForkingPickler

class SharedArray(np.ndarray):
    _ref = None                                   # views and results of calculations have no reference and are pickled as ordinary arrays
    def __reduce_ex__(self, protocol):
        return np.asarray(self).__reduce_ex__(protocol)
    def __reduce__(self):
        return np.asarray(self).__reduce__()

_libc = ctypes.CDLL(None, use_errno=True); _libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]; _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

def _map(fd, size, offset=0, private=False):
    """Memory of a file as a buffer.  Not mmap.mmap(): that keeps a descriptor open per map, and with more than 1024 of them select() in the pool fails"""
    p = _libc.mmap(None, size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE if private else mmap.MAP_SHARED, fd, offset)
    if p is None or p == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), 'mmap')
    b = (ctypes.c_char * size).from_address(p); weakref.finalize(b, _libc.munmap, p, size)
    return b

# Results that the main process has received and not yet used.  When the workers are faster than it is, these pile up (they are mapped, not yet read, so no
# process shows them in its memory): above LIMIT bytes the main process makes the file "full", and a worker with a new result waits, 30 s at most.
LIMIT = float(os.environ.get('LEGACYPIPE_FORWARD_RESULTS_GB', 8)) * 1e9
_held = [0, False]; import threading; _lock = threading.RLock()

def _account(n):
    with _lock:
        _held[0] += n; full = _held[0] > (0.7 if _held[1] else 1.) * LIMIT
        if full == _held[1]: return
        _held[1] = full; p = os.path.join(os.environ.get(ENV) or ROOT, 'full')
        try:
            if full: open(p, 'w').close()
            else: os.unlink(p)
        except OSError: pass

def _hold(m, n):
    _account(n); weakref.finalize(m, _account, -n)

def _open(path, dtype, shape, once, offset=0):
    dt = np.dtype(dtype); n = int(np.prod(shape)); fd = os.open(path, os.O_RDWR)
    try:
        if once: os.unlink(path)
        m = _map(fd, n * dt.itemsize, offset, not once)
    finally:
        os.close(fd)
    if once: _hold(m, n * dt.itemsize)
    return np.frombuffer(m, dtype=dt, count=n).reshape(shape)

def _reduce(a):
    return np.asarray(a).__reduce_ex__(2) if a._ref is None else (_open, a._ref)
ForkingPickler.register(SharedArray, _reduce)

def _put(fd, a):
    b = memoryview(np.ascontiguousarray(a)).cast('B'); k = 0
    while k < len(b):
        k += os.write(fd, b[k:k + (1 << 30)])

def on():
    d = os.environ.get(ENV)
    return bool(d) and hasattr(os, 'memfd_create') and not os.environ.get('LEGACYPIPE_FORWARD_NOSHARE')

class _Memory(object):
    """One piece of anonymous shared memory (one descriptor, memfd, closed when no array in it is left).  A page takes memory when it is first written"""
    def __init__(self, size):
        self.fd = os.memfd_create('legacypipe'); self.path = '/proc/%i/fd/%i' % (os.getpid(), self.fd); self.used = 0
        os.ftruncate(self.fd, size)
    def __del__(self):
        os.close(self.fd)
    def put(self, a):
        """A copy of array a in this memory"""
        m = _map(self.fd, a.nbytes, self.used); s = np.frombuffer(m, dtype=a.dtype, count=a.size).reshape(a.shape); s[...] = a; s = s.view(SharedArray)
        s._ref = (self.path, a.dtype.str, a.shape, False, self.used); s._memory = self; self.used += _pages(a.nbytes)
        return s

def _pages(n):
    return n + (-n) % mmap.ALLOCATIONGRANULARITY

def _ordinary(a):
    return isinstance(a, np.ndarray) and a.size > 0 and getattr(a, '_ref', None) is None

def share(a):
    return _Memory(_pages(a.nbytes)).put(a) if on() and _ordinary(a) else a

def result(a):
    d = os.environ.get(ENV)
    if a is None or not on() or a.size * a.itemsize < (1 << 20) or not os.path.isdir(d):
        return a
    t = time.time()
    while os.path.exists(os.path.join(d, 'full')) and time.time() - t < 30.: time.sleep(0.02)
    fd, path = tempfile.mkstemp(prefix='result-', dir=d)
    try:
        _put(fd, a)
    except OSError:                               # the memory file system is full
        os.unlink(path); return a
    finally:
        os.close(fd)
    s = np.empty(0, a.dtype).view(SharedArray); s._ref = (path, a.dtype.str, a.shape, True)
    return s

def results(r):
    """The arrays of a tuple (also nested) as result()"""
    return tuple(results(v) if isinstance(v, tuple) else result(v) if isinstance(v, np.ndarray) else v for v in r)

class _Returns(object):
    def __init__(self, f): self.f = f
    def __call__(self, *a):
        r = self.f(*a); return results(r) if isinstance(r, tuple) else r

def returns(f, mp):
    """The function f for a pool: its arrays come back through shared memory.  Without a pool (one process, or inside a worker) f itself"""
    return _Returns(f) if getattr(mp, 'pool', None) is not None and on() else f

_trimmed = [0.]
def trim(every=200.):
    """Give free memory of this process back to the system, once per "every" seconds.  Without it a worker that fits blobs of very different size for an hour holds twice what it uses"""
    t = time.time()
    if t - _trimmed[0] > every:
        _trimmed[0] = t
        try: _libc.malloc_trim(0)
        except AttributeError: pass

def share_tims(tims):
    """Pixels, errors and masks of the images of a brick, called by runbrick at the start of every stage"""
    if not tims or not on():
        return
    L = [(tim, n) for tim in tims for n in ('data', 'inverr', 'dq') if _ordinary(getattr(tim, n, None))]
    if L:
        M = _Memory(sum(_pages(getattr(tim, n).nbytes) for tim, n in L))
        for tim, n in L: setattr(tim, n, M.put(getattr(tim, n)))         # one after the other: the ordinary array is freed at once
        try: _libc.malloc_trim(0)
        except AttributeError: pass
