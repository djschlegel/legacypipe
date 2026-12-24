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
    # plain arrays on the mapped file (memmap objects are slow to index)
    return {k: np.asarray(np.load(_path(key + '.' + k, '.npy'), mmap_mode='r')) for k in open(p).read().split('\n')}

def pickled(key, build):
    p = _path(key, '.pickle')
    if p is None:
        return build()
    if not os.path.exists(p):
        o = build()
        try:
            _write(p, pickle.dumps(o, -1))
        except OSError:
            pass
        return o
    with open(p, 'rb') as f:
        return pickle.load(f)
