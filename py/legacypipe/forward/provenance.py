"""Provenance of the calibration files: which code, settings and input files made them.

A program that writes calibration files does

    from legacypipe.forward import provenance
    provenance.begin(args)            # first thing; args: the argparse result, if there is one
    ...
    provenance.item()                 # only if it makes files for many exposures in a loop: at the start of each
    ...
    provenance.stamp(filename)        # after the FITS file is closed (before it is renamed to its final name)

From begin() on, every data file that the process or its forked workers open for reading is noted, so the list of inputs is what
was read and not what somebody remembered to list.  stamp() adds to the FITS file

  primary header    LEGPIPEV, LPCOMMIT    git describe and commit of legacypipe ("-dirty": files differed from the commit)
                    TRACTORV, TRCOMMIT    version and commit of tractor, if the program loaded it
                    CODE                  the program
                    DATE                  time of writing, UTC
                    NPROV                 number of programs that wrote into the file
  HDU PROVENANCE    NAME, VALUE: the same, and the command line, all settings (ARG.*), environment variables (ENV.*),
                    package versions (VERSION.*), container image, computer and batch job
  HDU INPUTS        one row per file read: ROLE, ROOT (environment variable of the directory that PATH is relative to), PATH,
                    SIZE [byte], MTIME (UTC), MD5 (of calibrations, fits and tables up to 300 MB; blank for images and for the
                    catalogs of others, and where the file was replaced after it was read),
                    NFILES (more than 1: a directory of files of which this many were read)

A program that adds to an existing file (fp_wingmaps) adds a second pair of HDUs with EXTVER = 2, and so on.
The small files of 300,000 exposures (fp_distort_export) get the header cards only (cards()); record() puts the rest in one JSON file per
program run, <run>/provenance/.  meta() gives the same contents for an ECSV or JSON file.
"""
import os, sys, time, datetime, fcntl, hashlib, json, subprocess, tempfile

ROOTS = ('FORWARD_CALIB_DIR', 'FORWARD_DATA_DIR', 'FORWARD_CP_DIR', 'FORWARD_REFCAT_DIR', 'FORWARD_GAIA_DIR', 'FORWARD_DESI_DIR', 'FORWARD_WORK_DIR',
         'FORWARD_ARCHIVE_DIR', 'LEGACY_SURVEY_DIR')
ENV_PREFIXES = ('FORWARD_', 'GAIA_CAT', 'LEGACYPIPE_', 'LEGACY_SURVEY', 'SHIFTER_IMAGE')
ENV_NAMES = ('PYTHONPATH', 'OMP_NUM_THREADS', 'LARGEGALAXIES_CAT', 'TYCHO2_KD_DIR', 'SKY_TEMPLATE_DIR', 'PS1CAT_DIR')
PACKAGES = ('numpy', 'scipy', 'astropy', 'astropy_iers_data', 'fitsio', 'healpy', 'cupy', 'batoid', 'galsim', 'speclite', 'numba', 'pyarrow',
            'erfa', 'astrometry', 'tractor')
DATA_EXT = ('.fits', '.fz', '.gz', '.zip', '.ecsv', '.csv', '.json', '.npz', '.npy', '.parquet', '.h5', '.hdf5', '.txt', '.dat')
MD5_MAX = 300e6          # [byte] no md5 of larger files,
MD5_TOTAL = 3e9          # nor after this many bytes in one process
MAXROWS = 2000           # more inputs than this are given by directory
_S = dict(fd=None, pid=None, seen=set(), hooked=False, fixed=None, args=None, out=set(), code=None, md5={}, md5sum=0)

# ---- files read
def _data_roots():
    """[(variable, directory)], longest directory first; all names under which a directory is known."""
    out = []
    for k in ROOTS:
        v = os.environ.get(k, '').strip()
        if v: out.append((k, v.rstrip('/')))
    for x in os.environ.get('FORWARD_CALIB_ALIASES', '').split(':'):
        if x.strip(): out.append(('FORWARD_CALIB_DIR', x.strip().rstrip('/')))
    if os.environ.get('FORWARD_DATA_WRITE_DIR', '').strip(): out.append(('FORWARD_DATA_DIR', os.environ['FORWARD_DATA_WRITE_DIR'].strip().rstrip('/')))
    return sorted(out, key=lambda t: -len(t[1]))
def _note(path):
    """Append one path, with its size and time as read, to the log shared with the forked workers."""
    try:
        p = os.path.abspath(os.fsdecode(path))
        if p in _S['seen'] or _S['fd'] is None: return
        _S['seen'].add(p)
        inroot = any(p.startswith(d + os.sep) for _, d in _S['roots'])
        if not inroot and (not p.lower().endswith(DATA_EXT) or p.startswith(_S['skip'])): return
        if p.endswith(('.py', '.pyc', '.so')): return
        st = os.stat(p)
        if (st.st_mode & 0o170000) == 0o100000: os.write(_S['fd'], ('%d %d %s\n' % (st.st_size, st.st_mtime_ns, p)).encode())
    except (OSError, ValueError, TypeError): pass          # a file that cannot be read is no input; noting it never stops a program
def _hook(event, args):
    if event != 'open' or _S['fd'] is None or not isinstance(args[0], (str, bytes)): return
    mode, flags = args[1], args[2]
    if isinstance(mode, str):
        if any(c in mode for c in 'wax+'): return
    elif isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT): return
    _note(args[0])
def _hook_fitsio():
    """fitsio opens files in C, which Python does not see: note them in fitsio.FITS and fitsio.read_header."""
    import fitsio
    cls = fitsio.FITS
    if getattr(cls, '_provenance', False): return
    init = cls.__init__
    def __init__(self, filename, mode='r', *a, **k):
        if mode == 'r' and _S['fd'] is not None: _note(str(filename).split('[')[0])
        return init(self, filename, mode, *a, **k)
    cls.__init__ = __init__; cls._provenance = True
    rh = fitsio.read_header                             # does not go through fitsio.FITS
    def read_header(filename, *a, **k):
        if _S['fd'] is not None: _note(str(filename).split('[')[0])
        return rh(filename, *a, **k)
    fitsio.read_header = read_header
def _newlog(lines=()):
    """A new log: a file without a name (removed at once, gone with the last process that has it open), shared with later forks."""
    fd, fn = tempfile.mkstemp(prefix='forward-inputs-'); os.remove(fn); fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_APPEND)
    if lines: os.write(fd, ''.join(l + '\n' for l in lines).encode())
    old, oldpid = _S['fd'], _S['pid']; _S.update(fd=fd, pid=os.getpid(), seen=set(l.split(' ', 2)[2] for l in lines))
    if old is not None and oldpid == os.getpid(): os.close(old)
def _lines():
    b = b''
    while True:
        k = os.pread(_S['fd'], 1 << 20, len(b))
        if not k: break
        b += k
    return sorted(set(b.decode().splitlines()), key=lambda l: l.split(' ', 2)[2])
def begin(args=None):
    """Start of a program: note its settings, the state of the code and, from now on, the files it reads."""
    if args is not None: _S['args'] = dict(vars(args)) if hasattr(args, '__dict__') else dict(args)
    _S['roots'] = _data_roots(); code = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _S['skip'] = tuple(set([sys.prefix + '/', sys.base_prefix + '/', '/proc/', '/sys/', '/etc/', '/usr/', '/src/', '/dev/', tempfile.gettempdir() + '/', code + '/',
                             os.path.expanduser('~/.cache/matplotlib/'), os.path.realpath(os.path.expanduser('~')) + '/.cache/matplotlib/']))
    code_version(); _S.update(fixed=None, t0=time.time_ns()); _newlog()
    if not _S['hooked']: sys.addaudithook(_hook); _hook_fitsio(); _S['hooked'] = True
def item():
    """Start of the next exposure in a loop: forget the files of the one before, keep what was read before the loop and the static
    files and tables (read once and kept in memory)."""
    L = _lines()
    if _S['fixed'] is None: _S['fixed'] = L
    keep = set(_S['fixed']) | set(l for l in L if role(l.split(' ', 2)[2])[0] in ('static', 'table'))
    _S['fixed'] = sorted(keep); _newlog(_S['fixed'])
def role(path):
    """(role, root variable, path below it) of an input file."""
    for k, d in _S['roots']:
        if path.startswith(d + os.sep):
            r = path[len(d) + 1:]; q = r.split('/')
            if k == 'FORWARD_CALIB_DIR': return ('static' if 'static' in q[:2] else q[2] if len(q) > 3 else 'table'), k, r
            if k == 'FORWARD_GAIA_DIR': return ('gaia_xp' if 'Xp' in r or 'index' in q[:2] else 'gaia'), k, r
            if k == 'FORWARD_REFCAT_DIR': return 'refcat', k, r
            if k == 'FORWARD_DESI_DIR': return 'desi', k, r
            if k == 'FORWARD_DATA_DIR':                       # 'data': a table of one night or exposure
                return ('gaia_xp' if q[0] == 'gaia' else 'image' if r.endswith(('.zip', '.fz')) else 'data' if any(len(x) == 8 and x.isdigit() for x in q) else 'table'), k, r
            if k == 'LEGACY_SURVEY_DIR' and q[0] != 'images': return ('table' if 'survey-' in q[-1] else q[1] if q[0] == 'calib' and len(q) > 2 else 'survey'), k, r
            if k in ('FORWARD_CP_DIR', 'LEGACY_SURVEY_DIR'): return ('mask' if '_ood_' in r else 'weight' if '_oow_' in r else 'image'), k, r
            return 'work', k, r
    return 'other', '', path
def _md5(path, size, mtime):
    key = (path, size, mtime)
    if key not in _S['md5']:
        if size > MD5_MAX or _S['md5sum'] + size > MD5_TOTAL: return ''
        h = hashlib.md5(); fd = os.open(path, os.O_RDONLY)
        while True:
            b = os.read(fd, 1 << 22)
            if not b: break
            h.update(b)
        os.close(fd); _S['md5'][key] = h.hexdigest(); _S['md5sum'] += size
    return _S['md5'][key]
def _utc(t): return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
def inputs():
    """Rows (role, root, path, size, time, md5, number of files) of the files read; the files written by this program are left out."""
    rows = []; own = set(_S['out'])
    for l in _lines():
        s, t, p = l.split(' ', 2); s, t = int(s), int(t)
        if p in own and t >= _S['t0']: continue                # an older file of that name was an input, replaced since
        r, root, rel = role(p); rows.append([r, root, rel, s, t, p, 1])
    if len(rows) > MAXROWS:
        D = {}
        for r in rows:
            d = D.setdefault((r[0], r[1], os.path.dirname(r[2])), [0, 0, 0]); d[0] += r[3]; d[1] = max(d[1], r[4]); d[2] += r[6]
        while len(D) > MAXROWS:                               # still too many: one directory level up
            E = {}; n = max(k[2].count('/') for k in D)
            if n == 0: break
            for k, v in D.items():
                q = (k[0], k[1], os.path.dirname(k[2]) if k[2].count('/') == n else k[2]); d = E.setdefault(q, [0, 0, 0]); d[0] += v[0]; d[1] = max(d[1], v[1]); d[2] += v[2]
            D = E
        rows = [[k[0], k[1], k[2] + '/', v[0], v[1], None, v[2]] for k, v in D.items()]
    out = []
    for r, root, rel, s, t, p, n in sorted(rows, key=lambda x: (x[0], x[2])):
        m = ''
        if p and r != 'image' and root not in ('FORWARD_CP_DIR', 'FORWARD_REFCAT_DIR', 'FORWARD_GAIA_DIR', 'FORWARD_DESI_DIR', 'LEGACY_SURVEY_DIR'):
            try:
                st = os.stat(p)
                if (st.st_size, st.st_mtime_ns) == (s, t): m = _md5(p, s, t)          # else replaced since it was read: no md5
            except OSError: pass
        out.append((r, root, rel, s, _utc(t * 1e-9), m, n))
    return out

# ---- code, settings, computer
def _git(d, *a):
    r = subprocess.run(['git', '-C', d] + list(a), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, close_fds=True, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    if r.returncode: raise RuntimeError(r.stderr.strip())
    return r.stdout.strip()
def git_state(d):
    """(git describe, commit, files that differ from the commit, md5 of the differences) of the repository that holds directory d."""
    try:
        v, c = _git(d, 'describe', '--always'), _git(d, 'rev-parse', 'HEAD'); f = _git(d, 'diff', '--name-only', 'HEAD').split()
        return v + ('-dirty' if f else ''), c, ' '.join(f), hashlib.md5(_git(d, 'diff', 'HEAD').encode()).hexdigest() if f else ''
    except (OSError, RuntimeError) as e:
        print('provenance: no git version of %s: %s' % (d, str(e)[:200]), flush=True); return 'unknown', 'unknown', '', ''
def code_version():
    """The state of legacypipe, looked up once, when the program starts."""
    if _S['code'] is None: _S['code'] = git_state(os.path.dirname(os.path.abspath(__file__)))
    return _S['code']
def tractor_version():
    """(version, commit) of the tractor that is loaded; None if it is not."""
    m = sys.modules.get('tractor')
    if m is None or not getattr(m, '__file__', None): return None
    d = os.path.dirname(os.path.dirname(os.path.abspath(m.__file__))); v = str(getattr(m, '__version__', 'unknown'))
    if os.path.exists(d + '/COMMIT'):                          # built from a branch by mk_overlay.sh
        fd = os.open(d + '/COMMIT', os.O_RDONLY); c = os.read(fd, 200).decode().split(); os.close(fd); return v, c[0] if c else 'unknown'
    if os.path.exists(d + '/.git'): return git_state(d)[:2]
    return v, 'installed package'
def program():
    m = sys.modules.get('__main__'); f = getattr(m, '__file__', None) or sys.argv[0]
    return os.path.basename(f) or 'python'
def summary():
    """[(name, value)] of everything but the input files."""
    v, c, f, d = code_version(); T = tractor_version(); out = [('legacypipe version', v), ('legacypipe commit', c)]
    if f: out += [('legacypipe changed files', f), ('legacypipe md5 of git diff', d)]
    if T: out += [('tractor version', T[0]), ('tractor commit', T[1])]
    m = getattr(sys.modules.get('__main__'), '__file__', None)
    if m and os.path.exists(m) and not os.path.abspath(m).startswith(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep):
        fd = os.open(m, os.O_RDONLY); b = os.read(fd, 1 << 24); os.close(fd)        # a script that is not part of legacypipe has no git version
        out += [('script', os.path.abspath(m)), ('script md5', hashlib.md5(b).hexdigest())]
    out += [('program', program()), ('command', ' '.join(sys.argv)), ('written', _utc(datetime.datetime.now().timestamp()) + ' UTC'), ('user', os.environ.get('USER', '')),
            ('computer', os.environ.get('NERSC_HOST') or os.uname().nodename), ('batch job', os.environ.get('SLURM_JOB_ID', '')),
            ('container', os.environ.get('SHIFTER_IMAGEREQUEST', '')), ('python', sys.version.split()[0])]
    for k in PACKAGES:
        m = sys.modules.get(k)
        if m is not None: out.append(('VERSION.' + k, str(getattr(m, '__version__', 'unknown'))))
    for k, x in sorted((_S['args'] or {}).items()): out.append(('ARG.' + k, str(x)))
    for k in sorted(os.environ):
        if (k.startswith(ENV_PREFIXES) or k in ENV_NAMES) and k != 'FORWARD_EXPORTS': out.append(('ENV.' + k, os.environ[k]))
    return [(k, x) for k, x in out if x != '']

# ---- writing
def cards(nprov=1):
    """FITS header cards (keyword, value, comment)."""
    v, c = code_version()[:2]; T = tractor_version()
    out = [('LEGPIPEV', v, 'legacypipe git version'), ('LPCOMMIT', c, 'legacypipe commit')]
    if T: out += [('TRACTORV', T[0], 'tractor version'), ('TRCOMMIT', T[1], 'tractor commit')]
    return out + [('CODE', program(), 'program, legacypipe.forward'), ('DATE', _utc(datetime.datetime.now().timestamp()), 'time of writing, UTC'), ('NPROV', nprov, 'programs that wrote into this file')]
def output(*fns):
    """Name files that this program writes, before the first stamp() if it writes several and reads some of them back."""
    _S['out'].update(os.path.abspath(x) for x in fns if x)
def stamp(fn, final=None):
    """Add the provenance to a closed FITS file.  final: the name it will get, if fn is temporary."""
    import fitsio, numpy as np
    if _S['fd'] is None: raise RuntimeError('provenance.stamp without provenance.begin')
    output(fn, final)
    with fitsio.FITS(fn, 'rw') as F:
        n = 1 + sum(e.get_extname().strip().upper() == 'PROVENANCE' for e in F)          # not NPROV: a header may be a copy of that of an input
        if n == 1:
            q = cards(); old = F[0].read_header()
            for k in ('TRACTORV', 'TRCOMMIT'):
                if k in old and k not in [t[0] for t in q]: q.append((k, 'not loaded', ''))
            for k, v, c in q: F[0].write_key(k, v, comment=c)
        else: F[0].write_key('NPROV', n, comment='programs that wrote into this file')
        s = summary(); txt = lambda q: np.array([x.encode('ascii', 'replace') for x in q])
        F.write([txt([a for a, _ in s]), txt([b for _, b in s])], names=['NAME', 'VALUE'], extname='PROVENANCE', extver=n)
        F[-1].write_comment('Code, settings and computer of program %d that wrote into this file.' % n)
        I = inputs(); col = lambda j: [r[j] for r in I]
        if I:
            F.write([txt(col(0)), txt(col(1)), txt(col(2)), np.array(col(3), 'i8'), txt(col(4)), txt(col(5)), np.array(col(6), 'i4')],
                    names=['ROLE', 'ROOT', 'PATH', 'SIZE', 'MTIME', 'MD5', 'NFILES'], units=['', '', '', 'byte', '', '', ''], extname='INPUTS', extver=n)
            F[-1].write_comment('Files read by program %d. PATH is relative to the directory named by the' % n); F[-1].write_comment('environment variable ROOT (values: HDU PROVENANCE). MTIME: UTC.')
def meta(files=True):
    """The same contents as a dict of plain types, for the meta of an ECSV table or for a JSON file.  files=False: only code, program and time, for a
    table that people read."""
    if not files: return dict(t for t in summary() if not t[0].startswith(('ARG.', 'ENV.', 'VERSION.')))
    return dict(code=dict(summary()), inputs=[dict(zip(('role', 'root', 'path', 'size_bytes', 'mtime_utc', 'md5', 'nfiles'), r)) for r in inputs()])
def record(rundir, name=''):
    """The full provenance of one program run as <rundir>/provenance/<program>[-name]-<time>.json (for files that carry only cards())."""
    from legacypipe.forward import fppaths
    d = fppaths.makedirs(os.path.join(rundir, 'provenance')); t = _utc(datetime.datetime.now().timestamp()).replace(':', '').replace('-', '')
    fn = os.path.join(d, '%s%s-%s-%d.json' % (os.path.splitext(program())[0], '-' + name if name else '', t, os.getpid()))
    with open(fn, 'w') as f: json.dump(meta(), f, indent=1)
    os.chmod(fn, 0o640); return fn
