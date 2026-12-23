"""Peak memory of a legacypipe run, at no measurable cost to the run.

A thread of the main process adds up, every few seconds, the memory of the main process and of all its descendants (the
worker processes of the pool) and keeps the largest value.  The memory of a process is its proportional set size (PSS) from
/proc/<pid>/smaps_rollup: pages shared between processes (a worker shares most of its start-up memory with its parent) are
counted once, which a sum of resident set sizes (RSS; what `ps` and Slurm's MaxRSS report) does not do.  "Held" memory is
the anonymous and shared-memory part (Pss_Anon + Pss_Shmem: what the processes allocated); the total adds the mapped files
(libraries, memory-mapped data).  Nothing outside /proc is needed, so it works inside a container where the cgroup files of
the job are not visible, and without psutil.

One sample reads the list of children and one smaps_rollup per process of the run.  The period (default 10 s; LEGACYPIPE_MEMLOG_PERIOD) is stretched so that sampling takes at most 1% of one core's
time.  LEGACYPIPE_MEMLOG=0 turns it off.

In runbrick: start() before the stages, stage(name) when a stage begins, report(name) when it ends (a log line), summary()
at the end (a line starting MAXMEM).  A peak that lasts less than the period can be missed.
"""
import os, time, threading, logging
log = logging.getLogger('legacypipe.forward.memlog')
G = 1024. ** 2          # kB per GiB
_s = dict(thread=None, stop=None, lock=threading.Lock(), peak=0., peak_total=0., peak_stage='', peak_n=0, peak_t=0., stage='start', n=0, cost=0., t0=0., period=10., stage_peak={})

def _children(pid):
    """Children of one process from /proc/<pid>/task/<tid>/children; None if the kernel does not provide the file."""
    out = []
    try:
        for t in os.listdir('/proc/%d/task' % pid):
            with open('/proc/%d/task/%s/children' % (pid, t)) as f: out += [int(x) for x in f.read().split()]
    except FileNotFoundError:
        return None if not os.path.exists('/proc/%d' % pid) or not os.path.exists('/proc/%d/task/%d/children' % (pid, pid)) else out
    except Exception:
        pass
    return out

def _tree(pid):
    """The process pid and all its descendants."""
    out = [pid]; i = 0
    while i < len(out):
        c = _children(out[i])
        if c is None and i == 0: return _tree_scan(pid)
        out += c or []; i += 1
    return out

def _tree_scan(pid):
    """The same from the parent of every process in /proc (slower on a node with many processes)."""
    kids = {}
    for d in os.listdir('/proc'):
        if not d.isdigit(): continue
        try:
            with open('/proc/%s/stat' % d) as f: s = f.read()
            kids.setdefault(int(s[s.rindex(')') + 2:].split()[1]), []).append(int(d))
        except Exception:
            pass
    out = [pid]; i = 0
    while i < len(out):
        out += kids.get(out[i], []); i += 1
    return out

def _mem(pid):
    """(held kB, total kB) of one process: (Pss_Anon + Pss_Shmem, Pss); None if the process is gone."""
    try:
        v = {}
        with open('/proc/%d/smaps_rollup' % pid) as f:
            for l in f:
                if l.startswith('Pss'):
                    k, x = l.split(':'); v[k] = float(x.split()[0])
        if 'Pss_Anon' in v: return v['Pss_Anon'] + v.get('Pss_Shmem', 0.), v.get('Pss', 0.)
        return v.get('Pss', 0.), v.get('Pss', 0.)
    except Exception:
        try:
            with open('/proc/%d/statm' % pid) as f: r = float(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1024.
            return r, r
        except Exception:
            return None

def sample():
    """One measurement: dict(held, total, main [GiB], nproc, cost [s]); updates the peak."""
    t = time.time(); me = os.getpid(); held = tot = main = 0.; n = 0
    for p in _tree(me):
        m = _mem(p)
        if m is None: continue
        held += m[0]; tot += m[1]; n += 1
        if p == me: main = m[0]
    c = time.time() - t; held /= G; tot /= G; main /= G
    with _s['lock']:
        _s['n'] += 1; _s['cost'] += c; st = _s['stage']; _s['stage_peak'][st] = max(_s['stage_peak'].get(st, 0.), held)
        if held > _s['peak']: _s['peak'] = held; _s['peak_total'] = tot; _s['peak_stage'] = st; _s['peak_n'] = n; _s['peak_t'] = time.time() - _s['t0']
    return dict(held=held, total=tot, main=main, nproc=n, cost=c)

def _run(stop):
    while not stop.is_set():
        try: r = sample()
        except Exception: r = dict(cost=0.)
        stop.wait(max(_s['period'], 100. * r['cost']))

def start(period=None):
    """Start the sampling thread (once).  Returns False when turned off."""
    if os.environ.get('LEGACYPIPE_MEMLOG', '1') == '0': return False
    if _s['thread'] is not None: return True
    _s['period'] = float(period if period is not None else os.environ.get('LEGACYPIPE_MEMLOG_PERIOD', 10.)); _s['t0'] = time.time()
    _s['stop'] = threading.Event(); _s['thread'] = threading.Thread(target=_run, args=(_s['stop'],), name='memlog', daemon=True); _s['thread'].start()
    return True

def stage(name):
    """A stage begins: samples from now on are counted for it."""
    with _s['lock']: _s['stage'] = str(name)

def report(name):
    """A stage has ended: one log line with the memory now and the peaks."""
    if _s['thread'] is None: return
    r = sample()
    with _s['lock']: sp = _s['stage_peak'].get(str(name), r['held']); pk = _s['peak']; ps = _s['peak_stage']
    log.info('Memory after stage %s: %.2f GiB held by %d processes (main process %.2f GiB; %.2f GiB with mapped files); largest during the stage %.2f GiB; largest so far %.2f GiB (stage %s)'
             % (name, r['held'], r['nproc'], r['main'], r['total'], sp, pk, ps))

def summary():
    """End of the run: the line MAXMEM."""
    if _s['thread'] is None: return None
    sample(); _s['stop'].set()
    with _s['lock']:
        msg = ('MAXMEM: %.2f GiB held by the processes of this run at its peak (%.2f GiB with mapped files; %d processes; stage %s, %.0f s after the start); %d samples, %.0f ms each, one every %g s or more'
               % (_s['peak'], _s['peak_total'], _s['peak_n'], _s['peak_stage'], _s['peak_t'], _s['n'], 1e3 * _s['cost'] / max(_s['n'], 1), _s['period']))
    if log.isEnabledFor(logging.INFO): log.info(msg)
    else: print(msg, flush=True)
    return msg

if __name__ == '__main__':
    # self-test: a pool of workers that each allocate 200 MB, on top of 300 MB in the parent before the fork
    import multiprocessing as mp, numpy as np
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    def work(i):
        a = np.ones(25_000_000); time.sleep(3); return float(a.sum())
    big = np.ones(40_000_000); start(period=0.5); stage('alloc')
    with mp.get_context('fork').Pool(8) as P: P.map(work, range(8))
    report('alloc'); summary()
