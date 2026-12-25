"""Measured weather of each exposure of a star list (fp_distort_decam.py, fp_distort_lsst.py), for the refraction of the static
astrometric model: STARDIR/weather.ecsv with one row per exposure of STARDIR/exposures.ecsv, in the same order.
  pressure [hPa], temperature [deg C] (outside air), humidity [percent], measured (true: the temperature is valid; where the
  pressure is then missing, or measured is false, the fit uses the nominal values of meta.json)
DECam: keywords PRESSURE, OUTTEMP, HUMIDITY in the primary header of the CP image that the star file was made from, read in place.
LSSTCam: the table of dp2_fetch_weather.py (one visit-image header per visit), third argument or the default selection.
The fit (fp_distort.py) reads this file if it exists, and writes the values it used into its EXPOSURES table; the per-exposure
astrometry files carry them from there, so that nothing is read from an image header later.
usage: python -m legacypipe.forward.fp_distort_weather STARDIR [THREADS] [LSSTCAM-TABLE]"""
import sys, os, json, numpy as np
from astropy.table import Table
from multiprocessing.pool import ThreadPool
from legacypipe.forward import provenance

def decam_image(photom):
    """Path of the CP image of a legacyzpts star file, on the read-only mount."""
    p = photom.replace('-photom.fits', '.fits.fz'); k = p.find('/zpt/')
    return '/dvs_ro/cfs/cdirs/cosmo/staging/' + p[k + 5:] if k >= 0 else p

def write(D, M, E, V, src):
    ne = len(E)
    P, T, Hm = V.T; ok = np.isfinite(T) & (T > -20.) & (T < 40.); okp = ok & np.isfinite(P) & (P > 700.) & (P < 850.)
    O = Table({M['expkey']: np.asarray(E[M['expkey']]), 'pressure': np.where(okp, P, np.nan).astype('f4'), 'temperature': np.where(ok, T, np.nan).astype('f4'),
               'humidity': np.where(ok & (Hm >= 0) & (Hm <= 100), Hm, np.nan).astype('f4'), 'measured': ok})
    O['pressure'].unit = 'hPa'; O['temperature'].unit = 'deg_C'; O['humidity'].unit = 'percent'
    O.meta['comments'] = ['Weather of the exposure from the image header (%s).' % src, 'measured: valid temperature. Missing pressure, or measured = false: the fit uses the nominal values of meta.json.']
    O.meta['provenance'] = provenance.meta(files=False)
    O.write(D + '/weather.ecsv', overwrite=True); os.chmod(D + '/weather.ecsv', 0o640)
    print('%s %s: %d exposures, %d with measured temperature, %d of them with pressure; temperature median %.1f C (rms %.1f), pressure median %.1f hPa (rms %.2f)'
          % (M['camera'], M['band'], ne, ok.sum(), okp.sum(), np.median(T[ok]), T[ok].std(), np.median(P[okp]), P[okp].std()), flush=True)
    print('WEATHERDONE', flush=True)

def main():
    import fitsio
    provenance.begin(); D = sys.argv[1]; nthr = int(sys.argv[2]) if len(sys.argv) > 2 else 8; M = json.load(open(D + '/meta.json')); E = Table.read(D + '/exposures.ecsv'); ne = len(E)
    if M['camera'] == 'lsstcam':                                          # table of dp2_fetch_weather.py (already in hPa, deg C, percent)
        wf = sys.argv[3] if len(sys.argv) > 3 else os.environ['FORWARD_DATA_DIR'] + '/lsstcam/dp2/selections/distort-v1-weather.ecsv'
        Wt = Table.read(wf); key = np.asarray(E[M['expkey']]).astype(np.int64); wv = np.asarray(Wt['visit']).astype(np.int64); o = np.argsort(wv)
        k = np.clip(np.searchsorted(wv[o], key), 0, len(wv) - 1); hit = wv[o][k] == key
        V = np.stack([np.where(hit, np.asarray(Wt[c], dtype=float)[o][k], np.nan) for c in ('pressure', 'temperature', 'humidity')], 1); write(D, M, E, V, 'LSSTCam: PRESSURE, AIRTEMP, HUMIDITY of a visit image (%s)' % os.path.basename(wf)); return
    if M['camera'] != 'decam': raise SystemExit('no weather source defined for camera %s' % M['camera'])
    files = np.asarray(E['file']).astype(str)
    def rd(i):
        v = [np.nan, np.nan, np.nan]
        try:
            h = fitsio.read_header(decam_image(files[i]), ext=0)
            for j, k in enumerate(('PRESSURE', 'OUTTEMP', 'HUMIDITY')):
                try: v[j] = float(h[k])
                except Exception: pass
        except Exception: pass
        return v
    with ThreadPool(nthr) as tp: V = np.array(tp.map(rd, range(ne), chunksize=50))
    write(D, M, E, V, 'DECam: PRESSURE, OUTTEMP, HUMIDITY of the CP image')

if __name__ == '__main__': main()
