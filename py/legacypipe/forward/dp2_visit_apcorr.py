"""Bright point sources of each visit of a selection from Rubin's catalog (TAP table dp2.Source): aperture fluxes in 12, 17
and 25 pixel radius and the instrumental (electron) flux, for the flux-scale convention of the imcal files (the ratio of the
3.5 arcsec to the 2.4 arcsec aperture) and for checking the photometric scaling.  The RSP token is read from ~/.rsp-token and
is never printed.  usage: python -m legacypipe.forward.dp2_visit_apcorr SELECTION.ecsv OUTDIR      (writes OUTDIR/apsrc-<visit>.ecsv; existing kept)"""
import sys, os, requests, pyvo, numpy as np, time
from pathlib import Path
from astropy.table import Table
s = requests.Session(); s.headers["Authorization"] = "Bearer " + (Path.home() / ".rsp-token").read_text().strip()
svc = pyvo.dal.TAPService("https://data.lsst.cloud/api/tap", session=s); out = sys.argv[2]; os.makedirs(out, exist_ok=True); t0 = time.time()
for v in sorted({int(x) for x in Table.read(sys.argv[1])["visit"]}):
    fn = "%s/apsrc-%d.ecsv" % (out, v)
    if os.path.exists(fn): continue
    for attempt in range(3):
        try:
            t = svc.run_sync("SELECT detector, x, y, psfFlux, ap12Flux, ap17Flux, ap25Flux, apFlux_12_0_instFlux, extendedness FROM dp2.Source WHERE visit = %d AND psfFlux > 300000 AND psfFlux < 8000000" % v, maxrec=200000).to_table(); break
        except Exception as e: t = None; err = e; time.sleep(10)
    if t is None: print("FAILED", v, repr(err)[:150], flush=True); continue
    t.write(fn + ".part", format="ascii.ecsv", overwrite=True); os.rename(fn + ".part", fn); print("%d: %d sources (%.0f s)" % (v, len(t), time.time() - t0), flush=True)
print("APSRCDONE")
