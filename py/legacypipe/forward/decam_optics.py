#!/usr/bin/env python
"""
DECam optics from the batoid ray-trace model (nominal focus): as a function of
field radius and wavelength, the image centroid (lateral color), the geometric
spot second moments (size, ellipticity) and the wavefront Zernikes.
usage: python -m legacypipe.forward.decam_optics OUTPREFIX
"""
import sys
import numpy as np
import batoid
out = sys.argv[1]
tel = batoid.Optic.fromYaml('DECam.yaml')
# plate scale: trace a small field offset at 640 nm
def centroid(thx, thy, lam, nrad=40, naz=120):
    rv = batoid.RayVector.asPolar(optic=tel, wavelength=lam * 1e-9, theta_x=np.deg2rad(thx), theta_y=np.deg2rad(thy),
                                  nrad=nrad, naz=naz)
    tr = tel.trace(rv)
    ok = ~tr.vignetted
    x, y = tr.x[ok], tr.y[ok]
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    return mx, my, np.mean(dx * dx), np.mean(dy * dy), np.mean(dx * dy), ok.mean()
x1 = centroid(0.1, 0., 640.)[0]; x0 = centroid(0., 0., 640.)[0]
scale = 0.1 * 3600. / (x1 - x0)          # arcsec per metre
print('plate scale %.3f arcsec/mm' % (scale / 1000.))
bands = {'g': [400, 430, 460, 480, 500, 530, 550], 'r': [565, 600, 640, 680, 715], 'z': [850, 880, 915, 950, 990]}
radii = np.array([0., 0.2, 0.4, 0.6, 0.8, 0.95, 1.05, 1.1])
rows = []
for b, lams in bands.items():
    lref = lams[len(lams) // 2]
    for r in radii:
        ref = centroid(r, 0., lref)
        for lam in lams:
            mx, my, mxx, myy, mxy, fok = centroid(r, 0., lam)
            # radial = x direction (field point on +x axis)
            rows.append((b, r, lam, (mx - ref[0]) * scale * 1000., (my - ref[1]) * scale * 1000.,
                         np.sqrt(0.5 * (mxx + myy)) * scale, (mxx - myy) / (mxx + myy), 2 * mxy / (mxx + myy), fok))
print('# band  r[deg]  lambda[nm]  lateral(radial)[mas]  geometric spot sigma["]  e1(radial)  vignetted-ok frac')
for rr in rows:
    print('  %s  %4.2f  %4i   %8.1f   %6.3f   %+.3f   %.3f' % (rr[0], rr[1], rr[2], rr[3], rr[5], rr[6], rr[8]))
np.save(out + '-rows.npy', np.array(rows, dtype=object))
# Zernikes at a few field points (for diffraction PSFs later)
try:
    for b, lam in [('g', 480), ('r', 640), ('z', 915)]:
        for r in [0., 0.6, 1.05]:
            z = batoid.zernike(tel, np.deg2rad(r), 0., lam * 1e-9, jmax=22, nx=128, eps=0.33)
            print('zernike %s r=%.2f (waves) z4..z11:' % (b, r), np.round(z[4:12], 3))
except Exception as ex:
    print('zernike failed', repr(ex))
