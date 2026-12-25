#!/usr/bin/env python
"""
Precomputed DECam optical PSF table from the batoid design model at nominal focus.
The design is axisymmetric, so one table versus field radius covers the focal plane: a star at
position angle phi uses the table at its radius rotated by phi.
For each band: images I[r, lambda, y, x] on an oversampled grid (0.0262", +-1.31") in a frame with
+x = radially outward (sky field angle) and +y = tangential, in arcsec on the sky.  Each image is the
geometric ray spot (vignetted rays dropped) convolved with the diffraction pattern of the annular
4-m pupil (GalSim Airy, obscuration 0.33), and is positioned relative to the chief-ray position at
the band's reference wavelength, so the image centroids carry the lateral color.
usage: python -m legacypipe.forward.optics_table OUTDIR [band ...]
"""
import sys, os, time
import numpy as np
import batoid, galsim
from multiprocessing import get_context
from legacypipe.forward import provenance
provenance.begin()
out = sys.argv[1]; bands = sys.argv[2:] or ['g', 'r', 'z']
tel = batoid.Optic.fromYaml('DECam.yaml')
LREF = {'g': 480., 'r': 640., 'z': 915.}
LAMS = {'g': np.arange(390., 561., 10.), 'r': np.arange(550., 721., 10.), 'z': np.arange(830., 1011., 10.)}
RADII = np.round(np.arange(0., 1.121, 0.02), 3)
OS = 0.0262; HW = 50; GX = (np.arange(-HW, HW + 1)) * OS          # arcsec
D = 3.934; OBS = 0.33                                              # effective aperture (m), obscuration

def trace(r, lam, nrad=60, naz=180):
    rv = batoid.RayVector.asPolar(optic=tel, wavelength=lam * 1e-9, theta_x=np.deg2rad(r), theta_y=0.,
                                  nrad=nrad, naz=naz)
    tr = tel.trace(rv); ok = ~tr.vignetted
    return tr.x[ok], tr.y[ok], ok.mean()

def chief(r, lam):
    x, y, _ = trace(r, lam, nrad=20, naz=60)
    return x.mean(), y.mean()

def scales(r, lam):
    """arcsec per metre: radial (local derivative) and tangential."""
    h = 0.01
    xp = chief(r + h, lam)[0]; xm = chief(max(r - h, 0.), lam)[0]
    rad = (r + h - max(r - h, 0.)) * 3600. / (xp - xm)
    if r > 0:
        tan = r * 3600. / chief(r, lam)[0]
    else:
        tan = rad
    return rad, tan

def one(args):
    band, ir, r = args
    lref = LREF[band]
    x0, y0 = chief(r, lref)
    srad, stan = scales(r, lref)
    imgs = np.zeros((len(LAMS[band]), 2 * HW + 1, 2 * HW + 1), np.float32)
    cen = np.zeros((len(LAMS[band]), 2)); mom = np.zeros((len(LAMS[band]), 3)); vig = np.zeros(len(LAMS[band]))
    for il, lam in enumerate(LAMS[band]):
        x, y, fok = trace(r, lam)
        u = (x - x0) * srad; v = (y - y0) * stan                   # arcsec: radial, tangential
        cen[il] = u.mean(), v.mean(); du, dv = u - u.mean(), v - v.mean()
        mom[il] = np.mean(du * du), np.mean(dv * dv), np.mean(du * dv); vig[il] = fok
        # geometric spot as a GalSim image (cloud-in-cell onto the grid), then convolve with diffraction
        H = np.zeros((2 * HW + 1, 2 * HW + 1))
        fx = u / OS + HW; fy = v / OS + HW
        i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int); tx = fx - i0; ty = fy - j0
        for di, wx in ((0, 1 - tx), (1, tx)):
            for dj, wy in ((0, 1 - ty), (1, ty)):
                ii = i0 + di; jj = j0 + dj; ok = (ii >= 0) & (ii <= 2 * HW) & (jj >= 0) & (jj <= 2 * HW)
                np.add.at(H, (jj[ok], ii[ok]), (wx * wy)[ok])
        H /= len(u)
        geo = galsim.InterpolatedImage(galsim.Image(H, scale=OS), x_interpolant='linear', normalization='flux',
                                       calculate_stepk=False, calculate_maxk=False)
        airy = galsim.Airy(lam=lam, diam=D, obscuration=OBS, scale_unit=galsim.arcsec)
        img = galsim.Convolve(geo, airy).drawImage(nx=2 * HW + 1, ny=2 * HW + 1, scale=OS, method='no_pixel')
        imgs[il] = img.array
    return band, ir, imgs, cen, mom, vig, srad, stan

if __name__ == '__main__':
    os.makedirs(out, exist_ok=True)
    jobs = [(b, ir, r) for b in bands for ir, r in enumerate(RADII)]
    t0 = time.time()
    nproc = int(os.environ.get('NPROC', '32'))
    with get_context('fork').Pool(nproc) as P:
        res = P.map(one, jobs)
    for b in bands:
        nl = len(LAMS[b]); nr = len(RADII)
        I = np.zeros((nr, nl, 2 * HW + 1, 2 * HW + 1), np.float32); C = np.zeros((nr, nl, 2)); M = np.zeros((nr, nl, 3))
        V = np.zeros((nr, nl)); S = np.zeros((nr, 2))
        for bb, ir, imgs, cen, mom, vig, srad, stan in res:
            if bb != b: continue
            I[ir] = imgs; C[ir] = cen; M[ir] = mom; V[ir] = vig; S[ir] = srad, stan
        from legacypipe.forward import fpio
        fpio.write_optics(os.path.join(out, 'optics-%s.fits' % b), b, I, C, M, V, S, RADII, LAMS[b], LREF[b], OS); provenance.stamp(os.path.join(out, 'optics-%s.fits' % b))
        k = list(RADII).index(1.04)
        print('%s: lateral color at r=1.04 deg (mas, radial) vs lambda:' % b,
              ' '.join('%.0f:%+.0f' % (l, 1000 * c) for l, c in zip(LAMS[b], C[k, :, 0])))
        print('%s: spot sigma (") at %s:' % (b, LREF[b]),
              ' '.join('r%.1f %.3f' % (r, np.sqrt(0.5 * M[i, np.argmin(abs(LAMS[b] - LREF[b])), :2].sum())) for i, r in enumerate(RADII) if i % 10 == 0))
    print('done %.0f s' % (time.time() - t0))
