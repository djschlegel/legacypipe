"""Test values for an independent implementation (any language) of the focal-plane PSF and astrometry files; fprender.py
is the reference.  One star on one CCD of one exposure: every intermediate quantity of the evaluation, numbered as the
steps of the file-format description, the unit-flux model on the central 7 x 7 pixels and the brighter-fatter term.
Writes ECSV and the same table as plain text (name value unit # description).
usage: python -m legacypipe.forward.fp_testvec CALIBDIR EXPNUM CCD X Y GR RZ FLUX OUTBASE"""
import sys, numpy as np
from legacypipe.forward import fprender, fppaths
from legacypipe.forward.fprender import _grid_interp, n1_std
from astropy.table import Table
cd, e, ccd = sys.argv[1], sys.argv[2], sys.argv[3]; X, Y, gr, rz, flux = [float(v) for v in sys.argv[4:9]]; out = sys.argv[9]
pf, af = fppaths.find_product(cd, 'psf', int(e)), fppaths.find_product(cd, 'astrom', int(e))      # CALIBDIR: a run directory, $FORWARD_CALIB_DIR/<camera>/<run>
from legacypipe.forward.sed import psf_lam
c = fprender.Calib(pf, astrom_fn=af, calib_dir=cd)
xi0, eta0, ra, dec, J0 = c.pixel_geometry(ccd, X, Y)            # a sky position whose WCS pixel is (X, Y)
p = c.locate(ccd, ra, dec); sed = c.sed(gr, rz)
dE, dN = c.displacements(ccd, p['xw'], p['yw'], p['xi'], p['eta'], sed)
m3, lop = c.moments(ccd, p['xp'], p['yp'], p['xi'], p['eta'], sed, dE, dN)
H = 15; r = c.render(ccd, ra, dec, flux, gr=gr, rz=rz, half=H)
rows = []
def add(name, val, unit, desc): rows.append((name, float(val), unit, desc))
add('RA', ra, 'deg', 'input: right ascension at the epoch of the exposure'); add('DEC', dec, 'deg', 'input: declination')
add('GR', gr, 'mag', 'input: g-r'); add('RZ', rz, 'mag', 'input: r-z'); add('FLUX', flux, 'nanomaggy', 'input: flux (PSF normalized to 1 within NORMRAD)')
add('XI', p['xi'], 'deg', 'A1: gnomonic xi (East)'); add('ETA', p['eta'], 'deg', 'A1: gnomonic eta (North)')
add('XW', p['xw'], 'pixel', 'A2: WCS polynomial x (0-indexed)'); add('YW', p['yw'], 'pixel', 'A2: WCS polynomial y (0-indexed)')
add('SX', p['static'][0], 'pixel', 'A3: static map x shift (times STATAMP)'); add('SY', p['static'][1], 'pixel', 'A3: static map y shift')
add('XP', p['xp'], 'pixel', 'A3: XW + SX'); add('YP', p['yp'], 'pixel', 'A3: YW + SY')
add('J11', p['J'][0, 0], 'arcsec/pixel', 'A4: dEast/dx'); add('J12', p['J'][0, 1], 'arcsec/pixel', 'A4: dEast/dy')
add('J21', p['J'][1, 0], 'arcsec/pixel', 'A4: dNorth/dx'); add('J22', p['J'][1, 1], 'arcsec/pixel', 'A4: dNorth/dy')
add('SMOOTH_E', p['smooth'][0], 'mas', 'A5: SMOOTH at (XP, YP), East'); add('SMOOTH_N', p['smooth'][1], 'mas', 'A5: SMOOTH at (XP, YP), North')
add('X', p['x'], 'pixel', 'A6: final x of the star (0-indexed)'); add('Y', p['y'], 'pixel', 'A6: final y of the star (0-indexed)')
wr, lr = c.refsed
for k in range(len(sed[0])):
    add('REFW%02d' % k, wr[k], '', 'B: reference-star photon weight of bin %d (REFGR, REFRZ)' % k); add('REFLAM%02d' % k, lr[k], 'nm', 'B: reference-star mean wavelength of bin %d' % k)
for k in range(len(sed[0])):
    add('W%02d' % k, sed[0][k], '', 'B: photon weight of bin %d' % k); add('LAM%02d' % k, sed[1][k], 'nm', 'B: mean wavelength of bin %d' % k)
tE, tN = _grid_interp(c.refract[c.ic[ccd]], p['xw'], p['yw'], c.step, c.node0)
add('TE', tE, '', 'C1: REFRACT at (XW, YW), East'); add('TN', tN, '', 'C1: REFRACT at (XW, YW), North')
for k in range(len(sed[0])):
    add('DE%02d' % k, dE[k], 'arcsec', 'C1: East displacement of bin %d' % k); add('DN%02d' % k, dN[k], 'arcsec', 'C1: North displacement of bin %d' % k)
cs = c.cstat[ccd]; mst = cs[0] + (p['xp'] - 1023.5) / 1024. * cs[1] + (p['yp'] - 2047.5) / 2048. * cs[2]
for n_, v in zip(('SXX', 'SYY', 'SXY'), mst): add('STAT_' + n_, v, 'arcsec2', 'C2: CCD_STATIC moments at (XP, YP)')
from scipy.ndimage import map_coordinates
img, stp, c0 = c.mom; co = [[p['eta'] * 60. / stp + c0], [p['xi'] * 60. / stp + c0]]
for n_, pl in zip(('SXX', 'SYY', 'SXY'), img): add('MAP_' + n_, map_coordinates(pl, co, order=1, mode='constant')[0], 'arcsec2', 'C2: MOMENT_MAP at (XI, ETA)')
w = sed[0] / sed[0].sum(); q = -2. * np.log(psf_lam(sed[1], c.lref) / c.lref); Q = w @ q
add('QW', Q, '', 'C2: photon-weighted mean of -2 ln(lambda/LREF)')
add('COVE', w @ ((q - Q) * (dE - w @ dE)), 'arcsec', 'C2: weighted covariance of q with the East displacement')
add('COVN', w @ ((q - Q) * (dN - w @ dN)), 'arcsec', 'C2: weighted covariance of q with the North displacement')
add('SIG2', c.sig2, 'arcsec2', 'C2: (ANA_FWHM/2.3548)^2 - PIXSCALE^2/12')
for n_, v in zip(('SXX', 'SYY', 'SXY'), m3): add(n_, v, 'arcsec2', 'C2: total second moments of the star')
add('LOPE', lop[0], 'arcsec3', 'C2: lopsided coefficient East'); add('LOPN', lop[1], 'arcsec3', 'C2: lopsided coefficient North')
c.wing, wsave = None, c.wing
for rr in (0., 0.5, 1., 2., 3.):
    add('ANA_R%.1f' % rr, c.ana(np.array(rr * rr)), '', 'D1: analytic profile A(r) at r = %.1f arcsec (no wing table)' % rr)
c.wing = wsave
for rr in (3., 5., 10., 20.) if c.wing is not None else ():
    add('WING_R%.0f' % rr, c.wing_at(np.array(rr * rr))[0], '', 'D2: wing table at r = %.0f arcsec' % rr)
qt = c.quad_tables(p['xi'], p['eta']) if c.wingq is not None else None
for (ae, an) in ((2., 0.), (1.5, 1.5), (0., 4.)) if qt is not None else ():
    add('QUAD_%.1f_%.1f' % (ae, an), c.quad_term(qt, np.array(ae), np.array(an)), '', 'D3: wing quadrupole at (E, N) = (%.1f, %.1f) arcsec' % (ae, an))
g = c.grid_at(p['xi'], p['eta'], m3, lop).reshape(c.ng, c.ng); m0 = c.ng // 2
for (i, j) in ((0, 0), (1, 0), (0, 1), (3, -2)):
    add('GRID_%+d_%+d' % (i, j), g[m0 + j, m0 + i], '', 'D4: small-scale map at the node %+d East, %+d North of the center' % (i, j))
if c.pca is not None:
    M_ = c.pca_outer(p['xi'], p['eta'], sed[0], dE, dN, c.grid_at(p['xi'], p['eta'], m3, lop))[0]; h_ = M_.shape[0] // 2
    add('PAF', np.rad2deg(c.field_north(p['xi'], p['eta'])), 'deg', 'D5: position angle at the star of the second axis of the wing maps')
    for (i, j) in ((10, 0), (0, 10), (12, 12), (-15, 15), (0, -25)):
        add('WMAP_%+d_%+d' % (i, j), M_[h_ + j, h_ + i], '', 'D5: wing maps convolved with the core, node %+d East, %+d North of the star' % (i, j))
add('IX', r['ix'], 'pixel', 'E: stamp center pixel x = round(X)'); add('IY', r['iy'], 'pixel', 'E: stamp center pixel y = round(Y)')
for j in range(-3, 4):
    for i in range(-3, 4):
        add('U_%+d_%+d' % (i, j), r['unit'][H + j, H + i], '', 'E: unit model at pixel (IX%+d, IY%+d), before brighter-fatter' % (i, j))
add('SUM31', r['unit'].sum(), '', 'E: sum of the unit model over the 31 x 31 stamp centered on (IX, IY)')
for j in range(-3, 4):
    for i in range(-3, 4):
        add('BF_%+d_%+d' % (i, j), r['bf'][H + j, H + i], 'nanomaggy', 'F: brighter-fatter term at (IX%+d, IY%+d), FLUX, sky 0, 31 x 31 stamp' % (i, j))
T = Table(rows=rows, names=['name', 'value', 'unit', 'description'])
T.meta['comments'] = ['Test values for an independent implementation of the focal-plane PSF and astrometry files (reference: fprender.py).',
                      'Files: %s and %s (relative to $FORWARD_CALIB_DIR), with the star library and static map named in HDU FILES.' % (fppaths.relpath(pf), fppaths.relpath(af)),
                      'CCD %s. The sky position is the one whose WCS-polynomial pixel is (%.3f, %.3f). Step labels as in the format description.' % (ccd, X, Y)]
T.write(out + '.ecsv', format='ascii.ecsv', overwrite=True)
with open(out + '.txt', 'w') as f:
    for l in T.meta['comments']: f.write('# ' + l + '\n')
    f.write('# columns: name value unit, then # and a description; unit "-" means dimensionless\n')
    for n_, v, u, d in rows: f.write('%-12s %26.17e %-14s # %s\n' % (n_, v, u or '-', d))
print('wrote', out, len(T), 'rows')
for n_, v, u, d in rows:
    if n_[:2] not in ('W0', 'W1', 'LA', 'DE', 'DN', 'RE', 'U_', 'BF') or n_ in ('W00', 'LAM00', 'DE00', 'DN00', 'U_+0_+0', 'U_+1_+0', 'BF_+0_+0', 'BF_+1_+0', 'REFW00', 'REFLAM00'): print(n_, v)
