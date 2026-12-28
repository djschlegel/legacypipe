"""Our own bit masks of LSSTCam exposures, at full resolution, one file per exposure:
    $FORWARD_DATA_DIR/lsstcam/mask/<night>/mask-<visit>.fits
One image per CCD, HDU name = CCD name (R13_S10), 32-bit integers, losslessly compressed (FITS tile compression, GZIP; funpack makes plain images of them).  A CCD without
an HDU, and an exposure without a file, has no bit set.  Only what we find goes in here, not the flags of Rubin's own MASK plane.

Bits (value 2^bit; also in the primary header, keywords BIT16, BIT17, ...):
    16  STRAY_LIGHT       bar of stray light (stray_light.py)
    17  SATELLITE_TRACK   track of a satellite or meteor (satellite_tracks.py)
Bits 0 to 14 are those of Rubin's MASK plane (BAD ... UNMASKED_NAN) and are never used here, so that the two masks can be combined with a bitwise OR.
A new kind of mask takes the next free bit: add it to BITS (and to ZERO_WEIGHT if its pixels are not to be used) and write it with update(), which leaves the other bits as they are.

Pixels.  The active area only, without prescan and overscan, in the order of Rubin's visit images: 4096 x 4004 (x, y; e2v) or 4072 x 4000 (ITL), the same pixels as IMAGE and MASK there.
A raw frame is 16 amplifiers.  Take the pixels of DATASEC of each and put them at the place given by its DETSEC (sections written backwards are reversed); the raw frame is then upside down:
    raw pixel at (X, Y), counted from 1 as in DETSEC   <->   mask pixel (x, y) = (X - 1, H - Y), counted from 0,   H = number of rows
(checked on 299 raw frames of 75 CCDs of both kinds).  raw_amplifier() does this.
FORWARD_PIXEL_MASK=0 in the environment: these masks are not used.  FORWARD_MASK_DIR: read and write them below this directory instead of $FORWARD_DATA_DIR (tests)."""
import os, re, datetime, numpy as np
from legacypipe.forward import fppaths
BITS = {16: ('STRAY_LIGHT', 'bar of stray light'), 17: ('SATELLITE_TRACK', 'track of a satellite or meteor')}
ZERO_WEIGHT = ('STRAY_LIGHT', 'SATELLITE_TRACK')          # pixels with these bits get zero weight in bricks
def bit(name): return next(b for b, (n, _) in BITS.items() if n == name)
def value(names): return sum(1 << bit(n) for n in names)
def mask_file(visit, write=False):
    d = os.environ.get('FORWARD_MASK_DIR', '').strip() or fppaths.data_dir(write=write)
    return '%s/lsstcam/mask/%d/mask-%d.fits' % (d, int(visit) // 100000, int(visit))
def read(visit, ccdname, write=False):
    """The bit mask of a CCD (int32, rows x columns), None if no bit is set"""
    fn = mask_file(visit, write)
    if not os.path.exists(fn): return None
    from astropy.io import fits
    with fits.open(fn, memmap=False) as F: return np.array(F[str(ccdname).strip()].data, np.int32) if str(ccdname).strip() in F else None
def zero_weight(visit, ccdname, slc=None):
    """Pixels not to be used (bool; of the part slc = (rows, columns)), None if there are none"""
    if os.environ.get('FORWARD_PIXEL_MASK', '1') == '0': return None
    m = read(visit, ccdname)
    if m is None: return None
    m = (m[slc] if slc is not None else m) & value(ZERO_WEIGHT); return m != 0 if m.any() else None
def _section(s): return [int(v) for v in re.findall(r'\d+', s)]
def raw_amplifier(mask, detsec, datasec=None, shape=None):
    """The part of a CCD mask that belongs to a raw amplifier with this DETSEC, in the pixel order of the amplifier; with DATASEC and the shape (rows, columns) of the raw amplifier image: at its
    place in that image, 0 in prescan and overscan"""
    a, b, c, d = _section(detsec); r = mask[::-1][min(c, d) - 1:max(c, d), min(a, b) - 1:max(a, b)]; r = r[:, ::-1] if a > b else r; r = r[::-1] if c > d else r
    if datasec is None: return r
    x0, x1, y0, y1 = _section(datasec); o = np.zeros(shape, mask.dtype); o[y0 - 1:y1, x0 - 1:x1] = r; return o
def update(visit, band, name, ccds, note='', overwrite=False):
    """Set one bit of an exposure: ccds = {CCD name: bool image (rows x columns)}; the other bits stay.  Without overwrite nothing is changed if the exposure has this bit already.  Returns the file or None."""
    from astropy.io import fits
    fn = mask_file(visit, True); b = bit(name); D = {}; notes = {}
    if os.path.exists(fn):
        with fits.open(fn, memmap=False) as F:
            for h in F[1:]: D[h.name] = np.array(h.data, np.int32)
            notes = {i: str(F[0].header.get('NOTE%d' % i, '')) for i in BITS}
        if not overwrite and any((m & (1 << b)).any() for m in D.values()): return None
        for m in D.values(): m &= ~np.int32(1 << b)
    for n, m in ccds.items(): D[n] = D.get(n, np.zeros(m.shape, np.int32)) | (np.asarray(m, bool) * np.int32(1 << b))
    D = {n: D[n] for n in sorted(D) if D[n].any()}; notes[b] = note; p = fits.PrimaryHDU(); h = p.header
    h['VISIT'] = (int(visit), 'LSSTCam visit = raw exposure'); h['BAND'] = band; h['NCCD'] = (len(D), 'CCDs with a bit set (one HDU each)')
    for i, (n, t) in BITS.items():
        h['BIT%d' % i] = (n, 'value %d: %s' % (1 << i, t)); h['FRAC%d' % i] = (round(float(sum((m & (1 << i) != 0).sum() for m in D.values()) / (189 * 4002. * 4086.)), 4), 'share of the focal plane with bit %d' % i)
        if notes.get(i): h['NOTE%d' % i] = notes[i][:66]
    h['CREATED'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    for t in ('Bit masks made by us (legacypipe.forward.pixel_masks), 32-bit integers.', 'One image per CCD; a CCD without an HDU has no bit set.', 'Pixels: active area, no prescan or overscan, same order as the IMAGE',
              'and MASK planes of the visit image of this CCD from Rubin.', 'Raw frame: put DATASEC of each amplifier at its DETSEC.  Raw pixel', '(X, Y), counted from 1, is then mask pixel x = X - 1, y = NAXIS2 - Y,', 'counted from 0 (the raw frame is upside down).'): h['COMMENT'] = t
    H = [p] + [fits.CompImageHDU(m, name=n, compression_type='GZIP_1', tile_shape=(min(200, m.shape[0]), m.shape[1])) for n, m in D.items()]
    for e in H[1:]: e.header['CCDNAME'] = e.name; e.header['VISIT'] = int(visit)
    fppaths.makedirs(os.path.dirname(fn)); fits.HDUList(H).writeto(fn + '.part', overwrite=True, checksum=True); os.chmod(fn + '.part', 0o640); os.replace(fn + '.part', fn); return fn
