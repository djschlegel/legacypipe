if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
import pylab as plt
import numpy as np

from astrometry.util.plotutils import *
from astrometry.libkd.spherematch import match_radec
from astrometry.util.fits import *

def main():
    T0 = fits_table('c0/tractor/149/tractor-1498p017.fits')
    T1 = fits_table('c1/tractor/149/tractor-1498p017.fits')
    
    print 'T0', len(T0)
    print 'T1', len(T1)
    
    I,J,d = match_radec(T0.ra, T0.dec, T1.ra, T1.dec, 1./3600,
                        nearest=True)
    
    unmatched0 = np.zeros(len(T0), bool)
    unmatched0[I] = True
    un0 = T0[np.logical_not(unmatched0)]
    print len(un0), 'unmatched in T0'
    
    unmatched1 = np.zeros(len(T1), bool)
    unmatched1[J] = True
    un1 = T1[np.logical_not(unmatched1)]
    print len(un1), 'unmatched in T1'
    
    
    T0.cut(I)
    T1.cut(J)
    print len(T0), 'matched'
    
    print len(T0), len(T1)
    
    print T0.ra[:10]
    print T1.ra[:10]
    
    img0 = plt.imread('c0/coadd/149/1498p017/decals-1498p017-image.jpg')
    img0 = np.flipud(img0)

    img1 = plt.imread('c1/coadd/149/1498p017/decals-1498p017-image.jpg')
    img1 = np.flipud(img1)
    
    H,W,three = img0.shape
    print 'H,W,x', H,W,three
    
    S = 25
    iy = np.round(un0.by).astype(int)
    ix = np.round(un0.bx).astype(int)
    un0.cut((ix > S) * (iy > S) * (ix < (W-S-1)) * (iy < (H-S-1)))
    
    plt.subplots_adjust(hspace=0, wspace=0,
                        left=0.05, right=0.95, bottom=0.05, top=0.95)
    plt.clf()
    rows,cols = 10,15
    for i in range(rows*cols):
        plt.subplot(rows, cols, i+1)
        iy = np.round(un0.by).astype(int)
        ix = np.round(un0.bx).astype(int)
        dimshow(img0[iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
    plt.savefig('un0.png')

    plt.clf()
    rows,cols = 10,15
    for i in range(rows*cols):
        plt.subplot(rows, cols, i+1)
        iy = np.round(un0.by).astype(int)
        ix = np.round(un0.bx).astype(int)
        dimshow(img1[iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
    plt.savefig('un1.png')

    

main()
    


