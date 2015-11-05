if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
import pylab as plt
import numpy as np
import pickle

from astrometry.util.plotutils import *
from astrometry.libkd.spherematch import match_radec
from astrometry.util.fits import *

#def main():
path='/project/projectdirs/cosmo/www/temp/dstn/'
#nearest ra,dec to all cosmos "0" objects
T={}
T['0'] = fits_table(os.path.join(path,'cosmos0/tractor/149/tractor-1498p022.fits'))
T['1'] = fits_table(os.path.join(path,'cosmos1/tractor/149/tractor-1498p022.fits'))
I,J,d = match_radec(T['0'].ra, T['0'].dec, T['1'].ra, T['1'].dec, 1./3600,
                    nearest=True)
T['1'].cut(J)
T['0'].cut(I)
#get test data
flux={}
ivar={}
for i in range(2):
    flux[str(i)],ivar[str(i)]= {},{}
    for ctype in set(T['0'].type):
        flux[str(i)][ctype],ivar[str(i)][ctype]={},{}

for i in range(2):            
    for ctype in set(T['0'].type):
        for band,iband in zip(['g','r','z'],[1,2,4]):
            index= np.logical_and(T['0'].type == ctype,T['1'].type == ctype)
            flux[str(i)][ctype][band]= T[str(i)].decam_flux[index,iband]  #gband
            ivar[str(i)][ctype][band]= T[str(i)].decam_flux_ivar[index,iband] 


#get 1-3 for comparison
#for i in range(1,4):
#    ith='cosmos%d/tractor/149/tractor-1498p022.fits' % i
#    T[str(i)] = fits_table(os.path.join(path,ith))
#    T0_copy= T['0'].copy()
#    I,J,d = match_radec(T0_copy.ra, T0_copy.dec, T[str(i)].ra, T[str(i)].dec, 1./3600,
#                        nearest=True)
#    T[str(i)].cut(J)
#    T0_copy.cut(I)
#    by_type(T0_copy,T[str(i)])


fout=open('kaylan_py/cosmos.pickle','w')
pickle.dump((flux,ivar),fout)
fout.close()

#unmatched0 = np.zeros(len(T0), bool)
#unmatched0[I] = True
#un0 = T0[unmatched0 == True] #T0[np.logical_not(unmatched0)]
#print len(un0), 'unmatched in T0'
#
#unmatched1 = np.zeros(len(T1), bool)
#unmatched1[J] = True
#un1 = T1[unmatched1 == True]
#print len(un1), 'unmatched in T1'
#
#
#T0.cut(I)
#print len(T0), 'matched'
#
#print len(T0), len(T1)
#
#print T0.ra[:10]
#print T1.ra[:10]


#plot images
img={}
image1='cosmos1/coadd/149/1498p022/decals-1498p022-image.jpg'
for i in range(4):
    img[str(i)] = plt.imread(os.path.join(path,'cosmos%d/coadd/149/1498p022/decals-1498p022-image.jpg' % i))
    img[str(i)] = np.flipud(img[str(i)])

H,W,three = img['0'].shape
print 'H,W,x', H,W,three

S = 25
iy = np.round(T0_copy.by).astype(int)
ix = np.round(T0_copy.bx).astype(int)
T0_copy.cut((ix > S) * (iy > S) * (ix < (W-S-1)) * (iy < (H-S-1)))
iy = np.round(T0_copy.by).astype(int)
ix = np.round(T0_copy.bx).astype(int)

plt.subplots_adjust(hspace=0, wspace=0,
                    left=0.05, right=0.95, bottom=0.05, top=0.95)
plt.clf()
rows,cols = 10,15
for subset in [0,3]:
    for i in range(rows*cols):
        plt.subplot(rows, cols, i+1)
        #iy = np.round(un0.by).astype(int)
        #ix = np.round(un0.bx).astype(int)
        dimshow(img[str(subset)][iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
    plt.savefig('un%d.png' % subset)
    plt.clf()


