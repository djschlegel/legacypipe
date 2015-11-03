if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
import pylab as plt
import numpy as np

from astrometry.util.plotutils import *
from astrometry.libkd.spherematch import match_radec
from astrometry.util.fits import *

#def main():
path='/project/projectdirs/cosmo/www/temp/dstn/'
c0='cosmos0/tractor/149/tractor-1498p022.fits'
c1='cosmos1/tractor/149/tractor-1498p022.fits'
T0 = fits_table(os.path.join(path,c0))
T1 = fits_table(os.path.join(path,c1))

print 'T0', len(T0)
print 'T1', len(T1)

I,J,d = match_radec(T0.ra, T0.dec, T1.ra, T1.dec, 1./3600,
                    nearest=True)

unmatched0 = np.zeros(len(T0), bool)
unmatched0[I] = True
un0 = T0[unmatched0 == True] #T0[np.logical_not(unmatched0)]
print len(un0), 'unmatched in T0'

unmatched1 = np.zeros(len(T1), bool)
unmatched1[J] = True
un1 = T1[unmatched1 == True]
print len(un1), 'unmatched in T1'


T0.cut(I)
T1.cut(J)
print len(T0), 'matched'

print len(T0), len(T1)

print T0.ra[:10]
print T1.ra[:10]

image0='cosmos0/coadd/149/1498p022/decals-1498p022-image.jpg'
image1='cosmos1/coadd/149/1498p022/decals-1498p022-image.jpg'
img0 = plt.imread(os.path.join(path,image0))
img0 = np.flipud(img0)

img1 = plt.imread(os.path.join(path,image1))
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

plt.clf()
rows,cols = 10,15
for i in range(rows*cols):
    plt.subplot(rows, cols, i+1)
    iy = np.round(un0.by).astype(int)
    ix = np.round(un0.bx).astype(int)
    dimshow(img1[iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
plt.savefig('un2.png')

plt.clf()
rows,cols = 10,15
for i in range(rows*cols):
    plt.subplot(rows, cols, i+1)
    iy = np.round(un0.by).astype(int)
    ix = np.round(un0.bx).astype(int)
    dimshow(img1[iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
plt.savefig('un1.png')


#real vs. tractor uncertainties
def tractor_estimates(T0,T1,T2,T3, model_var):
    model_var['decam_flux']= 1./np.mean(np.array([T0.decam_flux_ivar[:,1],T1.decam_flux_ivar[:,1],T2.decam_flux_ivar[:,1],T3.decam_flux_ivar[:,1]]),axis=0) #gband 
    model_var['wise_flux']= 1./np.mean(np.array([T0.wise_flux_ivar[:,1],T1.wise_flux_ivar[:,1],T2.wise_flux_ivar[:,1],T3.wise_flux_ivar[:,1]]),axis=0) #W2 band
    model_var['ra']= 1./np.mean(np.array([T0.ra_ivar,T1.ra_ivar,T2.ra_ivar_ivar,T3.ra_ivar_ivar]),axis=0) 
    model_var['dec']= 1./np.mean(np.array([T0.dec_ivar,T1.dec_ivar,T2.dec_ivar,T3.dec_ivar]),axis=0) 

def true_var(Tvals0,Tvals1,Tvals2,Tvals3):
    m=np.mean(np.array([Tvals0,Tvals1,Tvals2,Tvals3]),axis=0) #gband 
    m2=np.mean(np.array([Tvals0**2,Tvals1**2,Tvals2**2,Tvals3**2]),axis=0) #gband 
    var=m2-m**2

def true_estimates(T0,T1,T2,T3, true_var):
    true_var['decam_flux']= true_var(T0.decam_flux[:,1],T1.decam_flux[:,1],T2.decam_flux[:,1],T3.decam_flux[:,1]) #gband 
    true_var['wise_flux']= true_var(T0.wise_flux[:,1],T1.wise_flux[:,1],T2.wise_flux[:,1],T3.wise_flux[:,1]) #gband 
    true_var['ra']= true_var(T0.ra[:,1],T1.ra[:,1],T2.ra[:,1],T3.ra[:,1]) #gband 
    true_var['dec']= true_var(T0.dec[:,1],T1.dec[:,1],T2.dec[:,1],T3.dec[:,1]) #gband 

#true_var={}
#true_estimates(T0,T1,T2,T3, true_var)
#model_var={}
#tractor_estimates(T0,T1,T2,T3, model_var)
#main()
