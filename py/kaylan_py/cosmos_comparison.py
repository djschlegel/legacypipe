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
#nearest ra,dec to all cosmos "0" objects
T={}
var_ratio={}
T['0'] = fits_table(os.path.join(path,'cosmos0/tractor/149/tractor-1498p022.fits'))
#get 1-3 for comparison
for i in range(1,4):
    ith='cosmos%d/tractor/149/tractor-1498p022.fits' % i
    T[str(i)] = fits_table(os.path.join(path,ith))
    T0_copy= T['0'].copy()
    I,J,d = match_radec(T0_copy.ra, T0_copy.dec, T[str(i)].ra, T[str(i)].dec, 1./3600,
                        nearest=True)
    T[str(i)].cut(J)
    T0_copy.cut(I)
    var_ratio[str(i)]= (T0_copy.decam_flux[:,1]-T[str(i)].decam_flux[:,1])**2*T0_copy.decam_flux_ivar[:,1] #gband 
#T['0'].cut(I)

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

img={}
image1='cosmos1/coadd/149/1498p022/decals-1498p022-image.jpg'
for i in range(4):
    img[str(i)] = plt.imread(os.path.join(path,'cosmos%d/coadd/149/1498p022/decals-1498p022-image.jpg' % i))
    img[str(i)] = np.flipud(img[str(i)])

H,W,three = img['0'].shape
print 'H,W,x', H,W,three

S = 25
iy = np.round(T['0'].by).astype(int)
ix = np.round(T['0'].bx).astype(int)
T['0'].cut((ix > S) * (iy > S) * (ix < (W-S-1)) * (iy < (H-S-1)))

plt.subplots_adjust(hspace=0, wspace=0,
                    left=0.05, right=0.95, bottom=0.05, top=0.95)
plt.clf()
rows,cols = 10,15
for subset in range(4):
    for i in range(rows*cols):
        plt.subplot(rows, cols, i+1)
        #iy = np.round(un0.by).astype(int)
        #ix = np.round(un0.bx).astype(int)
        dimshow(img[str(subset)][iy[i]-S:iy[i]+S+1, ix[i]-S:ix[i]+S+1, :], ticks=False)
    plt.savefig('un%d.png' % subset)
    plt.clf()

#real vs. tractor uncertainties
#def tractor_estimates(T0,T1,T2,T3, model_var):
#    model_var['decam_flux']= 1./np.mean(np.array([T0.decam_flux_ivar[:,1],T1.decam_flux_ivar[:,1],T2.decam_flux_ivar[:,1],T3.decam_flux_ivar[:,1]]),axis=0) #gband 
#    model_var['wise_flux']= 1./np.mean(np.array([T0.wise_flux_ivar[:,1],T1.wise_flux_ivar[:,1],T2.wise_flux_ivar[:,1],T3.wise_flux_ivar[:,1]]),axis=0) #W2 band
#    model_var['ra']= 1./np.mean(np.array([T0.ra_ivar,T1.ra_ivar,T2.ra_ivar_ivar,T3.ra_ivar_ivar]),axis=0) 
#    model_var['dec']= 1./np.mean(np.array([T0.dec_ivar,T1.dec_ivar,T2.dec_ivar,T3.dec_ivar]),axis=0) 
#
#def get_var(Tvals0,Tvals1,Tvals2,Tvals3):
#    m=np.mean(np.array([Tvals0,Tvals1,Tvals2,Tvals3]),axis=0) #gband 
#    m2=np.mean(np.array([Tvals0**2,Tvals1**2,Tvals2**2,Tvals3**2]),axis=0) #gband 
#    var=m2-m**2
#
#def true_estimates(T0,T1,T2,T3, true_var):
#    true_var['decam_flux']= get_var(T0.decam_flux[:,1],T1.decam_flux[:,1],T2.decam_flux[:,1],T3.decam_flux[:,1]) #gband 
#    true_var['wise_flux']= get_var(T0.wise_flux[:,1],T1.wise_flux[:,1],T2.wise_flux[:,1],T3.wise_flux[:,1]) #gband 
#    true_var['ra']= get_var(T0.ra[:,1],T1.ra[:,1],T2.ra[:,1],T3.ra[:,1]) #gband 
#    true_var['dec']= get_var(T0.dec[:,1],T1.dec[:,1],T2.dec[:,1],T3.dec[:,1]) #gband 

#true_var={}
#true_estimates(T['0'],T['1'],T['2'],T['3'], true_var)
#model_var={}
#tractor_estimates(T['0'],T['1'],T['2'],T['3'], model_var)
#main()
