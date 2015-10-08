import optparse
import fitsio
import os
import numpy as np
from astrometry.util.fits import fits_table

def exposure_metadata(filenames, hdus=None, trim=None):
    nan = np.nan
    primkeys = [('FILTER',''),
                ('RA', nan),
                ('DEC', nan),
                ('AIRMASS', nan),
                ('DATE-OBS', ''),
                ('EXPTIME', nan),
                ('EXPNUM', 0),
                ('MJD-OBS', 0),
                ('PROPID', ''),
                ]
    hdrkeys = [('AVSKY', nan),
               ('ARAWGAIN', nan),
               ('FWHM', nan),
               ('CRPIX1',nan),
               ('CRPIX2',nan),
               ('CRVAL1',nan),
               ('CRVAL2',nan),
               ('CD1_1',nan),
               ('CD1_2',nan),
               ('CD2_1',nan),
               ('CD2_2',nan),
               ('EXTNAME',''),
               ('CCDNUM',''),
               ]

    otherkeys = [('IMAGE_FILENAME',''), ('IMAGE_HDU',0),
                 ('HEIGHT',0),('WIDTH',0),
                 ]

    allkeys = primkeys + hdrkeys + otherkeys
    #for each hdu and file, append ptf header info to vals
    vals = dict([(k,[]) for k,d in allkeys])
    for i,fn in enumerate(filenames):
        print('Reading', (i+1), 'of', len(filenames), ':', fn)
        F = fitsio.FITS(fn)
        cpfn = fn
        if trim is not None:
            cpfn = cpfn.replace(trim, '')
        print('CP fn', cpfn)

        if hdus is not None:
            hdulist = hdus
        else:
            hdulist = range(0, len(F))
        #loop through hdus
        for hdu in hdulist:
            for k,d in allkeys: #d is not used below
                if k in F[hdu].read_header().keys():
                    vals[k].append(F[hdu].read_header()[k])
                else: 
                    continue #will be set below 
            #special handling
            H,W = F[hdu].get_info()['dims'] 
            vals['HEIGHT'].append(H)
            vals['WIDTH'].append(W)
            vals['IMAGE_HDU'].append(hdu)
            vals['AVSKY'].append(0.) #estimate of sky level, ok to set to 0 in legacypipe
            vals['EXTNAME'].append("CCD%d" % hdu) #name for the CCD, eg "N16" in DECam, for now CCD0, CCD1, ... for PTF
            vals['EXPNUM'].append(0) #default value givein in function "exposure_metadata"
            #diff naming convenctions between (DECaLS,PTF)
            map=[
                    ('RA', 'OBJRAD'),
                    ('DEC', 'OBJDECD'),
                    ('MJD-OBS', 'OBSMJD'),
                    ('PROPID', 'PTFPID'),
                   ('ARAWGAIN', 'GAIN'),
                   ('FWHM', 'MEDFWHM'),
                   ('CCDNUM','CCDID'),
                   ('IMAGE_FILENAME','FILENAME'),
                    ]
            for decal,ptf in map: 
                try: vals[decal].append(F[hdu].read_header()[ptf])
                except AttributeError: print "WARNING, could not find ",decal,"or",ptf
            #for k,d in allkeys: print "FINAL vals: k= ",k,"vals[k]= ",vals[k]
    #header info now stord in val dict
    T = fits_table()
    for k,d in allkeys:
        T.set(k.lower().replace('-','_'), np.array(vals[k]))
    #sanity check    
    for c in T.columns(): print (c,T.get(c))
    #finish naming conventions
#KJB LEFT OFF HERE
#    T.ccdname = np.array([t.strip() for t in T.extname])
#    
#    T.filter = np.array([s.split()[0] for s in T.filter])
#    T.ra_bore  = np.array([hmsstring2ra (s) for s in T.ra ])
#    T.dec_bore = np.array([dmsstring2dec(s) for s in T.dec])
#
#    T.ra  = np.zeros(len(T))
#    T.dec = np.zeros(len(T))
#    for i in range(len(T)):
#        W,H = T.width[i], T.height[i]
#
#        wcs = Tan(T.crval1[i], T.crval2[i], T.crpix1[i], T.crpix2[i],
#                  T.cd1_1[i], T.cd1_2[i], T.cd2_1[i], T.cd2_2[i], float(W), float(H))
#        
#        xc,yc = W/2.+0.5, H/2.+0.5
#        rc,dc = wcs.pixelxy2radec(xc,yc)
#        T.ra [i] = rc
#        T.dec[i] = dc

    return T

#parser = optparse.OptionParser(epilog=ep)
#parser.add_option('--splinesky', action='store_true', default=False,
#                  help='Use flexible sky model?')
#
#parser.add_option('--coadd-bw', action='store_true', default=False,
#                  help='Create grayscale coadds if only one band is available?')
#
#parser.add_option('--on-bricks', action='store_true', default=False,
#                  help='Tractor-on-bricks?')
#
#print()
#print('runbrick.py starting at', datetime.datetime.now().isoformat())
#print('Command-line args:', sys.argv)
#print()
#
#opt,args = parser.parse_args()
#

data_dir='/project/projectdirs/desi/imaging/data/ptf/ptf_22694/gband/science'
scie='PTF_201208112495_i_p_scie_t055920_u013844452_f01_p022694_c06.fits'
f_list=[os.path.join(data_dir,scie)]
T=exposure_metadata(f_list)
