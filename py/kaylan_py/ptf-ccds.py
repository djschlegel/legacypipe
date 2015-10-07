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
    #ptf specific keys
    #vals = dict([(k,[]) for k,d in allkeys])
    #
    for i,fn in enumerate(filenames):
        print('Reading', (i+1), 'of', len(filenames), ':', fn)
        F = fitsio.FITS(fn)
        #loop through hdus
        cpfn = fn
        if trim is not None:
            cpfn = cpfn.replace(trim, '')
        print('CP fn', cpfn)

        if hdus is not None:
            hdulist = hdus
        else:
            hdulist = range(1, len(F))

        #for hdu in hdulist:
        hdu=0
        primhdr = F[hdu].read_header()
        #expstr = '%08i' % primhdr.get('EXPNUM')
        
        T = fits_table()
        for k,d in allkeys:
            if k in F[hdu].read_header().keys():
                T.set(k.lower().replace('-','_'), F[hdu].read_header()[k])
                #print "found ",k.lower().replace('-','_'), "T.get(k)= ",T.get(k.lower().replace('-','_'))
            else: 
                T.set(k.lower().replace('-','_'), d)
                #print "not found ",k, "T.get(k)= ",T.get(k.lower().replace('-','_'))
        #special handling
        H,W = F[hdu].get_info()['dims'] 
        T.set('HEIGHT'.lower(), H)
        T.set('WIDTH'.lower(), W)
        T.set('IMAGE_HDU'.lower(), hdu)
        #diff naming convenctions between (DECaLS,PTF)
        map=[
                ('RA', 'OBJRAD'),
                ('DEC', 'OBJDECD'),
                ('EXPNUM','DBEXPID'),
                ('MJD-OBS', 'OBSMJD'),
                ('PROPID', 'PTFPID'),
                ('AVSKY', 'SEEING'),
               ('ARAWGAIN', 'GAIN'),
               ('FWHM', 'MEDFWHM'),
               ('EXTNAME','TELESCOP'),
               ('CCDNUM','CCDID'),
               ('IMAGE_FILENAME','FILENAME'),
                ]
        for decal,ptf in map: 
            #print "decal,type(decal),ptf,type(ptf)= ",decal,type(decal),ptf,type(ptf)
            try: T.set(decal.lower().replace('-','_'),F[hdu].read_header()[ptf])
            except AttributeError: print "attribute not found"
        for c in T.columns(): print c,T.get(c) 

        # # Parse date with format: 2014-08-09T04:20:50.812543
        # date = datetime.datetime.strptime(primhdr.get('DATE-OBS'),
        #                                   '%Y-%m-%dT%H:%M:%S.%f')
        # # Subract 12 hours to get the date used by the CP to label the night;
        # # CP20140818 includes observations with date 2014-08-18 evening and
        # # 2014-08-19 early AM.
        # cpdate = date - datetime.timedelta(0.5)
        # #cpdatestr = '%04i%02i%02i' % (cpdate.year, cpdate.month, cpdate.day)
        # #print 'Date', date, '-> CP', cpdatestr
        # cpdateval = cpdate.year * 10000 + cpdate.month * 100 + cpdate.day
        # print 'Date', date, '-> CP', cpdateval
#
#        cpfn = fn
#        if trim is not None:
#            cpfn = cpfn.replace(trim, '')
#        print('CP fn', cpfn)
#
#        if hdus is not None:
#            hdulist = hdus
#        else:
#            hdulist = range(1, len(F))
#
#        for hdu in hdulist:
#            hdr = F[hdu].read_header()
#
#            info = F[hdu].get_info()
#            #'extname': 'S1', 'dims': [4146L, 2160L]
#            H,W = info['dims']
#
#            for k,d in primkeys:
#                vals[k].append(primhdr.get(k, d))
#            for k,d in hdrkeys:
#                vals[k].append(hdr.get(k, d))
#
#            vals['IMAGE_FILENAME'].append(cpfn)
#            vals['IMAGE_HDU'].append(hdu)
#            vals['WIDTH'].append(int(W))
#            vals['HEIGHT'].append(int(H))
#
#    #T.about()
#
#    #T.rename('extname', 'ccdname')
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

data_dir='/project/projectdirs/cosmo/work/ptf'
scie='PTF_201206254159_i_p_scie_t095851_u013537326_f02_p022690_c00.fits'
mask='PTF_201206254159_i_p_scie_t095851_u013537326_f02_p022690_c00.fits'
f_list=[os.path.join(data_dir,scie)]
T=exposure_metadata(f_list)
