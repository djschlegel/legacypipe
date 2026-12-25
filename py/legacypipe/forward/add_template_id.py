"""Adds the columns TEMPLATEID and FEH to star library files written before 2026-12-25.  usage: add_template_id.py OUTDIR FILE..."""
import sys, os, shutil, numpy as np, fitsio
from legacypipe.forward import provenance
provenance.begin(); os.umask(0o027); T='/dvs_ro/cfs/cdirs/desi/spectro/templates/basis_templates/v3.2/star_templates_v3.1.fits'; m=fitsio.read(T,ext='METADATA'); s=m[(m['LOGG']>=4.)&(m['TEFF']>3000)&(m['TEFF']<12000)]
for fn in sys.argv[2:]:
    out=os.path.join(sys.argv[1],os.path.basename(fn)); shutil.copyfile(fn,out+'.new'); a=fitsio.read(fn,ext='TEMPLATES'); assert 'TEMPLATEID' not in a.dtype.names and len(a)==len(s) and np.array_equal(a['TEFF'].astype('f4'),s['TEFF'].astype('f4')) and np.array_equal(a['LOGG'].astype('f4'),s['LOGG'].astype('f4')),fn
    with fitsio.FITS(out+'.new','rw') as F:
        H=F['TEMPLATES']; H.insert_column('TEMPLATEID',s['TEMPLATEID'].astype('i4')); H.insert_column('FEH',s['FEH'].astype('f4')); H.write_key('TUNIT10','dex'); H.write_key('TCOMM9','TEMPLATEID in HDU METADATA of the file SOURCE'); H.write_key('TCOMM10','metallicity [Fe/H] of the template')
    provenance.stamp(out+'.new',final=out); os.replace(out+'.new',out); b=fitsio.read(out,ext='TEMPLATES'); assert all(np.array_equal(a[c],b[c]) for c in a.dtype.names) and np.array_equal(fitsio.read(out,ext='BIN_EDGES'),fitsio.read(fn,ext='BIN_EDGES')); print(out,b.dtype.names,b['TEMPLATEID'][:3],b['FEH'][:3])
