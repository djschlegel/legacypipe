def readFits(name):
    hdu=fits.open(name)
    print "fits data shape= ",hdu.data.shape,"data columns= ",hdu.data.columns
    return hdu
