def readFits(name):
    hdu=fits.open(name)
    print "fits data shape= ",hdu.data.shape,"data columns= ",hdu.data.columns
    #if it is the main tractor output in the tractor/ directory
    model_table = hdu[1].read() #this is np array
    hdu[1].print_header() #prints what columns/rows are
    return hdu
