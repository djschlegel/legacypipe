'''
Former location of legacypipe.forward.fpcalib.  Stage pickles written before
the move (test-brick runs that later runs restart from) name its classes as
legacypipe.fpcalib.*; this makes the old name the same module.
'''
import sys
from legacypipe.forward import fpcalib as _moved
sys.modules[__name__] = _moved
