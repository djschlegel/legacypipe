'''
Former location of legacypipe.forward.fprender.  Stage pickles written before
the move (test-brick runs that later runs restart from) name its classes as
legacypipe.fprender.*; this makes the old name the same module.
'''
import sys
from legacypipe.forward import fprender as _moved
sys.modules[__name__] = _moved
