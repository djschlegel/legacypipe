"""The optimizer of the blob fits (legacypipe/oneblob.py) for PSF models that depend on the source.

legacypipe fits one source at a time with tractor's GpuOptimizer (with numpy or cupy).  It is fast because it does not ask the
source for its model: it takes the PSF image of each tractor Image itself.  It therefore passes over the two hooks of tractor's
sources: getPsfForSource (the PSF of the source's own SED; point sources and galaxies) and chargeTerm (the brighter-fatter
stopgap; point sources).

ForwardOptimizer puts both back:
  SED              the images carry the PSF of the source's SED while the fast code runs
  brighter-fatter  for a point source; the model is then not proportional to the flux; the fit goes through PointSource.getParamDerivatives and
                   getModelPatch (tractor's SmarterDenseOptimizer, on the CPU)
On a CPU a single source is fitted by cpu_one_source.py, which does the same calculation one image at a time (GpuOptimizer with numpy is starved
of memory bandwidth when many workers share a node); $LEGACYPIPE_FORWARD_OPTIMIZER=vector keeps GpuOptimizer.

GpuOptimizer keeps the padded pixels and PSF transforms of a set of images between calls (cache_image_params).  oneblob fits
several kinds of source to the same set at one position; all have the SED of that position, so one set is enough, unless
$LEGACYPIPE_FORWARD_COLOR_PSF = stars gives galaxies the reference PSF: then two are kept.
"""
import os
from contextlib import contextmanager
from tractor import PointSource
from tractor.psf import HybridPixelizedPSF
from tractor.gpu_optimizer import GpuOptimizer
from tractor.smarter_dense_optimizer import SmarterDenseOptimizer
from legacypipe.forward import cpu_one_source
from legacypipe.forward.fpcalib import source_color


def point_source(tr):
    src = tr.catalog[0] if len(tr.catalog) else None
    return src if isinstance(src, PointSource) else None


def one_source(tr):
    return tr.catalog[0] if len(tr.catalog) else None


def swap_psfs(tr, src):
    '''Give the images of *tr* the PSF of *src*; returns [(tim, old PSF)] of those that changed.'''
    old = []
    for tim in tr.images:
        psf = tim.getPsf()
        f = getattr(psf, 'getPsfForSource', None)
        if f is None:
            continue
        q = f(src)
        if q is psf or q is getattr(psf, 'pix', None):
            continue
        old.append((tim, psf))
        tim.psf = HybridPixelizedPSF(q, psf.gauss) if isinstance(psf, HybridPixelizedPSF) else q
    return old


class ForwardOptimizer(GpuOptimizer):
    def __init__(self, cp, *args, **kwargs):
        super().__init__(cp, *args, **kwargs)
        self.caching = False
        self.kept = {}
        self.per_image = cp == 'numpy' and os.environ.get('LEGACYPIPE_FORWARD_OPTIMIZER') != 'vector'

    def _images(self, tr, src):
        '''The images prepared for cpu_one_source, with the PSF of the source.'''
        key = ('images', source_color(src) is not None)
        ims = self.kept.get(key) if self.caching else None
        if ims is None or not cpu_one_source.covered(ims, src):
            old = swap_psfs(tr, src)
            try:
                new = cpu_one_source.prepare(tr, src)
            finally:
                for tim, psf in old:
                    tim.psf = psf
            if self.caching and ims is None:
                self.kept[key] = new
            ims = new
        return ims

    def cache_image_params(self, tr):
        # filled when first needed, for the kind of PSF that is needed
        self.caching = True
        self.kept = {}

    def clear_cached_image_params(self):
        super().clear_cached_image_params()
        self.caching = False
        self.kept = {}

    @contextmanager
    def _prepared(self, tr, src):
        '''The images of *tr* with the PSF for *src* (None: reference PSF), and the prepared arrays that go with it.'''
        old = swap_psfs(tr, src) if src is not None else []
        kind = 'source' if len(old) else 'reference'
        try:
            if self.caching:
                self.image_params = self.kept.get(kind)
                if self.image_params is None:
                    super().cache_image_params(tr)
                    self.kept[kind] = self.image_params
            yield
        finally:
            self.image_params = None
            for tim, psf in old:
                tim.psf = psf

    def _nonlinear(self, tr, src):
        '''Is there an image on which the brighter-fatter term of this point source is not negligible?'''
        for tim in tr.images:
            f = getattr(tim.getPsf(), 'hasChargeTerm', None)
            if f is not None and f(tim.getPhotoCal().brightnessToCounts(src.getBrightness())):
                return True
        return False

    def _single(self, tr):
        '''Does GpuOptimizer handle this one itself?  (the images fixed; one source, or one source and a level of background)'''
        return tr.isParamFrozen('images') and len(tr.catalog) in (1, 2)

    def getLinearUpdateDirection(self, tr, priors=True, get_icov=False, **kwargs):
        if not self._single(tr):
            return super().getLinearUpdateDirection(tr, priors=priors, get_icov=get_icov, **kwargs)
        src = point_source(tr)
        if src is not None and self._nonlinear(tr, src):
            return SmarterDenseOptimizer.getLinearUpdateDirection(self, tr, priors=priors, get_icov=get_icov, **kwargs)
        if self.per_image and len(tr.catalog) == 1 and tr.catalog[0] is not None:
            ims = self._images(tr, tr.catalog[0])
            return cpu_one_source.update(tr, tr.catalog[0], ims, priors=priors) if ims else None
        with self._prepared(tr, one_source(tr)):
            return super().getLinearUpdateDirection(tr, priors=priors, get_icov=get_icov, **kwargs)

    def tryUpdates(self, tr, X, **kwargs):
        if not self._single(tr):
            return super().tryUpdates(tr, X, **kwargs)
        src = point_source(tr)
        if src is not None and self._nonlinear(tr, src):
            return SmarterDenseOptimizer.tryUpdates(self, tr, X, **kwargs)
        if self.per_image and len(tr.catalog) == 1 and tr.catalog[0] is not None:
            ims = self._images(tr, tr.catalog[0])
            return cpu_one_source.try_steps(self, tr, tr.catalog[0], ims, X, alphas=kwargs.get('alphas')) if ims else (0., 0.)
        with self._prepared(tr, one_source(tr)):
            return super().tryUpdates(tr, X, **kwargs)

