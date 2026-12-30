/* Adding the pixels of one image, resampled to the brick, to the sums of a coadd (legacypipe: coadds.Coadd.accumulate, outliers.mask_outlier_pixels, detection.detection_maps).
   The same sums as numpy's  sum[Yo, Xo] += ...  one pixel after the other: one pass over the memory instead of 10 to 20.  Built with one_source.c. */
#include <stdint.h>
#include <stddef.h>
#define PIX long p = (long)Yo[i] * W + Xo[i]

/* idx: number of this image; minidx, maxidx: image that gave the minimum and maximum.  Pixels without weight do not count for nimgs, minimum and maximum. */
void accum_blur_idx(long n, int W, const int16_t *Yo, const int16_t *Xo, const float *im, const float *wt,
                    float *coimg, float *cow, int16_t *nimgs, float *minimg, float *maximg, float *minwt, float *maxwt, int32_t *minidx, int32_t *maxidx, int idx) {
    for (long i = 0; i < n; i++) {
        PIX; float v = im[i], w = wt[i];
        coimg[p] += v * w; cow[p] += w;
        if (!(w > 0)) continue;
        nimgs[p] += 1;
        if (v < minimg[p]) { minimg[p] = v; minwt[p] = w; minidx[p] = idx; }
        if (v > maximg[p]) { maximg[p] = v; maxwt[p] = w; maxidx[p] = idx; }
    }
}

/* satsum: 0 = or into sat (bool), 1 = count with a ceiling */
void accum_det(long n, int W, const int16_t *Yo, const int16_t *Xo, const float *im, const float *iv, const uint8_t *sat, float *det, float *div, uint8_t *satmap, uint8_t *nmap, int satmax) {
    for (long i = 0; i < n; i++) {
        PIX; det[p] += im[i] * iv[i]; div[p] += iv[i];
        if (sat) { if (!nmap) satmap[p] |= sat[i]; else { int s = satmap[p] + sat[i], m = nmap[p] + 1; satmap[p] = s < satmax ? s : satmax; nmap[p] = m < satmax ? m : satmax; } }
    }
}

/* any output may be NULL.  okbits: bits of dq that still count as good for the unweighted sums; brightbits: pixels set to satval after the weighted sum (as in accumulate) */
void accum_coadd(long n, int W, const int16_t *Yo, const int16_t *Xo, const float *iv, float *im, const float *mo, const float *bmo, const int16_t *dq,
                 int brightbits, int okbits, int hassat, float satval, int satbit,
                 float *cowimg, float *cow, float *coimg, int16_t *con, int16_t *ormask, int16_t *andmask, int16_t *nobs,
                 int itim, const double *mjds, int16_t *argmin, int16_t *argmax, int16_t *satmap,
                 float *psfsize, float *flatcow, float psfadd, float iv1, float *psfdetiv, float psfdet, float *galdetiv, float galdet, int16_t *congood,
                 float *comod, float *cowmod, float *cochi2, float *coblobmod, float *cowblobmod, float *maximg) {
    double t = mjds ? mjds[itim] : 0.;
    for (long i = 0; i < n; i++) {
        PIX; float v = im[i], w = iv[i]; int d = dq ? dq[i] : 0, good = 1;
        cowimg[p] += w * v; cow[p] += w;
        if (coimg) { if (dq) { if (hassat && (d & brightbits)) v = im[i] = satval; good = (d & ~okbits) == 0; } if (good) { coimg[p] += v; con[p] += 1; } }
        if (ormask && dq) { ormask[p] |= dq[i]; andmask[p] &= dq[i]; }
        if (nobs) nobs[p] += 1;
        if (argmin) { int a = argmin[p]; if (a == -1 || (a > -1 && t < mjds[a])) argmin[p] = itim; a = argmax[p]; if (a == -1 || (a > -1 && t > mjds[a])) argmax[p] = itim; }
        if (satmap && dq) satmap[p] += (d & satbit) != 0;
        if (psfsize) { psfsize[p] += psfadd; flatcow[p] += iv1; }
        if (w > 0) { if (psfdetiv) { psfdetiv[p] += psfdet; galdetiv[p] += galdet; } if (congood) congood[p] += 1; }
        if (mo) { float m = mo[i]; if (good) comod[p] += m; cowmod[p] += w * m; cochi2[p] += w * (v - m) * (v - m); }
        if (bmo) { float m = bmo[i]; if (good) coblobmod[p] += m; cowblobmod[p] += w * m; }
        if (maximg) { float m = w > 0 ? v : 0.f; if (m > maximg[p]) maximg[p] = m; }
    }
}
