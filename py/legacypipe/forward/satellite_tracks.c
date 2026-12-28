/* Line sums for satellite_tracks.py.  Cells of a CCD: a = sum of the pixels in units of the pixel noise, n = number of pixels used.
   Line of angle t and distance r (cells, from the center of the CCD): x cos t + y sin t = r. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
/* sums of a and n along all lines: nt angles from 0 in steps of dt [rad], nr distances centered on nr/2 (steps of 1 cell); then the mean of the neighboring lines
   (3+core to far cells away) is taken out: d = s - base n */
void st_radon(const float *a, const float *n, int H, int W, int nt, double dt, int nr, int core, int far, float *d, float *v)
{
    double *cs = malloc(sizeof(double) * (nr + 1)), *cn = malloc(sizeof(double) * (nr + 1));
    memset(v, 0, sizeof(float) * (size_t)nt * nr); memset(d, 0, sizeof(float) * (size_t)nt * nr);
    float *t = malloc(sizeof(float) * 2 * nr);
    for (int i = 0; i < nt; i++) {
        float c = cos(i * dt), s = sin(i * dt); memset(t, 0, sizeof(float) * 2 * nr);
        for (int y = 0; y < H; y++) {
            float r0 = (y - .5f * (H - 1)) * s - .5f * (W - 1) * c + nr / 2 + .5f; const float *pa = a + (long)y * W, *pn = n + (long)y * W;
            for (int x = 0; x < W; x++) { int k = (int)(r0 + x * c); t[2 * k] += pa[x]; t[2 * k + 1] += pn[x]; }
        }
        cs[0] = cn[0] = 0; for (int k = 0; k < nr; k++) { cs[k + 1] = cs[k] + t[2 * k]; cn[k + 1] = cn[k] + t[2 * k + 1]; }
        float *D = d + (long)i * nr, *V = v + (long)i * nr;
        for (int k = 0; k < nr; k++) {
            int l0 = k - far < 0 ? 0 : k - far, l1 = k - core < 0 ? 0 : k - core, r0 = k + core + 1 > nr ? nr : k + core + 1, r1 = k + far + 1 > nr ? nr : k + far + 1;
            double sn = cn[l1] - cn[l0] + cn[r1] - cn[r0], ss = cs[l1] - cs[l0] + cs[r1] - cs[r0];
            V[k] = t[2 * k + 1]; D[k] = sn > 0 ? t[2 * k] - ss / sn * t[2 * k + 1] : 0;
        }
    }
    free(cs); free(cn); free(t);
}
/* best line of the whole focal plane.  d, v: [nc][nt][nr] of the CCDs, k[nc] their noise factors (0: not used).  For each of nT angles and CCD: it (row of the angle), sg (+1 or -1),
   off, sc: r = sg ((R - off) sc) for the distance R on the grid R0 + j dR (nR).  Widths: w = 1, 2, 4, 8 lines added.  The signal of a CCD is limited to +-clip.
   out[nT][4] = largest signal, its j, its width, number of CCDs with signal > 1 */
void st_global(const float *d, const float *v, const float *k, int nc, int nt, int nr, int T0, int T1, const int *it, const float *sg, const float *off, const float *sc,
               double R0, double dR, int nR, const int *wid, int nw, float clip, float minlen, float *out)
{
    float *S = malloc(sizeof(float) * nR), *V = malloc(sizeof(float) * nR), *dd = malloc(sizeof(float) * (nr + 16)), *vv = malloc(sizeof(float) * (nr + 16));
    for (int i = T0; i < T1; i++) {
        float *o = out + 4L * i; o[0] = 0;
        for (int iw = 0; iw < nw; iw++) {
            int w = wid[iw]; memset(S, 0, sizeof(float) * nR); memset(V, 0, sizeof(float) * nR);
            for (int c = 0; c < nc; c++) {
                if (!(k[c] > 0)) continue;
                long q = (long)i * nc + c; const float *D = d + ((long)c * nt + it[q]) * nr, *U = v + ((long)c * nt + it[q]) * nr; float ik = 1.f / k[c];
                /* window of w lines, centered; units of the noise of the CCD */
                int h0 = (w - 1) / 2, h1 = w / 2; double sd = 0, sv = 0; for (int j = 0; j < h1 && j < nr; j++) { sd += D[j]; sv += U[j]; }
                for (int j = 0; j < nr; j++) {
                    if (j + h1 < nr) { sd += D[j + h1]; sv += U[j + h1]; } if (j - h0 - 1 >= 0) { sd -= D[j - h0 - 1]; sv -= U[j - h0 - 1]; }
                    float x = sv > minlen * w ? sd * ik : 0, y = sv > minlen * w ? sv : 0, lim = clip * sqrtf(y); dd[j] = x > lim ? lim : (x < -lim ? -lim : x); vv[j] = y;
                }
                /* place it on the grid of the focal plane */
                float a = sg[q] * sc[q] * dR, b = sg[q] * sc[q] * (R0 - off[q]) + nr / 2; int j0, j1; float e0 = (0 - b) / a, e1 = (nr - 2 - b) / a; if (e0 > e1) { float t = e0; e0 = e1; e1 = t; }
                j0 = (int)ceilf(e0); j1 = (int)floorf(e1); if (j0 < 0) j0 = 0; if (j1 > nR - 1) j1 = nR - 1;
                for (int j = j0; j <= j1; j++) { float r = a * j + b; int m = (int)r; float f = r - m; S[j] += dd[m] * (1 - f) + dd[m + 1] * f; V[j] += vv[m] * (1 - f) + vv[m + 1] * f; }
            }
            for (int j = 0; j < nR; j++) if (V[j] > 0) { float z = S[j] / sqrtf(V[j]); if (z > o[0]) { o[0] = z; o[1] = j; o[2] = w; o[3] = V[j]; } }
        }
    }
    free(S); free(V); free(dd); free(vv);
}
/* best line of one CCD (d, v: [nt][nr]); angles within ax rows of 0 and 90 deg are left out.  out = signal, row, column, width */
void st_best(const float *d, const float *v, float k, int nt, int nr, const int *wid, int nw, int ax, float minlen, float *out)
{
    out[0] = 0; for (int i = 0; i < nt; i++) {
        int m = i % (nt / 2); if (m < ax || nt / 2 - m < ax) continue;
        const float *D = d + (long)i * nr, *V = v + (long)i * nr;
        for (int iw = 0; iw < nw; iw++) { int w = wid[iw]; double sd = 0, sv = 0;
            for (int j = 0; j < nr; j++) { sd += D[j]; sv += V[j]; if (j >= w) { sd -= D[j - w]; sv -= V[j - w]; } if (j >= w - 1 && sv > minlen * w) { float z = sd / (k * sqrt(sv)); if (z > out[0]) { out[0] = z; out[1] = i; out[2] = j - .5f * (w - 1); out[3] = w; } } } } }
}
