/* Inner loops of cpu_one_source.py (which also has them in numpy, used when this library is not built).
   build: python -m legacypipe.forward.cpu_one_source --build      (gcc -O3 -march=x86-64-v3 -ffast-math -shared) */
#include <math.h>
#include <string.h>

/* Transforms of nprof galaxies, each a sum of ncomp Gaussians (amplitude amp, variances a = Vxx, b = Vxy, d = Vyy [pixel^2]), times the transform P of
   the PSF: out[p][j][i], rows j the frequencies of fftfreq(n), columns i = 0 .. n/2 of rfftfreq(n).  Along a row each Gaussian follows from its
   neighbor by two multiplications. */
void gal_ft(int nprof, int ncomp, int n, const double *amp, const double *a, const double *b, const double *d, const float *P, float *out)
{
    const double t = -2. * M_PI * M_PI; const int m = n / 2 + 1;
    for (int p = 0; p < nprof; p++) {
        double q[64], A[64], B[64], D[64], W[64]; int nk = 0;
        for (int k = 0; k < ncomp && nk < 64; k++) {
            const double w = amp[p * ncomp + k]; if (w == 0.) continue;
            W[nk] = w; A[nk] = t * a[p * ncomp + k] / ((double) n * n); B[nk] = 2. * t * b[p * ncomp + k] / n; D[nk] = t * d[p * ncomp + k]; q[nk] = exp(2. * A[nk]); nk++;
        }
        for (int j = 0; j < n; j++) {
            const double w = (j < n / 2 ? j : j - n) / (double) n; double e[64], r[64]; float *o = out + 2L * ((long) p * n + j) * m; const float *f = P + 2L * j * m;
            #pragma omp simd
            for (int k = 0; k < nk; k++) { e[k] = W[k] * exp(D[k] * w * w); r[k] = exp(A[k] + B[k] * w); }
            for (int i = 0; i < m; i++) {
                double s = 0.;
                #pragma omp simd reduction(+:s)
                for (int k = 0; k < nk; k++) { s += e[k]; e[k] *= r[k]; r[k] *= q[k]; }
                o[2 * i] = (float) (s * f[2 * i]); o[2 * i + 1] = (float) (s * f[2 * i + 1]);
            }
        }
    }
}

/* S = G (n x n) moved by whole pixels (ix, iy) and by the 7-tap filters fx, fy, on rows y0 .. y0+ny-1 and columns x0 .. x0+nx-1 of the frame of G; zero
   outside G.  work: (ny + 6) x nx. */
void shift_block(int n, const float *G, int y0, int ny, int x0, int nx, int ix, int iy, const float *fx, const float *fy, float *work, float *S)
{
    x0 -= ix; y0 -= iy;
    for (int j = 0; j < ny + 6; j++) {
        const int row = y0 - 3 + j; float *w = work + (long) j * nx;
        memset(w, 0, nx * sizeof(float));
        if (row < 0 || row >= n) continue;
        const float *g = G + (long) row * n;
        for (int k = 0; k < 7; k++) {
            const int off = x0 - 3 + k; const int i0 = off < 0 ? -off : 0, i1 = off + nx > n ? n - off : nx; const float c = fx[k];
            for (int i = i0; i < i1; i++) w[i] += c * g[off + i];
        }
    }
    for (int j = 0; j < ny; j++) {
        float *s = S + (long) j * nx; const float *w = work + (long) j * nx;
        for (int i = 0; i < nx; i++)
            s[i] = fy[0] * w[i] + fy[1] * w[i + nx] + fy[2] * w[i + 2 * nx] + fy[3] * w[i + 3 * nx] + fy[4] * w[i + 4 * nx] + fy[5] * w[i + 5 * nx] + fy[6] * w[i + 6 * nx];
    }
}

/* chi^2(f1 S1) - chi^2(f0 S0) for pixels pix with inverse errors ie */
double dchisq(long np, const float *pix, const float *ie, const float *S0, float f0, const float *S1, float f1)
{
    double s = 0.;
    for (long b = 0; b < np; b += 4096) {
        const long e = b + 4096 < np ? b + 4096 : np; float t = 0.f;
        #pragma omp simd reduction(+:t)
        for (long i = b; i < e; i++) { const float m0 = f0 * S0[i], w = ie[i] * ie[i], dm = m0 - f1 * S1[i]; t += w * dm * (2.f * (pix[i] - m0) + dm); }
        s += t;
    }
    return s;
}

/* Normal equations of one image.  S: nprof models on (ny + 2 e) x (nx + 2 e) pixels, e = 1 if npos is 2 (derivatives in position from central differences),
   else 0.  Columns, in the order position (2, if npos), flux (1), shapes (nprof - 1): N (nc x nc), R (nc) are added to. */
void normal(int nprof, int npos, int ny, int nx, const float *S, const float *pix, const float *ie, double f, const double *cd, const double *step, double *N, double *R)
{
    const int e = npos ? 1 : 0, nc = npos + 1 + (nprof - 1), W = nx + 2 * e; const long L = (long) W * (ny + 2 * e); float c[24][1024]; float bb[1024];
    for (int j = 0; j < ny; j++) for (int x = 0; x < nx; x += 1024) {
        const int m = nx - x < 1024 ? nx - x : 1024; const float *s = S + (long) (j + e) * W + e + x; const float *w = ie + (long) j * nx + x, *p = pix + (long) j * nx + x; int k = 0;
        if (npos) {
            const float a0 = 0.5 * f * cd[0], b0 = 0.5 * f * cd[2], a1 = 0.5 * f * cd[1], b1 = 0.5 * f * cd[3];
            for (int i = 0; i < m; i++) { const float gx = s[i - 1] - s[i + 1], gy = s[i - W] - s[i + W]; c[0][i] = (gx * a0 + gy * b0) * w[i]; c[1][i] = (gx * a1 + gy * b1) * w[i]; }
            k = 2;
        }
        for (int i = 0; i < m; i++) { c[k][i] = s[i] * w[i]; bb[i] = (p[i] - (float) f * s[i]) * w[i]; }
        k++;
        for (int q = 1; q < nprof; q++, k++) { const float *u = s + q * L; const float g = f / step[q - 1]; for (int i = 0; i < m; i++) c[k][i] = g * (u[i] - s[i]) * w[i]; }
        for (int a = 0; a < nc; a++) {
            float t = 0.f;
            #pragma omp simd reduction(+:t)
            for (int i = 0; i < m; i++) t += c[a][i] * bb[i];
            R[a] += t;
            for (int b = 0; b <= a; b++) {
                t = 0.f;
                #pragma omp simd reduction(+:t)
                for (int i = 0; i < m; i++) t += c[a][i] * c[b][i];
                N[a * nc + b] += t; if (a != b) N[b * nc + a] += t;
            }
        }
    }
}
