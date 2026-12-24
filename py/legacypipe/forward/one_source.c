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

/* Transform of a mixture of centered Gaussians at the frequencies v (evenly spaced from 0) and w: tractor's gaussian_fourier_transform_zero_mean.  Along a
   row each Gaussian follows from its neighbor by two multiplications.  Returns -1 for more than 64 Gaussians. */
int mog_ft(int K, const double *amp, const double *var, int nv, const double *v, int nw, const double *w, double *out) {
    const double t = -2. * M_PI * M_PI, h = nv > 1 ? v[1] : 0.; double q[64], A[64], B[64], D[64]; if (K > 64) return -1;
    for (int k = 0; k < K; k++) { A[k] = t * var[4 * k] * h * h; B[k] = 2. * t * var[4 * k + 1] * h; D[k] = t * var[4 * k + 3]; q[k] = exp(2. * A[k]); }
    for (int j = 0; j < nw; j++) {
        double e[64], r[64], *o = out + (long) j * nv; const double y = w[j];
        #pragma omp simd
        for (int k = 0; k < K; k++) { e[k] = amp[k] * exp(D[k] * y * y); r[k] = exp(A[k] + B[k] * y); }
        for (int i = 0; i < nv; i++) {
            double s = 0.;
            #pragma omp simd reduction(+:s)
            for (int k = 0; k < K; k++) { s += e[k]; e[k] *= r[k]; r[k] *= q[k]; }
            o[i] = s;
        }
    }
    return 0;
}

static inline double bil_f(const float *m, int nx, int ix, int iy, double tx, double ty) { const float *p = m + (long) iy * nx + ix; return (1 - tx) * (1 - ty) * p[0] + tx * (1 - ty) * p[1] + (1 - tx) * ty * p[nx] + tx * ty * p[nx + 1]; }
static inline double bil_d(const double *m, int nx, int ix, int iy, double tx, double ty) { const double *p = m + (long) iy * nx + ix; return (1 - tx) * (1 - ty) * p[0] + tx * (1 - ty) * p[1] + (1 - tx) * ty * p[nx] + tx * ty * p[nx + 1]; }
static inline void node(double x, double y, double x0, double step, int nx, int ny, int *ix, int *iy, double *tx, double *ty) {
    double fx = (x - x0) / step, fy = (y - x0) / step; fx = fx > 0. ? fx : 0.; fy = fy > 0. ? fy : 0.; if (fx > nx - 1.000001) fx = nx - 1.000001; if (fy > ny - 1.000001) fy = ny - 1.000001;
    *ix = (int) fx; *iy = (int) fy; *tx = fx - *ix; *ty = fy - *iy;
}
/* fpcalib.FpAstromCorr.delta_pix: tot (2, fny, fnx) [pixel]; for a source with a color (chrom) refr (2, ny, nx), jinv (4, ny, nx), its two numbers A, B, and ra, dec, rb, db [rad] */
void astrom_delta(double x, double y, const float *tot, int fny, int fnx, double f0, double fstep, int chrom, const double *refr, const double *jinv, int ny, int nx, double c0, double cstep,
                  double A, double B, const double *lat, double ra, double dec, double rb, double db, double *out) {
    int ix, iy; double tx, ty; long n = (long) fny * fnx; node(x, y, f0, fstep, fnx, fny, &ix, &iy, &tx, &ty); out[0] = bil_f(tot, fnx, ix, iy, tx, ty); out[1] = bil_f(tot + n, fnx, ix, iy, tx, ty);
    if (!chrom) return;
    n = (long) ny * nx; node(x, y, c0, cstep, nx, ny, &ix, &iy, &tx, &ty); double de = A * bil_d(refr, nx, ix, iy, tx, ty), dn = A * bil_d(refr + n, nx, ix, iy, tx, ty);
    if (B != 0. && chrom > 1) {
        double c = sin(db) * sin(dec) + cos(db) * cos(dec) * cos(ra - rb), xi = cos(dec) * sin(ra - rb) / c * 180. / M_PI, eta = (cos(db) * sin(dec) - sin(db) * cos(dec) * cos(ra - rb)) / c * 180. / M_PI, r2 = xi * xi + eta * eta;
        double L = B * (lat[0] + lat[1] * r2 + lat[2] * r2 * r2); de += L * xi; dn += L * eta;
    }
    out[0] += bil_d(jinv, nx, ix, iy, tx, ty) * de + bil_d(jinv + n, nx, ix, iy, tx, ty) * dn; out[1] += bil_d(jinv + 2 * n, nx, ix, iy, tx, ty) * de + bil_d(jinv + 3 * n, nx, ix, iy, tx, ty) * dn;
}
