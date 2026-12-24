/* Inner loops of fp_psf6.py: the small-scale PSF map and the analytic profile of a star on its stamp (see render, operator and ana_render there; the same
   calculation, term by term, without the large temporary arrays of numpy).  Built together with one_source.c: python -m legacypipe.forward.cpu_one_source --build */
#include <math.h>
#include <string.h>

/* cubic (Keys, a = -1/2) weights of the taps -1, 0, 1, 2 for the fraction f in [0, 1), and their derivatives */
static inline void keys4(double f, double *w) {
    double a = -0.5, t = f + 1., u = 1. - f, v = 2. - f;
    w[0] = a * t * t * t - 5. * a * t * t + 8. * a * t - 4. * a; w[1] = (a + 2.) * f * f * f - (a + 3.) * f * f + 1.;
    w[2] = (a + 2.) * u * u * u - (a + 3.) * u * u + 1.;         w[3] = a * v * v * v - 5. * a * v * v + 8. * a * v - 4. * a;
}
static inline void dkeys4(double f, double *w) {
    double a = -0.5, t = f + 1., u = 1. - f, v = 2. - f;
    w[0] = 3. * a * t * t - 10. * a * t + 8. * a;                w[1] = 3. * (a + 2.) * f * f - 2. * (a + 3.) * f;
    w[2] = -(3. * (a + 2.) * u * u - 2. * (a + 3.) * u);         w[3] = -(3. * a * v * v - 10. * a * v + 8. * a);
}

/* sE, sN: pixel positions on the sky relative to the star [arcsec]; P: map (NG x NG) times its taper.  m, and with grad gX, gY (derivatives per node step) */
void render_map(int np, const double *sE, const double *sN, int K, const double *wt, const double *dE, const double *dN, double gs, double rg, int NG, const double *P,
                int grad, double *m, double *gX, double *gY) {
    memset(m, 0, np * sizeof(double)); if (grad) { memset(gX, 0, np * sizeof(double)); memset(gY, 0, np * sizeof(double)); }
    for (int k = 0; k < K; k++) for (int p = 0; p < np; p++) {
        double gx = (sE[p] - dE[k] + rg) / gs, gy = (sN[p] - dN[k] + rg) / gs; int ix = (int)floor(gx), iy = (int)floor(gy);
        if (ix < -2 || iy < -2 || ix > NG || iy > NG) continue;
        double wx[4], wy[4], ex[4], ey[4], s = 0., a = 0., b = 0.; keys4(gx - ix, wx); keys4(gy - iy, wy); if (grad) { dkeys4(gx - ix, ex); dkeys4(gy - iy, ey); }
        for (int j = 0; j < 4; j++) {
            int jy = iy - 1 + j; if (jy < 0 || jy >= NG) continue; const double *r = P + (long)jy * NG + ix - 1; double sx = 0., tx = 0.;
            if (ix >= 1 && ix + 2 < NG) { for (int i = 0; i < 4; i++) sx += r[i] * wx[i]; if (grad) for (int i = 0; i < 4; i++) tx += r[i] * ex[i]; }
            else for (int i = 0; i < 4; i++) { int jx = ix - 1 + i; if (jx < 0 || jx >= NG) continue; sx += r[i] * wx[i]; if (grad) tx += r[i] * ex[i]; }
            s += wy[j] * sx; if (grad) { a += wy[j] * tx; b += ey[j] * sx; }
        }
        m[p] += wt[k] * s; if (grad) { gX[p] += wt[k] * a; gY[p] += wt[k] * b; }
    }
}

/* The same as a sparse matrix (pixel, node) in rows: ptr (np + 1), col, val (room for 16 K np entries at most, cap); tmp: NG x NG zeros, returned as zeros.  Returns the number of entries, or -1 */
long operator_map(int np, const double *sE, const double *sN, int K, const double *wt, const double *dE, const double *dN, double gs, double rg, int NG, const double *T,
                  long cap, int *ptr, int *col, double *val, double *tmp) {
    long n = 0; ptr[0] = 0;
    for (int p = 0; p < np; p++) {
        int x0 = NG, x1 = -1, y0 = NG, y1 = -1;
        for (int k = 0; k < K; k++) {
            double gx = (sE[p] - dE[k] + rg) / gs, gy = (sN[p] - dN[k] + rg) / gs; int ix = (int)floor(gx), iy = (int)floor(gy);
            if (ix < -2 || iy < -2 || ix > NG || iy > NG) continue;
            double wx[4], wy[4]; keys4(gx - ix, wx); keys4(gy - iy, wy);
            for (int j = 0; j < 4; j++) { int jy = iy - 1 + j; if (jy < 0 || jy >= NG) continue; if (jy < y0) y0 = jy; if (jy > y1) y1 = jy;
                for (int i = 0; i < 4; i++) { int jx = ix - 1 + i; if (jx < 0 || jx >= NG) continue; if (jx < x0) x0 = jx; if (jx > x1) x1 = jx; tmp[(long)jy * NG + jx] += wt[k] * wy[j] * wx[i]; } }
        }
        for (int jy = y0; jy <= y1; jy++) for (int jx = x0; jx <= x1; jx++) { long q = (long)jy * NG + jx; double v = tmp[q] * T[q]; tmp[q] = 0.; if (v != 0.) { if (n >= cap) return -1; col[n] = (int)q; val[n++] = v; } }
        ptr[p + 1] = (int)n;
    }
    return n;
}

/* Two Moffats: c1 (1 + r2 / a2)^-beta + c2 (1 + r2 / w2)^-bw, summed over wavelength bins (c1, a2 per bin); with grad also the sums of d/dE and d/dN */
void render_ana(int np, const double *sE, const double *sN, int K, const double *wt, const double *dE, const double *dN, const double *c1, const double *a2, double beta,
                double c2, double w2, double bw, int grad, double *m, double *gE, double *gN) {
    memset(m, 0, np * sizeof(double)); if (grad) { memset(gE, 0, np * sizeof(double)); memset(gN, 0, np * sizeof(double)); }
    for (int k = 0; k < K; k++) {
        double w = wt[k], e0 = dE[k], n0 = dN[k], ia = 1. / a2[k], iw = 1. / w2, C1 = w * c1[k], C2 = w * c2;
        if (!grad) for (int p = 0; p < np; p++) { double e = sE[p] - e0, n = sN[p] - n0, r2 = e * e + n * n; m[p] += C1 * exp(-beta * log(1. + r2 * ia)) + C2 * exp(-bw * log(1. + r2 * iw)); }
        else for (int p = 0; p < np; p++) {
            double e = sE[p] - e0, n = sN[p] - n0, r2 = e * e + n * n, u = 1. + r2 * ia, v = 1. + r2 * iw, A = C1 * exp(-beta * log(u)), B = C2 * exp(-bw * log(v)), d = 2. * (beta * ia * A / u + bw * iw * B / v);
            m[p] += A + B; gE[p] += d * e; gN[p] += d * n;
        }
    }
}

/* sum over the training stars (tx, ty, weight al) of the kernel A1 exp(-(r / L1)^g1) + A2 exp(-(r / L2)^g2) at n positions (A1 = 0: one component) */
void gp_sum(int n, const double *x, const double *y, int nt, const double *tx, const double *ty, const double *al, double A1, double L1, double g1, double A2, double L2, double g2, double *out) {
    double i1 = 1. / (L1 * L1), i2 = 1. / (L2 * L2), h1 = 0.5 * g1, h2 = 0.5 * g2;
    for (int i = 0; i < n; i++) {
        double s = 0., X = x[i], Y = y[i];
        if (A1 != 0.) for (int j = 0; j < nt; j++) { double a = X - tx[j], b = Y - ty[j], r2 = a * a + b * b + 1e-300; s += al[j] * (A1 * exp(-exp(h1 * log(r2 * i1))) + A2 * exp(-exp(h2 * log(r2 * i2)))); }
        else for (int j = 0; j < nt; j++) { double a = X - tx[j], b = Y - ty[j], r2 = a * a + b * b + 1e-300; s += al[j] * A2 * exp(-exp(h2 * log(r2 * i2))); }
        out[i] = s;
    }
}
