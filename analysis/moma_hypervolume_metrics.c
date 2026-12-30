/* metrics.c: set metrics for the MOMA convergence check. All objectives are minimised,
 * six per point, row-major doubles. Build:
 *   gcc -O3 -march=native -fopenmp -shared -fPIC metrics.c -o libmetrics.so
 */
#include <stdlib.h>

#define D 6

/* x: n points sorted lexicographically (a dominator always comes first). keep[i]=1 for
 * the non-dominated rows; a row equal to an earlier kept row is dropped. Returns the
 * number kept. */
int nondominated(const double *x, int n, unsigned char *keep)
{
    int *kept = malloc(sizeof(int) * (size_t)n);
    int nk = 0;
    for (int i = 0; i < n; i++) {
        const double *xi = x + (size_t)i * D;
        int dom = 0;
        for (int k = 0; k < nk && !dom; k++) {
            const double *xk = x + (size_t)kept[k] * D;
            int le = 1;
            for (int d = 0; d < D; d++)
                if (xk[d] > xi[d]) { le = 0; break; }
            dom = le;
        }
        keep[i] = !dom;
        if (!dom) kept[nk++] = i;
    }
    free(kept);
    return nk;
}

/* Samples in [0,1]^D that at least one point dominates (point <= sample in every
 * objective). pts should be ordered by descending dominated volume for a fast exit. */
long hv_count(const double *pts, int m, const double *samples, long ns)
{
    long count = 0;
#pragma omp parallel for reduction(+ : count) schedule(static)
    for (long s = 0; s < ns; s++) {
        const double *sp = samples + (size_t)s * D;
        for (int j = 0; j < m; j++) {
            const double *p = pts + (size_t)j * D;
            int le = 1;
            for (int d = 0; d < D; d++)
                if (p[d] > sp[d]) { le = 0; break; }
            if (le) { count++; break; }
        }
    }
    return count;
}

/* Additive epsilon indicator of A with respect to R:
 * max over r in R of ( min over a in A of ( max over d of a_d - r_d ) ). */
double eps_indicator(const double *A, int na, const double *R, int nr)
{
    double worst = -1e300;
#pragma omp parallel for reduction(max : worst) schedule(static)
    for (int i = 0; i < nr; i++) {
        const double *r = R + (size_t)i * D;
        double best = 1e300;
        for (int j = 0; j < na; j++) {
            const double *a = A + (size_t)j * D;
            double m = -1e300;
            for (int d = 0; d < D; d++) {
                double v = a[d] - r[d];
                if (v > m) { m = v; if (m >= best) break; }
            }
            if (m < best) best = m;
        }
        if (best > worst) worst = best;
    }
    return worst;
}
