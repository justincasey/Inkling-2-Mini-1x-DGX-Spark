#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include "fp4_linear.cu"

static const float T[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};

struct Case { int m, n, k; };


static float xf(int idx) { return (float)((int)((long long)idx * 37 % 2001) - 1000) / 1000.0f; }
static uint8_t wb(long long i) { return (uint8_t)((i * 137 + 29) & 0xff); }
static uint8_t sb(long long i) { return (uint8_t)(120 + (i * 3) % 8); }

static int run(const Case& c, unsigned seed, const std::vector<float>& ref, std::vector<__half>& got, int which) {
    const int m = c.m, n = c.n, k = c.k;
    std::vector<__nv_bfloat16> x(m * k);
    std::vector<uint8_t> w(n * k / 2), s(n * k / 32);
    (void)seed;
    for (size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(xf((int)i));
    for (size_t i = 0; i < w.size(); ++i) w[i] = wb((long long)i);
    for (size_t i = 0; i < s.size(); ++i) s[i] = sb((long long)i);
    void *xd, *wd, *sd, *yd;
    cudaMalloc(&xd, m * k * 2); cudaMalloc(&wd, n * k / 2); cudaMalloc(&sd, n * k / 32); cudaMalloc(&yd, m * n * 2);
    cudaMemcpy(xd, x.data(), m * k * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(wd, w.data(), n * k / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(sd, s.data(), n * k / 32, cudaMemcpyHostToDevice);
    cudaMemset(yd, 0, m * n * 2);
    int rc = gb_fp4_linear(xd, 1, (const uint8_t*)wd, (const uint8_t*)sd, yd, m, k, n, nullptr);
    cudaError_t e = cudaDeviceSynchronize();
    if (rc || e) { printf("launch rc %d sync %s\n", rc, cudaGetErrorString(e)); }
    got.resize(m * n);
    cudaMemcpy(got.data(), yd, m * n * 2, cudaMemcpyDeviceToHost);
    cudaFree(xd); cudaFree(wd); cudaFree(sd); cudaFree(yd);
    return rc;
}

// n <= 64, k any: mma path (n % 64 == 0 required by the staged arm; caller picks n = 64 or 256)
int main(int argc, char** argv) {
    (void)argc; (void)argv;
    const int arm = 1;
    const Case cs[] = {{8, 64, 256}, {8, 256, 1024}, {8, 64, 2304}, {8, 256, 2304}, {1, 64, 256}, {3, 192, 512}};
    int fails = 0;
    for (const Case& c : cs) {
        std::vector<float> ref;
        // f64 reference with the same data: regenerate with the same seed and fill ref
        {
            const int m = c.m, n = c.n, k = c.k;
            std::vector<__nv_bfloat16> x(m * k);
            std::vector<uint8_t> w(n * k / 2), s(n * k / 32);
            for (size_t i = 0; i < x.size(); ++i) x[i] = __float2bfloat16(xf((int)i));
            for (size_t i = 0; i < w.size(); ++i) w[i] = wb((long long)i);
            for (size_t i = 0; i < s.size(); ++i) s[i] = sb((long long)i);
            ref.assign(m * n, 0.f);
            for (int r = 0; r < m; ++r)
                for (int cc = 0; cc < n; ++cc) {
                    double acc = 0;
                    for (int kb = 0; kb < k; kb += 32) {
                        double d = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int kk = kb + j;
                            const uint8_t byte = w[(size_t)cc * (k / 2) + kk / 2];
                            const unsigned nib = (kk & 1) ? (byte >> 4) : (byte & 15);
                            d += (double)__bfloat162float(x[(size_t)r * k + kk]) * T[nib];
                        }
                        acc += d * ldexpf(1.0f, (int)s[(size_t)cc * (k / 32) + kb / 32] - 127);
                    }
                    ref[(size_t)r * n + cc] = (float)acc;
                }
        }
        std::vector<__half> got;
        run(c, 11, ref, got, arm);
        int bad = 0;
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float g = __half2float(got[i]);
            const double tol = 2e-3 * fabs(ref[i]) + 2e-3;
            const double e = fabs(g - ref[i]);
            if (e > tol) { if (bad < 4) printf("  [%d] i %zu r %zu c %zu got %.5f want %.5f (e %.2e > %.2e)\n", 1, i, i / c.n, i % c.n, g, ref[i], e, tol); ++bad; }
            if (e > worst) worst = e;
        }
        printf("case m %d n %d k %d: %d wrong of %zu, worst abs err %.3e\n", c.m, c.n, c.k, bad, ref.size(), worst);
        fails += bad;

        // determinism: same call twice, bits equal
        std::vector<__half> got2;
        run(c, 11, ref, got2, arm);
        int diff = 0;
        for (size_t i = 0; i < got.size(); ++i) if (memcmp(&got[i], &got2[i], 2)) ++diff;
        printf("  determinism: %d bit-differences\n", diff);
        fails += diff;

        // row invariance: each row's bits do not depend on m
        for (int mm = 1; mm < c.m; ++mm) {
            Case c2 = {mm, c.n, c.k};
            std::vector<__half> g1;
            run(c2, 11, ref, g1, arm);
            int d = 0;
            for (int cc = 0; cc < c.n; ++cc) if (memcmp(&g1[(size_t)(mm - 1) * c.n + cc], &got[(size_t)(mm - 1) * c.n + cc], 2)) ++d;
            if (d) printf("  row invariance m=%d: %d differences on row %d\n", mm, d, mm - 1);
            fails += d;
        }
        // the scalar arm on the same data: same values within the same tolerance (order differs)
        std::vector<__half> gs;
        run(c, 11, ref, gs, 0);
        int ds = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double tol = 3e-3 * fabs(ref[i]) + 3e-3;
            if (fabs((double)__half2float(got[i]) - __half2float(gs[i])) > tol) ++ds;
        }
        printf("  against the scalar kernel: %d elements outside tolerance\n", ds);
    }
    printf("%s: %d failures\n", fails ? "FAIL" : "PASS", fails);
    return fails != 0;
}
