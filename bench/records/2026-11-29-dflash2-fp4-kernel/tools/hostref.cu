#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>
#include "fp4_linear.cu"   // the kernels + the GB_EXPORT launchers (anonymous namespace: usable from here)

int main() {
    const int m = 8, n = 64, k = 256;   // k = 8 cells of 32
    std::vector<__nv_bfloat16> x(m * k);
    std::vector<uint8_t> w(n * k / 2), s(n * k / 32);
    srand(7);
    for (auto& v : x) v = __float2bfloat16((float)(rand() % 2001 - 1000) / 1000.0f);
    for (auto& v : w) v = (uint8_t)(rand() & 0xff);
    for (auto& v : s) v = (uint8_t)(120 + (rand() % 8));           // 2^-7 .. 2^0
    static const float T[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
    std::vector<float> ref(m * n, 0.f);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < n; ++c) {
            double acc = 0;
            for (int kb = 0; kb < k; kb += 32) {
                double d = 0;
                for (int j = 0; j < 32; ++j) {
                    const int kk = kb + j;
                    const uint8_t byte = w[(size_t)c * (k / 2) + kk / 2];
                    const unsigned nib = (kk & 1) ? (byte >> 4) : (byte & 15);
                    d += (double)__bfloat162float(x[(size_t)r * k + kk]) * T[nib];
                }
                acc += d * ldexpf(1.0f, (int)s[(size_t)c * (k / 32) + kb / 32] - 127);
            }
            ref[(size_t)r * n + c] = (float)acc;
        }
    void *xd, *wd, *sd, *yd;
    cudaMalloc(&xd, m * k * 2); cudaMalloc(&wd, n * k / 2); cudaMalloc(&sd, n * k / 32); cudaMalloc(&yd, m * n * 2);
    cudaMemcpy(xd, x.data(), m * k * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(wd, w.data(), n * k / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(sd, s.data(), n * k / 32, cudaMemcpyHostToDevice);
    cudaMemset(yd, 0, m * n * 2);
    int rc = gb_fp4_linear(xd, 1, (const uint8_t*)wd, (const uint8_t*)sd, yd, m, k, n, nullptr);
    cudaError_t e = cudaDeviceSynchronize();
    printf("launch rc %d sync %s\n", rc, cudaGetErrorString(e));
    std::vector<__half> got(m * n);
    cudaMemcpy(got.data(), yd, m * n * 2, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int r = 0; r < m && r < 3; ++r)
        for (int c = 0; c < n; ++c) {
            const float g = __half2float(got[(size_t)r * n + c]);
            if (std::fabs(g - ref[(size_t)r * n + c]) > 0.05f * std::fabs(ref[(size_t)r * n + c]) + 1e-3f) {
                if (bad < 6) printf("r %d c %d: got %.4f want %.4f\n", r, c, g, ref[(size_t)r * n + c]);
                ++bad;
            }
        }
    printf("mismatched elements: %d of %d\n", bad, m * n);
    return 0;
}
