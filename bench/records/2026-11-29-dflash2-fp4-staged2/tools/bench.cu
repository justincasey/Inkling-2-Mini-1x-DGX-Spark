#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_fp16.h>
#include "fp4_linear.cu"

static float bench(int m, int n, int k, int reps) {
    void *xd, *wd, *sd, *yd;
    cudaMalloc(&xd, (size_t)m * k * 2); cudaMalloc(&wd, (size_t)n * k / 2);
    cudaMalloc(&sd, (size_t)n * k / 32); cudaMalloc(&yd, (size_t)m * n * 2);
    cudaMemset(xd, 1, (size_t)m * k * 2); cudaMemset(wd, 0x31, (size_t)n * k / 2); cudaMemset(sd, 126, (size_t)n * k / 32);
    for (int i = 0; i < 5; ++i) gb_fp4_linear(xd, 1, (const uint8_t*)wd, (const uint8_t*)sd, yd, m, k, n, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) gb_fp4_linear(xd, 1, (const uint8_t*)wd, (const uint8_t*)sd, yd, m, k, n, nullptr);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaFree(xd); cudaFree(wd); cudaFree(sd); cudaFree(yd);
    return ms * 1000.0f / reps;
}

int main(int argc, char** argv) {
    // the draft's shapes at the proposal's 8 rows: gate/up, down, q, o, k/v, fc
    const int shapes[][2] = {{6912, 2304}, {2304, 6912}, {4096, 2304}, {2304, 4096}, {1024, 2304}, {2304, 9216}};
    const int reps = 200;
    double tot_us = 0, tot_bytes = 0;
    for (auto& s : shapes) {
        const int n = s[0], k = s[1];
        const float us = bench(8, n, k, reps);
        const double bytes = (double)n * k / 2 + (double)n * k / 32;
        tot_us += us; tot_bytes += bytes;
        printf("n %5d k %5d: %8.1f us  %6.1f GB/s\n", n, k, us, bytes / (us * 1e3));
    }
    printf("total %8.1f us  %6.1f GB/s (one of each projection: a proposal runs 36)\n", tot_us, tot_bytes / (tot_us * 1e3));
    return 0;
}
