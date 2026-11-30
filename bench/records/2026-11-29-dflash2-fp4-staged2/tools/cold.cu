#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include "fp4_linear.cu"

int main(int argc, char** argv) {
    const int shapes[][2] = {{6912, 2304}, {2304, 6912}, {4096, 2304}, {2304, 4096}, {1024, 2304}, {2304, 9216}};
    const int nsh = 6, copies = 8;
    const int which = argc > 1 ? atoi(argv[1]) : 1;
    struct Buf { void *xd, *wd, *sd, *yd; double bytes; };
    static Buf b[6][8];
    for (int i = 0; i < nsh; ++i)
        for (int r = 0; r < copies; ++r) {
            const int n = shapes[i][0], k = shapes[i][1];
            Buf& q = b[i][r];
            cudaMalloc(&q.xd, (size_t)8 * k * 2); cudaMalloc(&q.wd, (size_t)n * k / 2);
            cudaMalloc(&q.sd, (size_t)n * k / 32); cudaMalloc(&q.yd, (size_t)8 * n * 2);
            cudaMemset(q.xd, 1, (size_t)8 * k * 2); cudaMemset(q.wd, 0x31, (size_t)n * k / 2); cudaMemset(q.sd, 126, (size_t)n * k / 32);
            q.bytes = (double)n * k / 2 + (double)n * k / 32;
        }
    // one warm pass per buffer (JIT/l2 state), then time each launch cold: buffer r is touched only once an outer iteration
    for (int r = 0; r < copies; ++r) for (int i = 0; i < nsh; ++i)
        gb_fp4_linear(b[i][r].xd, 1, (const uint8_t*)b[i][r].wd, (const uint8_t*)b[i][r].sd, b[i][r].yd, 8, shapes[i][1], shapes[i][0], nullptr);
    cudaDeviceSynchronize();
    double us[6] = {0};
    for (int it = 0; it < 60; ++it) {
        for (int i = 0; i < nsh; ++i) {
            const int r = it % copies;
            cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
            cudaEventRecord(a);
            gb_fp4_linear(b[i][r].xd, 1, (const uint8_t*)b[i][r].wd, (const uint8_t*)b[i][r].sd, b[i][r].yd, 8, shapes[i][1], shapes[i][0], nullptr);
            cudaEventRecord(e); cudaEventSynchronize(e);
            float ms = 0; cudaEventElapsedTime(&ms, a, e);
            us[i] += ms * 1000.0;
            cudaEventDestroy(a); cudaEventDestroy(e);
        }
    }
    double tu = 0, tb6 = 0;
    for (int i = 0; i < nsh; ++i) {
        const double u = us[i] / 60;
        printf("n %5d k %5d: %8.1f us  %6.1f GB/s cold\n", shapes[i][0], shapes[i][1], u, b[i][0].bytes / (u * 1e3));
        tu += u; tb6 += b[i][0].bytes;
    }
    printf("%s total one of each: %7.1f us  %6.1f GB/s cold (x6 = per proposal %.1f us)\n", "landed", tu, tb6 / (tu * 1e3), tu * 6);
    return 0;
}
