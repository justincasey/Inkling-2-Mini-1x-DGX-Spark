// ------------------------------------------------------------------ the shuffle arm (experiment): no shared memory in the k loop
//
// The landed kernel's 120 GB/s cold sits between its own raw-store ablation (152.6) and the bare strided read (288), so the cost is the
// per-K-block consume: a barrier, five shared stores, sixteen ldmatrix and eight mma for 512 B of weights. This arm removes the shared
// round trip and the barrier outright, and keeps the exact dequant:
//
//   * a lane owns 16 B of nibbles of its weight row (32 k, bytes 16q..16q+15) — as a *source*, its four 32-bit words are the four
//     8-byte groups of that range, i.e. word w holds the bytes a destination lane with j = 0..3 needs for one fragment register;
//   * as a *destination*, lane l needs B[n = l/4][k0 + 2j, 2j+1] (b0) and the +8 pair (b1) for every 16-k tile t, which is exactly
//     byte (t&1)*8 + j of word 0/1 and 2/3 of the source lane 4*(l/4) + (t/2): two `__shfl_sync` a tile, a byte extract, one table read
//     and one `mul.rn.bf16x2` (exact: E2M1 x a power of two is a bf16) — the fragment lands in the register the mma wants, no ldmatrix;
//   * A comes straight from x: lane l reads x[l/4][k0 + 2j, 2j+1] and x[l/4][k0 + 2j + 8, 2j + 9] as two 4-byte words an tile (a1 and a3
//     are the zero m16 rows), so there is no A tile and nothing to synchronise;
//   * consequently there is **no `__syncthreads` and no shared traffic in the k loop**; the only shared memory is the 1 KB decode table.
// The values are the same bf16 pairs the landed kernel stores, the C-column store rule and the exact scale handling are unchanged.
namespace {

template <int WARPS, int PRE>
__global__ void __launch_bounds__(WARPS * 32) fp4_gemm_shfl_kernel(const void* __restrict__ x,
                                                                   const uint8_t* __restrict__ w,
                                                                   const uint8_t* __restrict__ s,
                                                                   __half* __restrict__ y,
                                                                   int m,
                                                                   int k,
                                                                   int n) {
    __shared__ uint32_t s_lut[256];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j = lane & 3, nrow = lane >> 2;
    const int n0 = blockIdx.x * (WARPS * 8) + warp * 8;
    const int nc = n0 + nrow;
    const int nkb = k / 128;
    const int kt = k / 32;

    fp4_fill_lut_bf16(s_lut, tid, WARPS * 32);
    __syncthreads();  // the table only; the k loop has no barrier

    const uint8_t* __restrict__ wrow = w + (size_t)nc * (k / 2);
    const uint8_t* __restrict__ srow = s + (size_t)nc * kt;
    const __nv_bfloat16* __restrict__ xr = static_cast<const __nv_bfloat16*>(x) + (size_t)nrow * k;
    const bool rowok = nrow < m;  // rows at or past m are the m16 padding: their A half is zero
    const unsigned zero = 0u;

    uint32_t wv[PRE][4];
    uint32_t sv[PRE];
#pragma unroll
    for (int p = 0; p < PRE; ++p) {
        if (p < nkb) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)p * 64 + j * 16));
            wv[p][0] = v.x; wv[p][1] = v.y; wv[p][2] = v.z; wv[p][3] = v.w;
            sv[p] = __ldg(reinterpret_cast<const uint32_t*>(srow + p * 4));  // four scale cells a K-block
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kbi = 0; kbi < nkb; kbi += PRE) {
#pragma unroll
        for (int p = 0; p < PRE; ++p) {
            const int kb = kbi + p;
            if (kb < nkb) {
                const uint32_t scw = sv[p];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    // the source lane of this tile's nibbles, and which of its four words this half is
                    const int src = nrow * 4 + (t >> 1);
                    const uint32_t slo = (t & 1) ? wv[p][2] : wv[p][0];
                    const uint32_t shi = (t & 1) ? wv[p][3] : wv[p][1];
                    const unsigned b_lo = __shfl_sync(0xffffffffu, slo, src);
                    const unsigned b_hi = __shfl_sync(0xffffffffu, shi, src);
                    const uint32_t sp = e8m0_pair((uint8_t)(scw >> (8 * (t >> 1))));
                    const unsigned b0 = bf16x2_mul(s_lut[(b_lo >> (8 * j)) & 0xFFu], sp);
                    const unsigned b1 = bf16x2_mul(s_lut[(b_hi >> (8 * j)) & 0xFFu], sp);
                    const int ko = kb * 128 + t * 16 + 2 * j;
                    const __nv_bfloat16* pa = xr + ko;
                    const unsigned a0 = rowok ? *reinterpret_cast<const uint32_t*>(pa) : 0u;
                    const unsigned a2 = rowok ? *reinterpret_cast<const uint32_t*>(pa + 8) : 0u;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(zero), "r"(a2), "r"(zero), "r"(b0), "r"(b1));
                }
                const int nxt = kb + PRE;
                if (nxt < nkb) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)nxt * 64 + j * 16));
                    wv[p][0] = v.x; wv[p][1] = v.y; wv[p][2] = v.z; wv[p][3] = v.w;
                    sv[p] = __ldg(reinterpret_cast<const uint32_t*>(srow + nxt * 4));
                }
            }
        }
    }

    const int r = lane >> 2;
    if (r < m) {
        const int c = n0 + 2 * j;
        y[(size_t)r * n + c] = __float2half(d0);
        y[(size_t)r * n + c + 1] = __float2half(d1);
    }
}

}  // namespace

/// The shuffle arm, for the cold measurement.
GB_EXPORT int gb_fp4_linear_shfl(const void* x,
                                 int x_dtype,
                                 const uint8_t* w,
                                 const uint8_t* s,
                                 void* y,
                                 int m,
                                 int k,
                                 int n,
                                 int warps,
                                 int pre,
                                 void* stream) {
    if (x == nullptr || w == nullptr || s == nullptr || y == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int bad = check_args(m, k, n, x_dtype);
    if (bad != 0) {
        return bad;
    }
    if (x_dtype != 1 || m > 8 || (k % 128) != 0 || (n % (warps * 8)) != 0) {
        return gb_fp4_linear(x, x_dtype, w, s, y, m, k, n, stream);
    }
    __half* out = static_cast<__half*>(y);
    const dim3 grid((unsigned)(n / (warps * 8)));
    if (warps == 2) {
        if (pre == 1) {
            fp4_gemm_shfl_kernel<2, 1><<<grid, 64, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else if (pre == 2) {
            fp4_gemm_shfl_kernel<2, 2><<<grid, 64, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else {
            fp4_gemm_shfl_kernel<2, 4><<<grid, 64, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        }
    } else if (warps == 8) {
        if (pre == 1) {
            fp4_gemm_shfl_kernel<8, 1><<<grid, 256, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else if (pre == 2) {
            fp4_gemm_shfl_kernel<8, 2><<<grid, 256, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else {
            fp4_gemm_shfl_kernel<8, 4><<<grid, 256, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        }
    } else {
        if (pre == 1) {
            fp4_gemm_shfl_kernel<4, 1><<<grid, 128, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else if (pre == 2) {
            fp4_gemm_shfl_kernel<4, 2><<<grid, 128, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else {
            fp4_gemm_shfl_kernel<4, 4><<<grid, 128, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        }
    }
    return GB_CHECK_LAUNCH();
}
