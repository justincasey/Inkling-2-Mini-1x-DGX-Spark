// ------------------------------------------------------------------ the wide consume arm (experiment): two n8 tiles a warp
//
// The landed kernel spends, per K-block per warp: 5 shared stores, 8 ldmatrix.x4 (A) + 8 ldmatrix.x2 (B), 8 mma — for 512 B of weights.
// This arm doubles the columns a warp owns so one A ldmatrix and one B ldmatrix.x4 serve two output tiles, and halves everything the
// consume costs per weight byte:
//   * a warp owns 16 columns (two n8 tiles), a block of WARPS covers WARPS x 16;
//   * sB holds the two tiles' 8-n-row tiles back to back, so one `ldmatrix.x4` with lanes 0-7/8-15 on tile 0 (k, k+8) and 16-23/24-31
//     on tile 1 (k, k+8) returns b0,b1 of tile 0 and b0,b1 of tile 1 in its four registers: 8 B-LDSM a K-block for 16 columns;
//   * the A tile is 8 rows (rows 8..15 of the m16 fragment are the zero block, its 16-byte bank-conflict-free address a constant), so the
//     staged x is half of the landed kernel's and the A ldmatrix serves twice the columns;
//   * the decode is unchanged and exact (packed-bf16 table x E8M0 in one `mul.rn.bf16x2` a weight byte), the C-column store rule is
//     unchanged, and so is the one-barrier-a-K-block double buffer.
namespace {

constexpr int W_PAD = 16;
constexpr int W_KB = 128;
constexpr int W_COLS = 16;                 // columns a warp (two n8 tiles)
constexpr int W_AROWS = W_KB + W_PAD / 2;  // bf16 a row of the 8-row A tile
constexpr int W_BROWS = W_KB + W_PAD / 2;  // bf16 a row of a 16-row (two tiles) B tile
constexpr int W_SEGS = W_KB / 8;

template <int WARPS, int PRE>
__global__ void __launch_bounds__(WARPS * 32) fp4_gemm_mma_wide_kernel(const void* __restrict__ x,
                                                                       const uint8_t* __restrict__ w,
                                                                       const uint8_t* __restrict__ s,
                                                                       __half* __restrict__ y,
                                                                       int m,
                                                                       int k,
                                                                       int n) {
    __shared__ uint32_t s_lut[256];
    __shared__ __nv_bfloat16 sA[2][8 * W_AROWS];
    __shared__ uint4 sZero[2];  // the m16 padding rows: eight zero rows of 16 B, one address for every lane that reads them (16-B aligned)
    __shared__ __nv_bfloat16 sB[WARPS][2][16 * W_BROWS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = lane & 3;
    const int nrow = lane >> 2;
    const int n0 = blockIdx.x * (WARPS * W_COLS) + warp * W_COLS;
    const int nc0 = n0 + nrow;
    const int nc1 = n0 + 8 + nrow;
    const int nkb = k / W_KB;
    const int kt = k / 32;

    fp4_fill_lut_bf16(s_lut, tid, WARPS * 32);
    if (tid < 2) {
        sZero[tid] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const uint8_t* __restrict__ wr0 = w + (size_t)nc0 * (k / 2);
    const uint8_t* __restrict__ wr1 = w + (size_t)nc1 * (k / 2);
    const uint8_t* __restrict__ sr0 = s + (size_t)nc0 * kt;
    const uint8_t* __restrict__ sr1 = s + (size_t)nc1 * kt;
    const __nv_bfloat16* __restrict__ xr = static_cast<const __nv_bfloat16*>(x);
    // A: lanes 0-7 rows 0..7 at k, 8-15 the zero block, 16-23 rows 0..7 at k+8, 24-31 the zero block
    const int a_r = ((lane & 7) < 8 && (lane & 8) == 0) ? (lane & 7) : -1;
    const int a_k = (lane >= 16) ? 8 : 0;
    const unsigned zoff = (unsigned)__cvta_generic_to_shared(&sZero[0]);
    // B: lanes 0-7 tile 0 rows 0..7 at k, 8-15 tile 0 at k+8, 16-23 tile 1 rows 8..15 at k, 24-31 tile 1 at k+8
    const int b_row = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int b_k = (lane & 8) ? 8 : 0;

    uint32_t wv[2][PRE][4];
    uint32_t sv[2][PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j < nkb) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint8_t* __restrict__ row = t ? wr1 : wr0;
                const uint8_t* __restrict__ sz = t ? sr1 : sr0;
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + (size_t)j * (W_KB / 2) + q * 16));
                wv[t][j][0] = v.x; wv[t][j][1] = v.y; wv[t][j][2] = v.z; wv[t][j][3] = v.w;
                sv[t][j] = __ldg(sz + j * (W_KB / 32) + q);
            }
        }
    }

    float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int kbi = 0; kbi < nkb; kbi += PRE) {
#pragma unroll
        for (int j = 0; j < PRE; ++j) {
            const int kb = kbi + j;
            if (kb < nkb) {
                const int buf = kb & 1;
                __nv_bfloat16* __restrict__ at = sA[buf];
                __nv_bfloat16* __restrict__ bt = sB[warp][buf];

                for (int i = tid; i < 8 * W_SEGS; i += WARPS * 32) {
                    const int r = i / W_SEGS, seg = i % W_SEGS;
                    const uint4 v = (r < m) ? *reinterpret_cast<const uint4*>(xr + (size_t)r * k + kb * W_KB + seg * 8)
                                            : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(at + r * W_AROWS + seg * 8) = v;
                }
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint32_t sp = e8m0_pair((uint8_t)sv[t][j]);
                    __nv_bfloat16* __restrict__ btt = bt + t * 8 * W_BROWS;
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        unsigned o[4];
#pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            o[bb] = bf16x2_mul(s_lut[(wv[t][j][wi] >> (8 * bb)) & 0xFFu], sp);
                        }
                        *reinterpret_cast<uint4*>(btt + nrow * W_BROWS + q * 32 + wi * 8) = make_uint4(o[0], o[1], o[2], o[3]);
                    }
                }
                __syncthreads();

                const int nxt = kb + PRE;
                if (nxt < nkb) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const uint8_t* __restrict__ row = t ? wr1 : wr0;
                        const uint8_t* __restrict__ sz = t ? sr1 : sr0;
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + (size_t)nxt * (W_KB / 2) + q * 16));
                        wv[t][j][0] = v.x; wv[t][j][1] = v.y; wv[t][j][2] = v.z; wv[t][j][3] = v.w;
                        sv[t][j] = __ldg(sz + nxt * (W_KB / 32) + q);
                    }
                }

#pragma unroll
                for (int t16 = 0; t16 < W_KB / 16; ++t16) {
                    const int ko = t16 * 16;
                    unsigned a0, a1, a2, a3, b0, b1, b2, b3;
                    const unsigned aa = (a_r < 0) ? (zoff + a_k * 2)
                                                  : (unsigned)__cvta_generic_to_shared(at + a_r * W_AROWS + ko + a_k);
                    const unsigned ba = (unsigned)__cvta_generic_to_shared(bt + b_row * W_BROWS + ko + b_k);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                                 : "r"(ba));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};\n"
                        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};\n"
                        : "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
        }
    }

    const int r = lane >> 2;
    if (r < m) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = n0 + t * 8 + 2 * q;
            y[(size_t)r * n + c] = __float2half(d[t][0]);
            y[(size_t)r * n + c + 1] = __float2half(d[t][1]);
        }
    }
}

}  // namespace

/// The wide consume arm, for the cold measurement.
GB_EXPORT int gb_fp4_linear_w(const void* x,
                              int x_dtype,
                              const uint8_t* w,
                              const uint8_t* s,
                              void* y,
                              int m,
                              int k,
                              int n,
                              int warps,
                              void* stream) {
    if (x == nullptr || w == nullptr || s == nullptr || y == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int bad = check_args(m, k, n, x_dtype);
    if (bad != 0) {
        return bad;
    }
    if (x_dtype != 1 || m > 8 || (k % W_KB) != 0 || (n % (warps * 16)) != 0) {
        return gb_fp4_linear(x, x_dtype, w, s, y, m, k, n, stream);
    }
    __half* out = static_cast<__half*>(y);
    const dim3 grid((unsigned)(n / (warps * 16)));
    if (warps == 2) {
        fp4_gemm_mma_wide_kernel<2, 2><<<grid, 2 * 32, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
    } else {
        fp4_gemm_mma_wide_kernel<4, 2><<<grid, 4 * 32, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
    }
    return GB_CHECK_LAUNCH();
}
