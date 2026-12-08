// amp_split.cu: Ampere-legal (sm_86) FP16 & native-FP8 (sm_89/sm_120) drop-in replacements of NVIDIA's 512-wide
// split Swin kernels (cc_split_swin_16h_*_512_*_fp8) and cc_dec_input_upsample_1024_512_tilesync_fp8, DLSS-NR Model A.
//
// Parameter blocks match NVIDIA's runtime byte for byte (split-spec/abi.md F.1, P.1, Q.1, D.1).
// Under NR_NATIVE_FP8=1 (sm_89 / sm_120): hardware mma.m16n8k32.e4m3, cvt.rn.satfinite.e4m3x2.f16x2,
// cvt.rn.f16x2.e4m3x2, and (on sm_90+) red.global.v4.f16x2.add.noftz; zero software E4M3 conversions.
// Under NR_NATIVE_FP8=0 (sm_86): 100% Ampere-legal PTX (scan_ptx == []), m16n8k16 f16 MMA and fast sm_86 e4m3 pack.
//
// Builds:
//   base   default build (f16 acc on sm_86; native e4m3 MMA with -DNR_NATIVE_FP8=1 on sm_89/sm_120)
//   exact  -DAMP_F32ACC=1 (sm_86 lab reference)
// amp-variant: base
// amp-variant: exact -DAMP_F32ACC=1
#include "amp_common.cuh"

#ifndef AMP_HW_REF
#define AMP_HW_REF NR_NATIVE_FP8
#endif
#ifndef AMP_F32ACC
#define AMP_F32ACC 0
#endif
#ifndef NORM_PAIRS
#define NORM_PAIRS 0
#endif
#ifndef NORM_FMA
#define NORM_FMA 0
#endif
#ifndef DEC_MERGE
#define DEC_MERGE 0
#endif

// ---- parameter blocks (byte-exact copies of the runtime's) ---------------------------------------------------------
struct FfwdP {                      // 56 bytes: ffwd_512_chained, ffwd_inpview_512_tilesync
    const u8* in;                   // +0  input X (tile layout 512; inpview: view layout [32][H][W][16])
    u8* out;                        // +8  output F (tile layout 512)
    const u8* w;                    // +16 weight record (524288 B)
    int H, W;                       // +24 token rows, columns
    const int* pflags;              // +32 producer flags (proj / dec), 2 parts per unshifted window; inpview: unused
    int psx, psy;                   // +40 producer shift (0)
    int* oflags;                    // +48 own flags
};
struct ProjP {                      // 72 bytes: ffwd_proj (+inpview), proj, proj_outview
    const u8* in;                   // +0  X (tile layout 512)
    const u8* res;                  // +8  residual R (tile layout; ffwd_proj_inpview: view layout)
    u8* out;                        // +16 Y (tile layout; outview: view layout)
    const u8* w;                    // +24 record: e4m3 [512,512] slices, f16 gain[512] at +262144
    int H, W;                       // +32
    int unused0, unused1;           // +40 never read
    int* oflags;                    // +48 own flags (outview: not read)
    const int* pflags;              // +56 producer flags
    int psx, psy;                   // +64 producer shift
};
struct PoolP {                      // 80 bytes: proj_pool
    const u8* in;                   // +0
    const u8* res;                  // +8
    u8* out;                        // +16 full-resolution Y
    u8* pooled;                     // +24 pooled map, tile layout of prow x pcol tokens
    const u8* w;                    // +32
    const int* pflags;              // +40 qkv flags
    int* oflags;                    // +48
    int psx, psy;                   // +56
    int H, W;                       // +64
    int prow, pcol;                 // +72 roundup4(ceil(H/2)), roundup4(ceil(W/2))
};
struct HeadP {                      // 40 bytes: final_head
    const u8* in;                   // +0 pooled map (tile layout 512)
    u8* out;                        // +8 tile layout 1024
    const u8* w;                    // +16 e4m3 [1024,512] slices
    const int* pflags;              // +24 proj_pool flags
    int H, W;                       // +32 pooled rows, columns
};
struct QkvP {                       // 56 bytes: qkv_512_chained
    const u8* in;                   // +0
    u8* out;                        // +8
    const u8* w;                    // +16 qkv [1536,512] slices, bias f16 [16][4096] at 786432, f32 head scale[16] at 917504
    int H, W;                       // +24
    int sx, sy;                     // +32 own shift
    const int* pflags;              // +40 ffwd_proj flags (unshifted, 2 parts)
    int* oflags;                    // +48 own flags (4 parts per shifted window)
};
struct DecP {                       // 80 bytes: dec_input_upsample_1024_512_tilesync
    const u8* in;                   // +0  coarse map, tile layout 1024
    const u8* skip;                 // +8  tile layout 512, H x W
    u8* out;                        // +16 tile layout 512, H x W
    const u8* unused;               // +24 never read
    int* counter;                   // +32 merge counter per (coarse tile, half); -1 before the launch
    int* oflags;                    // +40 own flags
    u8* scratch;                    // +48 f16 partials [coarse tile][32][512]
    const u8* w;                    // +56 e4m3 [512,1024] slices, f16 gain[512] at 524288
    int Hc, Wc;                     // +64 coarse rows, columns
    int H, W;                       // +72 output rows, columns
};
static_assert(sizeof(FfwdP) == 56 && sizeof(ProjP) == 72 && sizeof(PoolP) == 80 && sizeof(HeadP) == 40 &&
              sizeof(QkvP) == 56 && sizeof(DecP) == 80, "parameter blocks must match the runtime's");

// ---- fragments of one NVIDIA k32 step --------------------------------------------------------------------------
#if AMP_HW_REF
struct FA { u32 r[4]; };
struct FB { u32 r[2]; };
AMP_INLINE FA make_a(u32 w0, u32 w1, u32 w2, u32 w3) { FA a; a.r[0] = w0; a.r[1] = w1; a.r[2] = w2; a.r[3] = w3; return a; }
AMP_INLINE FB make_b(u32 w0, u32 w1) { FB b; b.r[0] = w0; b.r[1] = w1; return b; }
AMP_INLINE void mma(u32* c, const FA& a, const FB& b)
{
    u32 d0, d1;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
                 : "=r"(d0), "=r"(d1) : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]), "r"(c[0]), "r"(c[1]));
    c[0] = d0; c[1] = d1;
}
#else
struct FA { u32 r[8]; };
struct FB { u32 r[4]; };
AMP_INLINE FA make_a(u32 w0, u32 w1, u32 w2, u32 w3)
{
    FA a;
    amp_e4m3x4_to_h2x2_finite(w0, a.r[0], a.r[2]);
    amp_e4m3x4_to_h2x2_finite(w1, a.r[1], a.r[3]);
    amp_e4m3x4_to_h2x2_finite(w2, a.r[4], a.r[6]);
    amp_e4m3x4_to_h2x2_finite(w3, a.r[5], a.r[7]);
    return a;
}
AMP_INLINE FB make_b(u32 w0, u32 w1)
{
    FB b;
    amp_e4m3x4_to_h2x2_finite(w0, b.r[0], b.r[1]);
    amp_e4m3x4_to_h2x2_finite(w1, b.r[2], b.r[3]);
    return b;
}
AMP_INLINE void mma(u32* c, const FA& a, const FB& b)
{
#if AMP_F32ACC
    float f[4];
    amp_h2_unpack(c[0], f[0], f[1]);
    amp_h2_unpack(c[1], f[2], f[3]);
    amp_mma16_f32(f, a.r, b.r);
    amp_mma16_f32(f, a.r + 4, b.r + 2);
    c[0] = amp_h2_pack(f[0], f[1]);
    c[1] = amp_h2_pack(f[2], f[3]);
#else
    amp_mma16_f16(c, a.r, b.r);
    amp_mma16_f16(c, a.r + 4, b.r + 2);
#endif
}
#endif
AMP_INLINE FA make_a(const amp_v4& v) { return make_a(v.x, v.y, v.z, v.w); }

// two f16 pairs -> four e4m3 codes (lo -> bytes 0, 1)
AMP_INLINE u32 pack4(u32 lo, u32 hi)
{
#if NR_NATIVE_FP8
    return amp_native_e4m3x4(lo, hi);
#else
    return amp_h2x2_to_e4m3x4_fast(lo, hi);
#endif
}
AMP_INLINE amp_v4 block_words(const u32 (*c)[2])
{
    amp_v4 v;
    v.x = pack4(c[0][0], c[1][0]); v.y = pack4(c[0][1], c[1][1]);
    v.z = pack4(c[2][0], c[3][0]); v.w = pack4(c[2][1], c[3][1]);
    return v;
}
AMP_INLINE FA acc_to_a(const u32 (*c)[2]) { return make_a(block_words(c)); }

AMP_INLINE amp_v4 lds16(const u8* p) { return *(const amp_v4*)p; }
AMP_INLINE void sts16(u8* p, const amp_v4& v) { *(amp_v4*)p = v; }
AMP_INLINE void sts16_zero(u8* p) { *(amp_v4*)p = amp_v4{0u, 0u, 0u, 0u}; }
AMP_INLINE void stg16(u8* p, const amp_v4& v) { *(amp_v4*)p = v; }
AMP_INLINE u32 ldg32(const u8* p) { return __ldg((const unsigned int*)p); }
AMP_INLINE u32 word_h2(u32 word, u32 h) { return amp_e4m3x2_to_h2_finite((word >> (16u * h)) & 0xFFFFu); }
AMP_INLINE u32 word_of(const amp_v4& v, u32 i) { return i == 0u ? v.x : i == 1u ? v.y : i == 2u ? v.z : v.w; }

AMP_INLINE void dec_red_add_h2_v4(u32* p, u32 x, u32 y, u32 z, u32 w)
{
#if __CUDA_ARCH__ >= 900
    asm volatile("red.relaxed.gpu.global.v4.f16x2.add.noftz [%0], {%1, %2, %3, %4};"
                 :: "l"((u64)p), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
#else
    const amp_v4 v = amp_load_cg(p);
    stg16((u8*)p, amp_v4{amp_h2_add(v.x, x), amp_h2_add(v.y, y), amp_h2_add(v.z, z), amp_h2_add(v.w, w)});
#endif
}

// ---- flags -----------------------------------------------------------------------------------------------------
AMP_INLINE void wait_parts(const int* f, int parts, int q0, int q1, int wl, int H, int W, int psx, int psy, int y0, int x0,
                           int rows, int cols, int& budget)
{
    const int win = 1 << wl;
    const int gx = (W - min(psx, 0) + win - 1) >> wl, gy = (H - min(psy, 0) + win - 1) >> wl;
    const int dy = y0 - psy, dx = x0 - psx;
    const int r0 = max(dy, 0) >> wl, r1 = min(dy + rows > 0 ? ((dy + rows - 1) >> wl) + 1 : 0, gy);
    const int c0 = max(dx, 0) >> wl, c1 = min(dx + cols > 0 ? ((dx + cols - 1) >> wl) + 1 : 0, gx);
    for (int r = r0; r < r1; ++r)
        for (int q = q0; q < q1; ++q)
            for (int c = c0; c < c1; ++c) amp_wait_not_negative(f + (r * parts + q) * gx + c, budget);
}

// ---- staging (4096 B per 2-K-block stage: [slot 4][sub 2][512 B]) ----------------------------------------------
// 4 warps: warp w owns tile slot = w (2 cp.async16 per thread, warp-uniform bounds).
// 8 warps: warp w owns tile slot = w >> 1, sub-block = w & 1 (1 cp.async16 per thread, warp-uniform bounds).
template <u32 NW>
AMP_INLINE void stage_pair_tile(u8* buf_sm, const u8* s_ptr, bool s_in, u32 w, u32 lane, u32 stage)
{
    if (NW == 4u) {
        u8* const dst = buf_sm + w * 1024u + lane * 16u;
        if (s_in) {
            amp_cp_async16(amp_smem(dst), s_ptr + (2u * stage) * 512u);
            amp_cp_async16(amp_smem(dst + 512u), s_ptr + (2u * stage + 1u) * 512u);
        } else {
            sts16_zero(dst);
            sts16_zero(dst + 512u);
        }
    } else {
        u8* const dst = buf_sm + w * 512u + lane * 16u;
        if (s_in) amp_cp_async16(amp_smem(dst), s_ptr + (2u * stage) * 512u);
        else sts16_zero(dst);
    }
    amp_cp_async_commit();
}

template <u32 NT>
AMP_INLINE void stage_pair_view(u8* buf_sm, const u8* map, int H, int W, int ty0, int tx0, u32 kb0, u32 tid)
{
    constexpr u32 N = 4u * 2u * 32u * 4u;
#pragma unroll
    for (u32 i = tid; i < N; i += NT) {
        const u32 j = i & 3u, l = (i >> 2) & 31u, sub = (i >> 7) & 1u, slot = i >> 8;
        const u32 blk = kb0 + sub;
        const u32 m = (l >> 2) + 8u * (j & 1u);
        const int y = 4 * (ty0 + (int)(slot >> 1)) + (int)(m >> 2), x = 4 * (tx0 + (int)(slot & 1u)) + (int)(m & 3u);
        const u32 group = 2u * blk + (j >> 1);
        u32 v = 0u;
        if (y >= 0 && y < H && x >= 0 && x < W)
            v = ldg32(map + ((u64)(group * (u32)H + (u32)y) * (u32)W + (u32)x) * 16u + (l & 3u) * 4u);
        *(u32*)(buf_sm + ((slot * 2u + sub) * 32u + l) * 16u + j * 4u) = v;
    }
}

AMP_INLINE amp_v4 view_load(const u8* map, int H, int W, int ty, int tx, u32 b, u32 lane)
{
    u32 words[4];
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const u32 m = (lane >> 2) + 8u * (j & 1u);
        const int y = 4 * ty + (int)(m >> 2), x = 4 * tx + (int)(m & 3u);
        const u32 group = 2u * b + (j >> 1);
        words[j] = (y >= 0 && y < H && x >= 0 && x < W)
                       ? amp_load_cg32(map + ((u64)(group * (u32)H + (u32)y) * (u32)W + (u32)x) * 16u + (lane & 3u) * 4u) : 0u;
    }
    return amp_v4{words[0], words[1], words[2], words[3]};
}
AMP_INLINE void view_store(u8* map, int H, int W, int ty, int tx, u32 b, u32 lane, const amp_v4& v)
{
#pragma unroll
    for (u32 j = 0; j < 4; ++j) {
        const u32 m = (lane >> 2) + 8u * (j & 1u);
        const int y = 4 * ty + (int)(m >> 2), x = 4 * tx + (int)(m & 3u);
        const u32 group = 2u * b + (j >> 1);
        if (y >= 0 && y < H && x >= 0 && x < W)
            *(u32*)(map + ((u64)(group * (u32)H + (u32)y) * (u32)W + (u32)x) * 16u + (lane & 3u) * 4u) = word_of(v, j);
    }
}

// Load all 4 weight slices (8 FB fragments) of one K block into b[8] in parallel.
AMP_INLINE void load_b8(FB (&b)[8], const u8* wk, u32 lane)
{
#pragma unroll
    for (u32 s = 0; s < 4; ++s) {
        const amp_v4 v = amp_load_nc(wk + s * 512u + lane * 16u);
        b[2 * s] = make_b(v.x, v.y);
        b[2 * s + 1] = make_b(v.z, v.w);
    }
}
// Multiply NT_ tiles x 8 output fragments using preloaded b[8] (zero load-to-use weight stalls, 4 regs for a).
template <u32 NT_>
AMP_INLINE void mma_b8(u32 (&acc)[NT_][8][2], const FB (&b)[8], const u8* buf_sm, u32 slot0, u32 sub, u32 lane)
{
#pragma unroll
    for (u32 t = 0; t < NT_; ++t) {
        const FA a = make_a(lds16(buf_sm + ((slot0 + t) * 2u + sub) * 512u + lane * 16u));
#pragma unroll
        for (u32 nf = 0; nf < 8; ++nf) mma(acc[t][nf], a, b[nf]);
    }
}
// Fallback single-K-block helper (used by sm_86 and view-staged ffwd_inpview).
template <u32 NT_>
AMP_INLINE void kblock8_staged(u32 (&acc)[NT_][8][2], const u8* wk, const u8* buf_sm, u32 slot0, u32 sub, u32 lane)
{
#if AMP_HW_REF
    FB b[8];
    load_b8(b, wk, lane);
    mma_b8<NT_>(acc, b, buf_sm, slot0, sub, lane);
#else
#pragma unroll
    for (u32 sg = 0; sg < 2; ++sg) {
        const amp_v4 v0 = amp_load_nc(wk + (2u * sg) * 512u + lane * 16u);
        const amp_v4 v1 = amp_load_nc(wk + (2u * sg + 1u) * 512u + lane * 16u);
        const FB b0 = make_b(v0.x, v0.y), b1 = make_b(v0.z, v0.w);
        const FB b2 = make_b(v1.x, v1.y), b3 = make_b(v1.z, v1.w);
#pragma unroll
        for (u32 t = 0; t < NT_; ++t) {
            const FA a = make_a(lds16(buf_sm + ((slot0 + t) * 2u + sub) * 512u + lane * 16u));
            mma(acc[t][4u * sg + 0u], a, b0);
            mma(acc[t][4u * sg + 1u], a, b1);
            mma(acc[t][4u * sg + 2u], a, b2);
            mma(acc[t][4u * sg + 3u], a, b3);
        }
    }
#endif
}

// =====================================================================================================================
// Grouped feed-forward (abi.md F; inpview P.8). CTA = one unshifted 8x8 window x groups 4 z .. 4 z + 3.
// Standard (x, y, z) CTA dispatch so all z=0 (half 0) CTAs finish first and overlap with ffwd_proj.
template <u32 NT, bool VIEW>
AMP_INLINE void ffwd_body(const FfwdP& p)
{
    __shared__ __align__(128) u8 sm[VIEW ? 4096u : 12288u];
    constexpr u32 NW = NT == 2u ? 8u : 4u;
    constexpr u32 NTHREADS = NW * 32u;
    const u32 lane = threadIdx.x, w = threadIdx.y, tid = w * 32u + lane;
    const bool leader = tid == 0u;
    const int cx = (int)blockIdx.x, cy = (int)blockIdx.y, z = (int)blockIdx.z;
    const int TH = p.H >> 2, TW = p.W >> 2, ty0 = 2 * cy, tx0 = 2 * cx;
    const u32 grp = (NT == 2u ? (w & 3u) : w) + 4u * (u32)z;
    const u32 slot0 = NT == 2u ? 2u * (w >> 2) : 0u;
    u32 acc[NT][8][2];
    int budget = AMP_WAIT_BUDGET_NS;

    if (VIEW) {
#pragma unroll
        for (u32 t = 0; t < NT; ++t)
#pragma unroll
            for (u32 nf = 0; nf < 8; ++nf) acc[t][nf][0] = acc[t][nf][1] = 0u;
#pragma unroll 1
        for (u32 s = 0; s < 8; ++s) {
            stage_pair_view<NTHREADS>(sm, p.in, p.H, p.W, ty0, tx0, 2u * s, tid);
            __syncthreads();
#pragma unroll
            for (u32 sub = 0; sub < 2; ++sub)
                kblock8_staged<NT>(acc, p.w + (2u * s + sub) * 16384u + grp * 4u * 512u, sm, slot0, sub, lane);
            if (s < 7u) __syncthreads();
        }
    } else {
        const int sty = ty0 + (int)(w >> 2), stx = tx0 + (int)((w >> 1) & 1u);
        const bool s_in = sty >= 0 && sty < TH && stx >= 0 && stx < TW;
        const u8* const s_ptr = p.in + (u64)(u32)(sty * TW + stx) * 8192u + (w & 1u) * 512u + lane * 16u;
        const u8* const wbase = p.w + grp * 4u * 512u;
#if AMP_HW_REF
        // Prefetch kb=0 weights before flag wait (weights are constant).
        FB bcur[8];
        load_b8(bcur, wbase, lane);
#endif
        if (p.pflags) {
            if (leader) {
                wait_parts(p.pflags, 2, 0, 1, 3, p.H, p.W, p.psx, p.psy, 8 * cy, 8 * cx, 8, 8, budget);
                amp_fence_acq_rel();
            }
            __syncthreads();
        }
        stage_pair_tile<NW>(sm + 0u, s_ptr, s_in, w, lane, 0u);
        stage_pair_tile<NW>(sm + 4096u, s_ptr, s_in, w, lane, 1u);
#pragma unroll
        for (u32 t = 0; t < NT; ++t)
#pragma unroll
            for (u32 nf = 0; nf < 8; ++nf) acc[t][nf][0] = acc[t][nf][1] = 0u;
        amp_cp_async_wait<1>();
        __syncthreads();
        u32 cur_slot = 0u, next_slot = 2u;
#pragma unroll 1
        for (u32 s = 0; s < 8; ++s) {
            const u8* const cur = sm + cur_slot * 4096u;
#if AMP_HW_REF
            FB bnxt[8];
            load_b8(bnxt, wbase + (2u * s + 1u) * 16384u, lane);
            mma_b8<NT>(acc, bcur, cur, slot0, 0u, lane);
            if (s < 7u) load_b8(bcur, wbase + (2u * s + 2u) * 16384u, lane);
            mma_b8<NT>(acc, bnxt, cur, slot0, 1u, lane);
#else
#pragma unroll
            for (u32 sub = 0; sub < 2; ++sub)
                kblock8_staged<NT>(acc, wbase + (2u * s + sub) * 16384u, cur, slot0, sub, lane);
#endif
            const u32 ns = s + 2u;
            if (ns < 8u) {
                if (ns == 4u && p.pflags) {
                    if (leader) {
                        wait_parts(p.pflags, 2, 1, 2, 3, p.H, p.W, p.psx, p.psy, 8 * cy, 8 * cx, 8, 8, budget);
                        amp_fence_acq_rel();
                    }
                    __syncthreads();
                }
                stage_pair_tile<NW>(sm + next_slot * 4096u, s_ptr, s_in, w, lane, ns);
                amp_cp_async_wait<1>();
                __syncthreads();
            } else if (s == 6u) {
                amp_cp_async_wait<0>();
                __syncthreads();
            }
            cur_slot = (cur_slot == 2u) ? 0u : (cur_slot + 1u);
            next_slot = (next_slot == 2u) ? 0u : (next_slot + 1u);
        }
    }

    // 64 reduced values -> e4m3 -> A operands of the expansion (two K blocks of 32)
    FA ra[NT][2];
#pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        ra[t][0] = acc_to_a(&acc[t][0]);
        ra[t][1] = acc_to_a(&acc[t][4]);
    }
    u32 o[NT][8][2];
#pragma unroll
    for (u32 t = 0; t < NT; ++t)
#pragma unroll
        for (u32 nf = 0; nf < 8; ++nf) o[t][nf][0] = o[t][nf][1] = 0u;
    const u8* const q0 = p.w + 262144u + grp * 16384u;
    const u8* const q2 = p.w + 393216u + grp * 16384u;
#pragma unroll 1
    for (u32 c = 0; c < 8; ++c) {
        u32 e[NT][4][2];
#pragma unroll
        for (u32 t = 0; t < NT; ++t)
#pragma unroll
            for (u32 nf = 0; nf < 4; ++nf) e[t][nf][0] = e[t][nf][1] = 0u;
#pragma unroll
        for (u32 kb = 0; kb < 2; ++kb) {
            FB b[4];
#pragma unroll
            for (u32 s = 0; s < 2; ++s) {
                const amp_v4 v = amp_load_nc(q0 + kb * 8192u + c * 1024u + s * 512u + lane * 16u);
                b[2 * s] = make_b(v.x, v.y);
                b[2 * s + 1] = make_b(v.z, v.w);
            }
#pragma unroll
            for (u32 t = 0; t < NT; ++t)
#pragma unroll
                for (u32 nf = 0; nf < 4; ++nf) mma(e[t][nf], ra[t][kb], b[nf]);
        }
#pragma unroll
        for (u32 t = 0; t < NT; ++t)
#pragma unroll
            for (u32 nf = 0; nf < 4; ++nf)
#pragma unroll
                for (u32 r = 0; r < 2; ++r) {
                    const u32 x = e[t][nf][r];
                    const u32 tt = amp_h2_xamin(x, 0x44004400u);
                    const u32 u = amp_h2_fma(0xAB28AB28u, amp_h2_abs(tt), 0x37283728u);
                    const u32 v = amp_h2_fma(tt, u, 0x3B283B28u);
                    e[t][nf][r] = amp_h2_mul(x, v);
                }
        FB b2[8];
#pragma unroll
        for (u32 s = 0; s < 4; ++s) {
            const amp_v4 v = amp_load_nc(q2 + c * 2048u + s * 512u + lane * 16u);
            b2[2 * s] = make_b(v.x, v.y);
            b2[2 * s + 1] = make_b(v.z, v.w);
        }
#pragma unroll
        for (u32 t = 0; t < NT; ++t) {
            const FA h = acc_to_a(&e[t][0]);
#pragma unroll
            for (u32 nf = 0; nf < 8; ++nf) mma(o[t][nf], h, b2[nf]);
        }
    }
#pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        const int ty = ty0 + (int)((slot0 + t) >> 1), tx = tx0 + (int)((slot0 + t) & 1u);
        if (ty < TH && tx < TW) {
            u8* const dst = p.out + (u64)(u32)(ty * TW + tx) * 8192u + grp * 1024u + lane * 16u;
            stg16(dst, block_words(&o[t][0]));
            stg16(dst + 512u, block_words(&o[t][4]));
        }
    }
    if (p.oflags) {
        __syncthreads();
        if (leader) amp_flag_publish(p.oflags + (2 * cy + z) * ((p.W + 7) >> 3) + cx, 0);
    }
}

#if NR_NATIVE_FP8
extern "C" __global__ void __launch_bounds__(256, 2) amp_split_ffwd(const FfwdP p) { ffwd_body<2u, false>(p); }
extern "C" __global__ void __launch_bounds__(128, 3) amp_split_ffwd_inpview(const FfwdP p) { ffwd_body<4u, true>(p); }
#else
extern "C" __global__ void __launch_bounds__(256) amp_split_ffwd(const FfwdP p) { ffwd_body<2u, false>(p); }
extern "C" __global__ void __launch_bounds__(128) amp_split_ffwd_inpview(const FfwdP p) { ffwd_body<4u, true>(p); }
#endif

// =====================================================================================================================
// 1x1 projections (abi.md P): 12 KB 3-stage cp.async ring (2 stages in flight) + software-pipelined weight prefetch
// (matching NVIDIA's Conv2d1x1Layer), per-part waits (quarters for qkv, halves for ffwd/pool), zero spills.
struct ProjArgs {
    const u8* in; const u8* res; u8* out; u8* pooled; const u8* w; const int* pflags; int* oflags;
    int psx, psy, H, W, prow, pcol;
};
template <u32 NT, bool RES, bool VRES, typename PA>
AMP_INLINE void seed_acc(u32 (&acc)[NT][8][2], const PA& p, u32 n0, u32 slot0, int ty0, int tx0, int TH, int TW, u32 ft, u32 lane)
{
    if (RES) {
#pragma unroll
        for (u32 jb = 0; jb < 2; ++jb) {
            u32 gain[4];
#pragma unroll
            for (u32 f = 0; f < 4; ++f) gain[f] = ldg32(p.w + 262144u + 2u * (n0 + 8u * (4u * jb + f) + 2u * ft));
            const u32 b = n0 / 32u + jb;
#pragma unroll
            for (u32 t = 0; t < NT; ++t) {
                const int ty = ty0 + (int)((slot0 + t) >> 1), tx = tx0 + (int)((slot0 + t) & 1u);
                const bool inside = ty < TH && tx < TW;
                amp_v4 r = amp_v4{0u, 0u, 0u, 0u};
                if (VRES) r = view_load(p.res, p.H, p.W, ty, tx, b, lane);
                else if (inside) r = amp_load_cg(p.res + (u64)(u32)(ty * TW + tx) * 8192u + b * 512u + lane * 16u);
#pragma unroll
                for (u32 f = 0; f < 4; ++f) {
                    const u32 nf = 4u * jb + f;
                    acc[t][nf][0] = amp_h2_mul(word_h2(word_of(r, (f >> 1) * 2u), f & 1u), gain[f]);
                    acc[t][nf][1] = amp_h2_mul(word_h2(word_of(r, (f >> 1) * 2u + 1u), f & 1u), gain[f]);
                }
            }
        }
    } else {
#pragma unroll
        for (u32 t = 0; t < NT; ++t)
#pragma unroll
            for (u32 nf = 0; nf < 8; ++nf) acc[t][nf][0] = acc[t][nf][1] = 0u;
    }
}

template <u32 NW, bool RES, bool VRES, bool VOUT, bool POOL, u32 COUT, int PARTS, int WL>
AMP_INLINE void proj_body(const ProjArgs& p)
{
    __shared__ __align__(128) u8 sm[12288u];
    constexpr u32 NT = NW == 4u ? 4u : 2u;
    constexpr u32 KBSTRIDE = COUT * 32u;
    constexpr u32 TILE = COUT * 16u;
    constexpr u32 PART_STAGES = 8u / (u32)PARTS;             // 4 for PARTS=2 (halves), 2 for PARTS=4 (quarters)
    const u32 lane = threadIdx.x, w = threadIdx.y, tid = w * 32u + lane, ft = lane & 3u;
    const bool leader = tid == 0u;
    const int Gx = (p.W + 7) >> 3;
    const int h = (int)blockIdx.x / Gx, col = (int)blockIdx.x - h * Gx, cy = (int)blockIdx.y;
    const int TH = p.H >> 2, TW = p.W >> 2, ty0 = 2 * cy, tx0 = 2 * col;
    const u32 n0 = 256u * (u32)h + 64u * (NW == 4u ? w : (w & 3u));
    const u32 slot0 = NW == 4u ? 0u : 2u * (w >> 2);
    const int sty = ty0 + (int)(NW == 4u ? (w >> 1) : (w >> 2));
    const int stx = tx0 + (int)(NW == 4u ? (w & 1u) : ((w >> 1) & 1u));
    const bool s_in = sty >= 0 && sty < TH && stx >= 0 && stx < TW;
    const u8* const s_ptr = p.in + (u64)(u32)(sty * TW + stx) * 8192u + (NW == 8u ? (w & 1u) * 512u : 0u) + lane * 16u;
    const u8* const wbase = p.w + (n0 / 16u) * 512u;
    u32 acc[NT][8][2];
    int budget = AMP_WAIT_BUDGET_NS;

#if AMP_HW_REF
    // Prefetch kb=0 weights before flag wait when 8-warp (NT=2, plenty of reg headroom).
    FB bcur[8];
    if (NT == 2u) load_b8(bcur, wbase, lane);
#endif
    if (p.pflags) {
        if (leader) {
            wait_parts(p.pflags, PARTS, 0, 1, WL, p.H, p.W, p.psx, p.psy, 8 * cy, 8 * col, 8, 8, budget);
            amp_fence_acq_rel();
        }
        __syncthreads();
    }
    stage_pair_tile<NW>(sm + 0u, s_ptr, s_in, w, lane, 0u);
    stage_pair_tile<NW>(sm + 4096u, s_ptr, s_in, w, lane, 1u);
    seed_acc<NT, RES, VRES>(acc, p, n0, slot0, ty0, tx0, TH, TW, ft, lane);
    amp_cp_async_wait<1>();
    __syncthreads();

    u32 cur_slot = 0u, next_slot = 2u;
#pragma unroll 1
    for (u32 s = 0; s < 8; ++s) {
        const u8* const cur = sm + cur_slot * 4096u;
#if AMP_HW_REF
        if (NT == 2u) {
            FB bnxt[8];
            load_b8(bnxt, wbase + (2u * s + 1u) * KBSTRIDE, lane);
            mma_b8<NT>(acc, bcur, cur, slot0, 0u, lane);
            if (s < 7u) load_b8(bcur, wbase + (2u * s + 2u) * KBSTRIDE, lane);
            mma_b8<NT>(acc, bnxt, cur, slot0, 1u, lane);
        } else {
            // NT=4: load all 4 slices of kb in parallel into b[8] (4-way MLP, sub=0..1 sequential so <= 128 regs & 0 spills).
#pragma unroll 1
            for (u32 sub = 0; sub < 2; ++sub) {
                FB b[8];
                load_b8(b, wbase + (2u * s + sub) * KBSTRIDE, lane);
                mma_b8<NT>(acc, b, cur, slot0, sub, lane);
            }
        }
#else
#pragma unroll
        for (u32 sub = 0; sub < 2; ++sub)
            kblock8_staged<NT>(acc, wbase + (2u * s + sub) * KBSTRIDE, cur, slot0, sub, lane);
#endif
        const u32 ns = s + 2u;
        if (ns < 8u) {
            if ((ns % PART_STAGES) == 0u && p.pflags) {
                const int q = (int)(ns / PART_STAGES);
                if (leader) {
                    wait_parts(p.pflags, PARTS, q, q + 1, WL, p.H, p.W, p.psx, p.psy, 8 * cy, 8 * col, 8, 8, budget);
                    amp_fence_acq_rel();
                }
                __syncthreads();
            }
            stage_pair_tile<NW>(sm + next_slot * 4096u, s_ptr, s_in, w, lane, ns);
            amp_cp_async_wait<1>();
            __syncthreads();
        } else if (s == 6u) {
            amp_cp_async_wait<0>();
            __syncthreads();
        }
        cur_slot = (cur_slot == 2u) ? 0u : (cur_slot + 1u);
        next_slot = (next_slot == 2u) ? 0u : (next_slot + 1u);
    }

#pragma unroll
    for (u32 t = 0; t < NT; ++t) {
        const int ty = ty0 + (int)((slot0 + t) >> 1), tx = tx0 + (int)((slot0 + t) & 1u);
#pragma unroll
        for (u32 jb = 0; jb < 2; ++jb) {
            const amp_v4 v = block_words(&acc[t][4u * jb]);
            if (VOUT) view_store(p.out, p.H, p.W, ty, tx, n0 / 32u + jb, lane, v);
            else if (ty < TH && tx < TW) stg16(p.out + (u64)(u32)(ty * TW + tx) * TILE + (n0 / 32u + jb) * 512u + lane * 16u, v);
        }
    }
    if (POOL) {
        const u32 s = ((lane << 1) & 8u) | ft;
        const u32 tc = (lane >> 3) & 1u, rh = (lane >> 4) & 1u;
        const u32 cand = tc * 2u + rh;
        const bool p_in = cy < p.prow / 4 && col < p.pcol / 4;
        u8* const pdst = p.pooled + (u64)(u32)(cy * (p.pcol / 4) + col) * 8192u + (n0 / 32u) * 512u + lane * 16u;
#pragma unroll
        for (u32 jb = 0; jb < 2; ++jb) {
            u32 pv[2][4];
#pragma unroll
            for (u32 tr = 0; tr < 2; ++tr)
#pragma unroll
                for (u32 f = 0; f < 4; ++f) {
                    const u32 nf = 4u * jb + f;
                    u32 a = 0u, b = 0u, c = 0u, d = 0u;
#pragma unroll
                    for (u32 k = 0; k < 4; ++k) {
                        const u32 src = acc[2u * tr + (k >> 1)][nf][k & 1u];
                        const u32 q0 = __shfl_sync(0xffffffffu, src, s);
                        const u32 q1 = __shfl_sync(0xffffffffu, src, s + 4u);
                        const u32 q2 = __shfl_sync(0xffffffffu, src, s + 16u);
                        const u32 q3 = __shfl_sync(0xffffffffu, src, s + 20u);
                        if (cand == k) { a = q0; b = q1; c = q2; d = q3; }
                    }
                    pv[tr][f] = amp_h2_mul(amp_h2_add(amp_h2_add(a, b), amp_h2_add(c, d)), 0x34003400u);
                }
            if (p_in) {
                amp_v4 v;
                v.x = pack4(pv[0][0], pv[0][1]); v.y = pack4(pv[1][0], pv[1][1]);
                v.z = pack4(pv[0][2], pv[0][3]); v.w = pack4(pv[1][2], pv[1][3]);
                stg16(pdst + jb * 512u, v);
            }
        }
    }
    if (p.oflags) {
        __syncthreads();
        if (leader) amp_flag_publish(p.oflags + 2 * cy * Gx + (int)blockIdx.x, 0);
    }
}

// Fast half-by-half 16 KB projection for ffwd_proj / ffwd_proj_inpview (NW=4, NT=4, PARTS=2):
// Only 2 staging phases (8 K-blocks per half, warp-uniform 8x cp.async16 burst overlapped with seed_acc),
// 5 barriers total (vs 11 in 3-stage), full #pragma unroll 2 across 8 K-blocks, 16 KB static smem (half of baseline).
template <bool VRES>
AMP_INLINE void ffwd_proj_body(const ProjP& p)
{
    __shared__ __align__(128) u8 sm[4u * 8u * 512u];
    const u32 lane = threadIdx.x, w = threadIdx.y, tid = w * 32u + lane, ft = lane & 3u;
    const bool leader = tid == 0u;
    const int Gx = (p.W + 7) >> 3;
    const int h = (int)blockIdx.x / Gx, col = (int)blockIdx.x - h * Gx, cy = (int)blockIdx.y;
    const int TH = p.H >> 2, TW = p.W >> 2, ty0 = 2 * cy, tx0 = 2 * col;
    const u32 n0 = 256u * (u32)h + 64u * w;
    const int sty = ty0 + (int)(w >> 1), stx = tx0 + (int)(w & 1u);
    const bool s_in = sty >= 0 && sty < TH && stx >= 0 && stx < TW;
    const u8* const s_ptr = p.in + (u64)(u32)(sty * TW + stx) * 8192u + lane * 16u;
    const u8* const wbase = p.w + (n0 / 16u) * 512u;
    u32 acc[4][8][2];
    int budget = AMP_WAIT_BUDGET_NS;

#pragma unroll 1
    for (u32 half = 0; half < 2; ++half) {
        if (p.pflags) {
            if (leader) {
                wait_parts(p.pflags, 2, (int)half, (int)half + 1, 3, p.H, p.W, p.psx, p.psy, 8 * cy, 8 * col, 8, 8, budget);
                amp_fence_acq_rel();
            }
            __syncthreads();
        } else if (half == 1u) {
            __syncthreads();
        }
        // Warp w copies all 8 K-blocks of tile w into sm[w][0..7] (warp-uniform 8x cp.async16 burst).
        u8* const dst0 = sm + w * 4096u + lane * 16u;
        if (s_in) {
            const u8* const src0 = s_ptr + (8u * half) * 512u;
#pragma unroll
            for (u32 k = 0; k < 8; ++k) amp_cp_async16(amp_smem(dst0 + k * 512u), src0 + k * 512u);
        } else {
#pragma unroll
            for (u32 k = 0; k < 8; ++k) sts16_zero(dst0 + k * 512u);
        }
        amp_cp_async_commit();
        if (half == 0u) seed_acc<4u, true, VRES>(acc, p, n0, 0u, ty0, tx0, TH, TW, ft, lane);
        amp_cp_async_wait_all();
        __syncthreads();
#pragma unroll 2
        for (u32 k = 0; k < 8; ++k) {
            const u8* const wk = wbase + (8u * half + k) * 16384u;
#if AMP_HW_REF
            FB b[8];
            load_b8(b, wk, lane);
#pragma unroll
            for (u32 t = 0; t < 4; ++t) {
                const FA a = make_a(lds16(sm + (t * 8u + k) * 512u + lane * 16u));
#pragma unroll
                for (u32 nf = 0; nf < 8; ++nf) mma(acc[t][nf], a, b[nf]);
            }
#else
#pragma unroll
            for (u32 sg = 0; sg < 2; ++sg) {
                const amp_v4 v0 = amp_load_nc(wk + (2u * sg) * 512u + lane * 16u);
                const amp_v4 v1 = amp_load_nc(wk + (2u * sg + 1u) * 512u + lane * 16u);
                const FB b0 = make_b(v0.x, v0.y), b1 = make_b(v0.z, v0.w);
                const FB b2 = make_b(v1.x, v1.y), b3 = make_b(v1.z, v1.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const FA a = make_a(lds16(sm + (t * 8u + k) * 512u + lane * 16u));
                    mma(acc[t][4u * sg + 0u], a, b0);
                    mma(acc[t][4u * sg + 1u], a, b1);
                    mma(acc[t][4u * sg + 2u], a, b2);
                    mma(acc[t][4u * sg + 3u], a, b3);
                }
            }
#endif
        }
    }

#pragma unroll
    for (u32 t = 0; t < 4; ++t) {
        const int ty = ty0 + (int)(t >> 1), tx = tx0 + (int)(t & 1u);
        if (ty < TH && tx < TW) {
            u8* const dst = p.out + (u64)(u32)(ty * TW + tx) * 8192u + (n0 / 32u) * 512u + lane * 16u;
            stg16(dst, block_words(&acc[t][0]));
            stg16(dst + 512u, block_words(&acc[t][4]));
        }
    }
    if (p.oflags) {
        __syncthreads();
        if (leader) amp_flag_publish(p.oflags + 2 * cy * Gx + (int)blockIdx.x, 0);
    }
}

AMP_INLINE ProjArgs args_of(const ProjP& q, bool publish)
{
    return ProjArgs{q.in, q.res, q.out, nullptr, q.w, q.pflags, publish ? q.oflags : nullptr, q.psx, q.psy, q.H, q.W, 0, 0};
}
#if NR_NATIVE_FP8
extern "C" __global__ void __launch_bounds__(128, 3) amp_split_ffwd_proj(const ProjP p) { ffwd_proj_body<false>(p); }
extern "C" __global__ void __launch_bounds__(128, 4) amp_split_ffwd_proj_inpview(const ProjP p)
{ proj_body<4u, true, true, false, false, 512u, 2, 3>(args_of(p, true)); }
extern "C" __global__ void __launch_bounds__(256, 2) amp_split_proj(const ProjP p)
{ proj_body<8u, true, false, false, false, 512u, 4, 3>(args_of(p, true)); }
extern "C" __global__ void __launch_bounds__(128, 4) amp_split_proj_outview(const ProjP p)
{ proj_body<4u, true, false, true, false, 512u, 4, 3>(args_of(p, false)); }
extern "C" __global__ void __launch_bounds__(128, 3) amp_split_proj_pool(const PoolP p)
{
    proj_body<4u, true, false, false, true, 512u, 4, 3>(
        ProjArgs{p.in, p.res, p.out, p.pooled, p.w, p.pflags, p.oflags, p.psx, p.psy, p.H, p.W, p.prow, p.pcol});
}
extern "C" __global__ void __launch_bounds__(256, 3) amp_split_final_head(const HeadP p)
{
    proj_body<8u, false, false, false, false, 1024u, 2, 2>(
        ProjArgs{p.in, nullptr, p.out, nullptr, p.w, p.pflags, nullptr, 0, 0, p.H, p.W, 0, 0});
}
#else
extern "C" __global__ void __launch_bounds__(128) amp_split_ffwd_proj(const ProjP p) { ffwd_proj_body<false>(p); }
extern "C" __global__ void __launch_bounds__(128) amp_split_ffwd_proj_inpview(const ProjP p) { ffwd_proj_body<true>(p); }
extern "C" __global__ void __launch_bounds__(256) amp_split_proj(const ProjP p)
{ proj_body<8u, true, false, false, false, 512u, 4, 3>(args_of(p, true)); }
extern "C" __global__ void __launch_bounds__(128) amp_split_proj_outview(const ProjP p)
{ proj_body<4u, true, false, true, false, 512u, 4, 3>(args_of(p, false)); }
extern "C" __global__ void __launch_bounds__(128) amp_split_proj_pool(const PoolP p)
{
    proj_body<4u, true, false, false, true, 512u, 4, 3>(
        ProjArgs{p.in, p.res, p.out, p.pooled, p.w, p.pflags, p.oflags, p.psx, p.psy, p.H, p.W, p.prow, p.pcol});
}
extern "C" __global__ void __launch_bounds__(256) amp_split_final_head(const HeadP p)
{
    proj_body<8u, false, false, false, false, 1024u, 2, 2>(
        ProjArgs{p.in, nullptr, p.out, nullptr, p.w, p.pflags, nullptr, 0, 0, p.H, p.W, 0, 0});
}
#endif

// =====================================================================================================================
// Shifted-window attention (abi.md Q): single-pass Q+K+V, 8-warp (32,8,1), 16 KB smem (12 KB 3-stage cp.async ring
// reused as 16 KB K+V exchange buffer), standard (x, y, z) CTA dispatch for full ffwd_proj -> qkv -> proj overlap,
// quad-shared rsqrt & rcp (4x fewer MUFU ops, bit-identical to NVIDIA).
AMP_INLINE u32 norm_floored(const u32 (&d)[4])
{
    const u32 s0 = amp_h2_mul(d[0], d[0]), s1 = amp_h2_mul(d[1], d[1]), s2 = amp_h2_mul(d[2], d[2]), s3 = amp_h2_mul(d[3], d[3]);
#if NORM_FMA >= 0
    const u32 a13 = (NORM_FMA & 1) ? amp_h2_fma(d[3], d[3], s1) : amp_h2_fma(d[1], d[1], s3);
    const u32 a02 = (NORM_FMA & 2) ? amp_h2_fma(d[2], d[2], s0) : amp_h2_fma(d[0], d[0], s2);
    u32 s = amp_h2_add(a13, a02);
#elif NORM_PAIRS == 0
    u32 s = amp_h2_add(amp_h2_add(s1, s3), amp_h2_add(s0, s2));
#elif NORM_PAIRS == 1
    u32 s = amp_h2_add(amp_h2_add(s0, s1), amp_h2_add(s2, s3));
#else
    u32 s = amp_h2_add(amp_h2_add(s0, s3), amp_h2_add(s1, s2));
#endif
    s = amp_h2_add(s, __shfl_xor_sync(0xffffffffu, s, 2));
    s = amp_h2_add(s, __shfl_xor_sync(0xffffffffu, s, 1));
    const u32 total = amp_h2_add(amp_prmt(s, 0u, 0x1010u), amp_prmt(s, 0u, 0x3232u));
    return amp_h2_max(total, 0x04100410u);
}

AMP_INLINE void qk_words_pair(amp_v4& out0, amp_v4& out1, const u32 (*acc0)[2], const u32 (*acc1)[2],
                              bool scaled, u32 scale, u32 lane)
{
    const u32 ft = lane & 3u, base = lane & ~3u;
    const u32 d00[4] = {acc0[0][0], acc0[1][0], acc0[2][0], acc0[3][0]};
    const u32 d01[4] = {acc0[0][1], acc0[1][1], acc0[2][1], acc0[3][1]};
    const u32 d10[4] = {acc1[0][0], acc1[1][0], acc1[2][0], acc1[3][0]};
    const u32 d11[4] = {acc1[0][1], acc1[1][1], acc1[2][1], acc1[3][1]};
    const u32 f0 = norm_floored(d00), f1 = norm_floored(d01), f2 = norm_floored(d10), f3 = norm_floored(d11);
    const u32 mine = (ft == 0u) ? f0 : (ft == 1u) ? f1 : (ft == 2u) ? f2 : f3;
    const float r = amp_rsqrt_approx(amp_h_to_f32((u16)(mine & 0xFFFFu)));
    const u32 r2 = amp_h2_pack(r, r);
    const u32 rs[2][2] = {
        {__shfl_sync(0xffffffffu, r2, base),      __shfl_sync(0xffffffffu, r2, base + 1u)},
        {__shfl_sync(0xffffffffu, r2, base + 2u), __shfl_sync(0xffffffffu, r2, base + 3u)}
    };
    u32 o0[4][2], o1[4][2];
#pragma unroll
    for (u32 r_i = 0; r_i < 2; ++r_i) {
#pragma unroll
        for (u32 n = 0; n < 4; ++n) {
            u32 v0 = amp_h2_mul(acc0[n][r_i], rs[0][r_i]);
            u32 v1 = amp_h2_mul(acc1[n][r_i], rs[1][r_i]);
            if (scaled) { v0 = amp_h2_mul(v0, scale); v1 = amp_h2_mul(v1, scale); }
            o0[n][r_i] = v0;
            o1[n][r_i] = v1;
        }
    }
    out0 = block_words(o0);
    out1 = block_words(o1);
}

// One query half (tiles 2*QH, 2*QH+1): normalise+scale Q (1 rsqrt/lane), logits on position bias,
// exp2 bit trick, quad-shared denominator rcp (1 rcp/lane), P.V context, and output store.
template <u32 QH>
AMP_INLINE void qkv_attn_half(const u32 (*q0)[2], const u32 (*q1)[2], const amp_v4 (&kw)[4],
                              const u32 (&vw)[2][4][2], const u8* bias, u32 scale, u8* out,
                              int TH, int TW, int ty0, int tx0, u32 head, u32 lane)
{
    const u32 ft = lane & 3u, base = lane & ~3u;
    amp_v4 qw0, qw1;
    qk_words_pair(qw0, qw1, q0, q1, true, scale, lane);
    u32 num[2][8][2];
    const FA qa0 = make_a(qw0), qa1 = make_a(qw1);
#pragma unroll
    for (u32 kt = 0; kt < 4; ++kt) {
        const FB kb0 = make_b(kw[kt].x, kw[kt].z), kb1 = make_b(kw[kt].y, kw[kt].w);
        const amp_v4 b0 = amp_load_nc(bias + ((2u * QH + 0u) * 4u + kt) * 512u);
        const amp_v4 b1 = amp_load_nc(bias + ((2u * QH + 1u) * 4u + kt) * 512u);
        num[0][2 * kt][0] = b0.x; num[0][2 * kt][1] = b0.y;
        num[0][2 * kt + 1][0] = b0.z; num[0][2 * kt + 1][1] = b0.w;
        num[1][2 * kt][0] = b1.x; num[1][2 * kt][1] = b1.y;
        num[1][2 * kt + 1][0] = b1.z; num[1][2 * kt + 1][1] = b1.w;
        mma(num[0][2 * kt], qa0, kb0); mma(num[0][2 * kt + 1], qa0, kb1);
        mma(num[1][2 * kt], qa1, kb0); mma(num[1][2 * kt + 1], qa1, kb1);
    }
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 kf = 0; kf < 8; ++kf)
#pragma unroll
            for (u32 r = 0; r < 2; ++r) {
                u32 x = amp_h2_fma(num[i][kf][r], 0x29C029C0u, 0x3D343D34u);
                x = amp_h2_min(amp_h2_max(x, 0x3C203C20u), 0x3E473E47u);
                num[i][kf][r] = (x << 5) + 0x7FF88000u;
            }
    u32 tot[2][2];
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 r = 0; r < 2; ++r) {
            const u32 (*f)[2] = num[i];
            const u32 part = amp_h2_add(amp_h2_add(amp_h2_add(amp_h2_add(f[0][r], f[1][r]), amp_h2_add(f[2][r], f[3][r])),
                                                   amp_h2_add(f[4][r], f[5][r])), amp_h2_add(f[6][r], f[7][r]));
            const u32 p0 = __shfl_sync(0xffffffffu, part, base), p1 = __shfl_sync(0xffffffffu, part, base + 1u);
            const u32 p2 = __shfl_sync(0xffffffffu, part, base + 2u), p3 = __shfl_sync(0xffffffffu, part, base + 3u);
            const u32 s = amp_h2_add(amp_h2_add(amp_h2_add(p0, p1), p2), p3);
            tot[i][r] = amp_h2_max(amp_h2_add(amp_prmt(s, 0u, 0x1010u), amp_prmt(s, 0u, 0x3232u)), 0x04100410u);
        }
    const u32 mine_r = (ft == 0u) ? tot[0][0] : (ft == 1u) ? tot[0][1] : (ft == 2u) ? tot[1][0] : tot[1][1];
    const float rc = amp_rcp_approx(amp_h_to_f32((u16)(mine_r & 0xFFFFu)));
    const u32 rc2 = amp_h2_pack(rc, rc);
    const u32 rec[2][2] = {
        {__shfl_sync(0xffffffffu, rc2, base),      __shfl_sync(0xffffffffu, rc2, base + 1u)},
        {__shfl_sync(0xffffffffu, rc2, base + 2u), __shfl_sync(0xffffffffu, rc2, base + 3u)}
    };
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        u32 cacc[4][2];
#pragma unroll
        for (u32 j = 0; j < 4; ++j) cacc[j][0] = cacc[j][1] = 0u;
#pragma unroll
        for (u32 ks = 0; ks < 2; ++ks) {
            u32 pr[4][2];
#pragma unroll
            for (u32 f = 0; f < 4; ++f)
#pragma unroll
                for (u32 r = 0; r < 2; ++r) pr[f][r] = amp_h2_mul(num[i][4 * ks + f][r], rec[i][r]);
            const FA pa = acc_to_a(pr);
#pragma unroll
            for (u32 j = 0; j < 4; ++j) mma(cacc[j], pa, make_b(vw[ks][j][0], vw[ks][j][1]));
        }
        const u32 qt = 2u * QH + i;
        const int ty = ty0 + (int)(qt >> 1), tx = tx0 + (int)(qt & 1u);
        if (ty >= 0 && ty < TH && tx >= 0 && tx < TW)
            stg16(out + (u64)(u32)(ty * TW + tx) * 8192u + head * 512u + lane * 16u, block_words(cacc));
    }
}

// 4-warp (32,4,1) matching NVIDIA's exact launch shape (zero manifest override):
// 8 KB 2-stage cp.async ring (9216 B on sm_120 = NVIDIA's 9232 B), 3 CTAs/SM (510 CTAs/wave),
// half-pipelined producer wait, single-pass Q+K+V, quad-shared rsqrt & rcp, zero spills.
#if NR_NATIVE_FP8
extern "C" __global__ void __launch_bounds__(128, 3) amp_split_qkv(const QkvP p)
#else
extern "C" __global__ void __launch_bounds__(128, 2) amp_split_qkv(const QkvP p)
#endif
{
    __shared__ __align__(128) u8 sm[8192u];
    const u32 lane = threadIdx.x, w = threadIdx.y, tid = w * 32u + lane;
    const bool leader = tid == 0u;
    const int x0 = p.sx + 8 * (int)blockIdx.x, y0 = p.sy + 8 * (int)blockIdx.y;
    const int TH = p.H >> 2, TW = p.W >> 2, tx0 = x0 >> 2, ty0 = y0 >> 2;
    const u32 head = 4u * blockIdx.z + w;
    const u8* const wq = p.w + head * 6u * 512u + lane * 16u;
    const int sty = ty0 + (int)(w >> 1), stx = tx0 + (int)(w & 1u);
    const bool s_in = sty >= 0 && sty < TH && stx >= 0 && stx < TW;
    const u8* const s_ptr = p.in + (u64)(u32)(sty * TW + stx) * 8192u + lane * 16u;
    int budget = AMP_WAIT_BUDGET_NS;

    if (p.pflags) {
        if (leader) {
            wait_parts(p.pflags, 2, 0, 1, 3, p.H, p.W, 0, 0, y0, x0, 8, 8, budget);
            amp_fence_acq_rel();
        }
        __syncthreads();
    }
    stage_pair_tile<4u>(sm + 0u, s_ptr, s_in, w, lane, 0u);
    u32 q[4][4][2], k[4][4][2], v[4][4][2];
#pragma unroll
    for (u32 t = 0; t < 4; ++t)
#pragma unroll
        for (u32 nf = 0; nf < 4; ++nf) {
            q[t][nf][0] = q[t][nf][1] = 0u;
            k[t][nf][0] = k[t][nf][1] = 0u;
            v[t][nf][0] = v[t][nf][1] = 0u;
        }
    amp_cp_async_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (u32 s = 0; s < 8; ++s) {
        if (s < 7u) {
            if (s == 3u && p.pflags) {
                if (leader) {
                    wait_parts(p.pflags, 2, 1, 2, 3, p.H, p.W, 0, 0, y0, x0, 8, 8, budget);
                    amp_fence_acq_rel();
                }
                __syncthreads();
            }
            stage_pair_tile<4u>(sm + ((s + 1u) & 1u) * 4096u, s_ptr, s_in, w, lane, s + 1u);
        }
        const u8* const cur = sm + (s & 1u) * 4096u;
#if AMP_HW_REF && __CUDA_ARCH__ >= 1000
#pragma unroll 2
#else
#pragma unroll 1
#endif
        for (u32 sub = 0; sub < 2; ++sub) {
            const u32 kb = 2u * s + sub;
            const u8* const wk = wq + kb * 49152u;
#if AMP_HW_REF
            FA a[4];
#pragma unroll
            for (u32 t = 0; t < 4; ++t) a[t] = make_a(lds16(cur + (t * 2u + sub) * 512u + lane * 16u));
            const amp_v4 q0 = amp_load_nc(wk + 0u * 512u), q1 = amp_load_nc(wk + 1u * 512u);
            const amp_v4 k0 = amp_load_nc(wk + 2u * 512u), k1 = amp_load_nc(wk + 3u * 512u);
            {
                const FB b0 = make_b(q0.x, q0.y), b1 = make_b(q0.z, q0.w), b2 = make_b(q1.x, q1.y), b3 = make_b(q1.z, q1.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) { mma(q[t][0], a[t], b0); mma(q[t][1], a[t], b1); mma(q[t][2], a[t], b2); mma(q[t][3], a[t], b3); }
            }
            const amp_v4 v0 = amp_load_nc(wk + 4u * 512u), v1 = amp_load_nc(wk + 5u * 512u);
            {
                const FB b0 = make_b(k0.x, k0.y), b1 = make_b(k0.z, k0.w), b2 = make_b(k1.x, k1.y), b3 = make_b(k1.z, k1.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) { mma(k[t][0], a[t], b0); mma(k[t][1], a[t], b1); mma(k[t][2], a[t], b2); mma(k[t][3], a[t], b3); }
            }
            {
                const FB b0 = make_b(v0.x, v0.y), b1 = make_b(v0.z, v0.w), b2 = make_b(v1.x, v1.y), b3 = make_b(v1.z, v1.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) { mma(v[t][0], a[t], b0); mma(v[t][1], a[t], b1); mma(v[t][2], a[t], b2); mma(v[t][3], a[t], b3); }
            }
#else
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const amp_v4 w0 = amp_load_nc(wk + j * 512u);
                const FB b0 = make_b(w0.x, w0.y), b1 = make_b(w0.z, w0.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const FA a = make_a(lds16(cur + (t * 2u + sub) * 512u + lane * 16u));
                    mma(q[t][2 * j], a, b0); mma(q[t][2 * j + 1], a, b1);
                }
            }
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const amp_v4 w0 = amp_load_nc(wk + (2u + j) * 512u);
                const FB b0 = make_b(w0.x, w0.y), b1 = make_b(w0.z, w0.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const FA a = make_a(lds16(cur + (t * 2u + sub) * 512u + lane * 16u));
                    mma(k[t][2 * j], a, b0); mma(k[t][2 * j + 1], a, b1);
                }
            }
#pragma unroll
            for (u32 j = 0; j < 2; ++j) {
                const amp_v4 w0 = amp_load_nc(wk + (4u + j) * 512u);
                const FB b0 = make_b(w0.x, w0.y), b1 = make_b(w0.z, w0.w);
#pragma unroll
                for (u32 t = 0; t < 4; ++t) {
                    const FA a = make_a(lds16(cur + (t * 2u + sub) * 512u + lane * 16u));
                    mma(v[t][2 * j], a, b0); mma(v[t][2 * j + 1], a, b1);
                }
            }
#endif
        }
        if (s < 7u) {
            amp_cp_async_wait<0>();
            __syncthreads();
        }
    }

    amp_v4 kw[4];
    qk_words_pair(kw[0], kw[1], k[0], k[1], false, 0u, lane);
    qk_words_pair(kw[2], kw[3], k[2], k[3], false, 0u, lane);
    u32 vw[2][4][2];
#pragma unroll
    for (u32 ks = 0; ks < 2; ++ks)
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            vw[ks][j][0] = pack4(amp_transpose8(v[2 * ks][j][0]), amp_transpose8(v[2 * ks][j][1]));
            vw[ks][j][1] = pack4(amp_transpose8(v[2 * ks + 1][j][0]), amp_transpose8(v[2 * ks + 1][j][1]));
        }
    const float sf = __ldg((const float*)(p.w + 917504u) + head);
    const u32 scale = amp_h2_pack(sf, sf);
    const u8* const bias = p.w + 786432u + head * 8192u + lane * 16u;
    qkv_attn_half<0u>(q[0], q[1], kw, vw, bias, scale, p.out, TH, TW, ty0, tx0, head, lane);
    qkv_attn_half<1u>(q[2], q[3], kw, vw, bias, scale, p.out, TH, TW, ty0, tx0, head, lane);

    if (p.oflags) {
        __syncthreads();
        const int gx_own = (p.W - min(p.sx, 0) + 7) >> 3;
        if (leader) amp_flag_publish(p.oflags + (4 * (int)blockIdx.y + (int)blockIdx.z) * gx_own + (int)blockIdx.x, 0);
    }
}

// =====================================================================================================================
// Decoder input (abi.md D): 2 KB 2-stage cp.async ring, standard (x, y, z) dispatch, vector red.global.v4.f16x2 on sm_90+.
extern "C" __global__ void __launch_bounds__(64) amp_dec_input_upsample(const DecP p)
{
    __shared__ __align__(128) u8 sm[2u * 2u * 512u];
    const u32 lane = threadIdx.x, w = threadIdx.y, tid = w * 32u + lane, ft = lane & 3u;
    const bool leader = tid == 0u;
    const int Tc = (p.Wc + 3) >> 2;
    const int half = (int)blockIdx.x / Tc, tx = (int)blockIdx.x - half * Tc, ty = (int)blockIdx.y, z = (int)blockIdx.z;
    const int TCH = p.Hc >> 2, TCW = p.Wc >> 2;
    const bool in_range = ty < TCH && tx < TCW;
    const u32 oc0 = 256u * (u32)half + 128u * w;
    const int idx = (2 * ty + half) * Tc + tx;
    const u8* const in_ptr = p.in + (u64)(u32)(ty * TCW + tx) * 16384u + (8u * (u32)z + w) * 512u + lane * 16u;

    if (in_range) amp_cp_async16(amp_smem(sm + w * 512u + lane * 16u), in_ptr);
    else sts16_zero(sm + w * 512u + lane * 16u);
    amp_cp_async_commit();
    u32 acc[16][2];
#pragma unroll
    for (u32 nf = 0; nf < 16; ++nf) acc[nf][0] = acc[nf][1] = 0u;
    amp_cp_async_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (u32 st = 0; st < 4; ++st) {
        if (st < 3u) {
            u8* const dst = sm + ((st + 1u) & 1u) * 1024u + w * 512u + lane * 16u;
            if (in_range) amp_cp_async16(amp_smem(dst), in_ptr + (2u * (st + 1u)) * 512u);
            else sts16_zero(dst);
            amp_cp_async_commit();
        }
        const u8* const cur = sm + (st & 1u) * 1024u;
#pragma unroll
        for (u32 sub = 0; sub < 2; ++sub) {
            const u32 kb = 8u * (u32)z + 2u * st + sub;
            const FA a = make_a(lds16(cur + sub * 512u + lane * 16u));
            const u8* const wk = p.w + kb * 16384u + (oc0 / 16u) * 512u + lane * 16u;
#pragma unroll
            for (u32 s = 0; s < 8; ++s) {
                const amp_v4 v = amp_load_nc(wk + s * 512u);
                mma(acc[2 * s], a, make_b(v.x, v.y));
                mma(acc[2 * s + 1], a, make_b(v.z, v.w));
            }
        }
        if (st < 3u) {
            amp_cp_async_wait<0>();
            __syncthreads();
        }
    }

    u8* const scr = p.scratch + (u64)(u32)(ty * TCW + tx) * 16384u + (oc0 / 16u) * 512u + lane * 16u;
    if (z != 0) {
        int budget = AMP_WAIT_BUDGET_NS;
        if (leader) {
            amp_wait_at_least(p.counter + idx, z - 1, budget);
            amp_fence_acq_rel();
        }
        __syncthreads();
    }
    if (z == 0) {
        if (in_range)
#pragma unroll
            for (u32 s = 0; s < 8; ++s) stg16(scr + s * 512u, amp_v4{acc[2 * s][0], acc[2 * s][1], acc[2 * s + 1][0], acc[2 * s + 1][1]});
    } else if (z < 3) {
        if (in_range)
#pragma unroll
            for (u32 s = 0; s < 8; ++s) {
                u32* const q = (u32*)(scr + s * 512u);
#if DEC_MERGE == 1
                const amp_v4 v = amp_load_cg(q);
                stg16((u8*)q, amp_v4{amp_h2_add(v.x, acc[2 * s][0]), amp_h2_add(v.y, acc[2 * s][1]),
                                     amp_h2_add(v.z, acc[2 * s + 1][0]), amp_h2_add(v.w, acc[2 * s + 1][1])});
#else
                dec_red_add_h2_v4(q, acc[2 * s][0], acc[2 * s][1], acc[2 * s + 1][0], acc[2 * s + 1][1]);
#endif
            }
    } else if (in_range) {
#pragma unroll
        for (u32 s = 0; s < 8; ++s) {
            const amp_v4 v = amp_load_cg(scr + s * 512u);
            acc[2 * s][0] = amp_h2_add(v.x, acc[2 * s][0]);
            acc[2 * s][1] = amp_h2_add(v.y, acc[2 * s][1]);
            acc[2 * s + 1][0] = amp_h2_add(v.z, acc[2 * s + 1][0]);
            acc[2 * s + 1][1] = amp_h2_add(v.w, acc[2 * s + 1][1]);
        }
        u32 gain[16];
#pragma unroll
        for (u32 nf = 0; nf < 16; ++nf) gain[nf] = ldg32(p.w + 524288u + 2u * (oc0 + 8u * nf + 2u * ft));
        const int TH = p.H >> 2, TW = p.W >> 2;
        const u32 src0 = ft | ((lane >> 1) & 4u);
#pragma unroll
        for (u32 oy = 0; oy < 2; ++oy)
#pragma unroll
            for (u32 ox = 0; ox < 2; ++ox) {
                const int oty = 2 * ty + (int)oy, otx = 2 * tx + (int)ox;
                const bool inside = oty < TH && otx < TW;
#pragma unroll
                for (u32 jb = 0; jb < 4; ++jb) {
                    const u32 b = oc0 / 32u + jb;
                    const amp_v4 sk = inside ? amp_load_cg(p.skip + (u64)(u32)(oty * TW + otx) * 8192u + b * 512u + lane * 16u)
                                             : amp_v4{0u, 0u, 0u, 0u};
                    u32 v[4][2];
#pragma unroll
                    for (u32 f = 0; f < 4; ++f) {
                        const u32 nf = 4u * jb + f;
                        const u32 up0 = __shfl_sync(0xffffffffu, acc[nf][oy], src0 | (8u * ox));
                        const u32 up1 = __shfl_sync(0xffffffffu, acc[nf][oy], src0 | (8u * ox) | 16u);
                        v[f][0] = amp_h2_fma(word_h2(word_of(sk, (f >> 1) * 2u), f & 1u), gain[nf], up0);
                        v[f][1] = amp_h2_fma(word_h2(word_of(sk, (f >> 1) * 2u + 1u), f & 1u), gain[nf], up1);
                    }
                    if (inside) stg16(p.out + (u64)(u32)(oty * TW + otx) * 8192u + b * 512u + lane * 16u, block_words(v));
                }
            }
    }
    __syncthreads();
    if (leader) {
        amp_flag_publish(p.counter + idx, z);
        if (z == 3 && p.oflags) amp_flag_publish(p.oflags + idx, 0);
    }
}
