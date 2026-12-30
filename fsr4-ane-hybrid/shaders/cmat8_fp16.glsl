// SPDX-License-Identifier: MIT
// Native 8x8x8 FP16 Cooperative Matrix (Apple G17P AGX3B f16matmad8x8) helpers
// with an exact software emulation mode (-DFSR4_EMULATE_CMAT8=1) for host
// llvmpipe verification of the identical shader source and packed weights.

#ifndef FSR4_CMAT8_FP16_GLSL
#define FSR4_CMAT8_FP16_GLSL

// Optional compile-time activation specialization (0xFFFFFFFFu = dynamic push constant).
layout(constant_id = 0) const uint SPEC_ACT_TYPE = 0xFFFFFFFFu;
#define CMAT8_RESOLVE_ACT(dyn_act) ((SPEC_ACT_TYPE != 0xFFFFFFFFu) ? SPEC_ACT_TYPE : (dyn_act))

#ifndef FSR4_EMULATE_CMAT8

#define CMAT8_A   coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseA>
#define CMAT8_B   coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseB>
#define CMAT8_ACC coopmat<float16_t, gl_ScopeSubgroup, 8, 8, gl_MatrixUseAccumulator>

#define CMAT8_ZERO_ACC() CMAT8_ACC(float16_t(0.0))

#define CMAT8_LOAD_A(dst, arr, elem, stride_uvec4) \
    coopMatLoad((dst), (arr), (elem), (stride_uvec4), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_LOAD_B(dst, arr, elem, stride_uvec4) \
    coopMatLoad((dst), (arr), (elem), (stride_uvec4), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_LOAD_ACC(dst, arr, elem, stride_uvec4) \
    coopMatLoad((dst), (arr), (elem), (stride_uvec4), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_STORE_ACC(src, arr, elem, stride_uvec4) \
    coopMatStore((src), (arr), (elem), (stride_uvec4), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_LOAD_A_F16(dst, arr, elem, stride_f16) \
    coopMatLoad((dst), (arr), (elem), (stride_f16), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_LOAD_B_F16(dst, arr, elem, stride_f16) \
    coopMatLoad((dst), (arr), (elem), (stride_f16), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_LOAD_ACC_F16(dst, arr, elem, stride_f16) \
    coopMatLoad((dst), (arr), (elem), (stride_f16), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_STORE_ACC_F16(src, arr, elem, stride_f16) \
    coopMatStore((src), (arr), (elem), (stride_f16), gl_CooperativeMatrixLayoutRowMajor)

#define CMAT8_MAD(a, b, c) coopMatMulAdd((a), (b), (c))

#define CMAT8_ADD_ACC(dst, rhs) do { (dst) += (rhs); } while (false)
#define CMAT8_SUB_ACC(dst, rhs) do { (dst) -= (rhs); } while (false)
#define CMAT8_ADD_A(dst, a, b)  do { (dst) = (a) + (b); } while (false)
#define CMAT8_SUB_A(dst, a, b)  do { (dst) = (a) - (b); } while (false)

// On Apple AGX2 / AGX3B / AGX3C, all uses of 8x8 FP16 cooperative matrices
// (UseA, UseB, UseAccumulator) share the identical layout_8 register mapping
// (2 halfs/lane, identical element indexing). Element-wise copy lowers to zero
// instructions in NIR, eliminating shared-memory round-trips and barriers.
#define CMAT8_ACC_TO_A(dst, src) do { \
    for (int _ci = 0; _ci < (src).length(); ++_ci) { \
        (dst)[_ci] = (src)[_ci]; \
    } \
} while (false)

#define CMAT8_A_TO_ACC(dst, src) do { \
    for (int _ci = 0; _ci < (src).length(); ++_ci) { \
        (dst)[_ci] = (src)[_ci]; \
    } \
} while (false)

#define CMAT8_RELU_ACC(m) do { \
    for (int _ci = 0; _ci < (m).length(); ++_ci) { \
        (m)[_ci] = max((m)[_ci], float16_t(0.0)); \
    } \
} while (false)

#define CMAT8_ACT_ACC(m, act_type) do { \
    if ((act_type) == FSR4_ACT_RELU) { \
        CMAT8_RELU_ACC(m); \
    } else if ((act_type) != FSR4_ACT_NONE) { \
        for (int _ci = 0; _ci < (m).length(); ++_ci) { \
            (m)[_ci] = apply_act_f16((m)[_ci], (act_type)); \
        } \
    } \
} while (false)

#define CMAT8_SUBGROUP_SHARED_BARRIER() \
    controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease)

#else // FSR4_EMULATE_CMAT8

// Exact lane-invariant 8x8 FP16 emulation of GL_KHR_cooperative_matrix over
// uvec4 arrays (matching AGX3B layout_8 row-major semantics bit-for-bit).
struct Cmat8 {
    f16vec4 r_lo[8];
    f16vec4 r_hi[8];
};

#define CMAT8_A   Cmat8
#define CMAT8_B   Cmat8
#define CMAT8_ACC Cmat8

Cmat8 cmat8_zero_emu() {
    Cmat8 m;
    for (int r = 0; r < 8; ++r) {
        m.r_lo[r] = f16vec4(0.0);
        m.r_hi[r] = f16vec4(0.0);
    }
    return m;
}

#define CMAT8_ZERO_ACC() cmat8_zero_emu()

#define CMAT8_LOAD_EMU(dst, arr, elem, stride_uvec4) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    uint _base = (elem); \
    uint _st = (stride_uvec4); \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        unpack_uvec4_2f16vec4((arr)[_base + _r * _st], (dst).r_lo[_r], (dst).r_hi[_r]); \
    } \
} while (false)

#define CMAT8_LOAD_A(dst, arr, elem, stride_uvec4)   CMAT8_LOAD_EMU(dst, arr, elem, stride_uvec4)
#define CMAT8_LOAD_B(dst, arr, elem, stride_uvec4)   CMAT8_LOAD_EMU(dst, arr, elem, stride_uvec4)
#define CMAT8_LOAD_ACC(dst, arr, elem, stride_uvec4) CMAT8_LOAD_EMU(dst, arr, elem, stride_uvec4)

#define CMAT8_STORE_ACC(src, arr, elem, stride_uvec4) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    uint _base = (elem); \
    uint _st = (stride_uvec4); \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (arr)[_base + _r * _st] = pack_2f16vec4_uvec4((src).r_lo[_r], (src).r_hi[_r]); \
    } \
} while (false)

#define CMAT8_LOAD_F16_EMU(dst, arr, elem, stride_f16) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    uint _base = (elem); \
    uint _st = (stride_f16); \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        uint _off = _base + _r * _st; \
        (dst).r_lo[_r] = f16vec4((arr)[_off + 0u], (arr)[_off + 1u], (arr)[_off + 2u], (arr)[_off + 3u]); \
        (dst).r_hi[_r] = f16vec4((arr)[_off + 4u], (arr)[_off + 5u], (arr)[_off + 6u], (arr)[_off + 7u]); \
    } \
} while (false)

#define CMAT8_LOAD_A_F16(dst, arr, elem, stride_f16)   CMAT8_LOAD_F16_EMU(dst, arr, elem, stride_f16)
#define CMAT8_LOAD_B_F16(dst, arr, elem, stride_f16)   CMAT8_LOAD_F16_EMU(dst, arr, elem, stride_f16)
#define CMAT8_LOAD_ACC_F16(dst, arr, elem, stride_f16) CMAT8_LOAD_F16_EMU(dst, arr, elem, stride_f16)

#define CMAT8_STORE_ACC_F16(src, arr, elem, stride_f16) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    uint _base = (elem); \
    uint _st = (stride_f16); \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        uint _off = _base + _r * _st; \
        (arr)[_off + 0u] = (src).r_lo[_r].x; (arr)[_off + 1u] = (src).r_lo[_r].y; \
        (arr)[_off + 2u] = (src).r_lo[_r].z; (arr)[_off + 3u] = (src).r_lo[_r].w; \
        (arr)[_off + 4u] = (src).r_hi[_r].x; (arr)[_off + 5u] = (src).r_hi[_r].y; \
        (arr)[_off + 6u] = (src).r_hi[_r].z; (arr)[_off + 7u] = (src).r_hi[_r].w; \
    } \
} while (false)

Cmat8 cmat8_mad_emu(Cmat8 a, Cmat8 b, Cmat8 c) {
    uint rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u;
    for (uint r = 0u; r < rows; ++r) {
        f16vec4 alo = a.r_lo[r];
        f16vec4 ahi = a.r_hi[r];
        f16vec4 clo = c.r_lo[r];
        f16vec4 chi = c.r_hi[r];
        clo = fma(f16vec4(alo.x), b.r_lo[0], clo); chi = fma(f16vec4(alo.x), b.r_hi[0], chi);
        clo = fma(f16vec4(alo.y), b.r_lo[1], clo); chi = fma(f16vec4(alo.y), b.r_hi[1], chi);
        clo = fma(f16vec4(alo.z), b.r_lo[2], clo); chi = fma(f16vec4(alo.z), b.r_hi[2], chi);
        clo = fma(f16vec4(alo.w), b.r_lo[3], clo); chi = fma(f16vec4(alo.w), b.r_hi[3], chi);
        clo = fma(f16vec4(ahi.x), b.r_lo[4], clo); chi = fma(f16vec4(ahi.x), b.r_hi[4], chi);
        clo = fma(f16vec4(ahi.y), b.r_lo[5], clo); chi = fma(f16vec4(ahi.y), b.r_hi[5], chi);
        clo = fma(f16vec4(ahi.z), b.r_lo[6], clo); chi = fma(f16vec4(ahi.z), b.r_hi[6], chi);
        clo = fma(f16vec4(ahi.w), b.r_lo[7], clo); chi = fma(f16vec4(ahi.w), b.r_hi[7], chi);
        c.r_lo[r] = clo;
        c.r_hi[r] = chi;
    }
    return c;
}

#define CMAT8_MAD(a, b, c) cmat8_mad_emu((a), (b), (c))

#define CMAT8_ADD_ACC(dst, rhs) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (dst).r_lo[_r] += (rhs).r_lo[_r]; \
        (dst).r_hi[_r] += (rhs).r_hi[_r]; \
    } \
} while (false)

#define CMAT8_SUB_ACC(dst, rhs) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (dst).r_lo[_r] -= (rhs).r_lo[_r]; \
        (dst).r_hi[_r] -= (rhs).r_hi[_r]; \
    } \
} while (false)

#define CMAT8_ADD_A(dst, a, b) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (dst).r_lo[_r] = (a).r_lo[_r] + (b).r_lo[_r]; \
        (dst).r_hi[_r] = (a).r_hi[_r] + (b).r_hi[_r]; \
    } \
} while (false)

#define CMAT8_SUB_A(dst, a, b) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (dst).r_lo[_r] = (a).r_lo[_r] - (b).r_lo[_r]; \
        (dst).r_hi[_r] = (a).r_hi[_r] - (b).r_hi[_r]; \
    } \
} while (false)

#define CMAT8_ACC_TO_A(dst, src) do { (dst) = (src); } while (false)
#define CMAT8_A_TO_ACC(dst, src) do { (dst) = (src); } while (false)

#define CMAT8_RELU_ACC(m) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    for (uint _r = 0u; _r < _rows; ++_r) { \
        (m).r_lo[_r] = max((m).r_lo[_r], f16vec4(0.0)); \
        (m).r_hi[_r] = max((m).r_hi[_r], f16vec4(0.0)); \
    } \
} while (false)

#define CMAT8_ACT_ACC(m, act_type) do { \
    uint _rows = (gl_LocalInvocationID.x == 0u) ? 8u : 0u; \
    if ((act_type) == FSR4_ACT_RELU) { \
        for (uint _r = 0u; _r < _rows; ++_r) { \
            (m).r_lo[_r] = max((m).r_lo[_r], f16vec4(0.0)); \
            (m).r_hi[_r] = max((m).r_hi[_r], f16vec4(0.0)); \
        } \
    } else if ((act_type) != FSR4_ACT_NONE) { \
        for (uint _r = 0u; _r < _rows; ++_r) { \
            (m).r_lo[_r] = apply_act_f16vec4((m).r_lo[_r], (act_type)); \
            (m).r_hi[_r] = apply_act_f16vec4((m).r_hi[_r], (act_type)); \
        } \
    } \
} while (false)

#define CMAT8_SUBGROUP_SHARED_BARRIER() barrier()

#endif // FSR4_EMULATE_CMAT8

// Winograd F(2x2, 3x3) Phase-1 16->16 3x3 convolution over a 16x2 warp tile
// (= 8 contiguous 2x2 tiles along X, matching M=8 coopmat rows).
// Cuts 3x3 CMAT8_MAD ops per warp from 144 -> 64 (-55.6%) and shared loads
// from 48 -> 32 (-33.3%).
// Output strip order in mid[0..3][0..1] (and residual in out_c[0..3][0..1]):
//   m=0: row wy+0, even X (0,2,4,6,8,10,12,14)
//   m=1: row wy+0, odd  X (1,3,5,7,9,11,13,15)
//   m=2: row wy+1, even X (0,2,4,6,8,10,12,14)
//   m=3: row wy+1, odd  X (1,3,5,7,9,11,13,15)
// Weights w_arr[w_base + (ic8*4 + p)*64 + q*16 + oc8*8] store U = G * g * G^T.
#define CMAT8_WINO_ROW_STEP(w_arr, wp_row, v0, v1, v2, v3, y00_0, y00_1, y01_0, y01_1, y10_0, y10_1, y11_0, y11_1, MODE) \
do { \
    CMAT8_B _w; \
    CMAT8_ACC _m; \
    if ((MODE) == 0u) { \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 0u,  1u); (y00_0) = CMAT8_MAD((v0), _w, (y00_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 48u, 1u); (y01_0) = CMAT8_MAD((v3), _w, (y01_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 16u, 1u); _m = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y00_0), _m); CMAT8_ADD_ACC((y01_0), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 32u, 1u); _m = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y00_0), _m); CMAT8_SUB_ACC((y01_0), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 8u,  1u); (y00_1) = CMAT8_MAD((v0), _w, (y00_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 56u, 1u); (y01_1) = CMAT8_MAD((v3), _w, (y01_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 24u, 1u); _m = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y00_1), _m); CMAT8_ADD_ACC((y01_1), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 40u, 1u); _m = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y00_1), _m); CMAT8_SUB_ACC((y01_1), _m); \
    } else if ((MODE) == 3u) { \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 0u,  1u); (y10_0) = CMAT8_MAD((v0), _w, (y10_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 48u, 1u); (y11_0) = CMAT8_MAD((v3), _w, (y11_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 16u, 1u); _m = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y10_0), _m); CMAT8_ADD_ACC((y11_0), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 32u, 1u); _m = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y10_0), _m); CMAT8_SUB_ACC((y11_0), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 8u,  1u); (y10_1) = CMAT8_MAD((v0), _w, (y10_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 56u, 1u); (y11_1) = CMAT8_MAD((v3), _w, (y11_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 24u, 1u); _m = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y10_1), _m); CMAT8_ADD_ACC((y11_1), _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 40u, 1u); _m = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC((y10_1), _m); CMAT8_SUB_ACC((y11_1), _m); \
    } else { \
        CMAT8_ACC _s0, _s1; \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 0u,  1u); _s0 = CMAT8_MAD((v0), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 48u, 1u); _s1 = CMAT8_MAD((v3), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 16u, 1u); _m  = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC(_s0, _m); CMAT8_ADD_ACC(_s1, _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 32u, 1u); _m  = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC(_s0, _m); CMAT8_SUB_ACC(_s1, _m); \
        if ((MODE) == 1u) { \
            CMAT8_ADD_ACC((y00_0), _s0); CMAT8_ADD_ACC((y01_0), _s1); \
            CMAT8_ADD_ACC((y10_0), _s0); CMAT8_ADD_ACC((y11_0), _s1); \
        } else { \
            CMAT8_ADD_ACC((y00_0), _s0); CMAT8_ADD_ACC((y01_0), _s1); \
            CMAT8_SUB_ACC((y10_0), _s0); CMAT8_SUB_ACC((y11_0), _s1); \
        } \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 8u,  1u); _s0 = CMAT8_MAD((v0), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 56u, 1u); _s1 = CMAT8_MAD((v3), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 24u, 1u); _m  = CMAT8_MAD((v1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC(_s0, _m); CMAT8_ADD_ACC(_s1, _m); \
        CMAT8_LOAD_B(_w, (w_arr), (wp_row) + 40u, 1u); _m  = CMAT8_MAD((v2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_ADD_ACC(_s0, _m); CMAT8_SUB_ACC(_s1, _m); \
        if ((MODE) == 1u) { \
            CMAT8_ADD_ACC((y00_1), _s0); CMAT8_ADD_ACC((y01_1), _s1); \
            CMAT8_ADD_ACC((y10_1), _s0); CMAT8_ADD_ACC((y11_1), _s1); \
        } else { \
            CMAT8_ADD_ACC((y00_1), _s0); CMAT8_ADD_ACC((y01_1), _s1); \
            CMAT8_SUB_ACC((y10_1), _s0); CMAT8_SUB_ACC((y11_1), _s1); \
        } \
    } \
} while (false)

// Wave-4 single-ic8 Winograd step over sh_in[0..323] (1 uvec4/px, row stride in_w=18).
#define CMAT8_WINOGRAD3X3_WAVE4_IC8(sh_arr, w_arr, w_base, wy_off, in_w, ic8, mid, out_c, add_res) \
do { \
    uint _wb = (w_base) + (ic8) * 256u; \
    CMAT8_A _r2_0, _r2_1, _r2_2, _r2_3; \
    CMAT8_LOAD_A(_r2_0, (sh_arr), ((wy_off) + 2u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r2_1, (sh_arr), ((wy_off) + 2u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r2_2, (sh_arr), ((wy_off) + 2u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r2_3, (sh_arr), ((wy_off) + 2u) * (in_w) + 3u, 2u); \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_LOAD_A(_t0, (sh_arr), ((wy_off) + 0u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), ((wy_off) + 0u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), ((wy_off) + 0u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), ((wy_off) + 0u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r2_0); CMAT8_SUB_A(_t1, _t1, _r2_1); \
        CMAT8_SUB_A(_t2, _t2, _r2_2); CMAT8_SUB_A(_t3, _t3, _r2_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 0u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 0u); \
    } \
    CMAT8_A _r1_0, _r1_1, _r1_2, _r1_3; \
    CMAT8_LOAD_A(_r1_0, (sh_arr), ((wy_off) + 1u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r1_1, (sh_arr), ((wy_off) + 1u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r1_2, (sh_arr), ((wy_off) + 1u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r1_3, (sh_arr), ((wy_off) + 1u) * (in_w) + 3u, 2u); \
    if (add_res) { \
        CMAT8_ACC _rr0, _rr1, _rr2, _rr3; \
        CMAT8_A_TO_ACC(_rr0, _r1_1); CMAT8_ADD_ACC((out_c)[0][(ic8)], _rr0); \
        CMAT8_A_TO_ACC(_rr1, _r1_2); CMAT8_ADD_ACC((out_c)[1][(ic8)], _rr1); \
        CMAT8_A_TO_ACC(_rr2, _r2_1); CMAT8_ADD_ACC((out_c)[2][(ic8)], _rr2); \
        CMAT8_A_TO_ACC(_rr3, _r2_2); CMAT8_ADD_ACC((out_c)[3][(ic8)], _rr3); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_ADD_A(_t0, _r1_0, _r2_0); CMAT8_ADD_A(_t1, _r1_1, _r2_1); \
        CMAT8_ADD_A(_t2, _r1_2, _r2_2); CMAT8_ADD_A(_t3, _r1_3, _r2_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 64u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 1u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_SUB_A(_t0, _r2_0, _r1_0); CMAT8_SUB_A(_t1, _r2_1, _r1_1); \
        CMAT8_SUB_A(_t2, _r2_2, _r1_2); CMAT8_SUB_A(_t3, _r2_3, _r1_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 128u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 2u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_LOAD_A(_t0, (sh_arr), ((wy_off) + 3u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), ((wy_off) + 3u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), ((wy_off) + 3u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), ((wy_off) + 3u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r1_0); CMAT8_SUB_A(_t1, _t1, _r1_1); \
        CMAT8_SUB_A(_t2, _t2, _r1_2); CMAT8_SUB_A(_t3, _t3, _r1_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 192u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 3u); \
    } \
} while (false)

// Wave-4 single-ic8 Winograd step over float16_t sh_in[0..2591] (8 f16/px, stride 16 f16 for 2 px).
#define CMAT8_WINOGRAD3X3_WAVE4_F16_IC8(sh_arr, w_arr, w_base, wy_off, in_w, ic8, mid, out_c, add_res) \
do { \
    uint _wb = (w_base) + (ic8) * 256u; \
    CMAT8_A _r2_0, _r2_1, _r2_2, _r2_3; \
    CMAT8_LOAD_A_F16(_r2_0, (sh_arr), (((wy_off) + 2u) * (in_w) + 0u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r2_1, (sh_arr), (((wy_off) + 2u) * (in_w) + 1u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r2_2, (sh_arr), (((wy_off) + 2u) * (in_w) + 2u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r2_3, (sh_arr), (((wy_off) + 2u) * (in_w) + 3u) * 8u, 16u); \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_LOAD_A_F16(_t0, (sh_arr), (((wy_off) + 0u) * (in_w) + 0u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t1, (sh_arr), (((wy_off) + 0u) * (in_w) + 1u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t2, (sh_arr), (((wy_off) + 0u) * (in_w) + 2u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t3, (sh_arr), (((wy_off) + 0u) * (in_w) + 3u) * 8u, 16u); \
        CMAT8_SUB_A(_t0, _t0, _r2_0); CMAT8_SUB_A(_t1, _t1, _r2_1); \
        CMAT8_SUB_A(_t2, _t2, _r2_2); CMAT8_SUB_A(_t3, _t3, _r2_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 0u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 0u); \
    } \
    CMAT8_A _r1_0, _r1_1, _r1_2, _r1_3; \
    CMAT8_LOAD_A_F16(_r1_0, (sh_arr), (((wy_off) + 1u) * (in_w) + 0u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r1_1, (sh_arr), (((wy_off) + 1u) * (in_w) + 1u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r1_2, (sh_arr), (((wy_off) + 1u) * (in_w) + 2u) * 8u, 16u); \
    CMAT8_LOAD_A_F16(_r1_3, (sh_arr), (((wy_off) + 1u) * (in_w) + 3u) * 8u, 16u); \
    if (add_res) { \
        CMAT8_ACC _rr0, _rr1, _rr2, _rr3; \
        CMAT8_A_TO_ACC(_rr0, _r1_1); CMAT8_ADD_ACC((out_c)[0][(ic8)], _rr0); \
        CMAT8_A_TO_ACC(_rr1, _r1_2); CMAT8_ADD_ACC((out_c)[1][(ic8)], _rr1); \
        CMAT8_A_TO_ACC(_rr2, _r2_1); CMAT8_ADD_ACC((out_c)[2][(ic8)], _rr2); \
        CMAT8_A_TO_ACC(_rr3, _r2_2); CMAT8_ADD_ACC((out_c)[3][(ic8)], _rr3); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_ADD_A(_t0, _r1_0, _r2_0); CMAT8_ADD_A(_t1, _r1_1, _r2_1); \
        CMAT8_ADD_A(_t2, _r1_2, _r2_2); CMAT8_ADD_A(_t3, _r1_3, _r2_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 64u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 1u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_SUB_A(_t0, _r2_0, _r1_0); CMAT8_SUB_A(_t1, _r2_1, _r1_1); \
        CMAT8_SUB_A(_t2, _r2_2, _r1_2); CMAT8_SUB_A(_t3, _r2_3, _r1_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 128u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 2u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
        CMAT8_LOAD_A_F16(_t0, (sh_arr), (((wy_off) + 3u) * (in_w) + 0u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t1, (sh_arr), (((wy_off) + 3u) * (in_w) + 1u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t2, (sh_arr), (((wy_off) + 3u) * (in_w) + 2u) * 8u, 16u); \
        CMAT8_LOAD_A_F16(_t3, (sh_arr), (((wy_off) + 3u) * (in_w) + 3u) * 8u, 16u); \
        CMAT8_SUB_A(_t0, _t0, _r1_0); CMAT8_SUB_A(_t1, _t1, _r1_1); \
        CMAT8_SUB_A(_t2, _t2, _r1_2); CMAT8_SUB_A(_t3, _t3, _r1_3); \
        CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
        CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP((w_arr), _wb + 192u, _v0, _v1, _v2, _v3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 3u); \
    } \
} while (false)

// Interleaved-ic8 Winograd helper (used by 4-warp s1_block_head_cmat where sh_in holds 2 uvec4/px).
#define CMAT8_WINOGRAD3X3_16X16(sh_arr, w_arr, w_base, wy_off, in_w, mid, out_c, add_res) \
do { \
    for (uint _ic8 = 0u; _ic8 < 2u; ++_ic8) { \
        uint _wb = (w_base) + _ic8 * 256u; \
        CMAT8_A _r2_0, _r2_1, _r2_2, _r2_3; \
        CMAT8_LOAD_A(_r2_0, (sh_arr), (((wy_off) + 2u) * (in_w) + 0u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r2_1, (sh_arr), (((wy_off) + 2u) * (in_w) + 1u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r2_2, (sh_arr), (((wy_off) + 2u) * (in_w) + 2u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r2_3, (sh_arr), (((wy_off) + 2u) * (in_w) + 3u) * 2u + _ic8, 4u); \
        { \
            CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
            CMAT8_LOAD_A(_t0, (sh_arr), (((wy_off) + 0u) * (in_w) + 0u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t1, (sh_arr), (((wy_off) + 0u) * (in_w) + 1u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t2, (sh_arr), (((wy_off) + 0u) * (in_w) + 2u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t3, (sh_arr), (((wy_off) + 0u) * (in_w) + 3u) * 2u + _ic8, 4u); \
            CMAT8_SUB_A(_t0, _t0, _r2_0); CMAT8_SUB_A(_t1, _t1, _r2_1); \
            CMAT8_SUB_A(_t2, _t2, _r2_2); CMAT8_SUB_A(_t3, _t3, _r2_3); \
            CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
            CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
            CMAT8_WINO_ROW_STEP((w_arr), _wb + 0u, _v0, _v1, _v2, _v3, \
                (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
                (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 0u); \
        } \
        CMAT8_A _r1_0, _r1_1, _r1_2, _r1_3; \
        CMAT8_LOAD_A(_r1_0, (sh_arr), (((wy_off) + 1u) * (in_w) + 0u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r1_1, (sh_arr), (((wy_off) + 1u) * (in_w) + 1u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r1_2, (sh_arr), (((wy_off) + 1u) * (in_w) + 2u) * 2u + _ic8, 4u); \
        CMAT8_LOAD_A(_r1_3, (sh_arr), (((wy_off) + 1u) * (in_w) + 3u) * 2u + _ic8, 4u); \
        if (add_res) { \
            CMAT8_ACC _rr0, _rr1, _rr2, _rr3; \
            CMAT8_A_TO_ACC(_rr0, _r1_1); CMAT8_ADD_ACC((out_c)[0][_ic8], _rr0); \
            CMAT8_A_TO_ACC(_rr1, _r1_2); CMAT8_ADD_ACC((out_c)[1][_ic8], _rr1); \
            CMAT8_A_TO_ACC(_rr2, _r2_1); CMAT8_ADD_ACC((out_c)[2][_ic8], _rr2); \
            CMAT8_A_TO_ACC(_rr3, _r2_2); CMAT8_ADD_ACC((out_c)[3][_ic8], _rr3); \
        } \
        { \
            CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
            CMAT8_ADD_A(_t0, _r1_0, _r2_0); CMAT8_ADD_A(_t1, _r1_1, _r2_1); \
            CMAT8_ADD_A(_t2, _r1_2, _r2_2); CMAT8_ADD_A(_t3, _r1_3, _r2_3); \
            CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
            CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
            CMAT8_WINO_ROW_STEP((w_arr), _wb + 64u, _v0, _v1, _v2, _v3, \
                (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
                (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 1u); \
        } \
        { \
            CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
            CMAT8_SUB_A(_t0, _r2_0, _r1_0); CMAT8_SUB_A(_t1, _r2_1, _r1_1); \
            CMAT8_SUB_A(_t2, _r2_2, _r1_2); CMAT8_SUB_A(_t3, _r2_3, _r1_3); \
            CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
            CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
            CMAT8_WINO_ROW_STEP((w_arr), _wb + 128u, _v0, _v1, _v2, _v3, \
                (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
                (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 2u); \
        } \
        { \
            CMAT8_A _t0, _t1, _t2, _t3, _v0, _v1, _v2, _v3; \
            CMAT8_LOAD_A(_t0, (sh_arr), (((wy_off) + 3u) * (in_w) + 0u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t1, (sh_arr), (((wy_off) + 3u) * (in_w) + 1u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t2, (sh_arr), (((wy_off) + 3u) * (in_w) + 2u) * 2u + _ic8, 4u); \
            CMAT8_LOAD_A(_t3, (sh_arr), (((wy_off) + 3u) * (in_w) + 3u) * 2u + _ic8, 4u); \
            CMAT8_SUB_A(_t0, _t0, _r1_0); CMAT8_SUB_A(_t1, _t1, _r1_1); \
            CMAT8_SUB_A(_t2, _t2, _r1_2); CMAT8_SUB_A(_t3, _t3, _r1_3); \
            CMAT8_SUB_A(_v0, _t0, _t2); CMAT8_ADD_A(_v1, _t1, _t2); \
            CMAT8_SUB_A(_v2, _t2, _t1); CMAT8_SUB_A(_v3, _t3, _t1); \
            CMAT8_WINO_ROW_STEP((w_arr), _wb + 192u, _v0, _v1, _v2, _v3, \
                (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
                (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 3u); \
        } \
    } \
} while (false)

// Joint ic8=0+1 Winograd F(2x2, 3x3) row step: accumulates M[p][q] = V0*W0 + V1*W1
// across 4 independent matmad8 chains BEFORE inverse transform A^T * M * A,
// cutting inverse-transform F16 ALU in half (-96 F16 ops/block) with 4-way ILP.
#define CMAT8_WINO_ROW_STEP_2IC8(w_arr, wp0, wp1, va0, va1, va2, va3, vb0, vb1, vb2, vb3, \
                                 y00_0, y00_1, y01_0, y01_1, y10_0, y10_1, y11_0, y11_1, MODE) \
do { \
    CMAT8_B _w; \
    CMAT8_ACC _m1, _m2; \
    if ((MODE) == 0u) { \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  0u, 1u); (y00_0) = CMAT8_MAD((va0), _w, (y00_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 48u, 1u); (y01_0) = CMAT8_MAD((va3), _w, (y01_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 16u, 1u); _m1     = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 32u, 1u); _m2     = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  0u, 1u); (y00_0) = CMAT8_MAD((vb0), _w, (y00_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 48u, 1u); (y01_0) = CMAT8_MAD((vb3), _w, (y01_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 16u, 1u); _m1     = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 32u, 1u); _m2     = CMAT8_MAD((vb2), _w, _m2); \
        CMAT8_ADD_ACC((y00_0), _m1); CMAT8_ADD_ACC((y01_0), _m1); \
        CMAT8_ADD_ACC((y00_0), _m2); CMAT8_SUB_ACC((y01_0), _m2); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  8u, 1u); (y00_1) = CMAT8_MAD((va0), _w, (y00_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 56u, 1u); (y01_1) = CMAT8_MAD((va3), _w, (y01_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 24u, 1u); _m1     = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 40u, 1u); _m2     = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  8u, 1u); (y00_1) = CMAT8_MAD((vb0), _w, (y00_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 56u, 1u); (y01_1) = CMAT8_MAD((vb3), _w, (y01_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 24u, 1u); _m1     = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 40u, 1u); _m2     = CMAT8_MAD((vb2), _w, _m2); \
        CMAT8_ADD_ACC((y00_1), _m1); CMAT8_ADD_ACC((y01_1), _m1); \
        CMAT8_ADD_ACC((y00_1), _m2); CMAT8_SUB_ACC((y01_1), _m2); \
    } else if ((MODE) == 3u) { \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  0u, 1u); (y10_0) = CMAT8_MAD((va0), _w, (y10_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 48u, 1u); (y11_0) = CMAT8_MAD((va3), _w, (y11_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 16u, 1u); _m1     = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 32u, 1u); _m2     = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  0u, 1u); (y10_0) = CMAT8_MAD((vb0), _w, (y10_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 48u, 1u); (y11_0) = CMAT8_MAD((vb3), _w, (y11_0)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 16u, 1u); _m1     = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 32u, 1u); _m2     = CMAT8_MAD((vb2), _w, _m2); \
        CMAT8_ADD_ACC((y10_0), _m1); CMAT8_ADD_ACC((y11_0), _m1); \
        CMAT8_ADD_ACC((y10_0), _m2); CMAT8_SUB_ACC((y11_0), _m2); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  8u, 1u); (y10_1) = CMAT8_MAD((va0), _w, (y10_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 56u, 1u); (y11_1) = CMAT8_MAD((va3), _w, (y11_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 24u, 1u); _m1     = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 40u, 1u); _m2     = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  8u, 1u); (y10_1) = CMAT8_MAD((vb0), _w, (y10_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 56u, 1u); (y11_1) = CMAT8_MAD((vb3), _w, (y11_1)); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 24u, 1u); _m1     = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 40u, 1u); _m2     = CMAT8_MAD((vb2), _w, _m2); \
        CMAT8_ADD_ACC((y10_1), _m1); CMAT8_ADD_ACC((y11_1), _m1); \
        CMAT8_ADD_ACC((y10_1), _m2); CMAT8_SUB_ACC((y11_1), _m2); \
    } else { \
        CMAT8_ACC _s0, _s1; \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 16u, 1u); _m1 = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 32u, 1u); _m2 = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 16u, 1u); _m1 = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 32u, 1u); _m2 = CMAT8_MAD((vb2), _w, _m2); \
        _s0 = _m1; CMAT8_ADD_ACC(_s0, _m2); \
        _s1 = _m1; CMAT8_SUB_ACC(_s1, _m2); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  0u, 1u); _s0 = CMAT8_MAD((va0), _w, _s0); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 48u, 1u); _s1 = CMAT8_MAD((va3), _w, _s1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  0u, 1u); _s0 = CMAT8_MAD((vb0), _w, _s0); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 48u, 1u); _s1 = CMAT8_MAD((vb3), _w, _s1); \
        if ((MODE) == 1u) { \
            CMAT8_ADD_ACC((y00_0), _s0); CMAT8_ADD_ACC((y01_0), _s1); \
            CMAT8_ADD_ACC((y10_0), _s0); CMAT8_ADD_ACC((y11_0), _s1); \
        } else { \
            CMAT8_ADD_ACC((y00_0), _s0); CMAT8_ADD_ACC((y01_0), _s1); \
            CMAT8_SUB_ACC((y10_0), _s0); CMAT8_SUB_ACC((y11_0), _s1); \
        } \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 24u, 1u); _m1 = CMAT8_MAD((va1), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 40u, 1u); _m2 = CMAT8_MAD((va2), _w, CMAT8_ZERO_ACC()); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 24u, 1u); _m1 = CMAT8_MAD((vb1), _w, _m1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 40u, 1u); _m2 = CMAT8_MAD((vb2), _w, _m2); \
        _s0 = _m1; CMAT8_ADD_ACC(_s0, _m2); \
        _s1 = _m1; CMAT8_SUB_ACC(_s1, _m2); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) +  8u, 1u); _s0 = CMAT8_MAD((va0), _w, _s0); \
        CMAT8_LOAD_B(_w, (w_arr), (wp0) + 56u, 1u); _s1 = CMAT8_MAD((va3), _w, _s1); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) +  8u, 1u); _s0 = CMAT8_MAD((vb0), _w, _s0); \
        CMAT8_LOAD_B(_w, (w_arr), (wp1) + 56u, 1u); _s1 = CMAT8_MAD((vb3), _w, _s1); \
        if ((MODE) == 1u) { \
            CMAT8_ADD_ACC((y00_1), _s0); CMAT8_ADD_ACC((y01_1), _s1); \
            CMAT8_ADD_ACC((y10_1), _s0); CMAT8_ADD_ACC((y11_1), _s1); \
        } else { \
            CMAT8_ADD_ACC((y00_1), _s0); CMAT8_ADD_ACC((y01_1), _s1); \
            CMAT8_SUB_ACC((y10_1), _s0); CMAT8_SUB_ACC((y11_1), _s1); \
        } \
    } \
} while (false)

// Wave-4 joint ic8=0+1 Winograd over split-plane sh_arr[0..323] (ic8=0) and sh_arr[324..647] (ic8=1).
// Leaves residual accumulation to the caller via CMAT8_ADD_RES_2IC8() right after Winograd (before
// barrier()) so out_c[4][2..4] stays completely out of Winograd's register-pressure peak.
#define CMAT8_WINOGRAD3X3_WAVE4_2IC8(sh_arr, w_arr, w_base, wy_off, in_w, plane_stride, mid) \
do { \
    uint _wb0 = (w_base); \
    uint _wb1 = (w_base) + 256u; \
    uint _ps  = (plane_stride); \
    CMAT8_A _r2a_0, _r2a_1, _r2a_2, _r2a_3; \
    CMAT8_A _r2b_0, _r2b_1, _r2b_2, _r2b_3; \
    CMAT8_LOAD_A(_r2a_0, (sh_arr), ((wy_off) + 2u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r2a_1, (sh_arr), ((wy_off) + 2u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r2a_2, (sh_arr), ((wy_off) + 2u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r2a_3, (sh_arr), ((wy_off) + 2u) * (in_w) + 3u, 2u); \
    CMAT8_LOAD_A(_r2b_0, (sh_arr), _ps + ((wy_off) + 2u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r2b_1, (sh_arr), _ps + ((wy_off) + 2u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r2b_2, (sh_arr), _ps + ((wy_off) + 2u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r2b_3, (sh_arr), _ps + ((wy_off) + 2u) * (in_w) + 3u, 2u); \
    { \
        CMAT8_A _t0, _t1, _t2, _t3; \
        CMAT8_A _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3; \
        CMAT8_LOAD_A(_t0, (sh_arr), ((wy_off) + 0u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), ((wy_off) + 0u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), ((wy_off) + 0u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), ((wy_off) + 0u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r2a_0); CMAT8_SUB_A(_t1, _t1, _r2a_1); \
        CMAT8_SUB_A(_t2, _t2, _r2a_2); CMAT8_SUB_A(_t3, _t3, _r2a_3); \
        CMAT8_SUB_A(_va0, _t0, _t2); CMAT8_ADD_A(_va1, _t1, _t2); \
        CMAT8_SUB_A(_va2, _t2, _t1); CMAT8_SUB_A(_va3, _t3, _t1); \
        CMAT8_LOAD_A(_t0, (sh_arr), _ps + ((wy_off) + 0u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), _ps + ((wy_off) + 0u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), _ps + ((wy_off) + 0u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), _ps + ((wy_off) + 0u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r2b_0); CMAT8_SUB_A(_t1, _t1, _r2b_1); \
        CMAT8_SUB_A(_t2, _t2, _r2b_2); CMAT8_SUB_A(_t3, _t3, _r2b_3); \
        CMAT8_SUB_A(_vb0, _t0, _t2); CMAT8_ADD_A(_vb1, _t1, _t2); \
        CMAT8_SUB_A(_vb2, _t2, _t1); CMAT8_SUB_A(_vb3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP_2IC8((w_arr), _wb0 + 0u, _wb1 + 0u, \
            _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 0u); \
    } \
    CMAT8_A _r1a_0, _r1a_1, _r1a_2, _r1a_3; \
    CMAT8_A _r1b_0, _r1b_1, _r1b_2, _r1b_3; \
    CMAT8_LOAD_A(_r1a_0, (sh_arr), ((wy_off) + 1u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r1a_1, (sh_arr), ((wy_off) + 1u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r1a_2, (sh_arr), ((wy_off) + 1u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r1a_3, (sh_arr), ((wy_off) + 1u) * (in_w) + 3u, 2u); \
    CMAT8_LOAD_A(_r1b_0, (sh_arr), _ps + ((wy_off) + 1u) * (in_w) + 0u, 2u); \
    CMAT8_LOAD_A(_r1b_1, (sh_arr), _ps + ((wy_off) + 1u) * (in_w) + 1u, 2u); \
    CMAT8_LOAD_A(_r1b_2, (sh_arr), _ps + ((wy_off) + 1u) * (in_w) + 2u, 2u); \
    CMAT8_LOAD_A(_r1b_3, (sh_arr), _ps + ((wy_off) + 1u) * (in_w) + 3u, 2u); \
    { \
        CMAT8_A _t0, _t1, _t2, _t3; \
        CMAT8_A _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3; \
        CMAT8_ADD_A(_t0, _r1a_0, _r2a_0); CMAT8_ADD_A(_t1, _r1a_1, _r2a_1); \
        CMAT8_ADD_A(_t2, _r1a_2, _r2a_2); CMAT8_ADD_A(_t3, _r1a_3, _r2a_3); \
        CMAT8_SUB_A(_va0, _t0, _t2); CMAT8_ADD_A(_va1, _t1, _t2); \
        CMAT8_SUB_A(_va2, _t2, _t1); CMAT8_SUB_A(_va3, _t3, _t1); \
        CMAT8_ADD_A(_t0, _r1b_0, _r2b_0); CMAT8_ADD_A(_t1, _r1b_1, _r2b_1); \
        CMAT8_ADD_A(_t2, _r1b_2, _r2b_2); CMAT8_ADD_A(_t3, _r1b_3, _r2b_3); \
        CMAT8_SUB_A(_vb0, _t0, _t2); CMAT8_ADD_A(_vb1, _t1, _t2); \
        CMAT8_SUB_A(_vb2, _t2, _t1); CMAT8_SUB_A(_vb3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP_2IC8((w_arr), _wb0 + 64u, _wb1 + 64u, \
            _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 1u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3; \
        CMAT8_A _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3; \
        CMAT8_SUB_A(_t0, _r2a_0, _r1a_0); CMAT8_SUB_A(_t1, _r2a_1, _r1a_1); \
        CMAT8_SUB_A(_t2, _r2a_2, _r1a_2); CMAT8_SUB_A(_t3, _r2a_3, _r1a_3); \
        CMAT8_SUB_A(_va0, _t0, _t2); CMAT8_ADD_A(_va1, _t1, _t2); \
        CMAT8_SUB_A(_va2, _t2, _t1); CMAT8_SUB_A(_va3, _t3, _t1); \
        CMAT8_SUB_A(_t0, _r2b_0, _r1b_0); CMAT8_SUB_A(_t1, _r2b_1, _r1b_1); \
        CMAT8_SUB_A(_t2, _r2b_2, _r1b_2); CMAT8_SUB_A(_t3, _r2b_3, _r1b_3); \
        CMAT8_SUB_A(_vb0, _t0, _t2); CMAT8_ADD_A(_vb1, _t1, _t2); \
        CMAT8_SUB_A(_vb2, _t2, _t1); CMAT8_SUB_A(_vb3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP_2IC8((w_arr), _wb0 + 128u, _wb1 + 128u, \
            _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 2u); \
    } \
    { \
        CMAT8_A _t0, _t1, _t2, _t3; \
        CMAT8_A _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3; \
        CMAT8_LOAD_A(_t0, (sh_arr), ((wy_off) + 3u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), ((wy_off) + 3u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), ((wy_off) + 3u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), ((wy_off) + 3u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r1a_0); CMAT8_SUB_A(_t1, _t1, _r1a_1); \
        CMAT8_SUB_A(_t2, _t2, _r1a_2); CMAT8_SUB_A(_t3, _t3, _r1a_3); \
        CMAT8_SUB_A(_va0, _t0, _t2); CMAT8_ADD_A(_va1, _t1, _t2); \
        CMAT8_SUB_A(_va2, _t2, _t1); CMAT8_SUB_A(_va3, _t3, _t1); \
        CMAT8_LOAD_A(_t0, (sh_arr), _ps + ((wy_off) + 3u) * (in_w) + 0u, 2u); \
        CMAT8_LOAD_A(_t1, (sh_arr), _ps + ((wy_off) + 3u) * (in_w) + 1u, 2u); \
        CMAT8_LOAD_A(_t2, (sh_arr), _ps + ((wy_off) + 3u) * (in_w) + 2u, 2u); \
        CMAT8_LOAD_A(_t3, (sh_arr), _ps + ((wy_off) + 3u) * (in_w) + 3u, 2u); \
        CMAT8_SUB_A(_t0, _t0, _r1b_0); CMAT8_SUB_A(_t1, _t1, _r1b_1); \
        CMAT8_SUB_A(_t2, _t2, _r1b_2); CMAT8_SUB_A(_t3, _t3, _r1b_3); \
        CMAT8_SUB_A(_vb0, _t0, _t2); CMAT8_ADD_A(_vb1, _t1, _t2); \
        CMAT8_SUB_A(_vb2, _t2, _t1); CMAT8_SUB_A(_vb3, _t3, _t1); \
        CMAT8_WINO_ROW_STEP_2IC8((w_arr), _wb0 + 192u, _wb1 + 192u, \
            _va0, _va1, _va2, _va3, _vb0, _vb1, _vb2, _vb3, \
            (mid)[0][0], (mid)[0][1], (mid)[1][0], (mid)[1][1], \
            (mid)[2][0], (mid)[2][1], (mid)[3][0], (mid)[3][1], 3u); \
    } \
} while (false)

#define CMAT8_ADD_RES_2IC8(sh_arr, wy_off, in_w, plane_stride, out_c) \
do { \
    CMAT8_A _ra; CMAT8_ACC _rr; \
    uint _r1 = ((wy_off) + 1u) * (in_w); \
    uint _r2 = ((wy_off) + 2u) * (in_w); \
    uint _ps = (plane_stride); \
    CMAT8_LOAD_A(_ra, (sh_arr), _r1 + 1u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[0][0], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _r1 + 2u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[1][0], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _r2 + 1u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[2][0], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _r2 + 2u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[3][0], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _ps + _r1 + 1u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[0][1], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _ps + _r1 + 2u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[1][1], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _ps + _r2 + 1u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[2][1], _rr); \
    CMAT8_LOAD_A(_ra, (sh_arr), _ps + _r2 + 2u, 2u); CMAT8_A_TO_ACC(_rr, _ra); CMAT8_ADD_ACC((out_c)[3][1], _rr); \
} while (false)

#endif // FSR4_CMAT8_FP16_GLSL
