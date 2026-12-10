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

#endif // FSR4_CMAT8_FP16_GLSL
