// SPDX-License-Identifier: MIT
// Shared FP16 math, activations, packed uvec4/f16vec4 helpers, and ANE/GPU
// tensor addressing helpers for Borealis (Apple G17P) Vulkan 1.3 compute shaders.

#ifndef FSR4_COMMON_FP16_GLSL
#define FSR4_COMMON_FP16_GLSL

const uint FSR4_ACT_NONE       = 0u;
const uint FSR4_ACT_RELU       = 1u;
const uint FSR4_ACT_GELU       = 2u;
const uint FSR4_ACT_SILU       = 3u;
const uint FSR4_ACT_LEAKY_RELU = 4u;

const uint FSR4_BLOCK_CONVNEXT_DW3X3     = 0u;
const uint FSR4_BLOCK_FASTERNET_PCONV3X3 = 1u;
const uint FSR4_BLOCK_DENSE3X3           = 2u;

const uint FSR4_SCALE1_ANE_IN_QUARTER_RES = 0u;
const uint FSR4_SCALE1_ANE_IN_HALF_RES_P2 = 1u;

const uint FSR4_UP_ONLY        = 0u;
const uint FSR4_UP_SKIP_ADD    = 1u;
const uint FSR4_UP_SKIP_CONCAT = 2u;

const uint FSR4_STITCH_BOTH_D2S_32CH     = 0u;
const uint FSR4_STITCH_BOTH_DIRECT_8CH   = 1u;
const uint FSR4_STITCH_ANE_ONLY_D2S_32CH = 2u;
const uint FSR4_STITCH_ANE_ONLY_8CH      = 3u;

// Numerically safe FP16 activations (transcendentals evaluated in FP32 to avoid
// FP16 exp/tanh overflow while keeping all MAC loops in native f16vec4).
f16vec4 apply_act_f16vec4(f16vec4 x, uint act_type) {
    if (act_type == FSR4_ACT_NONE) {
        return x;
    }
    if (act_type == FSR4_ACT_RELU) {
        return max(x, f16vec4(0.0));
    }
    if (act_type == FSR4_ACT_LEAKY_RELU) {
        f16vec4 neg = x * float16_t(0.01);
        return mix(neg, x, greaterThanEqual(x, f16vec4(0.0)));
    }
    vec4 xf = vec4(x);
    if (act_type == FSR4_ACT_GELU) {
        vec4 xc = clamp(xf, vec4(-10.0), vec4(10.0));
        vec4 inner = 0.7978845608 * (xc + 0.044715 * xc * xc * xc);
        vec4 g = 0.5 * xf * (1.0 + tanh(inner));
        return f16vec4(g);
    }
    if (act_type == FSR4_ACT_SILU) {
        vec4 xc = clamp(xf, vec4(-10.0), vec4(10.0));
        vec4 s = xf / (1.0 + exp(-xc));
        return f16vec4(s);
    }
    return x;
}

float16_t apply_act_f16(float16_t x, uint act_type) {
    return apply_act_f16vec4(f16vec4(x, float16_t(0.0), float16_t(0.0), float16_t(0.0)), act_type).x;
}

// Planar [1, C, H, W] 64B-row-aligned FP16 element index (ANE dma-buf layout).
uint planar_f16_idx(uint c, uint y, uint x, uint h, uint row_stride_f16) {
    return (c * h + y) * row_stride_f16 + x;
}

// Packed GPU VRAM skip tensor [H, W, C/4] interleaved as f16vec4.
uint gpu_skip_vec4_idx(uint y, uint x, uint cg, uint w, uint c_groups) {
    return (y * w + x) * c_groups + cg;
}

// Packed GPU VRAM tensor [H, W, C/8] interleaved as 128-bit uvec4 (8 FP16 per uvec4).
uint gpu_packed_uvec4_idx(uint y, uint x, uint u, uint w, uint c_uvec4) {
    return (y * w + x) * c_uvec4 + u;
}

// Zero-cost bitcast unpack: 128-bit uvec4 -> two f16vec4s (8 native FP16 half-regs).
void unpack_uvec4_2f16vec4(uvec4 v, out f16vec4 lo, out f16vec4 hi) {
    lo = f16vec4(unpackFloat2x16(v.x), unpackFloat2x16(v.y));
    hi = f16vec4(unpackFloat2x16(v.z), unpackFloat2x16(v.w));
}

// Zero-cost bitcast pack: two f16vec4s -> 128-bit uvec4.
uvec4 pack_2f16vec4_uvec4(f16vec4 lo, f16vec4 hi) {
    return uvec4(
        packFloat2x16(lo.xy),
        packFloat2x16(lo.zw),
        packFloat2x16(hi.xy),
        packFloat2x16(hi.zw)
    );
}

// Outer-product 4x4 FP16 MAC across two pixels (x0, x1) reusing 4 weight columns
// unpacked from two 128-bit uniform uvec4 loads (wu0 -> cols 0..1, wu1 -> cols 2..3).
// Each column w_k holds W[og*4 + 0..3, ig*4 + k].
void mac4x4_2px(uvec4 wu0, uvec4 wu1, f16vec4 x0, f16vec4 x1, inout f16vec4 acc0, inout f16vec4 acc1) {
    f16vec4 w0, w1, w2, w3;
    unpack_uvec4_2f16vec4(wu0, w0, w1);
    unpack_uvec4_2f16vec4(wu1, w2, w3);
    acc0 = fma(f16vec4(x0.x), w0, acc0);
    acc1 = fma(f16vec4(x1.x), w0, acc1);
    acc0 = fma(f16vec4(x0.y), w1, acc0);
    acc1 = fma(f16vec4(x1.y), w1, acc1);
    acc0 = fma(f16vec4(x0.z), w2, acc0);
    acc1 = fma(f16vec4(x1.z), w2, acc1);
    acc0 = fma(f16vec4(x0.w), w3, acc0);
    acc1 = fma(f16vec4(x1.w), w3, acc1);
}

// Outer-product 4x4 FP16 MAC across four pixels (2x2 quad) reusing 4 weight columns
// unpacked from two 128-bit uniform uvec4 loads -> 32 FP16 FMAs per 128-bit weight load.
void mac4x4_4px(
    uvec4 wu0, uvec4 wu1,
    f16vec4 x0, f16vec4 x1, f16vec4 x2, f16vec4 x3,
    inout f16vec4 a0, inout f16vec4 a1, inout f16vec4 a2, inout f16vec4 a3)
{
    f16vec4 w0, w1, w2, w3;
    unpack_uvec4_2f16vec4(wu0, w0, w1);
    unpack_uvec4_2f16vec4(wu1, w2, w3);
    a0 = fma(f16vec4(x0.x), w0, a0);
    a1 = fma(f16vec4(x1.x), w0, a1);
    a2 = fma(f16vec4(x2.x), w0, a2);
    a3 = fma(f16vec4(x3.x), w0, a3);
    a0 = fma(f16vec4(x0.y), w1, a0);
    a1 = fma(f16vec4(x1.y), w1, a1);
    a2 = fma(f16vec4(x2.y), w1, a2);
    a3 = fma(f16vec4(x3.y), w1, a3);
    a0 = fma(f16vec4(x0.z), w2, a0);
    a1 = fma(f16vec4(x1.z), w2, a1);
    a2 = fma(f16vec4(x2.z), w2, a2);
    a3 = fma(f16vec4(x3.z), w2, a3);
    a0 = fma(f16vec4(x0.w), w3, a0);
    a1 = fma(f16vec4(x1.w), w3, a1);
    a2 = fma(f16vec4(x2.w), w3, a2);
    a3 = fma(f16vec4(x3.w), w3, a3);
}

#endif // FSR4_COMMON_FP16_GLSL
