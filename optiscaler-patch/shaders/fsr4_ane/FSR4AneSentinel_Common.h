// SPDX-License-Identifier: MIT
#pragma once

#include "SysUtils.h"

// Runtime D3DCompile fallback source for fsr4_ane_sentinel.hlsl
// (matches 64-byte Fsr4AneSentinelHeader + 96-byte Fsr4AneVkHandlesExt = 40 DWORDs).
inline static const std::string fsr4AneSentinelShader = R"(
cbuffer FSR4AneSentinelCB : register(b0)
{
    uint Magic;
    uint MagicEx;
    uint VersionAndMode;
    uint Flags;

    uint Width;
    uint Height;
    uint ChannelsPacked;
    uint TileXY;

    uint TileWH;
    uint ModelHashLo;
    uint ModelHashHi;
    uint BindingsPacked;

    uint FrameIndex;
    uint Reserved0;
    uint Reserved1;
    uint Checksum;

    uint4 HandlesExt[6];
};

Texture2D<float4>   InputTensor0  : register(t0);
Texture2D<float4>   InputTensor1  : register(t1);
Texture2D<float4>   InputTensor2  : register(t2);
Texture2D<float4>   InputTensor3  : register(t3);

RWTexture2D<float4> OutputTensor0 : register(u0);
RWTexture2D<float4> OutputTensor1 : register(u1);
RWTexture2D<float4> OutputTensor2 : register(u2);
RWTexture2D<float4> OutputTensor3 : register(u3);

RWByteAddressBuffer StatusBuf     : register(u4);
ByteAddressBuffer   HybridInBuf   : register(t4);
RWByteAddressBuffer HybridOutBuf  : register(u5);

static const uint kStatusNoLayer      = 0xDEAD0001u;
static const uint kFlagInputIsBuffer  = 1u << 0;
static const uint kFlagOutputIsBuffer = 1u << 1;

[numthreads(1, 1, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID)
{
    if (DTid.x != 0u || DTid.y != 0u || DTid.z != 0u)
        return;

    uint w0 = 0u, h0 = 0u, w1 = 0u, h1 = 0u;
    uint w2 = 0u, h2 = 0u, w3 = 0u, h3 = 0u;
    InputTensor0.GetDimensions(w0, h0);
    InputTensor1.GetDimensions(w1, h1);
    InputTensor2.GetDimensions(w2, h2);
    InputTensor3.GetDimensions(w3, h3);

    uint ow0 = 0u, oh0 = 0u, ow1 = 0u, oh1 = 0u;
    uint ow2 = 0u, oh2 = 0u, ow3 = 0u, oh3 = 0u;
    OutputTensor0.GetDimensions(ow0, oh0);
    OutputTensor1.GetDimensions(ow1, oh1);
    OutputTensor2.GetDimensions(ow2, oh2);
    OutputTensor3.GetDimensions(ow3, oh3);

    uint hbIn = 0u, hbOut = 0u;
    if ((Flags & kFlagInputIsBuffer) != 0u)
        HybridInBuf.GetDimensions(hbIn);
    if ((Flags & kFlagOutputIsBuffer) != 0u)
        HybridOutBuf.GetDimensions(hbOut);

    uint extMix = 0u;
    [unroll]
    for (uint i = 0u; i < 6u; ++i)
        extMix ^= HandlesExt[i].x ^ HandlesExt[i].y ^ HandlesExt[i].z ^ HandlesExt[i].w;

    uint dimMix = (w0 + h0 + w1 + h1 + w2 + h2 + w3 + h3) ^
                  (ow0 + oh0 + ow1 + oh1 + ow2 + oh2 + ow3 + oh3) ^
                  (hbIn + hbOut) ^ extMix;

    StatusBuf.Store(0u, kStatusNoLayer);
    StatusBuf.Store(4u, Magic ^ MagicEx ^ VersionAndMode ^ dimMix);
    StatusBuf.Store(8u, FrameIndex);
    StatusBuf.Store(12u, Checksum);
}
)";
