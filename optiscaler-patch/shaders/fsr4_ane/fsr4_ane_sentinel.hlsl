// SPDX-License-Identifier: MIT
// Sentinel compute shader bridging OptiScaler DX12 -> vkd3d-proton -> VK_LAYER_AURORA_fsr4_ane.
//
// Canonical 64-byte Fsr4AneSentinelHeader is pushed via 16x 32-bit DX12 Root Constants
// (register b0, root param 0), which vkd3d-proton translates directly to
// vkCmdPushConstants(offset=0, size=64), followed by Dispatch(1, 1, 1).
//
// When VK_LAYER_AURORA_fsr4_ane is active on native aarch64 Borealis, the layer intercepts
// vkCmdDispatch(1, 1, 1) and runs:
//   [Borealis Pack] -> [DRM_IOCTL_ANE_H16_EXEC_TIMELINE / EXEC_SYNC] -> [Borealis Unpack]
//
// If the Vulkan layer is NOT present (e.g., running without ENABLE_AURORA_FSR4_ANE=1 or on a
// non-ANE host), this shader executes safely in <1 us, writes kStatusNoLayer (0xDEAD0001)
// to StatusBuf[0], and triggers OptiScaler's automatic fallback to FSR 3.1.

cbuffer FSR4AneSentinelCB : register(b0)
{
    uint Magic;          // 0x46535234 ('FSR4')
    uint MagicEx;        // 0x414E4531 ('ANE1')
    uint VersionAndMode; // low 16b = version (1), high 16b = Fsr4AneMode (0..3)
    uint Flags;          // FSR4_ANE_FLAG_* bitmask

    uint Width;
    uint Height;
    uint ChannelsPacked; // low 16b = in_channels, high 16b = out_channels
    uint TileXY;         // low 16b = tile_x, high 16b = tile_y

    uint TileWH;         // low 16b = tile_w, high 16b = tile_h
    uint ModelHashLo;
    uint ModelHashHi;
    uint BindingsPacked; // b0=in_set, b1=in_binding_base, b2=out_set, b3=out_binding_base

    uint FrameIndex;
    uint Reserved0;
    uint Reserved1;
    uint Checksum;       // FNV-1a 32-bit over bytes [0..59]

    uint HandlesExt[24]; // Optional 96-byte Fsr4AneVkHandlesExt ('HNDL')
};

// Captured ML entry SRVs (t0..t3) and exit UAVs (u0..u3) for texture modes (PURE_ANE / HYBRID_TILE).
Texture2D<float4>   InputTensor0  : register(t0);
Texture2D<float4>   InputTensor1  : register(t1);
Texture2D<float4>   InputTensor2  : register(t2);
Texture2D<float4>   InputTensor3  : register(t3);

RWTexture2D<float4> OutputTensor0 : register(u0);
RWTexture2D<float4> OutputTensor1 : register(u1);
RWTexture2D<float4> OutputTensor2 : register(u2);
RWTexture2D<float4> OutputTensor3 : register(u3);

// Root UAV (u4): 16-byte status/probe handshake buffer read back by OptiScaler.
RWByteAddressBuffer StatusBuf     : register(u4);

// Root SRV (t4) & Root UAV (u5): planar FP16/FP32 buffers for HYBRID_SCALE1 mode.
ByteAddressBuffer   HybridInBuf   : register(t4);
RWByteAddressBuffer HybridOutBuf  : register(u5);

static const uint kStatusNoLayer       = 0xDEAD0001u;
static const uint kFlagInputIsBuffer   = 1u << 0;
static const uint kFlagOutputIsBuffer  = 1u << 1;

[numthreads(1, 1, 1)]
void CSMain(uint3 DTid : SV_DispatchThreadID)
{
    if (DTid.x != 0u || DTid.y != 0u || DTid.z != 0u)
        return;

    // Non-destructive binding anchor: touch dimensions so every descriptor stays live
    // in the compiled DXBC/SPIR-V root signature without modifying output pixels.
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
    for (uint i = 0u; i < 24u; ++i)
        extMix ^= HandlesExt[i];

    uint dimMix = (w0 + h0 + w1 + h1 + w2 + h2 + w3 + h3) ^
                  (ow0 + oh0 + ow1 + oh1 + ow2 + oh2 + ow3 + oh3) ^
                  (hbIn + hbOut) ^ extMix;

    // If this executes on the GPU, VK_LAYER_AURORA_fsr4_ane did not intercept the dispatch.
    StatusBuf.Store(0u, kStatusNoLayer);
    StatusBuf.Store(4u, Magic ^ MagicEx ^ VersionAndMode ^ dimMix);
    StatusBuf.Store(8u, FrameIndex);
    StatusBuf.Store(12u, Checksum);
}
