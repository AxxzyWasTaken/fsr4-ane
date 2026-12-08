// SPDX-License-Identifier: MIT
#pragma once

#include "FSR4AneAbi.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fsr4_ane
{

// Logical role assigned to each compute PSO created by AMD's FSR 4 DX12 backend.
enum class MlPassRole : uint8_t
{
    NonMl      = 0, // SPD auto-exposure, MV dilation, prepass, pass0_post, postpass, RCAS, debug
    MlScale1   = 1, // pass1..pass3, pass10..pass12 (and their *_post passes)
    MlScale2Up = 2, // pass4..pass9 (and their *_post passes; Scale 2 + Scale 3 bottleneck)
};

enum class Fsr4ShaderKind : uint8_t
{
    Unknown          = 0,
    Prepass          = 1, // fsr4_model_*_prepass (runs on GPU, writes ScratchBuffer @ in_offset=0)
    Pass0Post        = 2, // fsr4_model_*_pass0_post (runs on GPU, zeroes 1-px border)
    MlPass           = 3, // fsr4_model_*_pass1..pass12 (intercepted & suppressed)
    MlPassPost       = 4, // fsr4_model_*_pass1_post..pass12_post (intercepted & suppressed)
    Postpass         = 5, // fsr4_model_*_postpass (runs on GPU, reads ScratchBuffer @ out_offset)
    LegacyMlScale1   = 6, // Backwards-compat synthetic/legacy ML2Code shader names
    LegacyMlScale2Up = 7,
};

struct ScratchTensorLayout
{
    uint32_t rowStrideBytes = 0; // 15392 (<=1080p), 30752 (<=4K), 61472 (<=8K)
    uint64_t inOffsetBytes  = 0; // Always 0 for prepass
    uint64_t outOffsetBytes = 0; // 0 (FP8/INT8 12-pass) or 16684928 / 66547328 / 265804928 (INT8_Lite)
    uint32_t padX           = 1;
    uint32_t padY           = 1;
    uint32_t elemFmt        = kScratchFmtFp8E4m3fn; // 0=FP8 E4M3FN, 1=FP16, 2=INT8
    bool valid              = false;
};

struct ShaderInspection
{
    Fsr4ShaderKind kind          = Fsr4ShaderKind::Unknown;
    MlPassRole role              = MlPassRole::NonMl;
    uint32_t passIndex           = 0; // 1..12 for MlPass / MlPassPost
    bool isPost                  = false;
    bool isRealFsr4Model         = false;
    bool usesAmdExt              = false; // True when DXIL uses AMD ext register space 2147420894 (FP8 WMMA)
    bool isLiteModel             = false; // True for 2-scale INT8_Lite model (must pass through, incompatible with 3-scale)
    bool hasExplicitElemFmt      = false; // True when scratchElemFmt was determined from symbol or DXIL constants
    uint32_t scratchRowStride    = 0;
    uint64_t scratchInOffset     = 0;
    uint64_t scratchOutOffset    = 0;
    uint32_t scratchElemFmt      = kScratchFmtFp8E4m3fn;
    char matchedName[96]         = {};
};

namespace detail
{

inline bool BytesContainAscii(const uint8_t* hay, size_t hayLen, const char* needle)
{
    const size_t nLen = std::strlen(needle);
    if (nLen == 0 || hayLen < nLen)
        return false;
    for (size_t i = 0; i + nLen <= hayLen; i++)
    {
        if (std::memcmp(hay + i, needle, nLen) == 0)
            return true;
    }
    return false;
}

inline uint32_t ReadLe32(const uint8_t* p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline bool IsIdentChar(uint8_t c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

// Find the first `fsr4_model_[A-Za-z0-9_]+` symbol inside DXBC/DXIL bytecode.
inline bool ExtractFsr4ModelName(const uint8_t* data, size_t len, char* outBuf, size_t outCap)
{
    static constexpr const char kPrefix[] = "fsr4_model_";
    static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (data == nullptr || len < kPrefixLen || outBuf == nullptr || outCap == 0)
        return false;

    for (size_t i = 0; i + kPrefixLen <= len; i++)
    {
        if (std::memcmp(data + i, kPrefix, kPrefixLen) != 0)
            continue;
        size_t end = i + kPrefixLen;
        while (end < len && IsIdentChar(data[end]))
            end++;
        const size_t nameLen = end - i;
        if (nameLen <= kPrefixLen)
            continue;
        const size_t copyLen = (nameLen < outCap - 1) ? nameLen : (outCap - 1);
        std::memcpy(outBuf, data + i, copyLen);
        outBuf[copyLen] = '\0';
        return true;
    }
    return false;
}

// Lightweight LLVM 3.7 bitcode reader (DXIL CONSTANTS_BLOCK + METADATA_BLOCK scanner).
// Extracts the exact ScratchBuffer row stride (15392 / 30752 / 61472), postpass output
// byte offset (0 or 16684928 / 66547328 / 265804928), and AMD extension register space
// (2147420894 / 0x7FFF08DE) without external dependencies.
class DxilBitReader
{
  public:
    DxilBitReader(const uint8_t* data, size_t sizeBytes)
        : _data(data), _totalBits(sizeBytes * 8u)
    {
    }

    bool Eof() const { return _bitPos >= _totalBits; }
    size_t BitPos() const { return _bitPos; }
    void SkipBits(size_t bits)
    {
        if (bits >= _totalBits - _bitPos)
            _bitPos = _totalBits;
        else
            _bitPos += bits;
    }

    uint64_t Read(uint32_t n)
    {
        if (n == 0 || n > 64 || _bitPos >= _totalBits)
            return 0;
        uint64_t val = 0;
        uint32_t shift = 0;
        while (n > 0 && _bitPos < _totalBits)
        {
            const size_t byteIdx = _bitPos >> 3;
            const uint32_t bitOff = static_cast<uint32_t>(_bitPos & 7u);
            const uint32_t avail = 8u - bitOff;
            const uint32_t take = (n < avail) ? n : avail;
            const uint64_t bits = (static_cast<uint64_t>(_data[byteIdx]) >> bitOff) & ((1ull << take) - 1ull);
            val |= (bits << shift);
            _bitPos += take;
            shift += take;
            n -= take;
        }
        return val;
    }

    uint64_t ReadVbr(uint32_t width)
    {
        if (width < 2 || width > 32)
            return 0;
        uint64_t val = 0;
        uint32_t shift = 0;
        const uint64_t contBit = 1ull << (width - 1u);
        const uint64_t mask = contBit - 1ull;
        for (uint32_t iter = 0; iter < 16 && _bitPos < _totalBits; iter++)
        {
            const uint64_t piece = Read(width);
            if (shift < 64)
                val |= ((piece & mask) << shift);
            if ((piece & contBit) == 0)
                break;
            shift += (width - 1u);
        }
        return val;
    }

    void Align32()
    {
        const size_t rem = _bitPos & 31u;
        if (rem != 0)
            SkipBits(32u - rem);
    }

  private:
    const uint8_t* _data = nullptr;
    size_t _totalBits = 0;
    size_t _bitPos = 0;
};

struct AbbrevOp
{
    uint8_t kind = 0; // 0=Literal, 1=Fixed, 2=VBR, 3=Array, 4=Char6, 5=Blob
    uint8_t elemKind = 0;
    uint32_t data = 0;
    uint32_t elemData = 0;
};

struct DxilConstantScan
{
    uint32_t stride = 0;
    uint64_t altOutOffset = 0;
    bool hasAmdExtSpace = false;
    bool hasInt8PrepassScale = false;  // CST_CODE_FLOAT 64.0f (0x42800000): INT8 stem quantization scale
    bool hasInt8PostpassScale = false; // CST_CODE_FLOAT 0.0625f (0x3d800000) / 16.0f (0x41800000): INT8 postpass dequant
    bool parsedOk = false;
};

inline void RecordScannedFloatConstant(uint32_t bits, DxilConstantScan& out)
{
    if (bits == 0x42800000u) // 64.0f
        out.hasInt8PrepassScale = true;
    else if (bits == 0x3D800000u || bits == 0x41800000u) // 0.0625f or 16.0f
        out.hasInt8PostpassScale = true;
}

inline void RecordScannedIntConstant(int64_t sv, DxilConstantScan& out)
{
    switch (sv)
    {
    case 15392:
    case 30752:
    case 61472:
        if (out.stride == 0 || static_cast<uint32_t>(sv) > out.stride)
            out.stride = static_cast<uint32_t>(sv);
        break;
    case 16684928:
    case 66547328:
    case 265804928:
        out.altOutOffset = static_cast<uint64_t>(sv);
        break;
    case 2147420894: // 0x7FFF08DE: AmdExtD3DShaderIntrinsicsUAV register space
        out.hasAmdExtSpace = true;
        break;
    default:
        break;
    }
}

inline DxilConstantScan ScanDxbcConstants(const uint8_t* dxbc, size_t sizeBytes)
{
    DxilConstantScan out {};
    if (dxbc == nullptr || sizeBytes < 32 || std::memcmp(dxbc, "DXBC", 4) != 0)
        return out;

    const uint32_t totalSize = ReadLe32(dxbc + 24);
    const uint32_t partCount = ReadLe32(dxbc + 28);
    if (totalSize > sizeBytes || partCount == 0 || partCount > 64 || 32ull + 4ull * partCount > totalSize)
        return out;

    const uint8_t* dxilPart = nullptr;
    uint32_t dxilPartSize = 0;
    for (uint32_t i = 0; i < partCount; i++)
    {
        const uint32_t po = ReadLe32(dxbc + 32 + i * 4);
        if (po + 8ull > totalSize)
            continue;
        if (std::memcmp(dxbc + po, "DXIL", 4) == 0)
        {
            const uint32_t psize = ReadLe32(dxbc + po + 4);
            if (po + 8ull + psize <= totalSize)
            {
                dxilPart = dxbc + po + 8;
                dxilPartSize = psize;
            }
            break;
        }
    }

    if (dxilPart == nullptr || dxilPartSize < 24)
        return out;

    // DXIL program header: [0]=ProgramVersion, [4]=SizeInUint32, [8]='DXIL', [12]=DxilVersion,
    //                      [16]=BitcodeOffset (from offset 8), [20]=BitcodeSize
    if (std::memcmp(dxilPart + 8, "DXIL", 4) != 0)
        return out;
    const uint32_t bcOff = ReadLe32(dxilPart + 16);
    const uint32_t bcSize = ReadLe32(dxilPart + 20);
    if (8ull + bcOff + bcSize > dxilPartSize || bcSize < 4)
        return out;

    const uint8_t* bc = dxilPart + 8 + bcOff;
    if (bc[0] != 'B' || bc[1] != 'C')
        return out;

    DxilBitReader r(bc, bcSize);
    r.SkipBits(32); // 'B','C',0xC0,0xDE

    struct BlockFrame
    {
        uint32_t blockId = 0;
        uint32_t abbrevWidth = 2;
        std::vector<std::vector<AbbrevOp>> abbrevs;
    };

    std::vector<BlockFrame> stack;
    std::unordered_map<uint32_t, std::vector<std::vector<AbbrevOp>>> blockInfoAbbrevs;
    uint32_t curBlock = 0;
    uint32_t curWidth = 2;
    std::vector<std::vector<AbbrevOp>> curAbbrevs;
    uint32_t blockInfoTarget = 0;

    auto readScalarOp = [&](uint8_t kind, uint32_t data) -> uint64_t {
        switch (kind)
        {
        case 0:
            return data;
        case 1:
            return r.Read(data);
        case 2:
            return r.ReadVbr(data);
        case 4:
            return r.Read(6);
        default:
            return 0;
        }
    };

    auto parseDefineAbbrev = [&]() -> std::vector<AbbrevOp> {
        const uint64_t numOps = r.ReadVbr(5);
        std::vector<AbbrevOp> ops;
        if (numOps > 256)
            return ops;
        ops.reserve(static_cast<size_t>(numOps));
        for (uint64_t i = 0; i < numOps && !r.Eof(); i++)
        {
            AbbrevOp op {};
            const uint64_t isLit = r.Read(1);
            if (isLit)
            {
                op.kind = 0;
                op.data = static_cast<uint32_t>(r.ReadVbr(8));
            }
            else
            {
                const uint8_t enc = static_cast<uint8_t>(r.Read(3));
                op.kind = enc;
                if (enc == 1 || enc == 2)
                {
                    op.data = static_cast<uint32_t>(r.ReadVbr(5));
                }
                else if (enc == 3 && i + 1 < numOps)
                {
                    i++;
                    const uint64_t isLit2 = r.Read(1);
                    if (isLit2)
                    {
                        op.elemKind = 0;
                        op.elemData = static_cast<uint32_t>(r.ReadVbr(8));
                    }
                    else
                    {
                        const uint8_t enc2 = static_cast<uint8_t>(r.Read(3));
                        op.elemKind = enc2;
                        if (enc2 == 1 || enc2 == 2)
                            op.elemData = static_cast<uint32_t>(r.ReadVbr(5));
                    }
                }
            }
            ops.push_back(op);
        }
        return ops;
    };

    constexpr uint32_t kMaxRecords = 200000;
    for (uint32_t rec = 0; rec < kMaxRecords && !r.Eof(); rec++)
    {
        const uint64_t abbrevId = r.Read(curWidth);
        if (abbrevId == 0) // END_BLOCK
        {
            r.Align32();
            if (stack.empty())
                break;
            curBlock = stack.back().blockId;
            curWidth = stack.back().abbrevWidth;
            curAbbrevs = std::move(stack.back().abbrevs);
            stack.pop_back();
        }
        else if (abbrevId == 1) // ENTER_SUBBLOCK
        {
            const uint32_t subId = static_cast<uint32_t>(r.ReadVbr(8));
            const uint32_t newWidth = static_cast<uint32_t>(r.ReadVbr(4));
            r.Align32();
            const uint32_t blockWords = static_cast<uint32_t>(r.Read(32));
            const bool interesting =
                (subId == 0 || subId == 8 || subId == 11 || subId == 12 || subId == 15) &&
                newWidth >= 2 && newWidth <= 32 && stack.size() < 32;
            if (interesting)
            {
                stack.push_back(BlockFrame { curBlock, curWidth, std::move(curAbbrevs) });
                curBlock = subId;
                curWidth = newWidth;
                auto it = blockInfoAbbrevs.find(subId);
                curAbbrevs = (it != blockInfoAbbrevs.end()) ? it->second : std::vector<std::vector<AbbrevOp>> {};
            }
            else
            {
                r.SkipBits(static_cast<size_t>(blockWords) * 32u);
            }
        }
        else if (abbrevId == 2) // DEFINE_ABBREV
        {
            auto ab = parseDefineAbbrev();
            if (curBlock == 0)
                blockInfoAbbrevs[blockInfoTarget].push_back(std::move(ab));
            else
                curAbbrevs.push_back(std::move(ab));
        }
        else if (abbrevId == 3) // UNABBREV_RECORD
        {
            const uint64_t code = r.ReadVbr(6);
            const uint64_t numOps = r.ReadVbr(6);
            if (numOps > 65536)
                break;
            uint64_t firstVal = 0;
            for (uint64_t i = 0; i < numOps && !r.Eof(); i++)
            {
                const uint64_t v = r.ReadVbr(6);
                if (i == 0)
                    firstVal = v;
                if (curBlock == 15 && (code == 2 || code == 3 || code == 4 || code == 8))
                {
                    if (v == 2147420894ull || v == (2147420894ull << 1))
                        out.hasAmdExtSpace = true;
                }
            }
            if (curBlock == 0 && code == 1 && numOps >= 1)
            {
                blockInfoTarget = static_cast<uint32_t>(firstVal);
            }
            else if (curBlock == 11 && code == 4 && numOps >= 1) // CST_CODE_INTEGER
            {
                const int64_t sv = (firstVal & 1ull) ? -static_cast<int64_t>(firstVal >> 1)
                                                     : static_cast<int64_t>(firstVal >> 1);
                RecordScannedIntConstant(sv, out);
            }
            else if (curBlock == 11 && code == 6 && numOps >= 1) // CST_CODE_FLOAT
            {
                RecordScannedFloatConstant(static_cast<uint32_t>(firstVal), out);
            }
        }
        else
        {
            const size_t idx = static_cast<size_t>(abbrevId - 4);
            if (idx >= curAbbrevs.size())
                break;
            const auto& ab = curAbbrevs[idx];
            uint64_t recCode = 0;
            uint64_t arg0 = 0;
            size_t fieldIdx = 0;
            for (const auto& op : ab)
            {
                if (op.kind == 3) // Array
                {
                    const uint64_t n = r.ReadVbr(6);
                    if (n > 65536)
                        return out;
                    for (uint64_t j = 0; j < n && !r.Eof(); j++)
                    {
                        const uint64_t v = readScalarOp(op.elemKind, op.elemData);
                        if (fieldIdx == 0)
                            recCode = v;
                        else if (fieldIdx == 1)
                            arg0 = v;
                        fieldIdx++;
                    }
                }
                else if (op.kind == 5) // Blob
                {
                    const uint64_t n = r.ReadVbr(6);
                    r.Align32();
                    r.SkipBits(static_cast<size_t>(n) * 8u);
                    r.Align32();
                    fieldIdx++;
                }
                else
                {
                    const uint64_t v = readScalarOp(op.kind, op.data);
                    if (fieldIdx == 0)
                        recCode = v;
                    else if (fieldIdx == 1)
                        arg0 = v;
                    fieldIdx++;
                }
            }
            if (curBlock == 11 && recCode == 4 && fieldIdx >= 2)
            {
                const int64_t sv =
                    (arg0 & 1ull) ? -static_cast<int64_t>(arg0 >> 1) : static_cast<int64_t>(arg0 >> 1);
                RecordScannedIntConstant(sv, out);
            }
            else if (curBlock == 11 && recCode == 6 && fieldIdx >= 2)
            {
                RecordScannedFloatConstant(static_cast<uint32_t>(arg0), out);
            }
        }
    }

    out.parsedOk = true;
    return out;
}

} // namespace detail

// Fallback ScratchBuffer row stride from full output resolution when DXIL bytecode
// metadata wasn't captured yet (matches AMD's 3 exact FSR 4 resolution buckets).
inline uint32_t InferScratchRowStrideForResolution(uint32_t outW, uint32_t outH)
{
    if (outW <= 1920u && outH <= 1080u)
        return 15392u; // (960 + 2) * 16
    if (outW <= 3840u && outH <= 2160u)
        return 30752u; // (1920 + 2) * 16
    return 61472u;     // (3840 + 2) * 16
}

// Inspect DXBC/DXIL compute shader bytecode and classify it for FSR 4 ANE interception.
inline ShaderInspection InspectShaderBytecode(const void* bytecode, size_t sizeBytes)
{
    ShaderInspection info {};
    if (bytecode == nullptr || sizeBytes < 16)
        return info;

    const auto* bytes = static_cast<const uint8_t*>(bytecode);

    // 1. Real AMD FSR 4 DLL shader names (both amd_fidelityfx_upscaler_dx12.dll 4.1.2
    //    and amdxcffx64.dll 4.1.0): fsr4_model_v07_fp8_no_scale_{prepass,pass0_post,pass1..12,pass1..12_post,postpass}
    if (detail::ExtractFsr4ModelName(bytes, sizeBytes, info.matchedName, sizeof(info.matchedName)))
    {
        info.isRealFsr4Model = true;
        const std::string_view name(info.matchedName);

        if (name.ends_with("_prepass"))
        {
            info.kind = Fsr4ShaderKind::Prepass;
            info.role = MlPassRole::NonMl;
        }
        else if (name.ends_with("_pass0_post"))
        {
            info.kind = Fsr4ShaderKind::Pass0Post;
            info.role = MlPassRole::NonMl;
        }
        else if (name.ends_with("_postpass"))
        {
            info.kind = Fsr4ShaderKind::Postpass;
            info.role = MlPassRole::NonMl;
        }
        else
        {
            // Match `_pass<N>` or `_pass<N>_post`
            const size_t pos = name.rfind("_pass");
            if (pos != std::string_view::npos)
            {
                size_t p = pos + 5;
                uint32_t passNum = 0;
                bool hasDigit = false;
                while (p < name.size() && name[p] >= '0' && name[p] <= '9')
                {
                    hasDigit = true;
                    passNum = passNum * 10u + static_cast<uint32_t>(name[p] - '0');
                    p++;
                }
                const std::string_view tail = name.substr(p);
                if (hasDigit && passNum >= 1u && (tail.empty() || tail == "_post"))
                {
                    info.passIndex = passNum;
                    info.isPost = (tail == "_post");
                    info.kind = info.isPost ? Fsr4ShaderKind::MlPassPost : Fsr4ShaderKind::MlPass;
                    info.role = (passNum >= 4u && passNum <= 9u) ? MlPassRole::MlScale2Up : MlPassRole::MlScale1;
                }
            }
        }

        const bool nameHasLite = (name.find("_lite_") != std::string_view::npos);
        const bool nameHasInt8 = (name.find("_int8_") != std::string_view::npos);
        const bool nameHasFp16 = (name.find("_fp16_") != std::string_view::npos);
        const bool nameHasFp8 = (name.find("_fp8_") != std::string_view::npos);
        if (nameHasLite)
            info.isLiteModel = true;

        // Extract exact ScratchBuffer (stride, in_offset, out_offset, elem_fmt) from DXBC/DXIL
        // for the boundary GPU shaders (prepass, pass0_post, postpass).
        if (info.kind == Fsr4ShaderKind::Prepass || info.kind == Fsr4ShaderKind::Pass0Post ||
            info.kind == Fsr4ShaderKind::Postpass)
        {
            const auto scan = detail::ScanDxbcConstants(bytes, sizeBytes);
            if (scan.parsedOk)
            {
                info.scratchRowStride = scan.stride;
                info.usesAmdExt = scan.hasAmdExtSpace;
                if (info.kind == Fsr4ShaderKind::Postpass)
                {
                    // Validate that any detected non-zero out_offset matches the detected bucket stride
                    if ((scan.stride == 15392u && scan.altOutOffset == 16684928ull) ||
                        (scan.stride == 30752u && scan.altOutOffset == 66547328ull) ||
                        (scan.stride == 61472u && scan.altOutOffset == 265804928ull))
                    {
                        info.scratchOutOffset = scan.altOutOffset;
                        // In AMD FSR 4.1.x, non-zero postpass ScratchBuffer offset uniquely
                        // identifies the 2-scale INT8_Lite model.
                        info.isLiteModel = true;
                    }
                    else
                    {
                        info.scratchOutOffset = 0ull;
                    }
                }
            }

            // Determine ScratchBuffer element format without blindly falling back to INT8
            // when a prepass/postpass shader omits AMD extension register space:
            //   1. Explicit _int8_ / _fp16_ tag in symbol name
            //   2. DXIL AMD extension space -> FP8_E4M3FN
            //   3. DXIL INT8 quantization constants (64.0f prepass / 0.0625f|16.0f postpass) -> INT8
            //   4. Symbol tag _fp8_ -> FP8_E4M3FN
            if (info.kind == Fsr4ShaderKind::Prepass || info.kind == Fsr4ShaderKind::Postpass)
            {
                if (nameHasInt8)
                {
                    info.scratchElemFmt = kScratchFmtInt8;
                    info.hasExplicitElemFmt = true;
                }
                else if (nameHasFp16)
                {
                    info.scratchElemFmt = kScratchFmtFp16;
                    info.hasExplicitElemFmt = true;
                }
                else if (scan.parsedOk)
                {
                    if (scan.hasAmdExtSpace)
                    {
                        info.scratchElemFmt = kScratchFmtFp8E4m3fn;
                        info.hasExplicitElemFmt = true;
                    }
                    else if ((info.kind == Fsr4ShaderKind::Prepass && scan.hasInt8PrepassScale) ||
                             (info.kind == Fsr4ShaderKind::Postpass && scan.hasInt8PostpassScale))
                    {
                        info.scratchElemFmt = kScratchFmtInt8;
                        info.hasExplicitElemFmt = true;
                    }
                    else if (nameHasFp8)
                    {
                        info.scratchElemFmt = kScratchFmtFp8E4m3fn;
                        info.hasExplicitElemFmt = true;
                    }
                }
                else if (nameHasFp8)
                {
                    info.scratchElemFmt = kScratchFmtFp8E4m3fn;
                    info.hasExplicitElemFmt = true;
                }
            }
        }
        return info;
    }

    // 2. Backwards-compatible legacy matchers for synthetic tests / older ML2Code bytecode
    const bool isLegacyMl = detail::BytesContainAscii(bytes, sizeBytes, "ml2code") ||
                            detail::BytesContainAscii(bytes, sizeBytes, "ConvNeXt") ||
                            detail::BytesContainAscii(bytes, sizeBytes, "FasterNet") ||
                            detail::BytesContainAscii(bytes, sizeBytes, "DownscaleStrided") ||
                            detail::BytesContainAscii(bytes, sizeBytes, "UpscaleConvTranspose") ||
                            detail::BytesContainAscii(bytes, sizeBytes, "dot4add_i8packed");
    if (!isLegacyMl)
        return info;

    const bool isDeepScale = detail::BytesContainAscii(bytes, sizeBytes, "encoder2") ||
                             detail::BytesContainAscii(bytes, sizeBytes, "encoder3") ||
                             detail::BytesContainAscii(bytes, sizeBytes, "bottleneck") ||
                             detail::BytesContainAscii(bytes, sizeBytes, "decoder2") ||
                             detail::BytesContainAscii(bytes, sizeBytes, "decoder3");
    info.kind = isDeepScale ? Fsr4ShaderKind::LegacyMlScale2Up : Fsr4ShaderKind::LegacyMlScale1;
    info.role = isDeepScale ? MlPassRole::MlScale2Up : MlPassRole::MlScale1;
    return info;
}

} // namespace fsr4_ane
