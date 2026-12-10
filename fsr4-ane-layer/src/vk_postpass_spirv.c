/* SPDX-License-Identifier: MIT
 *
 * Pure-C SPIR-V ML-bypass patcher for AMD FSR 4.1 3-scale INT8 postpass shaders (v2).
 *
 * Replaces all 960 OpSDot instructions AND the 32 head activation chains
 * (36 Exp2 + 32 FDiv + 36 FMul + 36 FAdd/FSub + 32 ConvertSToF) with:
 *   - One 32-byte (2 uvec4) coalesced BDA head load injected inside the in-bounds
 *     dominating block (skipping OOB edge threads, halving DRAM traffic vs v1).
 *   - Sunk per-subpixel UnpackUnorm4x8 unpacks emitted right at each subpixel's
 *     first rec / recon use (cutting peak live head registers from 32 FP32 -> 6 u32).
 *   - Dead-constant pruning to strip ~1,080 unused INT8 weight OpConstants.
 */

#include "vk_postpass_spirv.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* SPIR-V constants and opcodes used by the patcher */
#define SPV_MAGIC                           0x07230203U

#define SPV_OP_NOP                          0U
#define SPV_OP_SOURCE_CONTINUED             2U
#define SPV_OP_SOURCE                       3U
#define SPV_OP_SOURCE_EXTENSION             4U
#define SPV_OP_NAME                         5U
#define SPV_OP_MEMBER_NAME                  6U
#define SPV_OP_STRING                       7U
#define SPV_OP_LINE                         8U
#define SPV_OP_EXTENSION                    10U
#define SPV_OP_EXT_INST_IMPORT              11U
#define SPV_OP_EXT_INST                     12U
#define SPV_OP_MEMORY_MODEL                 14U
#define SPV_OP_ENTRY_POINT                  15U
#define SPV_OP_EXECUTION_MODE               16U
#define SPV_OP_CAPABILITY                   17U
#define SPV_OP_TYPE_INT                     21U
#define SPV_OP_TYPE_FLOAT                   22U
#define SPV_OP_TYPE_VECTOR                  23U
#define SPV_OP_TYPE_ARRAY                   28U
#define SPV_OP_TYPE_STRUCT                  30U
#define SPV_OP_TYPE_POINTER                 32U
#define SPV_OP_CONSTANT_TRUE                41U
#define SPV_OP_CONSTANT_FALSE               42U
#define SPV_OP_CONSTANT                     43U
#define SPV_OP_CONSTANT_COMPOSITE           44U
#define SPV_OP_CONSTANT_NULL                46U
#define SPV_OP_SPEC_CONSTANT_COMPOSITE      51U
#define SPV_OP_SPEC_CONSTANT_OP             52U
#define SPV_OP_FUNCTION                     54U
#define SPV_OP_FUNCTION_PARAMETER           55U
#define SPV_OP_FUNCTION_END                 56U
#define SPV_OP_FUNCTION_CALL                57U
#define SPV_OP_VARIABLE                     59U
#define SPV_OP_LOAD                         61U
#define SPV_OP_STORE                        62U
#define SPV_OP_COPY_MEMORY                  63U
#define SPV_OP_COPY_MEMORY_SIZED            64U
#define SPV_OP_ACCESS_CHAIN                 65U
#define SPV_OP_IN_BOUNDS_ACCESS_CHAIN       66U
#define SPV_OP_DECORATE                     71U
#define SPV_OP_MEMBER_DECORATE              72U
#define SPV_OP_DECORATION_GROUP             73U
#define SPV_OP_GROUP_DECORATE               74U
#define SPV_OP_GROUP_MEMBER_DECORATE        75U
#define SPV_OP_COMPOSITE_CONSTRUCT          80U
#define SPV_OP_COMPOSITE_EXTRACT            81U
#define SPV_OP_IMAGE_WRITE                  99U
#define SPV_OP_CONVERT_STOF                 111U
#define SPV_OP_UCONVERT                     113U
#define SPV_OP_CONVERT_UTOPTR               120U
#define SPV_OP_IADD                         128U
#define SPV_OP_FADD                         129U
#define SPV_OP_FSUB                         131U
#define SPV_OP_IMUL                         132U
#define SPV_OP_FMUL                         133U
#define SPV_OP_FDIV                         136U
#define SPV_OP_SHIFT_LEFT_LOGICAL           196U
#define SPV_OP_CONTROL_BARRIER              224U
#define SPV_OP_MEMORY_BARRIER               225U
#define SPV_OP_ATOMIC_STORE                 228U
#define SPV_OP_ATOMIC_EXCHANGE              229U
#define SPV_OP_ATOMIC_COMPARE_EXCHANGE      230U
#define SPV_OP_ATOMIC_IINCREMENT            232U
#define SPV_OP_ATOMIC_IDECREMENT            233U
#define SPV_OP_ATOMIC_IADD                  234U
#define SPV_OP_ATOMIC_ISUB                  235U
#define SPV_OP_ATOMIC_SMIN                  236U
#define SPV_OP_ATOMIC_UMIN                  237U
#define SPV_OP_ATOMIC_SMAX                  238U
#define SPV_OP_ATOMIC_UMAX                  239U
#define SPV_OP_ATOMIC_AND                   240U
#define SPV_OP_ATOMIC_OR                    241U
#define SPV_OP_ATOMIC_XOR                   242U
#define SPV_OP_PHI                          245U
#define SPV_OP_LOOP_MERGE                   246U
#define SPV_OP_SELECTION_MERGE              247U
#define SPV_OP_LABEL                        248U
#define SPV_OP_BRANCH                       249U
#define SPV_OP_BRANCH_CONDITIONAL           250U
#define SPV_OP_SWITCH                       251U
#define SPV_OP_KILL                         252U
#define SPV_OP_RETURN                       253U
#define SPV_OP_RETURN_VALUE                 254U
#define SPV_OP_UNREACHABLE                  255U
#define SPV_OP_MODULE_PROCESSED             330U
#define SPV_OP_EXECUTION_MODE_ID            331U
#define SPV_OP_DECORATE_ID                  332U
#define SPV_OP_SDOT                         4450U
#define SPV_OP_TERMINATE_INVOCATION         4416U
#define SPV_OP_DECORATE_STRING              5632U
#define SPV_OP_MEMBER_DECORATE_STRING       5633U

/* Capabilities */
#define SPV_CAP_INT64                       11U
#define SPV_CAP_PHYS_STORAGE_BUF_ADDR       5347U
#define SPV_CAP_DOT_PRODUCT_INPUT_ALL       6016U
#define SPV_CAP_DOT_PRODUCT_INPUT_4X8       6017U
#define SPV_CAP_DOT_PRODUCT_INPUT_4X8_PACK  6018U
#define SPV_CAP_DOT_PRODUCT                 6019U

/* Addressing / Storage / Execution / Decoration / Memory */
#define SPV_ADDR_LOGICAL                    0U
#define SPV_ADDR_PHYSICAL_STORAGE_BUFFER64  5348U
#define SPV_STORAGE_PHYSICAL_STORAGE_BUF    5349U
#define SPV_EXEC_MODE_LOCAL_SIZE            17U
#define SPV_DEC_BLOCK                       2U
#define SPV_DEC_OFFSET                      35U
#define SPV_MEM_ACCESS_ALIGNED              2U

/* GLSL.std.450 opcodes */
#define GLSL_STD_450_EXP2                   29U
#define GLSL_STD_450_UMIN                   38U
#define GLSL_STD_450_UNPACK_UNORM_4X8       64U

/* Exact FSR 4.1 3-scale INT8 postpass constants */
#define FSR4_3SCALE_SDOT_COUNT              960U
#define FSR4_HEAD_LOG2E_DIV_2048_F32        0.000704440929F
#define FSR4_RHO_SCALE_F32_BITS             0x40008102U /* 255.0F / 127.0F */
#define FSR4_NEG_ONE_F32_BITS               0xBF800000U /* -1.0F */
#define FSR4_TWO_F32_BITS                   0x40000000U /*  2.0F */

typedef struct SpvInst {
    uint32_t *words;
    uint32_t  len;
    uint16_t  op;
    bool      alive;
} SpvInst;

typedef struct SpvInstList {
    SpvInst *items;
    size_t   count;
    size_t   cap;
} SpvInstList;

static float u32_to_f32(uint32_t u)
{
    float f = 0.0F;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static bool spv_str_eq(const uint32_t *w, uint32_t word_len, const char *lit)
{
    size_t lit_len = strlen(lit);
    size_t max_bytes = (size_t)word_len * 4U;
    if (lit_len >= max_bytes) {
        return false;
    }
    const char *s = (const char *)w;
    if (memcmp(s, lit, lit_len) != 0) {
        return false;
    }
    return s[lit_len] == '\0';
}

static bool is_lite_alt_offset(uint32_t v)
{
    return v == 16684928U || v == 66547328U || v == 265804928U;
}

static bool is_valid_scratch_stride(uint32_t v)
{
    return v == 15392U || v == 30752U || v == 61472U;
}

/* Returns result ID operand index (1 or 2) if instruction produces an SSA result ID, else 0. */
static uint32_t spv_result_id_operand(uint16_t op, uint32_t len)
{
    switch (op) {
    case SPV_OP_NOP:
    case SPV_OP_SOURCE_CONTINUED:
    case SPV_OP_SOURCE:
    case SPV_OP_SOURCE_EXTENSION:
    case SPV_OP_NAME:
    case SPV_OP_MEMBER_NAME:
    case SPV_OP_LINE:
    case SPV_OP_EXTENSION:
    case SPV_OP_MEMORY_MODEL:
    case SPV_OP_ENTRY_POINT:
    case SPV_OP_EXECUTION_MODE:
    case SPV_OP_EXECUTION_MODE_ID:
    case SPV_OP_CAPABILITY:
    case SPV_OP_FUNCTION_END:
    case SPV_OP_STORE:
    case SPV_OP_COPY_MEMORY:
    case SPV_OP_COPY_MEMORY_SIZED:
    case SPV_OP_DECORATE:
    case SPV_OP_MEMBER_DECORATE:
    case SPV_OP_GROUP_DECORATE:
    case SPV_OP_GROUP_MEMBER_DECORATE:
    case SPV_OP_DECORATE_ID:
    case SPV_OP_DECORATE_STRING:
    case SPV_OP_MEMBER_DECORATE_STRING:
    case SPV_OP_IMAGE_WRITE:
    case SPV_OP_CONTROL_BARRIER:
    case SPV_OP_MEMORY_BARRIER:
    case SPV_OP_ATOMIC_STORE:
    case SPV_OP_LOOP_MERGE:
    case SPV_OP_SELECTION_MERGE:
    case SPV_OP_BRANCH:
    case SPV_OP_BRANCH_CONDITIONAL:
    case SPV_OP_SWITCH:
    case SPV_OP_KILL:
    case SPV_OP_RETURN:
    case SPV_OP_RETURN_VALUE:
    case SPV_OP_UNREACHABLE:
    case SPV_OP_TERMINATE_INVOCATION:
    case SPV_OP_MODULE_PROCESSED:
    case 9U:   /* OpNoLine */
    case 256U: /* OpLifetimeStart */
    case 257U: /* OpLifetimeStop */
        return 0U;

    case SPV_OP_STRING:
    case SPV_OP_EXT_INST_IMPORT:
    case SPV_OP_LABEL:
    case SPV_OP_DECORATION_GROUP:
    case 19U: /* OpTypeVoid */
    case 20U: /* OpTypeBool */
    case SPV_OP_TYPE_INT:
    case SPV_OP_TYPE_FLOAT:
    case SPV_OP_TYPE_VECTOR:
    case 24U: /* OpTypeMatrix */
    case 25U: /* OpTypeImage */
    case 26U: /* OpTypeSampler */
    case 27U: /* OpTypeSampledImage */
    case SPV_OP_TYPE_ARRAY:
    case 29U: /* OpTypeRuntimeArray */
    case SPV_OP_TYPE_STRUCT:
    case 31U: /* OpTypeOpaque */
    case SPV_OP_TYPE_POINTER:
    case 33U: /* OpTypeFunction */
    case 39U: /* OpTypeForwardPointer */
        return (len >= 2U) ? 1U : 0U;

    default:
        return (len >= 3U) ? 2U : 0U;
    }
}

/* Returns true if instruction has side effects or control-flow role and must be a DCE root. */
static bool spv_is_dce_root(uint16_t op)
{
    switch (op) {
    case SPV_OP_FUNCTION:
    case SPV_OP_FUNCTION_PARAMETER:
    case SPV_OP_FUNCTION_END:
    case SPV_OP_FUNCTION_CALL:
    case SPV_OP_VARIABLE:
    case SPV_OP_STORE:
    case SPV_OP_COPY_MEMORY:
    case SPV_OP_COPY_MEMORY_SIZED:
    case SPV_OP_IMAGE_WRITE:
    case SPV_OP_CONTROL_BARRIER:
    case SPV_OP_MEMORY_BARRIER:
    case SPV_OP_ATOMIC_STORE:
    case SPV_OP_ATOMIC_EXCHANGE:
    case SPV_OP_ATOMIC_COMPARE_EXCHANGE:
    case SPV_OP_ATOMIC_IINCREMENT:
    case SPV_OP_ATOMIC_IDECREMENT:
    case SPV_OP_ATOMIC_IADD:
    case SPV_OP_ATOMIC_ISUB:
    case SPV_OP_ATOMIC_SMIN:
    case SPV_OP_ATOMIC_UMIN:
    case SPV_OP_ATOMIC_SMAX:
    case SPV_OP_ATOMIC_UMAX:
    case SPV_OP_ATOMIC_AND:
    case SPV_OP_ATOMIC_OR:
    case SPV_OP_ATOMIC_XOR:
    case SPV_OP_LOOP_MERGE:
    case SPV_OP_SELECTION_MERGE:
    case SPV_OP_LABEL:
    case SPV_OP_BRANCH:
    case SPV_OP_BRANCH_CONDITIONAL:
    case SPV_OP_SWITCH:
    case SPV_OP_KILL:
    case SPV_OP_RETURN:
    case SPV_OP_RETURN_VALUE:
    case SPV_OP_UNREACHABLE:
    case SPV_OP_TERMINATE_INVOCATION:
    case SPV_OP_LINE:
    case 9U: /* OpNoLine */
        return true;
    default:
        return false;
    }
}

/* Marks operand IDs consumed by a function-body instruction for backward DCE and use-def analysis. */
static void spv_collect_used_ids(const SpvInst *inst, uint32_t bound, uint32_t *out_ids, uint32_t *out_n)
{
    uint32_t n = 0U;
    uint32_t start = 1U;
    uint32_t end = inst->len;
    uint32_t rid_op = spv_result_id_operand(inst->op, inst->len);

    if (inst->op == SPV_OP_LABEL || inst->op == SPV_OP_FUNCTION_END ||
        inst->op == SPV_OP_FUNCTION || inst->op == SPV_OP_FUNCTION_PARAMETER ||
        inst->op == SPV_OP_VARIABLE || inst->op == SPV_OP_LOOP_MERGE ||
        inst->op == SPV_OP_SELECTION_MERGE || inst->op == SPV_OP_BRANCH ||
        inst->op == SPV_OP_RETURN || inst->op == SPV_OP_KILL ||
        inst->op == SPV_OP_UNREACHABLE || inst->op == SPV_OP_TERMINATE_INVOCATION ||
        inst->op == SPV_OP_LINE || inst->op == 9U) {
        *out_n = 0U;
        return;
    }

    if (inst->op == SPV_OP_BRANCH_CONDITIONAL) {
        if (inst->len >= 2U && inst->words[1] < bound) {
            out_ids[n++] = inst->words[1];
        }
        *out_n = n;
        return;
    }

    if (inst->op == SPV_OP_SWITCH) {
        if (inst->len >= 2U && inst->words[1] < bound) {
            out_ids[n++] = inst->words[1];
        }
        *out_n = n;
        return;
    }

    if (inst->op == SPV_OP_PHI) {
        for (uint32_t k = 3U; k + 1U < inst->len; k += 2U) {
            if (inst->words[k] < bound) {
                out_ids[n++] = inst->words[k];
            }
        }
        *out_n = n;
        return;
    }

    if (inst->op == SPV_OP_EXT_INST) {
        start = 5U;
    } else if (inst->op == SPV_OP_COMPOSITE_EXTRACT) {
        if (inst->len >= 4U && inst->words[3] < bound) {
            out_ids[n++] = inst->words[3];
        }
        *out_n = n;
        return;
    } else if (inst->op == 82U /* OpCompositeInsert */) {
        if (inst->len >= 5U) {
            if (inst->words[3] < bound) out_ids[n++] = inst->words[3];
            if (inst->words[4] < bound) out_ids[n++] = inst->words[4];
        }
        *out_n = n;
        return;
    } else if (inst->op == 79U /* OpVectorShuffle */) {
        if (inst->len >= 5U) {
            if (inst->words[3] < bound) out_ids[n++] = inst->words[3];
            if (inst->words[4] < bound) out_ids[n++] = inst->words[4];
        }
        *out_n = n;
        return;
    } else if (inst->op == SPV_OP_LOAD) {
        if (inst->len >= 4U && inst->words[3] < bound) {
            out_ids[n++] = inst->words[3];
        }
        *out_n = n;
        return;
    } else if (inst->op == SPV_OP_STORE) {
        if (inst->len >= 3U) {
            if (inst->words[1] < bound) out_ids[n++] = inst->words[1];
            if (inst->words[2] < bound) out_ids[n++] = inst->words[2];
        }
        *out_n = n;
        return;
    } else if (inst->op == SPV_OP_IMAGE_WRITE) {
        if (inst->len >= 4U) {
            if (inst->words[1] < bound) out_ids[n++] = inst->words[1];
            if (inst->words[2] < bound) out_ids[n++] = inst->words[2];
            if (inst->words[3] < bound) out_ids[n++] = inst->words[3];
        }
        if (inst->len >= 6U) {
            for (uint32_t k = 5U; k < inst->len; ++k) {
                if (inst->words[k] < bound) out_ids[n++] = inst->words[k];
            }
        }
        *out_n = n;
        return;
    } else if (inst->op == 87U /* OpImageSampleImplicitLod */ ||
               inst->op == 88U /* OpImageSampleExplicitLod */ ||
               inst->op == 95U /* OpImageFetch */ ||
               inst->op == 96U /* OpImageGather */ ||
               inst->op == 98U /* OpImageRead */) {
        if (inst->len >= 5U) {
            if (inst->words[3] < bound) out_ids[n++] = inst->words[3];
            if (inst->words[4] < bound) out_ids[n++] = inst->words[4];
        }
        for (uint32_t k = 6U; k < inst->len; ++k) {
            if (inst->words[k] < bound) out_ids[n++] = inst->words[k];
        }
        *out_n = n;
        return;
    } else if (inst->op == SPV_OP_SDOT) {
        if (inst->len >= 5U) {
            if (inst->words[3] < bound) out_ids[n++] = inst->words[3];
            if (inst->words[4] < bound) out_ids[n++] = inst->words[4];
        }
        *out_n = n;
        return;
    } else if (rid_op == 2U) {
        start = 3U;
    } else if (rid_op == 1U) {
        start = 2U;
    }

    for (uint32_t k = start; k < end; ++k) {
        if (inst->words[k] < bound) {
            out_ids[n++] = inst->words[k];
        }
    }
    *out_n = n;
}

bool fsr4_postpass_spirv_is_candidate(const uint32_t *words, size_t word_count)
{
    if (!words || word_count < 5U || words[0] != SPV_MAGIC) {
        return false;
    }
    uint32_t bound = words[3];
    if (bound == 0U || bound > (1U << 24)) {
        return false;
    }

    bool has_valid_addr_model = false;
    bool has_local_256 = false;
    bool has_glsl450 = false;
    bool has_scale_pos = false;
    bool has_scale_neg = false;
    bool has_lite_alt = false;
    bool has_valid_stride = false;
    uint32_t n_sdot = 0U;
    uint32_t f32_type = 0U;
    uint32_t u32_type = 0U;
    uint32_t i32_type = 0U;

    size_t pos = 5U;
    while (pos < word_count) {
        uint32_t hdr = words[pos];
        uint16_t op = (uint16_t)(hdr & 0xFFFFU);
        uint32_t len = hdr >> 16U;
        if (len == 0U || pos + len > word_count) {
            return false;
        }
        const uint32_t *w = &words[pos];
        switch (op) {
        case SPV_OP_MEMORY_MODEL:
            if (len >= 3U &&
                (w[1] == SPV_ADDR_PHYSICAL_STORAGE_BUFFER64 || w[1] == SPV_ADDR_LOGICAL)) {
                has_valid_addr_model = true;
            }
            break;
        case SPV_OP_EXECUTION_MODE:
            if (len >= 6U && w[2] == SPV_EXEC_MODE_LOCAL_SIZE &&
                w[3] == 256U && w[4] == 1U && w[5] == 1U) {
                has_local_256 = true;
            }
            break;
        case SPV_OP_EXT_INST_IMPORT:
            if (len >= 3U && spv_str_eq(&w[2], len - 2U, "GLSL.std.450")) {
                has_glsl450 = true;
            }
            break;
        case SPV_OP_TYPE_FLOAT:
            if (len >= 3U && w[2] == 32U) {
                f32_type = w[1];
            }
            break;
        case SPV_OP_TYPE_INT:
            if (len >= 4U && w[2] == 32U) {
                if (w[3] == 0U) {
                    u32_type = w[1];
                } else if (w[3] == 1U) {
                    i32_type = w[1];
                }
            }
            break;
        case SPV_OP_CONSTANT:
            if (len == 4U) {
                if (f32_type != 0U && w[1] == f32_type) {
                    float v = u32_to_f32(w[3]);
                    if (fabsf(v - FSR4_HEAD_LOG2E_DIV_2048_F32) < 1.0e-7F) {
                        has_scale_pos = true;
                    } else if (fabsf(v + FSR4_HEAD_LOG2E_DIV_2048_F32) < 1.0e-7F) {
                        has_scale_neg = true;
                    }
                } else if ((u32_type != 0U && w[1] == u32_type) ||
                           (i32_type != 0U && w[1] == i32_type)) {
                    if (is_lite_alt_offset(w[3])) {
                        has_lite_alt = true;
                    }
                    if (is_valid_scratch_stride(w[3])) {
                        has_valid_stride = true;
                    }
                }
            }
            break;
        case SPV_OP_SDOT:
            n_sdot++;
            break;
        default:
            break;
        }
        pos += len;
    }

    return has_valid_addr_model && has_local_256 && has_glsl450 &&
           has_scale_pos && has_scale_neg &&
           !has_lite_alt && has_valid_stride &&
           n_sdot == FSR4_3SCALE_SDOT_COUNT;
}

static bool inst_list_push(SpvInstList *list, const uint32_t *words, uint32_t len)
{
    if (list->count == list->cap) {
        size_t new_cap = (list->cap == 0U) ? 256U : (list->cap * 2U);
        SpvInst *ni = (SpvInst *)realloc(list->items, new_cap * sizeof(SpvInst));
        if (!ni) {
            return false;
        }
        list->items = ni;
        list->cap = new_cap;
    }
    uint32_t *copy = (uint32_t *)malloc((size_t)len * sizeof(uint32_t));
    if (!copy) {
        return false;
    }
    memcpy(copy, words, (size_t)len * sizeof(uint32_t));
    list->items[list->count].words = copy;
    list->items[list->count].len = len;
    list->items[list->count].op = (uint16_t)(words[0] & 0xFFFFU);
    list->items[list->count].alive = true;
    list->count++;
    return true;
}

static void inst_list_free(SpvInstList *list)
{
    if (!list) {
        return;
    }
    for (size_t i = 0; i < list->count; ++i) {
        free(list->items[i].words);
    }
    free(list->items);
    list->items = NULL;
    list->count = 0U;
    list->cap = 0U;
}

static bool emit_w(SpvInstList *list, uint16_t op, const uint32_t *ops, uint32_t n_ops)
{
    uint32_t buf[16];
    uint32_t len = 1U + n_ops;
    if (len > 16U) {
        return false;
    }
    buf[0] = (len << 16U) | (uint32_t)op;
    for (uint32_t i = 0; i < n_ops; ++i) {
        buf[1U + i] = ops[i];
    }
    return inst_list_push(list, buf, len);
}

static bool is_dot_product_cap(uint32_t cap)
{
    return cap == SPV_CAP_DOT_PRODUCT ||
           cap == SPV_CAP_DOT_PRODUCT_INPUT_ALL ||
           cap == SPV_CAP_DOT_PRODUCT_INPUT_4X8 ||
           cap == SPV_CAP_DOT_PRODUCT_INPUT_4X8_PACK;
}

static bool is_prunable_const_op(uint16_t op)
{
    return op == SPV_OP_CONSTANT ||
           op == SPV_OP_CONSTANT_COMPOSITE ||
           op == SPV_OP_CONSTANT_NULL;
}

/* Trace px = s1_x << 1 (or s1_x * 2 or s1_x + s1_x) back to s1_x. */
static uint32_t trace_half_coord(
    const SpvInst *insts,
    const int32_t *def_idx,
    uint32_t bound,
    const uint32_t *u32_const_val,
    const uint8_t *is_u32_const,
    uint32_t px_id)
{
    if (px_id >= bound || def_idx[px_id] < 0) {
        return 0U;
    }
    const SpvInst *in = &insts[(size_t)def_idx[px_id]];
    if (in->op == SPV_OP_SHIFT_LEFT_LOGICAL && in->len == 5U) {
        uint32_t sh = in->words[4];
        if (sh < bound && is_u32_const[sh] && u32_const_val[sh] == 1U) {
            return in->words[3];
        }
    } else if (in->op == SPV_OP_IMUL && in->len == 5U) {
        uint32_t a = in->words[3];
        uint32_t b = in->words[4];
        if (b < bound && is_u32_const[b] && u32_const_val[b] == 2U) {
            return a;
        }
        if (a < bound && is_u32_const[a] && u32_const_val[a] == 2U) {
            return b;
        }
    } else if (in->op == SPV_OP_IADD && in->len == 5U) {
        if (in->words[3] == in->words[4]) {
            return in->words[3];
        }
    }
    return 0U;
}

/* O(V + E) dominance test: block `dom_b` dominates all `targets[0..nt-1]` iff
 * none of `targets` (except `dom_b` itself) is reachable from entry block 0
 * when `dom_b` is removed from the CFG. */
static bool cfg_blk_dominates_all(
    uint32_t n_blks,
    const int32_t *edge_head,
    const uint32_t *edge_to,
    const int32_t *edge_next,
    uint32_t dom_b,
    const uint32_t *targets,
    uint32_t nt)
{
    if (dom_b >= n_blks) {
        return false;
    }
    if (dom_b == 0U) {
        return true;
    }
    uint8_t *vis = (uint8_t *)calloc(n_blks, sizeof(uint8_t));
    uint32_t *q = (uint32_t *)malloc((size_t)n_blks * sizeof(uint32_t));
    if (!vis || !q) {
        free(vis);
        free(q);
        return false;
    }

    vis[dom_b] = 1U;
    uint32_t qh = 0U;
    uint32_t qt = 0U;
    vis[0] = 1U;
    q[qt++] = 0U;

    while (qh < qt) {
        uint32_t u = q[qh++];
        for (int32_t e = edge_head[u]; e >= 0; e = edge_next[e]) {
            uint32_t v = edge_to[e];
            if (v < n_blks && !vis[v]) {
                vis[v] = 1U;
                q[qt++] = v;
            }
        }
    }

    bool ok = true;
    for (uint32_t i = 0U; i < nt; ++i) {
        uint32_t t = targets[i];
        if (t >= n_blks || (t != dom_b && vis[t])) {
            ok = false;
            break;
        }
    }

    free(vis);
    free(q);
    return ok;
}

static bool mark_list_consts(
    const SpvInstList *list,
    uint32_t bound,
    const uint8_t *is_const_id,
    uint8_t *const_live,
    uint32_t *op_scratch)
{
    for (size_t i = 0U; i < list->count; ++i) {
        const SpvInst *in = &list->items[i];
        if (!in->alive) {
            continue;
        }
        uint32_t n_used = 0U;
        spv_collect_used_ids(in, bound, op_scratch, &n_used);
        for (uint32_t k = 0U; k < n_used; ++k) {
            uint32_t uid = op_scratch[k];
            if (uid < bound && is_const_id[uid]) {
                const_live[uid] = 1U;
            }
        }
    }
    return true;
}

bool fsr4_postpass_spirv_patch(
    const uint32_t *in_words,
    size_t in_word_count,
    uint64_t meta_bda,
    uint32_t **out_words,
    size_t *out_word_count,
    Fsr4PostpassPatchStats *out_stats)
{
    if (!in_words || in_word_count < 5U || meta_bda == 0ULL || !out_words || !out_word_count) {
        return false;
    }
    if (!fsr4_postpass_spirv_is_candidate(in_words, in_word_count)) {
        return false;
    }

    uint32_t bound = in_words[3];
    if (bound == 0U || bound > (1U << 24)) {
        return false;
    }

    bool ok = false;
    SpvInstList orig = {0};
    SpvInstList new_caps = {0};
    SpvInstList new_exts = {0};
    SpvInstList new_decs = {0};
    SpvInstList new_types = {0};
    SpvInstList injected_load = {0};
    SpvInstList injected_rec[4] = {{0}, {0}, {0}, {0}};
    SpvInstList injected_recon[4] = {{0}, {0}, {0}, {0}};
    SpvInstList out_insts = {0};

    int32_t *def_idx = NULL;
    uint32_t *u32_const_val = NULL;
    uint8_t *is_u32_const = NULL;
    float *f32_const_val = NULL;
    uint8_t *is_f32_const = NULL;
    uint8_t *is_const_id = NULL;
    uint8_t *const_live = NULL;
    uint8_t *used_by_pos = NULL;
    uint8_t *used_by_neg = NULL;
    uint32_t *use_cnt = NULL;
    int32_t *use_idx0 = NULL;
    int32_t *use_idx1 = NULL;
    uint8_t *is_head_fdiv = NULL;
    uint8_t *id_in_func = NULL;
    uint8_t *id_alive = NULL;
    int32_t *inst_blk = NULL;
    int32_t *lbl_to_blk = NULL;
    int32_t *edge_head = NULL;
    uint32_t *edge_to = NULL;
    int32_t *edge_next = NULL;
    uint8_t *blk_pin = NULL;
    size_t *worklist = NULL;
    uint32_t *op_scratch = NULL;
    uint32_t *result_buf = NULL;

    /* 1. Parse all instructions */
    size_t pos = 5U;
    while (pos < in_word_count) {
        uint32_t hdr = in_words[pos];
        uint32_t len = hdr >> 16U;
        if (len == 0U || pos + len > in_word_count) {
            goto cleanup;
        }
        if (!inst_list_push(&orig, &in_words[pos], len)) {
            goto cleanup;
        }
        pos += len;
    }

    def_idx = (int32_t *)malloc((size_t)bound * sizeof(int32_t));
    u32_const_val = (uint32_t *)calloc((size_t)bound, sizeof(uint32_t));
    is_u32_const = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    f32_const_val = (float *)calloc((size_t)bound, sizeof(float));
    is_f32_const = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    is_const_id = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    const_live = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    used_by_pos = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    used_by_neg = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    use_cnt = (uint32_t *)calloc((size_t)bound, sizeof(uint32_t));
    use_idx0 = (int32_t *)malloc((size_t)bound * sizeof(int32_t));
    use_idx1 = (int32_t *)malloc((size_t)bound * sizeof(int32_t));
    is_head_fdiv = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    id_in_func = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    id_alive = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    inst_blk = (int32_t *)malloc(orig.count * sizeof(int32_t));
    lbl_to_blk = (int32_t *)malloc((size_t)bound * sizeof(int32_t));
    worklist = (size_t *)malloc(orig.count * sizeof(size_t));
    op_scratch = (uint32_t *)malloc(1024U * sizeof(uint32_t));

    if (!def_idx || !u32_const_val || !is_u32_const || !f32_const_val || !is_f32_const ||
        !is_const_id || !const_live || !used_by_pos || !used_by_neg ||
        !use_cnt || !use_idx0 || !use_idx1 || !is_head_fdiv || !id_in_func ||
        !id_alive || !inst_blk || !lbl_to_blk || !worklist || !op_scratch) {
        goto cleanup;
    }

    for (uint32_t i = 0U; i < bound; ++i) {
        def_idx[i] = -1;
        use_idx0[i] = -1;
        use_idx1[i] = -1;
        lbl_to_blk[i] = -1;
    }
    for (size_t i = 0U; i < orig.count; ++i) {
        inst_blk[i] = -1;
    }

    /* 2. Analyze module types, constants, capabilities, and function range */
    bool has_int64_cap = false;
    bool has_psba_cap = false;
    bool has_psb_ext = false;
    uint32_t glsl450_id = 0U;
    uint32_t t_f32 = 0U;
    uint32_t t_u32 = 0U;
    uint32_t t_i32 = 0U;
    uint32_t t_u64 = 0U;
    uint32_t t_v4f32 = 0U;
    uint32_t t_v4u32 = 0U;
    uint32_t c_u32_small[6] = {0}; /* constants 0..5 */
    uint32_t c_rho_scale = 0U;
    uint32_t c_neg_one = 0U;
    uint32_t c_two = 0U;
    uint32_t scale_pos_id = 0U;
    uint32_t scale_neg_id = 0U;
    uint32_t scratch_stride = 0U;
    size_t first_func_idx = orig.count;
    size_t first_sdot_idx = orig.count;
    size_t entry_label_idx = orig.count;
    uint32_t n_blks = 0U;

    for (size_t i = 0U; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        uint32_t rid_op = spv_result_id_operand(in->op, in->len);
        if (rid_op != 0U) {
            uint32_t rid = in->words[rid_op];
            if (rid < bound) {
                def_idx[rid] = (int32_t)i;
                if (first_func_idx != orig.count) {
                    id_in_func[rid] = 1U;
                } else if (is_prunable_const_op(in->op)) {
                    is_const_id[rid] = 1U;
                }
            }
        }

        if (in->op == SPV_OP_CAPABILITY && in->len == 2U) {
            if (in->words[1] == SPV_CAP_INT64) {
                has_int64_cap = true;
            } else if (in->words[1] == SPV_CAP_PHYS_STORAGE_BUF_ADDR) {
                has_psba_cap = true;
            }
        } else if (in->op == SPV_OP_EXTENSION && in->len >= 2U) {
            if (spv_str_eq(&in->words[1], in->len - 1U, "SPV_KHR_physical_storage_buffer")) {
                has_psb_ext = true;
            }
        } else if (in->op == SPV_OP_EXT_INST_IMPORT && in->len >= 3U) {
            if (spv_str_eq(&in->words[2], in->len - 2U, "GLSL.std.450")) {
                glsl450_id = in->words[1];
            }
        } else if (in->op == SPV_OP_TYPE_FLOAT && in->len == 3U && in->words[2] == 32U) {
            t_f32 = in->words[1];
        } else if (in->op == SPV_OP_TYPE_INT && in->len == 4U) {
            if (in->words[2] == 32U && in->words[3] == 0U) {
                t_u32 = in->words[1];
            } else if (in->words[2] == 32U && in->words[3] == 1U) {
                t_i32 = in->words[1];
            } else if (in->words[2] == 64U && in->words[3] == 0U) {
                t_u64 = in->words[1];
            }
        } else if (in->op == SPV_OP_TYPE_VECTOR && in->len == 4U) {
            if (t_f32 != 0U && in->words[2] == t_f32 && in->words[3] == 4U) {
                t_v4f32 = in->words[1];
            } else if (t_u32 != 0U && in->words[2] == t_u32 && in->words[3] == 4U) {
                t_v4u32 = in->words[1];
            }
        } else if (in->op == SPV_OP_CONSTANT && in->len == 4U) {
            uint32_t rid = in->words[2];
            if (t_f32 != 0U && in->words[1] == t_f32) {
                float v = u32_to_f32(in->words[3]);
                if (rid < bound) {
                    f32_const_val[rid] = v;
                    is_f32_const[rid] = 1U;
                }
                if (fabsf(v - FSR4_HEAD_LOG2E_DIV_2048_F32) < 1.0e-7F) {
                    scale_pos_id = rid;
                } else if (fabsf(v + FSR4_HEAD_LOG2E_DIV_2048_F32) < 1.0e-7F) {
                    scale_neg_id = rid;
                }
                if (in->words[3] == FSR4_RHO_SCALE_F32_BITS && c_rho_scale == 0U) {
                    c_rho_scale = rid;
                } else if (in->words[3] == FSR4_NEG_ONE_F32_BITS && c_neg_one == 0U) {
                    c_neg_one = rid;
                } else if (in->words[3] == FSR4_TWO_F32_BITS && c_two == 0U) {
                    c_two = rid;
                }
            } else if ((t_u32 != 0U && in->words[1] == t_u32) ||
                       (t_i32 != 0U && in->words[1] == t_i32)) {
                uint32_t v = in->words[3];
                if (rid < bound) {
                    u32_const_val[rid] = v;
                    is_u32_const[rid] = 1U;
                }
                if (t_u32 != 0U && in->words[1] == t_u32 && v <= 5U && c_u32_small[v] == 0U) {
                    c_u32_small[v] = rid;
                }
                if (is_valid_scratch_stride(v)) {
                    scratch_stride = v;
                }
            }
        } else if (in->op == SPV_OP_FUNCTION && first_func_idx == orig.count) {
            first_func_idx = i;
        } else if (in->op == SPV_OP_LABEL && first_func_idx != orig.count && in->len == 2U) {
            if (entry_label_idx == orig.count) {
                entry_label_idx = i;
            }
            if (in->words[1] < bound) {
                lbl_to_blk[in->words[1]] = (int32_t)n_blks;
            }
            n_blks++;
        } else if (in->op == SPV_OP_SDOT && first_sdot_idx == orig.count) {
            first_sdot_idx = i;
        }

        if (first_func_idx != orig.count && n_blks > 0U) {
            inst_blk[i] = (int32_t)(n_blks - 1U);
        }
    }

    if (glsl450_id == 0U || t_f32 == 0U || t_u32 == 0U ||
        scale_pos_id == 0U || scale_neg_id == 0U ||
        first_func_idx == orig.count || entry_label_idx == orig.count ||
        first_sdot_idx == orig.count || n_blks == 0U) {
        goto cleanup;
    }

    /* 3. Build function use-counts (up to 2 uses tracked) & find the 32 head OpConvertSToF */
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        uint32_t n_used = 0U;
        spv_collect_used_ids(in, bound, op_scratch, &n_used);
        for (uint32_t k = 0U; k < n_used; ++k) {
            uint32_t uid = op_scratch[k];
            if (uid < bound) {
                if (use_cnt[uid] == 0U) {
                    use_idx0[uid] = (int32_t)i;
                } else if (use_cnt[uid] == 1U) {
                    use_idx1[uid] = (int32_t)i;
                }
                use_cnt[uid]++;
            }
        }
        if (in->op == SPV_OP_FMUL && in->len == 5U) {
            uint32_t a = in->words[3];
            uint32_t b = in->words[4];
            if (a == scale_pos_id && b < bound) used_by_pos[b] = 1U;
            if (b == scale_pos_id && a < bound) used_by_pos[a] = 1U;
            if (a == scale_neg_id && b < bound) used_by_neg[b] = 1U;
            if (b == scale_neg_id && a < bound) used_by_neg[a] = 1U;
        }
    }

    uint32_t head_convs[32];
    size_t head_conv_idx[32];
    uint32_t n_head = 0U;
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (in->op == SPV_OP_CONVERT_STOF && in->len == 4U && in->words[1] == t_f32) {
            uint32_t rid = in->words[2];
            if (rid < bound && (used_by_pos[rid] || used_by_neg[rid])) {
                if (n_head >= 32U) {
                    goto cleanup;
                }
                head_convs[n_head] = rid;
                head_conv_idx[n_head] = i;
                n_head++;
            }
        }
    }
    if (n_head != 32U) {
        goto cleanup;
    }

    /* 3b. Trace and strictly verify all 32 head activation chains -> 32 OpFDiv outputs:
     *   For each subpixel sp in 0..3:
     *     slot 0..3 (ch4..7, rec0..3): FMul(-log2e/2048) -> Exp2 -> FAdd(1) -> FDiv(1, x)
     *     slot 4    (ch0, rho):        FMul(+/-log2e/2048) -> Exp2(ep, en) -> FDiv(ep-en, ep+en)
     *     slot 5..6 (ch1..2, sx, sy):  FMul(-log2e/2048) -> Exp2 -> FAdd(1) -> FDiv(2, x)
     *     slot 7    (ch3, alpha):      FMul(-log2e/2048) -> Exp2 -> FAdd(1) -> FDiv(1, x) */
    uint32_t head_fdiv_id[32];
    size_t head_fdiv_idx[32];
    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        for (uint32_t slot = 0U; slot < 8U; ++slot) {
            uint32_t ci = sp * 8U + slot;
            uint32_t cid = head_convs[ci];
            if (slot == 4U) {
                if (use_cnt[cid] != 2U || use_idx0[cid] < 0 || use_idx1[cid] < 0) {
                    goto cleanup;
                }
                uint32_t ep_id = 0U;
                uint32_t en_id = 0U;
                int32_t fm_idxs[2] = { use_idx0[cid], use_idx1[cid] };
                for (uint32_t k = 0U; k < 2U; ++k) {
                    const SpvInst *fm = &orig.items[(size_t)fm_idxs[k]];
                    if (fm->op != SPV_OP_FMUL || fm->len != 5U || fm->words[1] != t_f32) {
                        goto cleanup;
                    }
                    uint32_t other = (fm->words[3] == cid) ? fm->words[4] : fm->words[3];
                    uint32_t fm_id = fm->words[2];
                    if (fm_id >= bound || use_cnt[fm_id] != 1U || use_idx0[fm_id] < 0) {
                        goto cleanup;
                    }
                    const SpvInst *ex = &orig.items[(size_t)use_idx0[fm_id]];
                    if (ex->op != SPV_OP_EXT_INST || ex->len != 6U ||
                        ex->words[1] != t_f32 || ex->words[3] != glsl450_id ||
                        ex->words[4] != GLSL_STD_450_EXP2 || ex->words[5] != fm_id) {
                        goto cleanup;
                    }
                    if (other == scale_pos_id) {
                        ep_id = ex->words[2];
                    } else if (other == scale_neg_id) {
                        en_id = ex->words[2];
                    } else {
                        goto cleanup;
                    }
                }
                if (ep_id == 0U || en_id == 0U || ep_id >= bound || en_id >= bound ||
                    use_cnt[ep_id] != 2U || use_cnt[en_id] != 2U ||
                    use_idx0[ep_id] < 0 || use_idx1[ep_id] < 0) {
                    goto cleanup;
                }
                uint32_t fsub_id = 0U;
                uint32_t fadd_id = 0U;
                int32_t ep_uses[2] = { use_idx0[ep_id], use_idx1[ep_id] };
                for (uint32_t k = 0U; k < 2U; ++k) {
                    const SpvInst *u = &orig.items[(size_t)ep_uses[k]];
                    if (u->op == SPV_OP_FSUB && u->len == 5U && u->words[1] == t_f32 &&
                        u->words[3] == ep_id && u->words[4] == en_id) {
                        fsub_id = u->words[2];
                    } else if (u->op == SPV_OP_FADD && u->len == 5U && u->words[1] == t_f32 &&
                               ((u->words[3] == ep_id && u->words[4] == en_id) ||
                                (u->words[3] == en_id && u->words[4] == ep_id))) {
                        fadd_id = u->words[2];
                    } else {
                        goto cleanup;
                    }
                }
                if (fsub_id == 0U || fadd_id == 0U || fsub_id >= bound || fadd_id >= bound ||
                    use_cnt[fsub_id] != 1U || use_cnt[fadd_id] != 1U ||
                    use_idx0[fsub_id] < 0 || use_idx0[fsub_id] != use_idx0[fadd_id]) {
                    goto cleanup;
                }
                size_t didx = (size_t)use_idx0[fsub_id];
                const SpvInst *fd = &orig.items[didx];
                if (fd->op != SPV_OP_FDIV || fd->len != 5U || fd->words[1] != t_f32 ||
                    fd->words[3] != fsub_id || fd->words[4] != fadd_id || fd->words[2] >= bound) {
                    goto cleanup;
                }
                head_fdiv_id[ci] = fd->words[2];
                head_fdiv_idx[ci] = didx;
            } else {
                if (use_cnt[cid] != 1U || use_idx0[cid] < 0) {
                    goto cleanup;
                }
                const SpvInst *fm = &orig.items[(size_t)use_idx0[cid]];
                if (fm->op != SPV_OP_FMUL || fm->len != 5U || fm->words[1] != t_f32) {
                    goto cleanup;
                }
                uint32_t other = (fm->words[3] == cid) ? fm->words[4] : fm->words[3];
                if (other != scale_neg_id) {
                    goto cleanup;
                }
                uint32_t fm_id = fm->words[2];
                if (fm_id >= bound || use_cnt[fm_id] != 1U || use_idx0[fm_id] < 0) {
                    goto cleanup;
                }
                const SpvInst *ex = &orig.items[(size_t)use_idx0[fm_id]];
                if (ex->op != SPV_OP_EXT_INST || ex->len != 6U ||
                    ex->words[1] != t_f32 || ex->words[3] != glsl450_id ||
                    ex->words[4] != GLSL_STD_450_EXP2 || ex->words[5] != fm_id) {
                    goto cleanup;
                }
                uint32_t exp_id = ex->words[2];
                if (exp_id >= bound || use_cnt[exp_id] != 1U || use_idx0[exp_id] < 0) {
                    goto cleanup;
                }
                const SpvInst *fa = &orig.items[(size_t)use_idx0[exp_id]];
                if (fa->op != SPV_OP_FADD || fa->len != 5U || fa->words[1] != t_f32) {
                    goto cleanup;
                }
                uint32_t add_c = (fa->words[3] == exp_id) ? fa->words[4] : fa->words[3];
                if (add_c >= bound || !is_f32_const[add_c] || fabsf(f32_const_val[add_c] - 1.0F) > 1.0e-6F) {
                    goto cleanup;
                }
                uint32_t add_id = fa->words[2];
                if (add_id >= bound || use_cnt[add_id] != 1U || use_idx0[add_id] < 0) {
                    goto cleanup;
                }
                size_t didx = (size_t)use_idx0[add_id];
                const SpvInst *fd = &orig.items[didx];
                if (fd->op != SPV_OP_FDIV || fd->len != 5U || fd->words[1] != t_f32 ||
                    fd->words[4] != add_id || fd->words[2] >= bound) {
                    goto cleanup;
                }
                uint32_t num_c = fd->words[3];
                float exp_num = (slot == 5U || slot == 6U) ? 2.0F : 1.0F;
                if (num_c >= bound || !is_f32_const[num_c] || fabsf(f32_const_val[num_c] - exp_num) > 1.0e-6F) {
                    goto cleanup;
                }
                head_fdiv_id[ci] = fd->words[2];
                head_fdiv_idx[ci] = didx;
            }
            if (is_head_fdiv[head_fdiv_id[ci]]) {
                goto cleanup;
            }
            is_head_fdiv[head_fdiv_id[ci]] = 1U;
        }
    }

    /* 4. Recover (s1_x, s1_y) from the first OpImageWrite after head_convs[0] */
    uint32_t s1_x_id = 0U;
    uint32_t s1_y_id = 0U;
    for (size_t i = head_conv_idx[0]; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (in->op == SPV_OP_IMAGE_WRITE && in->len >= 4U) {
            uint32_t coord_id = in->words[2];
            if (coord_id < bound && def_idx[coord_id] >= 0) {
                const SpvInst *cc = &orig.items[(size_t)def_idx[coord_id]];
                if (cc->op == SPV_OP_COMPOSITE_CONSTRUCT && cc->len == 5U) {
                    uint32_t cx = trace_half_coord(orig.items, def_idx, bound, u32_const_val, is_u32_const, cc->words[3]);
                    uint32_t cy = trace_half_coord(orig.items, def_idx, bound, u32_const_val, is_u32_const, cc->words[4]);
                    if (cx != 0U && cy != 0U) {
                        s1_x_id = cx;
                        s1_y_id = cy;
                        break;
                    }
                }
            }
        }
    }

    if (s1_x_id == 0U || s1_y_id == 0U ||
        s1_x_id >= bound || s1_y_id >= bound ||
        def_idx[s1_x_id] < 0 || def_idx[s1_y_id] < 0) {
        goto cleanup;
    }

    /* Verify both s1_x and s1_y are defined in the same basic block BEFORE the first OpSDot. */
    size_t s1_x_pos = (size_t)def_idx[s1_x_id];
    size_t s1_y_pos = (size_t)def_idx[s1_y_id];
    if (s1_x_pos <= entry_label_idx || s1_x_pos >= first_sdot_idx ||
        s1_y_pos <= entry_label_idx || s1_y_pos >= first_sdot_idx) {
        goto cleanup;
    }
    if (inst_blk[s1_x_pos] < 0 || inst_blk[s1_x_pos] != inst_blk[s1_y_pos]) {
        goto cleanup;
    }
    uint32_t s1_xy_blk = (uint32_t)inst_blk[s1_x_pos];
    size_t hi_pos = (s1_x_pos > s1_y_pos) ? s1_x_pos : s1_y_pos;

    size_t insert_after_idx = hi_pos;
    while (insert_after_idx + 1U < orig.count &&
           (orig.items[insert_after_idx + 1U].op == SPV_OP_PHI ||
            orig.items[insert_after_idx + 1U].op == SPV_OP_VARIABLE)) {
        insert_after_idx++;
    }

    /* 4b. Compute per-subpixel rec / recon sink positions and verify CFG dominance */
    size_t rec_pos[4];
    size_t recon_pos[4];
    uint32_t rec_blk[4];
    uint32_t all_target_blks[8];
    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        int32_t rb = inst_blk[head_fdiv_idx[sp * 8U + 0U]];
        int32_t cb = inst_blk[head_fdiv_idx[sp * 8U + 4U]];
        if (rb < 0 || cb < 0) {
            goto cleanup;
        }
        size_t rmin = head_fdiv_idx[sp * 8U + 0U];
        size_t cmin = head_fdiv_idx[sp * 8U + 4U];
        for (uint32_t k = 1U; k < 4U; ++k) {
            size_t ri = head_fdiv_idx[sp * 8U + k];
            size_t ci_idx = head_fdiv_idx[sp * 8U + 4U + k];
            if (inst_blk[ri] != rb || inst_blk[ci_idx] != cb) {
                goto cleanup;
            }
            if (ri < rmin) rmin = ri;
            if (ci_idx < cmin) cmin = ci_idx;
        }
        rec_pos[sp] = rmin;
        recon_pos[sp] = cmin;
        rec_blk[sp] = (uint32_t)rb;
        all_target_blks[sp * 2U + 0U] = (uint32_t)rb;
        all_target_blks[sp * 2U + 1U] = (uint32_t)cb;
    }

    /* Build CFG adjacency for O(V+E) dominance check */
    size_t max_edges = 0U;
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (in->op == SPV_OP_BRANCH) {
            max_edges += 1U;
        } else if (in->op == SPV_OP_BRANCH_CONDITIONAL) {
            max_edges += 2U;
        } else if (in->op == SPV_OP_SWITCH && in->len >= 3U) {
            max_edges += 1U + (in->len - 3U) / 2U;
        }
    }
    edge_head = (int32_t *)malloc((size_t)n_blks * sizeof(int32_t));
    edge_to = (uint32_t *)malloc((max_edges + 1U) * sizeof(uint32_t));
    edge_next = (int32_t *)malloc((max_edges + 1U) * sizeof(int32_t));
    blk_pin = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
    if (!edge_head || !edge_to || !edge_next || !blk_pin) {
        goto cleanup;
    }
    for (uint32_t b = 0U; b < n_blks; ++b) {
        edge_head[b] = -1;
    }
    uint32_t n_edges = 0U;
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (inst_blk[i] < 0) continue;
        uint32_t u = (uint32_t)inst_blk[i];
        if (in->op == SPV_OP_BRANCH && in->len >= 2U) {
            uint32_t l = in->words[1];
            if (l < bound && lbl_to_blk[l] >= 0) {
                edge_to[n_edges] = (uint32_t)lbl_to_blk[l];
                edge_next[n_edges] = edge_head[u];
                edge_head[u] = (int32_t)n_edges++;
            }
        } else if (in->op == SPV_OP_BRANCH_CONDITIONAL && in->len >= 4U) {
            for (uint32_t k = 2U; k <= 3U; ++k) {
                uint32_t l = in->words[k];
                if (l < bound && lbl_to_blk[l] >= 0) {
                    edge_to[n_edges] = (uint32_t)lbl_to_blk[l];
                    edge_next[n_edges] = edge_head[u];
                    edge_head[u] = (int32_t)n_edges++;
                }
            }
        } else if (in->op == SPV_OP_SWITCH && in->len >= 3U) {
            uint32_t dl = in->words[2];
            if (dl < bound && lbl_to_blk[dl] >= 0) {
                edge_to[n_edges] = (uint32_t)lbl_to_blk[dl];
                edge_next[n_edges] = edge_head[u];
                edge_head[u] = (int32_t)n_edges++;
            }
            for (uint32_t k = 4U; k < in->len; k += 2U) {
                uint32_t l = in->words[k];
                if (l < bound && lbl_to_blk[l] >= 0) {
                    edge_to[n_edges] = (uint32_t)lbl_to_blk[l];
                    edge_next[n_edges] = edge_head[u];
                    edge_head[u] = (int32_t)n_edges++;
                }
            }
        }
    }

    /* Check whether rec_blk[0] dominates all 8 unpack blocks (and is dominated by s1_x/s1_y)
     * so we can place the BDA load inside the in-bounds branch (skipping OOB edge threads). */
    bool s1_doms_all = cfg_blk_dominates_all(n_blks, edge_head, edge_to, edge_next,
                                             s1_xy_blk, all_target_blks, 8U);
    if (!s1_doms_all) {
        goto cleanup;
    }
    bool load_at_b0 =
        (rec_blk[0] != s1_xy_blk || rec_pos[0] > insert_after_idx) &&
        cfg_blk_dominates_all(n_blks, edge_head, edge_to, edge_next,
                              rec_blk[0], all_target_blks, 8U);

    /* Pin all blocks that host injection points so empty-diamond CFG collapse never deletes them */
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        if (orig.items[i].op == SPV_OP_LABEL && orig.items[i].len == 2U && orig.items[i].words[1] < bound) {
            uint32_t b = (uint32_t)inst_blk[i];
            if (b == s1_xy_blk) {
                blk_pin[orig.items[i].words[1]] = 1U;
            }
            for (uint32_t t = 0U; t < 8U; ++t) {
                if (b == all_target_blks[t]) {
                    blk_pin[orig.items[i].words[1]] = 1U;
                }
            }
        }
    }

    /* 5. Allocate fresh SPIR-V IDs for new types, constants, and BDA load/unpack instructions */
    uint32_t next_id = bound;

    if (!has_int64_cap) {
        uint32_t cap = SPV_CAP_INT64;
        if (!emit_w(&new_caps, SPV_OP_CAPABILITY, &cap, 1U)) goto cleanup;
    }
    if (!has_psba_cap) {
        uint32_t cap = SPV_CAP_PHYS_STORAGE_BUF_ADDR;
        if (!emit_w(&new_caps, SPV_OP_CAPABILITY, &cap, 1U)) goto cleanup;
    }
    if (!has_psb_ext && in_words[1] < 0x00010500U) {
        const char ext_name[] = "SPV_KHR_physical_storage_buffer";
        uint32_t ext_words[10];
        memset(ext_words, 0, sizeof(ext_words));
        size_t str_w = (sizeof(ext_name) + 3U) / 4U;
        ext_words[0] = ((uint32_t)(1U + str_w) << 16U) | SPV_OP_EXTENSION;
        memcpy(&ext_words[1], ext_name, sizeof(ext_name));
        if (!inst_list_push(&new_exts, ext_words, (uint32_t)(1U + str_w))) goto cleanup;
    }

    if (t_u64 == 0U) {
        t_u64 = next_id++;
        uint32_t ops[3] = { t_u64, 64U, 0U };
        if (!emit_w(&new_types, SPV_OP_TYPE_INT, ops, 3U)) goto cleanup;
    }
    if (t_v4f32 == 0U) {
        t_v4f32 = next_id++;
        uint32_t ops[3] = { t_v4f32, t_f32, 4U };
        if (!emit_w(&new_types, SPV_OP_TYPE_VECTOR, ops, 3U)) goto cleanup;
    }
    if (t_v4u32 == 0U) {
        t_v4u32 = next_id++;
        uint32_t ops[3] = { t_v4u32, t_u32, 4U };
        if (!emit_w(&new_types, SPV_OP_TYPE_VECTOR, ops, 3U)) goto cleanup;
    }

    /* Small u32 constants 0, 1, 2, 3, 5 (px_idx << 5 = 32 B/pixel; reuse existing if present) */
    uint32_t need_u32[5] = { 0U, 1U, 2U, 3U, 5U };
    for (uint32_t k = 0U; k < 5U; ++k) {
        uint32_t v = need_u32[k];
        if (c_u32_small[v] == 0U) {
            c_u32_small[v] = next_id++;
            uint32_t ops[3] = { t_u32, c_u32_small[v], v };
            if (!emit_w(&new_types, SPV_OP_CONSTANT, ops, 3U)) goto cleanup;
        }
    }

    /* Float32 constants for unorm8 -> activation decode: 255/127, -1.0, 2.0 */
    if (c_rho_scale == 0U) {
        c_rho_scale = next_id++;
        uint32_t ops[3] = { t_f32, c_rho_scale, FSR4_RHO_SCALE_F32_BITS };
        if (!emit_w(&new_types, SPV_OP_CONSTANT, ops, 3U)) goto cleanup;
    }
    if (c_neg_one == 0U) {
        c_neg_one = next_id++;
        uint32_t ops[3] = { t_f32, c_neg_one, FSR4_NEG_ONE_F32_BITS };
        if (!emit_w(&new_types, SPV_OP_CONSTANT, ops, 3U)) goto cleanup;
    }
    if (c_two == 0U) {
        c_two = next_id++;
        uint32_t ops[3] = { t_f32, c_two, FSR4_TWO_F32_BITS };
        if (!emit_w(&new_types, SPV_OP_CONSTANT, ops, 3U)) goto cleanup;
    }

    /* Metadata struct { u64 head_bda; u32 s1_stride; u32 s1_w_m1; u32 s1_h_m1; } */
    uint32_t t_meta_struct = next_id++;
    uint32_t t_ptr_meta = next_id++;
    uint32_t t_ptr_u64 = next_id++;
    uint32_t t_ptr_u32 = next_id++;
    {
        uint32_t s_ops[5] = { t_meta_struct, t_u64, t_u32, t_u32, t_u32 };
        if (!emit_w(&new_types, SPV_OP_TYPE_STRUCT, s_ops, 5U)) goto cleanup;

        uint32_t p_ops[3] = { t_ptr_meta, SPV_STORAGE_PHYSICAL_STORAGE_BUF, t_meta_struct };
        if (!emit_w(&new_types, SPV_OP_TYPE_POINTER, p_ops, 3U)) goto cleanup;
        p_ops[0] = t_ptr_u64; p_ops[2] = t_u64;
        if (!emit_w(&new_types, SPV_OP_TYPE_POINTER, p_ops, 3U)) goto cleanup;
        p_ops[0] = t_ptr_u32; p_ops[2] = t_u32;
        if (!emit_w(&new_types, SPV_OP_TYPE_POINTER, p_ops, 3U)) goto cleanup;

        uint32_t dec_blk[2] = { t_meta_struct, SPV_DEC_BLOCK };
        if (!emit_w(&new_decs, SPV_OP_DECORATE, dec_blk, 2U)) goto cleanup;
        uint32_t mo[4] = { t_meta_struct, 0U, SPV_DEC_OFFSET, 0U };
        if (!emit_w(&new_decs, SPV_OP_MEMBER_DECORATE, mo, 4U)) goto cleanup;
        mo[1] = 1U; mo[3] = 8U;
        if (!emit_w(&new_decs, SPV_OP_MEMBER_DECORATE, mo, 4U)) goto cleanup;
        mo[1] = 2U; mo[3] = 12U;
        if (!emit_w(&new_decs, SPV_OP_MEMBER_DECORATE, mo, 4U)) goto cleanup;
        mo[1] = 3U; mo[3] = 16U;
        if (!emit_w(&new_decs, SPV_OP_MEMBER_DECORATE, mo, 4U)) goto cleanup;
    }

    /* Compact 32-byte head pixel struct { v4u32 u0, u1 } */
    uint32_t t_head_struct = next_id++;
    uint32_t t_ptr_head = next_id++;
    uint32_t t_ptr_v4u32 = next_id++;
    {
        uint32_t s_ops[3] = { t_head_struct, t_v4u32, t_v4u32 };
        if (!emit_w(&new_types, SPV_OP_TYPE_STRUCT, s_ops, 3U)) goto cleanup;

        uint32_t p_ops[3] = { t_ptr_head, SPV_STORAGE_PHYSICAL_STORAGE_BUF, t_head_struct };
        if (!emit_w(&new_types, SPV_OP_TYPE_POINTER, p_ops, 3U)) goto cleanup;
        p_ops[0] = t_ptr_v4u32; p_ops[2] = t_v4u32;
        if (!emit_w(&new_types, SPV_OP_TYPE_POINTER, p_ops, 3U)) goto cleanup;

        uint32_t dec_blk[2] = { t_head_struct, SPV_DEC_BLOCK };
        if (!emit_w(&new_decs, SPV_OP_DECORATE, dec_blk, 2U)) goto cleanup;
        for (uint32_t m = 0U; m < 2U; ++m) {
            uint32_t mo[4] = { t_head_struct, m, SPV_DEC_OFFSET, m * 16U };
            if (!emit_w(&new_decs, SPV_OP_MEMBER_DECORATE, mo, 4U)) goto cleanup;
        }
    }

    /* Baked constant 64-bit metadata BDA */
    uint32_t c_meta_bda = next_id++;
    {
        uint32_t ops[4] = {
            t_u64, c_meta_bda,
            (uint32_t)(meta_bda & 0xFFFFFFFFULL),
            (uint32_t)(meta_bda >> 32U)
        };
        if (!emit_w(&new_types, SPV_OP_CONSTANT, ops, 4U)) goto cleanup;
    }

    /* 6. Build injected 32B BDA load + sunk per-subpixel UnpackUnorm4x8 sequences */
    uint32_t u_vec[2];
    {
        uint32_t ptr_meta = next_id++;
        uint32_t ops2[3] = { t_ptr_meta, ptr_meta, c_meta_bda };
        if (!emit_w(&injected_load, SPV_OP_CONVERT_UTOPTR, ops2, 3U)) goto cleanup;

        uint32_t p_hbda = next_id++;
        uint32_t v_hbda = next_id++;
        {
            uint32_t ac[4] = { t_ptr_u64, p_hbda, ptr_meta, c_u32_small[0] };
            uint32_t ld[5] = { t_u64, v_hbda, p_hbda, SPV_MEM_ACCESS_ALIGNED, 8U };
            if (!emit_w(&injected_load, SPV_OP_ACCESS_CHAIN, ac, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_LOAD, ld, 5U)) goto cleanup;
        }

        uint32_t v_meta_u32[3]; /* [0]=stride, [1]=w_m1, [2]=h_m1 */
        for (uint32_t m = 0U; m < 3U; ++m) {
            uint32_t pm = next_id++;
            uint32_t vm = next_id++;
            uint32_t ac[4] = { t_ptr_u32, pm, ptr_meta, c_u32_small[m + 1U] };
            uint32_t ld[5] = { t_u32, vm, pm, SPV_MEM_ACCESS_ALIGNED, 4U };
            if (!emit_w(&injected_load, SPV_OP_ACCESS_CHAIN, ac, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_LOAD, ld, 5U)) goto cleanup;
            v_meta_u32[m] = vm;
        }

        uint32_t cx_clamped = next_id++;
        uint32_t cy_clamped = next_id++;
        {
            uint32_t umin_x[6] = { t_u32, cx_clamped, glsl450_id, GLSL_STD_450_UMIN, s1_x_id, v_meta_u32[1] };
            uint32_t umin_y[6] = { t_u32, cy_clamped, glsl450_id, GLSL_STD_450_UMIN, s1_y_id, v_meta_u32[2] };
            if (!emit_w(&injected_load, SPV_OP_EXT_INST, umin_x, 6U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_EXT_INST, umin_y, 6U)) goto cleanup;
        }

        /* px_idx = cy_clamped * s1_stride + cx_clamped; addr = head_bda + (u64(px_idx) << 5) */
        uint32_t row_off = next_id++;
        uint32_t px_idx = next_id++;
        uint32_t px_idx64 = next_id++;
        uint32_t byte_off64 = next_id++;
        uint32_t px_addr = next_id++;
        uint32_t ptr_head = next_id++;
        {
            uint32_t mul[4] = { t_u32, row_off, cy_clamped, v_meta_u32[0] };
            uint32_t add[4] = { t_u32, px_idx, row_off, cx_clamped };
            uint32_t uc[3]  = { t_u64, px_idx64, px_idx };
            uint32_t shl[4] = { t_u64, byte_off64, px_idx64, c_u32_small[5] };
            uint32_t a64[4] = { t_u64, px_addr, v_hbda, byte_off64 };
            uint32_t ptr[3] = { t_ptr_head, ptr_head, px_addr };
            if (!emit_w(&injected_load, SPV_OP_IMUL, mul, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_IADD, add, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_UCONVERT, uc, 3U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_SHIFT_LEFT_LOGICAL, shl, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_IADD, a64, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_CONVERT_UTOPTR, ptr, 3U)) goto cleanup;
        }

        /* Load 2 coalesced uvec4s (32 bytes):
         *   u_vec[0] = [sp0_recon, sp0_rec, sp1_recon, sp1_rec]
         *   u_vec[1] = [sp2_recon, sp2_rec, sp3_recon, sp3_rec] */
        for (uint32_t m = 0U; m < 2U; ++m) {
            uint32_t pu = next_id++;
            uint32_t vu = next_id++;
            uint32_t ac[4] = { t_ptr_v4u32, pu, ptr_head, c_u32_small[m] };
            uint32_t ld[5] = { t_v4u32, vu, pu, SPV_MEM_ACCESS_ALIGNED, 16U };
            if (!emit_w(&injected_load, SPV_OP_ACCESS_CHAIN, ac, 4U)) goto cleanup;
            if (!emit_w(&injected_load, SPV_OP_LOAD, ld, 5U)) goto cleanup;
            u_vec[m] = vu;
        }
    }

    /* Per-subpixel sunk unpacks:
     *   injected_rec[sp]   -> head_fdiv_id[sp*8 + 0..3] (rec0..3 = sigmoid(ch4..7))
     *   injected_recon[sp] -> head_fdiv_id[sp*8 + 4..7] (rho=tanh(ch0), sx=2*sig, sy=2*sig, alpha=sig) */
    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        uint32_t u_idx = sp >> 1U;
        uint32_t comp_recon = (sp & 1U) * 2U;
        uint32_t comp_rec = comp_recon + 1U;

        /* rec0..3 */
        {
            uint32_t w_rec = next_id++;
            uint32_t v_rec = next_id++;
            uint32_t ex_w[4] = { t_u32, w_rec, u_vec[u_idx], comp_rec };
            uint32_t un_v[5] = { t_v4f32, v_rec, glsl450_id, GLSL_STD_450_UNPACK_UNORM_4X8, w_rec };
            if (!emit_w(&injected_rec[sp], SPV_OP_COMPOSITE_EXTRACT, ex_w, 4U)) goto cleanup;
            if (!emit_w(&injected_rec[sp], SPV_OP_EXT_INST, un_v, 5U)) goto cleanup;
            for (uint32_t c = 0U; c < 4U; ++c) {
                uint32_t ex[4] = { t_f32, head_fdiv_id[sp * 8U + c], v_rec, c };
                if (!emit_w(&injected_rec[sp], SPV_OP_COMPOSITE_EXTRACT, ex, 4U)) goto cleanup;
            }
        }

        /* rho, sx, sy, alpha */
        {
            uint32_t w_recon = next_id++;
            uint32_t v_recon = next_id++;
            uint32_t rx = next_id++;
            uint32_t rx_s = next_id++;
            uint32_t ry = next_id++;
            uint32_t rz = next_id++;
            uint32_t ex_w[4] = { t_u32, w_recon, u_vec[u_idx], comp_recon };
            uint32_t un_v[5] = { t_v4f32, v_recon, glsl450_id, GLSL_STD_450_UNPACK_UNORM_4X8, w_recon };
            uint32_t ex_x[4] = { t_f32, rx, v_recon, 0U };
            uint32_t mul_x[4] = { t_f32, rx_s, rx, c_rho_scale };
            uint32_t add_x[4] = { t_f32, head_fdiv_id[sp * 8U + 4U], rx_s, c_neg_one };
            uint32_t ex_y[4] = { t_f32, ry, v_recon, 1U };
            uint32_t mul_y[4] = { t_f32, head_fdiv_id[sp * 8U + 5U], ry, c_two };
            uint32_t ex_z[4] = { t_f32, rz, v_recon, 2U };
            uint32_t mul_z[4] = { t_f32, head_fdiv_id[sp * 8U + 6U], rz, c_two };
            uint32_t ex_a[4] = { t_f32, head_fdiv_id[sp * 8U + 7U], v_recon, 3U };
            if (!emit_w(&injected_recon[sp], SPV_OP_COMPOSITE_EXTRACT, ex_w, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_EXT_INST, un_v, 5U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_COMPOSITE_EXTRACT, ex_x, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_FMUL, mul_x, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_FADD, add_x, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_COMPOSITE_EXTRACT, ex_y, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_FMUL, mul_y, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_COMPOSITE_EXTRACT, ex_z, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_FMUL, mul_z, 4U)) goto cleanup;
            if (!emit_w(&injected_recon[sp], SPV_OP_COMPOSITE_EXTRACT, ex_a, 4U)) goto cleanup;
        }
    }

    /* 7. Kill the 32 original head OpFDiv instructions so backward DCE deletes all 36 Exp2,
     *    32 FDiv, 36 FMul, 36 FAdd/FSub, 32 ConvertSToF, and all 960 OpSDot instructions! */
    for (uint32_t h = 0U; h < 32U; ++h) {
        orig.items[head_fdiv_idx[h]].alive = false;
    }

    /* 8. Iterative backward DCE + empty-diamond CFG collapse over the function body. */
    for (int iter = 0; iter < 8; ++iter) {
        uint8_t *keep = (uint8_t *)calloc(orig.count, sizeof(uint8_t));
        if (!keep) {
            goto cleanup;
        }
        size_t wl_head = 0U;
        size_t wl_tail = 0U;

        for (size_t i = first_func_idx; i < orig.count; ++i) {
            const SpvInst *in = &orig.items[i];
            if (!in->alive) {
                continue;
            }
            if (spv_is_dce_root(in->op)) {
                keep[i] = 1U;
                worklist[wl_tail++] = i;
            }
        }
        /* Pin s1_x and s1_y definitions as roots for our injected BDA sequence */
        if (orig.items[s1_x_pos].alive && !keep[s1_x_pos]) {
            keep[s1_x_pos] = 1U;
            worklist[wl_tail++] = s1_x_pos;
        }
        if (orig.items[s1_y_pos].alive && !keep[s1_y_pos]) {
            keep[s1_y_pos] = 1U;
            worklist[wl_tail++] = s1_y_pos;
        }

        while (wl_head < wl_tail) {
            size_t idx = worklist[wl_head++];
            const SpvInst *in = &orig.items[idx];
            uint32_t n_used = 0U;
            spv_collect_used_ids(in, bound, op_scratch, &n_used);
            for (uint32_t k = 0U; k < n_used; ++k) {
                uint32_t uid = op_scratch[k];
                if (uid < bound && !is_head_fdiv[uid] && def_idx[uid] >= (int32_t)first_func_idx) {
                    size_t di = (size_t)def_idx[uid];
                    if (orig.items[di].alive && !keep[di]) {
                        keep[di] = 1U;
                        worklist[wl_tail++] = di;
                    }
                }
            }
        }

        bool changed = false;
        for (size_t i = first_func_idx; i < orig.count; ++i) {
            if (orig.items[i].alive && !keep[i]) {
                orig.items[i].alive = false;
                changed = true;
            }
        }
        free(keep);

        /* 8b. Empty-diamond CFG collapse (removes now-empty ScratchBuffer bounds branches) */
        uint32_t *blk_goto = (uint32_t *)calloc((size_t)bound, sizeof(uint32_t));
        uint8_t *phi_ref_blk = (uint8_t *)calloc((size_t)bound, sizeof(uint8_t));
        if (!blk_goto || !phi_ref_blk) {
            free(blk_goto);
            free(phi_ref_blk);
            goto cleanup;
        }

        for (size_t i = first_func_idx; i < orig.count; ++i) {
            const SpvInst *in = &orig.items[i];
            if (!in->alive) continue;
            if (in->op == SPV_OP_PHI) {
                for (uint32_t k = 4U; k < in->len; k += 2U) {
                    if (in->words[k] < bound) {
                        phi_ref_blk[in->words[k]] = 1U;
                    }
                }
            }
        }

        for (size_t i = first_func_idx; i < orig.count; ++i) {
            if (!orig.items[i].alive || orig.items[i].op != SPV_OP_LABEL) {
                continue;
            }
            uint32_t lbl = orig.items[i].words[1];
            if (lbl >= bound || i == entry_label_idx || blk_pin[lbl]) {
                continue;
            }
            size_t nxt = i + 1U;
            while (nxt < orig.count && !orig.items[nxt].alive) {
                nxt++;
            }
            if (nxt < orig.count && orig.items[nxt].op == SPV_OP_BRANCH && orig.items[nxt].len == 2U) {
                blk_goto[lbl] = orig.items[nxt].words[1];
            }
        }

        for (size_t i = first_func_idx; i < orig.count; ++i) {
            if (!orig.items[i].alive || orig.items[i].op != SPV_OP_SELECTION_MERGE || orig.items[i].len < 2U) {
                continue;
            }
            size_t br_idx = i + 1U;
            while (br_idx < orig.count && !orig.items[br_idx].alive) {
                br_idx++;
            }
            if (br_idx >= orig.count || orig.items[br_idx].op != SPV_OP_BRANCH_CONDITIONAL ||
                orig.items[br_idx].len < 4U) {
                continue;
            }
            uint32_t merge_lbl = orig.items[i].words[1];
            uint32_t t_lbl = orig.items[br_idx].words[2];
            uint32_t f_lbl = orig.items[br_idx].words[3];
            bool t_empty = (t_lbl == merge_lbl) ||
                           (t_lbl < bound && blk_goto[t_lbl] == merge_lbl && !phi_ref_blk[t_lbl]);
            bool f_empty = (f_lbl == merge_lbl) ||
                           (f_lbl < bound && blk_goto[f_lbl] == merge_lbl && !phi_ref_blk[f_lbl]);
            if (t_empty && f_empty) {
                orig.items[i].alive = false;
                orig.items[br_idx].words[0] = (2U << 16U) | SPV_OP_BRANCH;
                orig.items[br_idx].words[1] = merge_lbl;
                orig.items[br_idx].len = 2U;
                orig.items[br_idx].op = SPV_OP_BRANCH;

                uint32_t del_lbls[2] = {
                    (t_lbl != merge_lbl) ? t_lbl : 0U,
                    (f_lbl != merge_lbl && f_lbl != t_lbl) ? f_lbl : 0U
                };
                for (uint32_t d = 0U; d < 2U; ++d) {
                    uint32_t dl = del_lbls[d];
                    if (dl != 0U && dl < bound && def_idx[dl] >= (int32_t)first_func_idx) {
                        size_t di = (size_t)def_idx[dl];
                        orig.items[di].alive = false;
                        size_t dj = di + 1U;
                        while (dj < orig.count && !orig.items[dj].alive) dj++;
                        if (dj < orig.count && orig.items[dj].op == SPV_OP_BRANCH) {
                            orig.items[dj].alive = false;
                        }
                    }
                }
                changed = true;
            }
        }

        free(blk_goto);
        free(phi_ref_blk);

        if (!changed) {
            break;
        }
    }

    /* 9a. Prune unused global OpConstant / OpConstantComposite / OpConstantNull */
    for (size_t i = 0U; i < first_func_idx; ++i) {
        const SpvInst *in = &orig.items[i];
        if (!in->alive) continue;
        if (in->op == SPV_OP_TYPE_ARRAY && in->len >= 4U) {
            if (in->words[3] < bound && is_const_id[in->words[3]]) const_live[in->words[3]] = 1U;
        } else if (in->op == SPV_OP_VARIABLE && in->len >= 5U) {
            if (in->words[4] < bound && is_const_id[in->words[4]]) const_live[in->words[4]] = 1U;
        } else if (in->op == SPV_OP_SPEC_CONSTANT_COMPOSITE && in->len >= 4U) {
            for (uint32_t k = 3U; k < in->len; ++k) {
                if (in->words[k] < bound && is_const_id[in->words[k]]) const_live[in->words[k]] = 1U;
            }
        } else if (in->op == SPV_OP_SPEC_CONSTANT_OP && in->len >= 5U) {
            for (uint32_t k = 4U; k < in->len; ++k) {
                if (in->words[k] < bound && is_const_id[in->words[k]]) const_live[in->words[k]] = 1U;
            }
        } else if ((in->op == SPV_OP_EXECUTION_MODE_ID || in->op == SPV_OP_DECORATE_ID) && in->len >= 4U) {
            for (uint32_t k = 3U; k < in->len; ++k) {
                if (in->words[k] < bound && is_const_id[in->words[k]]) const_live[in->words[k]] = 1U;
            }
        }
    }
    for (size_t i = first_func_idx; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (!in->alive) continue;
        uint32_t n_used = 0U;
        spv_collect_used_ids(in, bound, op_scratch, &n_used);
        for (uint32_t k = 0U; k < n_used; ++k) {
            uint32_t uid = op_scratch[k];
            if (uid < bound && is_const_id[uid]) {
                const_live[uid] = 1U;
            }
        }
    }
    mark_list_consts(&injected_load, bound, is_const_id, const_live, op_scratch);
    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        mark_list_consts(&injected_rec[sp], bound, is_const_id, const_live, op_scratch);
        mark_list_consts(&injected_recon[sp], bound, is_const_id, const_live, op_scratch);
    }

    /* Transitively keep constituents of live OpConstantComposite */
    for (int iter = 0; iter < 8; ++iter) {
        bool c_changed = false;
        for (size_t i = 0U; i < first_func_idx; ++i) {
            const SpvInst *in = &orig.items[i];
            if (in->alive && in->op == SPV_OP_CONSTANT_COMPOSITE && in->len >= 4U) {
                uint32_t rid = in->words[2];
                if (rid < bound && const_live[rid]) {
                    for (uint32_t k = 3U; k < in->len; ++k) {
                        uint32_t u = in->words[k];
                        if (u < bound && is_const_id[u] && !const_live[u]) {
                            const_live[u] = 1U;
                            c_changed = true;
                        }
                    }
                }
            }
        }
        if (!c_changed) break;
    }

    for (size_t i = 0U; i < first_func_idx; ++i) {
        SpvInst *in = &orig.items[i];
        if (in->alive && is_prunable_const_op(in->op) && in->len >= 3U) {
            uint32_t rid = in->words[2];
            if (rid < bound && !const_live[rid]) {
                in->alive = false;
            }
        }
    }

    /* 9b. Verify ZERO OpSDot instructions remain alive and compute live ID set */
    uint32_t rem_sdot = 0U;
    for (size_t i = 0U; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];
        if (!in->alive) continue;
        if (in->op == SPV_OP_SDOT) {
            rem_sdot++;
        }
        uint32_t rid_op = spv_result_id_operand(in->op, in->len);
        if (rid_op != 0U && in->words[rid_op] < bound) {
            id_alive[in->words[rid_op]] = 1U;
        }
    }
    for (uint32_t h = 0U; h < 32U; ++h) {
        id_alive[head_fdiv_id[h]] = 1U;
    }
    if (rem_sdot != 0U) {
        goto cleanup;
    }

    /* 10. Assemble final instruction stream with strict SPIR-V section ordering */
    size_t last_cap_idx = 0U;
    size_t last_dec_idx = 0U;
    bool have_cap = false;
    bool have_dec = false;
    for (size_t i = 0U; i < first_func_idx; ++i) {
        uint16_t op = orig.items[i].op;
        if (op == SPV_OP_CAPABILITY) {
            last_cap_idx = i;
            have_cap = true;
        } else if (op == SPV_OP_DECORATE || op == SPV_OP_MEMBER_DECORATE ||
                   op == SPV_OP_DECORATION_GROUP || op == SPV_OP_GROUP_DECORATE ||
                   op == SPV_OP_GROUP_MEMBER_DECORATE || op == SPV_OP_DECORATE_ID ||
                   op == SPV_OP_DECORATE_STRING || op == SPV_OP_MEMBER_DECORATE_STRING) {
            last_dec_idx = i;
            have_dec = true;
        }
    }
    if (!have_cap) {
        goto cleanup;
    }

    bool emitted_decs = false;
    bool emitted_load = false;
    for (size_t i = 0U; i < orig.count; ++i) {
        const SpvInst *in = &orig.items[i];

        if (i == first_func_idx) {
            if (!emitted_decs) {
                for (size_t k = 0U; k < new_decs.count; ++k) {
                    if (!inst_list_push(&out_insts, new_decs.items[k].words, new_decs.items[k].len)) {
                        goto cleanup;
                    }
                }
                emitted_decs = true;
            }
            for (size_t k = 0U; k < new_types.count; ++k) {
                if (!inst_list_push(&out_insts, new_types.items[k].words, new_types.items[k].len)) {
                    goto cleanup;
                }
            }
        }

        if (in->alive) {
            bool drop = false;
            if (i < first_func_idx) {
                if (in->op == SPV_OP_CAPABILITY && in->len == 2U && is_dot_product_cap(in->words[1])) {
                    drop = true;
                } else if (in->op == SPV_OP_EXTENSION && in->len >= 2U &&
                           spv_str_eq(&in->words[1], in->len - 1U, "SPV_KHR_integer_dot_product")) {
                    drop = true;
                } else if (in->op == SPV_OP_MEMORY_MODEL && in->len >= 3U &&
                           in->words[1] == SPV_ADDR_LOGICAL) {
                    uint32_t mm[3] = { in->words[0], SPV_ADDR_PHYSICAL_STORAGE_BUFFER64, in->words[2] };
                    if (!inst_list_push(&out_insts, mm, 3U)) goto cleanup;
                    drop = true;
                } else if (in->op == SPV_OP_DECORATE || in->op == SPV_OP_DECORATE_ID ||
                           in->op == SPV_OP_DECORATE_STRING || in->op == SPV_OP_NAME ||
                           in->op == SPV_OP_MEMBER_NAME) {
                    uint32_t target = (in->len >= 2U) ? in->words[1] : 0U;
                    if (target < bound && (id_in_func[target] || is_const_id[target]) && !id_alive[target]) {
                        drop = true;
                    }
                }
            }
            if (!drop) {
                if (!inst_list_push(&out_insts, in->words, in->len)) {
                    goto cleanup;
                }
            }
        }

        if (i == last_cap_idx) {
            for (size_t k = 0U; k < new_caps.count; ++k) {
                if (!inst_list_push(&out_insts, new_caps.items[k].words, new_caps.items[k].len)) {
                    goto cleanup;
                }
            }
            for (size_t k = 0U; k < new_exts.count; ++k) {
                if (!inst_list_push(&out_insts, new_exts.items[k].words, new_exts.items[k].len)) {
                    goto cleanup;
                }
            }
        }
        if (have_dec && i == last_dec_idx) {
            for (size_t k = 0U; k < new_decs.count; ++k) {
                if (!inst_list_push(&out_insts, new_decs.items[k].words, new_decs.items[k].len)) {
                    goto cleanup;
                }
            }
            emitted_decs = true;
        }
        if (!load_at_b0 && i == insert_after_idx) {
            for (size_t k = 0U; k < injected_load.count; ++k) {
                if (!inst_list_push(&out_insts, injected_load.items[k].words, injected_load.items[k].len)) {
                    goto cleanup;
                }
            }
            emitted_load = true;
        }
        for (uint32_t sp = 0U; sp < 4U; ++sp) {
            if (i == rec_pos[sp]) {
                if (load_at_b0 && sp == 0U && !emitted_load) {
                    for (size_t k = 0U; k < injected_load.count; ++k) {
                        if (!inst_list_push(&out_insts, injected_load.items[k].words, injected_load.items[k].len)) {
                            goto cleanup;
                        }
                    }
                    emitted_load = true;
                }
                for (size_t k = 0U; k < injected_rec[sp].count; ++k) {
                    if (!inst_list_push(&out_insts, injected_rec[sp].items[k].words, injected_rec[sp].items[k].len)) {
                        goto cleanup;
                    }
                }
            }
            if (i == recon_pos[sp]) {
                for (size_t k = 0U; k < injected_recon[sp].count; ++k) {
                    if (!inst_list_push(&out_insts, injected_recon[sp].items[k].words, injected_recon[sp].items[k].len)) {
                        goto cleanup;
                    }
                }
            }
        }
    }
    if (!emitted_load) {
        goto cleanup;
    }

    /* 11. Serialize final SPIR-V binary */
    size_t total_words = 5U;
    for (size_t i = 0U; i < out_insts.count; ++i) {
        total_words += out_insts.items[i].len;
    }

    result_buf = (uint32_t *)malloc(total_words * sizeof(uint32_t));
    if (!result_buf) {
        goto cleanup;
    }
    result_buf[0] = in_words[0];
    result_buf[1] = in_words[1];
    result_buf[2] = in_words[2];
    result_buf[3] = next_id;
    result_buf[4] = in_words[4];

    size_t wp = 5U;
    for (size_t i = 0U; i < out_insts.count; ++i) {
        memcpy(&result_buf[wp], out_insts.items[i].words, (size_t)out_insts.items[i].len * sizeof(uint32_t));
        wp += out_insts.items[i].len;
    }

    *out_words = result_buf;
    *out_word_count = total_words;
    result_buf = NULL;
    if (out_stats) {
        out_stats->orig_sdot_count = FSR4_3SCALE_SDOT_COUNT;
        out_stats->patched_sdot_count = rem_sdot;
        out_stats->orig_word_count = (uint32_t)in_word_count;
        out_stats->patched_word_count = (uint32_t)total_words;
        out_stats->scratch_stride_u32 = scratch_stride;
    }
    ok = true;

cleanup:
    free(result_buf);
    free(op_scratch);
    free(worklist);
    free(blk_pin);
    free(edge_next);
    free(edge_to);
    free(edge_head);
    free(lbl_to_blk);
    free(inst_blk);
    free(id_alive);
    free(id_in_func);
    free(is_head_fdiv);
    free(use_idx1);
    free(use_idx0);
    free(use_cnt);
    free(used_by_neg);
    free(used_by_pos);
    free(const_live);
    free(is_const_id);
    free(is_f32_const);
    free(f32_const_val);
    free(is_u32_const);
    free(u32_const_val);
    free(def_idx);
    inst_list_free(&out_insts);
    for (uint32_t sp = 0U; sp < 4U; ++sp) {
        inst_list_free(&injected_recon[sp]);
        inst_list_free(&injected_rec[sp]);
    }
    inst_list_free(&injected_load);
    inst_list_free(&new_types);
    inst_list_free(&new_decs);
    inst_list_free(&new_exts);
    inst_list_free(&new_caps);
    inst_list_free(&orig);
    return ok;
}
