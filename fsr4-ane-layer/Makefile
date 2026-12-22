# SPDX-License-Identifier: MIT
# Build system for VK_LAYER_AURORA_fsr4_ane (ARM64 native Vulkan layer + host x86_64 tests)

ARM64_CC      ?= aarch64-linux-gnu-gcc
HOST_CC       ?= gcc
GLSLC         ?= glslc
SPIRV_VAL     ?= spirv-val
PYTHON3       ?= python3

HYBRID_DIR    ?= ../fsr4-ane-hybrid
HYBRID_INC    := $(HYBRID_DIR)/include
HYBRID_ARM64  := $(HYBRID_DIR)/build/libfsr4_hybrid.a
HYBRID_HOST   := $(HYBRID_DIR)/build/libfsr4_hybrid_host.a

WARN_FLAGS    := -Wall -Wextra -Werror -Wpedantic -Wno-unused-function
COMMON_CFLAGS := -std=c11 -O2 -g $(WARN_FLAGS) -Iinclude -Isrc -Ishaders/generated -I$(HYBRID_INC)
LAYER_CFLAGS  := $(COMMON_CFLAGS) -fPIC -fvisibility=hidden -DVK_NO_PROTOTYPES
LAYER_LDFLAGS := -shared -Wl,--as-needed -Wl,--no-undefined -Wl,--exclude-libs,ALL -lpthread -lm

BUILD_DIR     := build
GEN_DIR       := shaders/generated
E2E_GEN_DIR   := e2e/shaders/generated

SPV_HEADERS   := $(GEN_DIR)/fsr4_pack_s2d_spv.h \
                 $(GEN_DIR)/fsr4_unpack_d2s_spv.h \
                 $(GEN_DIR)/fsr4_planar_copy_spv.h \
                 $(GEN_DIR)/fsr4_stem_s2d_sampled_spv.h \
                 $(GEN_DIR)/fsr4_tile_pack_sampled_spv.h \
                 $(GEN_DIR)/fsr4_scratch_unpack_spv.h \
                 $(GEN_DIR)/fsr4_scratch_pack_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_scratch_in_cmat_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_scratch_out_cmat_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_head_bda_gpu_cmat_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_head_bda_ane_cmat_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_scratch_in_cmat_bda_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_scratch_out_cmat_bda_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_head_bda_gpu_cmat_bda_spv.h \
                 $(GEN_DIR)/gpu_unet_s1_block_head_bda_ane_cmat_bda_spv.h \
                 $(GEN_DIR)/fsr4_ane_head_pack_spv.h \
                 $(GEN_DIR)/mlfi_stageB_pack_spv.h \
                 $(GEN_DIR)/mlfi_stageB_unpack_softmax_spv.h \
                 $(GEN_DIR)/mlfi_tiled16_copy_spv.h

E2E_SPV_HEADERS := $(E2E_GEN_DIR)/e2e_pre_marker_spv.h \
                   $(E2E_GEN_DIR)/e2e_post_marker_spv.h \
                   $(E2E_GEN_DIR)/e2e_sentinel_noop_spv.h \
                   $(E2E_GEN_DIR)/e2e_scratch_post_marker_spv.h

LAYER_SRCS    := src/ane_h16_runtime.c \
                 src/fsr4_dll_extract.c \
                 src/vk_dispatch.c \
                 src/vk_ane_interop.c \
                 src/vk_hybrid_exec.c \
                 src/vk_mlfi_exec.c \
                 src/vk_postpass_spirv.c \
                 src/vk_sentinel_submit.c

ARM64_OBJS    := $(patsubst src/%.c,$(BUILD_DIR)/arm64/%.o,$(LAYER_SRCS))
ARM64_SO      := $(BUILD_DIR)/libVkLayer_aurora_fsr4_ane.so
ARM64_E2E_BIN := $(BUILD_DIR)/fsr4-layer-e2e

HOST_TEST_BIN := $(BUILD_DIR)/test_fsr4_ane_layer

.PHONY: all shaders arm64 e2e test clean
.PRECIOUS: $(GEN_DIR)/%.spv $(E2E_GEN_DIR)/%.spv

all: arm64 e2e test

shaders: $(SPV_HEADERS) $(E2E_SPV_HEADERS)

$(GEN_DIR)/fsr4_stem_s2d_sampled.spv: shaders/fsr4_stem_s2d_sampled.comp $(HYBRID_DIR)/shaders/common_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@

$(GEN_DIR)/fsr4_tile_pack_sampled.spv: shaders/fsr4_tile_pack_sampled.comp $(HYBRID_DIR)/shaders/common_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@

$(GEN_DIR)/fsr4_scratch_unpack.spv: shaders/fsr4_scratch_unpack.comp $(HYBRID_DIR)/shaders/common_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@

$(GEN_DIR)/fsr4_scratch_pack.spv: shaders/fsr4_scratch_pack.comp $(HYBRID_DIR)/shaders/common_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/fsr4_ane_head_pack.spv: shaders/fsr4_ane_head_pack.comp $(HYBRID_DIR)/shaders/common_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_scratch_in_cmat.spv: shaders/gpu_unet_s1_block_scratch_in_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_scratch_out_cmat.spv: shaders/gpu_unet_s1_block_scratch_out_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_head_bda_gpu_cmat.spv: shaders/gpu_unet_s1_block_head_bda_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_HEAD_SRC_PLANAR=0 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_head_bda_ane_cmat.spv: shaders/gpu_unet_s1_block_head_bda_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_HEAD_SRC_PLANAR=1 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_scratch_in_cmat_bda.spv: shaders/gpu_unet_s1_block_scratch_in_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_USE_BDA=1 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_scratch_out_cmat_bda.spv: shaders/gpu_unet_s1_block_scratch_out_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_USE_BDA=1 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_head_bda_gpu_cmat_bda.spv: shaders/gpu_unet_s1_block_head_bda_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_USE_BDA=1 -DFSR4_HEAD_SRC_PLANAR=0 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/gpu_unet_s1_block_head_bda_ane_cmat_bda.spv: shaders/gpu_unet_s1_block_head_bda_cmat.comp $(HYBRID_DIR)/shaders/common_fp16.glsl $(HYBRID_DIR)/shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 -DFSR4_USE_BDA=1 -DFSR4_HEAD_SRC_PLANAR=1 -I$(HYBRID_DIR)/shaders $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/mlfi_stageB_pack.spv: shaders/mlfi_stageB_pack.comp
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/mlfi_stageB_unpack_softmax.spv: shaders/mlfi_stageB_unpack_softmax.comp
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/mlfi_tiled16_copy.spv: shaders/mlfi_tiled16_copy.comp
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.3 $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/%.spv: shaders/%.comp
	@mkdir -p $(GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

$(GEN_DIR)/%_spv.h: $(GEN_DIR)/%.spv shaders/spv_to_c.py
	$(PYTHON3) shaders/spv_to_c.py $< $@ $*_spv

$(E2E_GEN_DIR)/%.spv: e2e/shaders/%.comp
	@mkdir -p $(E2E_GEN_DIR)
	$(GLSLC) -O --target-env=vulkan1.1 $< -o $@

$(E2E_GEN_DIR)/%_spv.h: $(E2E_GEN_DIR)/%.spv shaders/spv_to_c.py
	$(PYTHON3) shaders/spv_to_c.py $< $@ $*_spv

LAYER_HDRS    := include/fsr4_ane_protocol.h \
                 include/ane_accel_uapi.h \
                 src/ane_h16_runtime.h \
                 src/fsr4_dll_extract.h \
                 src/vk_hybrid_exec.h \
                 src/vk_mlfi_exec.h \
                 src/vk_postpass_spirv.h \
                 src/layer_internal.h

$(BUILD_DIR)/arm64/%.o: src/%.c $(LAYER_HDRS) $(SPV_HEADERS)
	@mkdir -p $(BUILD_DIR)/arm64
	$(ARM64_CC) $(LAYER_CFLAGS) -c $< -o $@

arm64: $(ARM64_SO)

$(ARM64_SO): $(ARM64_OBJS) $(HYBRID_ARM64) VkLayer_aurora_fsr4_ane.json
	$(ARM64_CC) $(ARM64_OBJS) $(HYBRID_ARM64) $(LAYER_LDFLAGS) -o $@
	cp VkLayer_aurora_fsr4_ane.json $(BUILD_DIR)/VkLayer_aurora_fsr4_ane.json

e2e: $(ARM64_E2E_BIN)

$(ARM64_E2E_BIN): e2e/fsr4_layer_e2e.c include/fsr4_ane_protocol.h $(E2E_SPV_HEADERS)
	@mkdir -p $(BUILD_DIR)
	$(ARM64_CC) -std=c11 -O2 -g -Wall -Wextra -Werror -Iinclude -I$(E2E_GEN_DIR) \
		e2e/fsr4_layer_e2e.c -Wl,--as-needed -o $@

$(HOST_TEST_BIN): tests/test_fsr4_ane_layer.c $(LAYER_SRCS) $(LAYER_HDRS) $(SPV_HEADERS) $(HYBRID_HOST)
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) $(COMMON_CFLAGS) -DVK_NO_PROTOTYPES \
		tests/test_fsr4_ane_layer.c \
		$(LAYER_SRCS) \
		$(HYBRID_HOST) \
		-lpthread -lm -o $@

test: $(HOST_TEST_BIN)
	./$(HOST_TEST_BIN)

clean:
	rm -rf $(BUILD_DIR) $(GEN_DIR) $(E2E_GEN_DIR)
