# SPDX-License-Identifier: MIT
# Build system for libfsr4_hybrid (Borealis FP16 shaders + ARM64 static library + host tests)

ARM64_CC      ?= aarch64-linux-gnu-gcc
ARM64_AR      ?= aarch64-linux-gnu-ar
HOST_CC       ?= gcc
HOST_AR       ?= ar
GLSLC         ?= glslc
SPIRV_VAL     ?= spirv-val
PYTHON3       ?= python3
LAYER_DIR     ?= ../fsr4-ane-layer

WARN_FLAGS    := -Wall -Wextra -Werror -Wpedantic
COMMON_CFLAGS := -std=c11 -O2 -g $(WARN_FLAGS) -Iinclude -Ishaders/generated
LIB_CFLAGS    := $(COMMON_CFLAGS) -fPIC

BUILD_DIR     := build
GEN_DIR       := shaders/generated

SHADERS       := scale1_stem_enc \
                 scale1_dec_head \
                 tile_pack_s2d \
                 gpu_unet_conv1x1 \
                 gpu_unet_dw3x3 \
                 gpu_unet_dense3x3 \
                 gpu_unet_pconv3x3 \
                 gpu_unet_down2x2 \
                 gpu_unet_up2x2_skip \
                 tile_stitch \
                 gpu_unet_stem_s2d \
                 gpu_unet_s1_block \
                 gpu_unet_s1_block_head \
                 gpu_unet_s2_block \
                 gpu_unet_s3_block \
                 gpu_unet_s1_block_cmat \
                 gpu_unet_s1_block_head_cmat \
                 gpu_unet_s1_block_down_cmat \
                 gpu_unet_s2_block_cmat \
                 gpu_unet_s2_block_down_cmat \
                 gpu_unet_s2_block_up_cmat \
                 gpu_unet_s3_block_cmat \
                 gpu_unet_s3_block_up_cmat \
                 gpu_unet_down2x2_packed \
                 gpu_unet_down2x2_packed_cmat \
                 gpu_unet_down2x2_ane \
                 gpu_unet_down2x2_ane_cmat \
                 gpu_unet_up2x2_packed \
                 gpu_unet_up2x2_packed_cmat \
                 gpu_unet_up2x2_ane \
                 gpu_unet_up2x2_ane_cmat \
                 gpu_unet_head_d2s

BDA_SHADERS   := gpu_unet_s1_block_cmat_bda \
                 gpu_unet_s1_block_down_cmat_bda \
                 gpu_unet_s2_block_cmat_bda \
                 gpu_unet_s2_block_down_cmat_bda \
                 gpu_unet_s2_block_up_cmat_bda \
                 gpu_unet_s3_block_cmat_bda \
                 gpu_unet_s3_block_up_cmat_bda

SPV_FILES     := $(patsubst %,$(GEN_DIR)/%.spv,$(SHADERS)) \
                 $(patsubst %,$(GEN_DIR)/%.spv,$(BDA_SHADERS))
SPV_HEADERS   := $(patsubst %,$(GEN_DIR)/%_spv.h,$(SHADERS)) \
                 $(patsubst %,$(GEN_DIR)/%_spv.h,$(BDA_SHADERS))

LIB_SRCS      := src/fsr4_hybrid_layout.c \
                 src/tile_planner.c \
                 src/fsr4_hybrid_policy.c \
                 src/fsr4_hybrid_shaders.c \
                 src/fsr4_hybrid_weights.c

ARM64_OBJS    := $(patsubst src/%.c,$(BUILD_DIR)/arm64/%.o,$(LIB_SRCS))
HOST_OBJS     := $(patsubst src/%.c,$(BUILD_DIR)/host/%.o,$(LIB_SRCS))

ARM64_LIB     := $(BUILD_DIR)/libfsr4_hybrid.a
ARM64_BENCH   := $(BUILD_DIR)/fsr4-hybrid-bench
HOST_LIB      := $(BUILD_DIR)/libfsr4_hybrid_host.a
HOST_TEST_BIN := $(BUILD_DIR)/test_fsr4_hybrid

.PHONY: all shaders arm64 bench host test clean
.PRECIOUS: $(SPV_FILES)

all: shaders arm64 bench test

shaders: $(SPV_HEADERS)

$(GEN_DIR)/%_bda.spv: shaders/%.comp shaders/common_fp16.glsl shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) --target-env=vulkan1.3 -O -DFSR4_USE_BDA=1 $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/%.spv: shaders/%.comp shaders/common_fp16.glsl shaders/cmat8_fp16.glsl
	@mkdir -p $(GEN_DIR)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@
	@if command -v $(SPIRV_VAL) >/dev/null 2>&1; then \
		$(SPIRV_VAL) --target-env vulkan1.3 $@; \
	fi

$(GEN_DIR)/%_spv.h: $(GEN_DIR)/%.spv shaders/spv_to_c.py
	$(PYTHON3) shaders/spv_to_c.py $< $@ fsr4_spv_$*

$(BUILD_DIR)/arm64/%.o: src/%.c $(SPV_HEADERS)
	@mkdir -p $(BUILD_DIR)/arm64
	$(ARM64_CC) $(LIB_CFLAGS) -c $< -o $@

arm64: $(ARM64_LIB)

$(ARM64_LIB): $(ARM64_OBJS)
	$(ARM64_AR) rcs $@ $(ARM64_OBJS)

bench: $(ARM64_BENCH)

$(ARM64_BENCH): bench/fsr4_hybrid_bench.c $(ARM64_LIB)
	@mkdir -p $(BUILD_DIR)
	$(ARM64_CC) -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -idirafter /usr/include $< $(ARM64_LIB) -ldl -lm -o $@

$(BUILD_DIR)/host/%.o: src/%.c $(SPV_HEADERS)
	@mkdir -p $(BUILD_DIR)/host
	$(HOST_CC) $(LIB_CFLAGS) -c $< -o $@

host: $(HOST_LIB)

$(HOST_LIB): $(HOST_OBJS)
	$(HOST_AR) rcs $@ $(HOST_OBJS)

$(HOST_TEST_BIN): tests/test_fsr4_hybrid.c $(HOST_LIB)
	@mkdir -p $(BUILD_DIR)
	$(HOST_CC) $(COMMON_CFLAGS) -I$(LAYER_DIR)/include $< $(HOST_LIB) -lm -o $@

test: $(HOST_TEST_BIN)
	./$(HOST_TEST_BIN)

clean:
	rm -rf $(BUILD_DIR) $(GEN_DIR)
