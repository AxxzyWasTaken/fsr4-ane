# SPDX-License-Identifier: MIT

.PHONY: all hybrid layer test bench-vane clean

all: hybrid layer

hybrid:
	$(MAKE) -C fsr4-ane-hybrid all

layer: hybrid
	$(MAKE) -C fsr4-ane-layer all

test:
	$(MAKE) -C fsr4-ane-hybrid test
	$(MAKE) -C fsr4-ane-layer test

bench-vane:
	./tools/bench_fsr4_vane.sh

clean:
	$(MAKE) -C fsr4-ane-hybrid clean
	$(MAKE) -C fsr4-ane-layer clean
	rm -rf build
