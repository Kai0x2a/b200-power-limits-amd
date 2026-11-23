NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= -gencode arch=compute_100a,code=sm_100a
LIBS = -L/usr/local/cuda/targets/x86_64-linux/lib/stubs -lnvidia-ml -lcuda

all: build/lm build/lq build/smclock build/ridge/ridge build/ridge_below/below

build/lm: kernel/lm.cu kernel/cap.cuh kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/lm.cu $(LIBS)

build/lq: kernel/lq.cu kernel/cap.cuh kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/lq.cu $(LIBS)

build/smclock: kernel/smclock.cu kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/smclock.cu $(LIBS)

build/ridge/ridge: kernel/ridge/ridge.cu kernel/ridge/host.cuh kernel/ptx.cuh
	@mkdir -p build/ridge
	$(NVCC) -Ikernel/ridge $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/ridge/ridge.cu $(LIBS)

build/ridge_below/below: kernel/ridge/below.cu kernel/ridge/host.cuh kernel/ptx.cuh
	@mkdir -p build/ridge_below
	$(NVCC) -Ikernel/ridge $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/ridge/below.cu $(LIBS)

# phase C of results/ridge_below.md: make build/ridge_bx/<tag> builds kernel/ridge/bx_<tag>.cu (tags ring, ts, box, mp)
build/ridge_bx/%: kernel/ridge/bx_%.cu kernel/ridge/host.cuh kernel/ptx.cuh
	@mkdir -p build/ridge_bx
	$(NVCC) -Ikernel/ridge $(ARCH) -O3 -std=c++17 -lineinfo -o $@ $< $(LIBS)

ridge: build/ridge/ridge
below: build/ridge_below/below build/ridge_bx/ring build/ridge_bx/ts build/ridge_bx/box build/ridge_bx/mp

cfg:
	python3 harness/configs.py

clean:
	rm -rf build

.PHONY: all cfg clean ridge below
