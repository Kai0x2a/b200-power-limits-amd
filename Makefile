NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= -gencode arch=compute_100a,code=sm_100a
LIBS = -L/usr/local/cuda/targets/x86_64-linux/lib/stubs -lnvidia-ml -lcuda

all: build/lm build/smclock

build/lm: kernel/lm.cu kernel/cap.cuh kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/lm.cu $(LIBS)

build/smclock: kernel/smclock.cu kernel/ptx.cuh
	@mkdir -p build
	$(NVCC) -Ikernel $(ARCH) -O3 -std=c++17 -lineinfo -o $@ kernel/smclock.cu $(LIBS)

cfg:
	python3 harness/configs.py

clean:
	rm -rf build

.PHONY: all cfg clean
