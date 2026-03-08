# 2D wave equation solver - targets H100 (sm_90), needs cuSPARSE

NVCC = nvcc
ARCH = -arch=sm_90
# -lineinfo keeps debug symbols without hurting perf
NVCCFLAGS = $(ARCH) -O3 -lineinfo -Xcompiler -Wall

all: wave2d

# links against cuSPARSE for the Part B solver
wave2d: src/wave2d.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $< -lm -lcusparse

# also cleans up .bin files left in the project root after a run
clean:
	rm -f wave2d *.bin

.PHONY: all clean
