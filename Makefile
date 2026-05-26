NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++14
LDFLAGS ?= -lcublas

.PHONY: all clean

all: gpu_stress

gpu_stress: gpu_stress.cu
	tmp="$@.tmp.$$$$"; \
	$(NVCC) $(CXXFLAGS) -Xcompiler -pthread $< -o "$$tmp" $(LDFLAGS); \
	mv -f "$$tmp" $@

clean:
	rm -f gpu_stress
