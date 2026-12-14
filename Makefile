CXX = g++
CXXFLAGS = -O3 -std=c++11 -pthread
NVCC = nvcc
NVCCFLAGS = -O3 -arch=sm_75

all: generate main_cpu main_cuda test_k

generate: generate.cpp
	$(CXX) $(CXXFLAGS) generate.cpp -o generate

main_cpu: main_cpu.cpp
	$(CXX) $(CXXFLAGS) main_cpu.cpp -o main_cpu

main_cuda: main.cu cuda_kernels.cuh
	$(NVCC) $(NVCCFLAGS) main.cu -o main_cuda

test_k: test_kernels.cu cuda_kernels.cuh
	$(NVCC) $(NVCCFLAGS) test_kernels.cu -o test_k

clean:
	rm -f generate main_cpu main_cuda test_k *.o date.txt output*.txt
