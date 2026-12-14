#include "cuda_kernels.cuh"

#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

// Exact CPU reference matching L2/main.cpp clamped 3x3 convolution
std::vector<int> convolveCPU(const std::vector<int> &F, int n, int m,
                             const int *C) {
  std::vector<int> out(static_cast<size_t>(n) * m);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      int sum = 0;
      for (int di = -1; di <= 1; ++di) {
        int ri = std::max(0, std::min(n - 1, i + di));
        for (int dj = -1; dj <= 1; ++dj) {
          int cj = std::max(0, std::min(m - 1, j + dj));
          sum += F[static_cast<size_t>(ri) * m + cj] * C[(di + 1) * 3 + (dj + 1)];
        }
      }
      out[static_cast<size_t>(i) * m + j] = sum;
    }
  }
  return out;
}

bool verifyEqual(const std::vector<int> &got, const std::vector<int> &expected,
                 int n, int m, const std::string &label) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      size_t idx = static_cast<size_t>(i) * m + j;
      if (got[idx] != expected[idx]) {
        std::cerr << "FAIL [" << label << "] at (" << i << ", " << j
                  << "): got " << got[idx] << ", expected " << expected[idx]
                  << "\n";
        return false;
      }
    }
  }
  std::cout << "PASS [" << label << "]\n";
  return true;
}

} // namespace

int main() {
  const int h_C[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  uploadKernelToConstant(h_C);

  struct Case {
    int n;
    int m;
  };
  const Case cases[] = {{1, 1}, {1, 17}, {17, 1}, {10, 10}, {65, 130}, {1000, 1000}};
  const int blockSizes[] = {8, 16, 32};

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> dist(0, 9);

  bool allPassed = true;

  for (const auto &tc : cases) {
    const size_t total = static_cast<size_t>(tc.n) * tc.m;
    const size_t bytes = total * sizeof(int);

    std::vector<int> h_in(total);
    for (size_t idx = 0; idx < total; ++idx) {
      h_in[idx] = dist(rng);
    }
    const std::vector<int> expected = convolveCPU(h_in, tc.n, tc.m, h_C);

    int *d_in = nullptr;
    int *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    std::vector<int> h_out(total);

    for (int b : blockSizes) {
      const std::string tag =
          std::to_string(tc.n) + "x" + std::to_string(tc.m) + " b=" + std::to_string(b);

      // Mode 1: Naive 2D
      CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_out, 0, bytes));
      launchNaive2D(d_in, d_out, tc.n, tc.m, b);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      allPassed &= verifyEqual(h_out, expected, tc.n, tc.m, "naive " + tag);

      // Mode 2: Shared-Memory Tiled 2D
      CUDA_CHECK(cudaMemset(d_out, 0, bytes));
      launchSharedTiled2D(d_in, d_out, tc.n, tc.m, b);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      allPassed &= verifyEqual(h_out, expected, tc.n, tc.m, "shared " + tag);

      // Mode 3: In-Place 2-Pass Ghost Tile
      CUDA_CHECK(cudaMemcpy(d_out, h_in.data(), bytes, cudaMemcpyHostToDevice));
      launchInPlaceGhost(d_out, tc.n, tc.m, b);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
      allPassed &= verifyEqual(h_out, expected, tc.n, tc.m, "inplace " + tag);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
  }

  if (!allPassed) {
    std::cerr << "One or more CUDA kernel tests FAILED.\n";
    return 1;
  }
  std::cout << "All 54 CUDA kernel tests passed!\n";
  return 0;
}
