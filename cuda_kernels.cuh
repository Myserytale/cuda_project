#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d -> %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err__));                                 \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// 3x3 convolution kernel stored in fast cached constant memory
__constant__ int d_C[9];

// Upload 3x3 row-major host kernel into __constant__ memory
inline void uploadKernelToConstant(const int *h_C) {
  CUDA_CHECK(cudaMemcpyToSymbol(d_C, h_C, 9 * sizeof(int)));
}

// Clamped/replicated border indexing matching L2/main.cpp
__device__ __forceinline__ int clampIdx(int idx, int limit) {
  return idx < 0 ? 0 : (idx >= limit ? limit - 1 : idx);
}

// ---------------------------------------------------------------------------
// Mode 1: Out-of-place Naive 2D Global Memory Convolution
// ---------------------------------------------------------------------------
__global__ void naive2DKernel(const int *__restrict__ d_in,
                              int *__restrict__ d_out, int n, int m) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = blockIdx.y * blockDim.y + threadIdx.y;

  if (i >= n || j >= m) {
    return;
  }

  int sum = 0;
  for (int di = -1; di <= 1; ++di) {
    int ri = clampIdx(i + di, n);
    int kRow = (di + 1) * 3;
    for (int dj = -1; dj <= 1; ++dj) {
      int cj = clampIdx(j + dj, m);
      sum += d_in[ri * m + cj] * d_C[kRow + (dj + 1)];
    }
  }
  d_out[i * m + j] = sum;
}

inline void launchNaive2D(const int *d_in, int *d_out, int n, int m,
                          int blockDimXY = 16) {
  if (n <= 0 || m <= 0) {
    return;
  }
  int b = (blockDimXY > 0 && blockDimXY <= 32) ? blockDimXY : 16;
  dim3 block(b, b);
  dim3 grid((m + b - 1) / b, (n + b - 1) / b);
  naive2DKernel<<<grid, block>>>(d_in, d_out, n, m);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Mode 2: Out-of-place Shared-Memory Tiled 2D Convolution
// ---------------------------------------------------------------------------
__global__ void sharedTiled2DKernel(const int *__restrict__ d_in,
                                    int *__restrict__ d_out, int n, int m) {
  extern __shared__ int tile[];

  const int shW = blockDim.x + 2;
  const int shH = blockDim.y + 2;
  const int totalShared = shW * shH;

  const int blockStartRow = blockIdx.y * blockDim.y;
  const int blockStartCol = blockIdx.x * blockDim.x;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int blockThreads = blockDim.x * blockDim.y;

  // Cooperatively load tile + 1-pixel clamped halo into shared memory
  for (int idx = tid; idx < totalShared; idx += blockThreads) {
    int sRow = idx / shW;
    int sCol = idx % shW;
    int gRow = clampIdx(blockStartRow - 1 + sRow, n);
    int gCol = clampIdx(blockStartCol - 1 + sCol, m);
    tile[idx] = d_in[gRow * m + gCol];
  }

  __syncthreads();

  int j = blockStartCol + threadIdx.x;
  int i = blockStartRow + threadIdx.y;
  if (i >= n || j >= m) {
    return;
  }

  int sum = 0;
  for (int di = -1; di <= 1; ++di) {
    int sRow = threadIdx.y + 1 + di;
    int kRow = (di + 1) * 3;
    for (int dj = -1; dj <= 1; ++dj) {
      int sCol = threadIdx.x + 1 + dj;
      sum += tile[sRow * shW + sCol] * d_C[kRow + (dj + 1)];
    }
  }
  d_out[i * m + j] = sum;
}

inline void launchSharedTiled2D(const int *d_in, int *d_out, int n, int m,
                                int blockDimXY = 16) {
  if (n <= 0 || m <= 0) {
    return;
  }
  int b = (blockDimXY > 0 && blockDimXY <= 32) ? blockDimXY : 16;
  dim3 block(b, b);
  dim3 grid((m + b - 1) / b, (n + b - 1) / b);
  size_t shMemBytes = static_cast<size_t>(b + 2) * (b + 2) * sizeof(int);
  sharedTiled2DKernel<<<grid, block, shMemBytes>>>(d_in, d_out, n, m);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Mode 3: Lab-2-Faithful In-Place 2-Pass Tile-Perimeter Ghost Convolution
// Pass 1 snapshots the 1-pixel perimeter of each disjoint tile into O(tiles*(tileH+tileW))
// auxiliary memory; the kernel boundary acts as the global barrier; Pass 2 updates
// each tile in-place inside d_F without allocating a second n x m matrix.
// ---------------------------------------------------------------------------
__global__ void snapshotTileHalosKernel(const int *__restrict__ d_F,
                                        int *__restrict__ d_halos, int n, int m,
                                        int tileH, int tileW) {
  const int tileIdx = blockIdx.y * gridDim.x + blockIdx.x;
  const int haloStride = 2 * (tileW + 2) + 2 * tileH;
  int *halo = d_halos + tileIdx * haloStride;

  const int blockStartRow = blockIdx.y * tileH;
  const int blockStartCol = blockIdx.x * tileW;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int blockThreads = blockDim.x * blockDim.y;

  const int topLen = tileW + 2;
  const int topBotLen = 2 * topLen;

  for (int idx = tid; idx < haloStride; idx += blockThreads) {
    int gRow, gCol;
    if (idx < topLen) {
      // Top halo row (includes top-left and top-right corners)
      gRow = clampIdx(blockStartRow - 1, n);
      gCol = clampIdx(blockStartCol - 1 + idx, m);
    } else if (idx < topBotLen) {
      // Bottom halo row (includes bottom-left and bottom-right corners)
      int c = idx - topLen;
      gRow = clampIdx(blockStartRow + tileH, n);
      gCol = clampIdx(blockStartCol - 1 + c, m);
    } else if (idx < topBotLen + tileH) {
      // Left halo column
      int r = idx - topBotLen;
      gRow = clampIdx(blockStartRow + r, n);
      gCol = clampIdx(blockStartCol - 1, m);
    } else {
      // Right halo column
      int r = idx - topBotLen - tileH;
      gRow = clampIdx(blockStartRow + r, n);
      gCol = clampIdx(blockStartCol + tileW, m);
    }
    halo[idx] = d_F[gRow * m + gCol];
  }
}

__global__ void convolveInPlaceTileKernel(int *__restrict__ d_F,
                                          const int *__restrict__ d_halos,
                                          int n, int m, int tileH, int tileW) {
  extern __shared__ int tile[];

  const int shW = tileW + 2;
  const int tileIdx = blockIdx.y * gridDim.x + blockIdx.x;
  const int haloStride = 2 * (tileW + 2) + 2 * tileH;
  const int *halo = d_halos + tileIdx * haloStride;

  const int blockStartRow = blockIdx.y * tileH;
  const int blockStartCol = blockIdx.x * tileW;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int blockThreads = blockDim.x * blockDim.y;

  // Step 1: Load this block's own disjoint interior tile from d_F
  const int interiorCount = tileH * tileW;
  for (int idx = tid; idx < interiorCount; idx += blockThreads) {
    int ly = idx / tileW;
    int lx = idx % tileW;
    int gRow = clampIdx(blockStartRow + ly, n);
    int gCol = clampIdx(blockStartCol + lx, m);
    tile[(ly + 1) * shW + (lx + 1)] = d_F[gRow * m + gCol];
  }

  // Step 2: Load the pre-snapshotted 1-pixel perimeter from d_halos
  const int topLen = tileW + 2;
  const int topBotLen = 2 * topLen;
  for (int idx = tid; idx < haloStride; idx += blockThreads) {
    if (idx < topLen) {
      tile[idx] = halo[idx];
    } else if (idx < topBotLen) {
      int c = idx - topLen;
      tile[(tileH + 1) * shW + c] = halo[idx];
    } else if (idx < topBotLen + tileH) {
      int r = idx - topBotLen;
      tile[(r + 1) * shW] = halo[idx];
    } else {
      int r = idx - topBotLen - tileH;
      tile[(r + 1) * shW + (tileW + 1)] = halo[idx];
    }
  }

  __syncthreads();

  // Step 3: Compute convolution from shared memory and write back in-place
  for (int idx = tid; idx < interiorCount; idx += blockThreads) {
    int ly = idx / tileW;
    int lx = idx % tileW;
    int gy = blockStartRow + ly;
    int gx = blockStartCol + lx;

    if (gy < n && gx < m) {
      int sum = 0;
      for (int di = -1; di <= 1; ++di) {
        int sRow = ly + 1 + di;
        int kRow = (di + 1) * 3;
        for (int dj = -1; dj <= 1; ++dj) {
          int sCol = lx + 1 + dj;
          sum += tile[sRow * shW + sCol] * d_C[kRow + (dj + 1)];
        }
      }
      d_F[gy * m + gx] = sum;
    }
  }
}

inline void launchInPlaceGhost(int *d_F, int n, int m, int rowsPerStripe,
                               int blockDimX) {
  if (n <= 0 || m <= 0) {
    return;
  }
  const int tileSize = (rowsPerStripe > 0 && rowsPerStripe <= 64) ? rowsPerStripe : 64;
  const int b = (blockDimX > 0 && blockDimX <= 32) ? blockDimX : 16;

  dim3 block(b, b);
  dim3 grid((m + tileSize - 1) / tileSize, (n + tileSize - 1) / tileSize);

  const size_t numTiles = static_cast<size_t>(grid.x) * grid.y;
  const size_t haloStride = static_cast<size_t>(2 * (tileSize + 2) + 2 * tileSize);
  int *d_halos = nullptr;
  CUDA_CHECK(cudaMalloc(&d_halos, numTiles * haloStride * sizeof(int)));

  snapshotTileHalosKernel<<<grid, block>>>(d_F, d_halos, n, m, tileSize, tileSize);
  CUDA_CHECK(cudaGetLastError());

  const size_t shMemBytes =
      static_cast<size_t>(tileSize + 2) * (tileSize + 2) * sizeof(int);
  convolveInPlaceTileKernel<<<grid, block, shMemBytes>>>(d_F, d_halos, n, m,
                                                         tileSize, tileSize);
  CUDA_CHECK(cudaGetLastError());

  CUDA_CHECK(cudaFree(d_halos));
}

inline void launchInPlaceGhost(int *d_F, int n, int m, int blockDimXY = 16) {
  launchInPlaceGhost(d_F, n, m, 64, blockDimXY);
}
