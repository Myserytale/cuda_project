# Lab 2 → CUDA: 2D Image Convolution Report & Lab 2 Comparison

## 1. Problem Overview & CUDA Architecture

This project converts **Laboratory 2 (In-Place 2D Image Convolution)** from multi-threaded CPU (`L2/main.cpp` using `std::thread` and Java `Thread`) to **CUDA** running on Google Colab's **NVIDIA Tesla T4** GPU.

- **Input**: Matrix $F(n \times m)$ of integers (`0..9`) and $3 \times 3$ kernel $C$ ($k = 3$), read into flat 1D row-major memory (`F[i * m + j]`).
- **Border Padding**: Clamped / replicated edge pixels (`top = max(0, i-1)`, `bottom = min(n-1, i+1)`, `left = max(0, j-1)`, `right = min(m-1, j+1)`), identical to `L2/main.cpp`.
- **Constant Memory**: The $3 \times 3$ kernel $C$ is copied once into `__constant__ int d_C[9]` via `cudaMemcpyToSymbol`, broadcasting weights to all threads in a warp.
- **Hardware & Toolchain**:
  - **GPU**: NVIDIA Tesla T4 (Turing, Compute Capability `7.5`, `15,360 MiB` GDDR6 VRAM)
  - **Compiler**: `nvcc` CUDA 13.0 (`-O3 -arch=sm_75`)
  - **Verification**: Every single trial across all configurations passed byte-for-byte `cmp -s output.txt output_seq.txt` against `main_cpu`.

### Three Implemented CUDA Variants (`cuda_kernels.cuh`)

1. **`naive` (Out-of-Place Global Memory)**:
   Each thread `(i, j)` reads its 9 clamped neighbors from `d_in` in global VRAM and writes to `d_out`. Simple baseline requiring $2 \times O(nm)$ device memory.
2. **`shared` (Out-of-Place Shared-Memory Tiled)**:
   Each `b × b` block cooperatively loads a `(b + 2) × (b + 2)` tile (including its 1-pixel clamped halo) into dynamic `__shared__` memory, calls `__syncthreads()`, and computes from on-chip shared memory.
3. **`inplace` (Lab-2-Faithful 2-Pass Tile-Perimeter Snapshot)**:
   Preserves Lab 2's strict constraint (*no second full $n \times m$ matrix allocated*).
   - **Pass 1 (`snapshotTileHalosKernel`)**: Partitions `d_F` into disjoint `64 × 64` tiles and saves only the 1-pixel outer perimeter (`260` ints/tile) into `d_halos`.
   - **Implicit Barrier**: The kernel launch boundary on the default CUDA stream acts as the global synchronization barrier (replacing Lab 2's CPU `Barrier`).
   - **Pass 2 (`convolveInPlaceTileKernel`)**: Each block loads its disjoint `64 × 64` interior from `d_F` plus its saved perimeter from `d_halos` into `__shared__` memory (`66 × 66` ints $\approx 17.4\text{ KB}$), calls `__syncthreads()`, and writes the convolved pixels directly back into `d_F` in-place with zero inter-block race conditions.

---

## 2. Space Complexity Comparison (Lab 1 vs. Lab 2 vs. CUDA)

| Implementation | Matrix Allocation | Auxiliary Buffer ($10000 \times 10000$) | Total Working Memory | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Lab 1 CPU (Out-of-Place)** | $F + V$ ($2 \times 400\text{ MB}$) | $O(n \cdot m)$ | **800 MB** RAM | Two full matrices |
| **Lab 2 CPU In-Place ($p=16$)** | $F$ only ($400\text{ MB}$) | $16 \times 4 \times 10000 \times 4\text{ B} = 2.56\text{ MB}$ | **402.56 MB** RAM | Rolling row + ghost vectors |
| **CUDA `naive` / `shared`** | `d_in` + `d_out` ($2 \times 400\text{ MB}$) | `__shared__` tile ($< 4.6\text{ KB}$/block) | **800 MB** VRAM (+ 400 MB host) | Out-of-place on GPU |
| **CUDA `inplace` (2-Pass)** | `d_F` only ($400\text{ MB}$) | `d_halos`: $24{,}649 \times 260 \times 4\text{ B} = 25.63\text{ MB}$ | **425.63 MB** VRAM (+ 400 MB host) | **-46.8% VRAM** vs. out-of-place |

---

## 3. Empirical CUDA Benchmark Results (Tesla T4, Mean of 10 Runs)

All timings are measured using `cudaEvent_t` (after CUDA context warm-up) and compared against Colab's sequential CPU execution (`main_cpu 1`). Every run passed `cmp -s` verification (`10/10`).

### 3.1 Case 1: $10 \times 10$ ($k = 3$) — Colab CPU Seq = `1.33 µs`

| Mode | Block Size | Kernel Time (µs) | E2E Time (µs) | Kernel Speedup | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive` | 8×8 | 57.30 | 97.70 | 0.02x | 0.01x |
| `naive` | 16×16 | 40.30 | 71.30 | 0.03x | 0.02x |
| `naive` | 32×32 | 40.90 | 67.30 | 0.03x | 0.02x |
| `shared` | 8×8 | **40.00** | **66.00** | **0.03x** | **0.02x** |
| `shared` | 16×16 | 54.00 | 82.10 | 0.02x | 0.02x |
| `shared` | 32×32 | 53.90 | 87.20 | 0.02x | 0.02x |
| `inplace` | 8×8 | 94.60 | 126.80 | 0.01x | 0.01x |
| `inplace` | 16×16 | 88.30 | 114.40 | 0.02x | 0.01x |
| `inplace` | 32×32 | 90.80 | 119.60 | 0.01x | 0.01x |

### 3.2 Case 2: $1000 \times 1000$ ($k = 3$) — Colab CPU Seq = `4.124 ms` (`4124 µs`)

| Mode | Block Size | Kernel Time (ms) | E2E Time (ms) | Kernel Speedup | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive` | 8×8 | 0.0469 | 2.0895 | 87.93x | 1.97x |
| `naive` | 16×16 | **0.0455** | 2.1068 | **90.64x** | 1.96x |
| `naive` | 32×32 | 0.0498 | 2.1140 | 82.81x | 1.95x |
| `shared` | 8×8 | 0.0599 | 2.0841 | 68.85x | 1.98x |
| `shared` | 16×16 | 0.0642 | **2.0666** | 64.24x | **2.00x** |
| `shared` | 32×32 | 0.0789 | 2.1556 | 52.27x | 1.91x |
| `inplace` | 8×8 | 0.2700 | 2.2593 | 15.27x | 1.83x |
| `inplace` | 16×16 | 0.2431 | 2.2245 | 16.96x | 1.85x |
| `inplace` | 32×32 | 0.2687 | 2.2528 | 15.35x | 1.83x |

### 3.3 Case 3: $10000 \times 10000$ ($k = 3$) — Colab CPU Seq = `545.43 ms` (`545,429 µs`)

| Mode | Block Size | Kernel Time (ms) | E2E Time (ms) | Kernel Speedup | E2E Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `naive` | 8×8 | 6.9819 | 191.82 | 78.12x | 2.84x |
| `naive` | 16×16 | **4.1523** | 185.51 | **131.36x** | 2.94x |
| `naive` | 32×32 | 5.6567 | **185.41** | 96.42x | **2.94x** |
| `shared` | 8×8 | 7.3349 | 191.29 | 74.36x | 2.85x |
| `shared` | 16×16 | 7.6733 | 190.11 | 71.08x | 2.87x |
| `shared` | 32×32 | 9.4736 | 195.28 | 57.57x | 2.79x |
| `inplace` | 8×8 | 9.6497 | 196.34 | 56.52x | 2.78x |
| `inplace` | 16×16 | 5.5200 | 186.56 | 98.81x | 2.92x |
| `inplace` | 32×32 | 7.6366 | 189.24 | 71.42x | 2.88x |

---

## 4. Direct Comparison: CUDA (Tesla T4) vs. Lab 2 (C++ & Java)

The table below compares the best CUDA configurations on Tesla T4 against the Lab 2 multi-threaded CPU baselines recorded in `L2/Report.md` (run on local laptop hardware).

| Matrix Size | Implementation | Best Config | Compute Time | End-to-End Time | Speedup vs. Lab 2 C++ Seq | Speedup vs. Lab 2 Best CPU Parallel |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **10×10** | Lab 2 C++ Seq | $p=1$ | **5.0 µs** | 5.0 µs | 1.00x | — |
| **10×10** | Lab 2 C++ Threads | $p=2$ | 331.0 µs | 331.0 µs | 0.02x | 1.00x |
| **10×10** | Lab 2 Java Threads | $p=1$ / $p=2$ | 424 µs / 5.97 ms | — | 0.01x / <0.01x | — |
| **10×10** | CUDA `shared` / `naive` | `b=8` / `b=16` | 40.0 µs / 40.3 µs | 66.0 µs / 71.3 µs | 0.13x (kernel) | 8.28x vs. C++ $p=2$ |
| **1000×1000** | Lab 2 C++ Seq | $p=1$ | 2.71 ms | 2.71 ms | 1.00x | — |
| **1000×1000** | Lab 2 C++ Threads | $p=8$ | 1.66 ms | 1.66 ms | 1.63x | 1.00x |
| **1000×1000** | Lab 2 Java Threads | $p=1$ / $p=8$ | 8.38 ms / 25.0 ms | — | 0.32x / 0.11x | — |
| **1000×1000** | CUDA `naive` | `b=16` | **0.0455 ms** | 2.11 ms | **59.56x** (kernel) / 1.29x (E2E) | **36.48x** (kernel) / 0.79x (E2E) |
| **1000×1000** | CUDA `inplace` | `b=16` | 0.2431 ms | 2.22 ms | **11.15x** (kernel) / 1.22x (E2E) | **6.83x** (kernel) / 0.75x (E2E) |
| **10000×10000** | Lab 2 C++ Seq | $p=1$ | 277.49 ms | 277.49 ms | 1.00x | — |
| **10000×10000** | Lab 2 C++ Threads | $p=16$ | 37.07 ms | 37.07 ms | 7.48x | 1.00x |
| **10000×10000** | Lab 2 Java Threads | $p=8$ | 72.98 ms | 72.98 ms | 3.80x | 0.51x |
| **10000×10000** | CUDA `naive` | `b=16` | **4.15 ms** | 185.51 ms | **66.83x** (kernel) / 1.50x (E2E) | **8.93x** (kernel) / 0.20x (E2E) |
| **10000×10000** | CUDA `shared` | `b=8` / `b=16` | 7.33 ms / 7.67 ms | 191.29 / 190.11 ms | **37.83x** (kernel) / 1.46x (E2E) | **5.05x** (kernel) / 0.19x (E2E) |
| **10000×10000** | CUDA `inplace` | `b=16` | **5.52 ms** | 186.56 ms | **50.27x** (kernel) / 1.49x (E2E) | **6.72x** (kernel) / 0.20x (E2E) |

*(Note: Colab's 2-vCPU Xeon host ran `10000×10000` C++ sequential in `545.43 ms`, making CUDA E2E `2.94x` faster than the Colab host CPU and kernel-only `131.36x` faster.)*

---

## 5. Key Performance Findings & Conclusions

1. **Small Matrices ($10 \times 10$): Launch & Transfer Overhead Dominates**
   CPU sequential (`1.33 µs` on Colab, `5 µs` on laptop) vastly outperforms CUDA (`40–94 µs` kernel, `66–127 µs` E2E) because launching a kernel and copying 400 bytes across PCIe costs tens of microseconds regardless of workload size.
2. **Large Matrices ($10000 \times 10000$): Compute vs. PCIe Bottleneck**
   - **Pure GPU Compute**: The Tesla T4 processes 100 million pixels in **`4.15 ms`** (`naive b=16`) — **`131.4x`** faster than Colab's CPU sequential and **`8.93x`** faster than 16 C++ threads (`37.07 ms`).
   - **End-to-End Bottleneck**: Moving `400 MB` Host→Device + `400 MB` Device→Host (`800 MB` total) over PCIe takes **~180 ms**, accounting for **~97% of E2E runtime**. Consequently, GPU acceleration shines most when multiple filters/passes stay resident in VRAM rather than transferring back to host RAM after a single $3 \times 3$ pass.
3. **Why `naive` Outperforms `shared` on Tesla T4 for $3 \times 3$ Stencil**
   On Turing (`sm_75`), the unified L1/texture cache automatically coalesces and caches adjacent rows of `d_in`. For a tiny $3 \times 3$ kernel (only 9 reads/pixel), the extra index math, cooperative halo loop, and `__syncthreads()` barrier in `shared` add ~3 ms of overhead compared to `naive`. Shared tiling pays off much more for larger kernels ($k \ge 7$ or $11$).
4. **Why `inplace` (2-Pass) Is the Sweet Spot Under Memory Constraints**
   `inplace` (`b=16`) executes in **`5.52 ms`** (faster than `shared`'s `7.67 ms`, and only `1.37 ms` behind `naive`) while slashing VRAM usage by **46.8%** (`425.6 MB` vs `800 MB`) and strictly obeying Lab 2's single-matrix constraint.
5. **Optimal Block Size (`16 × 16 = 256` threads)**
   Across `1000×1000` and `10000×10000`, `16×16` consistently yields the fastest kernel times (`4.15 ms` `naive`, `5.52 ms` `inplace`), balancing warp occupancy with register/shared-memory pressure better than `8×8` (too small per block) or `32×32` (1024 threads/block limits concurrent blocks per SM).
