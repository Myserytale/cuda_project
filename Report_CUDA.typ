#set page(
  paper: "a4",
  margin: (x: 1.4cm, top: 1.5cm, bottom: 1.5cm),
  header: [
    #text(8pt, fill: luma(100))[
      *Laboratory 2 → CUDA: 2D Image Convolution & Performance Comparison*
      #h(1fr)
      Parallel & Distributed Programming (PPD)
    ]
    #v(-2pt)
    #line(length: 100%, stroke: 0.5pt + luma(180))
  ],
  footer: [
    #line(length: 100%, stroke: 0.5pt + luma(180))
    #v(-2pt)
    #align(center, text(8pt, fill: luma(100))[
      CUDA (NVIDIA Tesla T4) vs. Lab 2 (C++ & Java) — Benchmark Report
    ])
  ]
)

#set text(font: "Liberation Sans", size: 8.5pt)
#set par(justify: true, leading: 0.45em)
#show table.cell: set text(size: 7.4pt)

#align(center)[
  #text(15pt, weight: "bold")[Lab 2 → CUDA: 2D Convolution & Comparison Report] \
  #v(2pt)
  #text(9.5pt, fill: luma(90))[NVIDIA Tesla T4 (`sm_75`, CUDA 13.0) vs. Lab 2 Multi-Threaded CPU (C++ / Java)]
]

#v(5pt)

== 1. Architecture & CUDA Implementation Overview

This project ports *Laboratory 2 (In-Place $3 times 3$ Image Convolution)* from CPU threads (`L2/main.cpp`) to CUDA on Google Colab's *NVIDIA Tesla T4* (`15,360 MiB` VRAM, Compute Capability `7.5`, compiled with `nvcc -O3 -arch=sm_75`). All matrices use flat 1D row-major indexing (`F[i * m + j]`), replicated/clamped border padding, and `__constant__ int d_C[9]` for the convolution weights.

- *`naive` (Out-of-Place Global Memory):* Each thread computes one pixel `(i, j)` directly from `d_in` into `d_out` ($2 times O(n m)$ VRAM).
- *`shared` (Out-of-Place Shared-Memory Tiled):* Each `b × b` block cooperatively loads a `(b+2) × (b+2)` tile + halo into `__shared__` memory, calls `__syncthreads()`, and writes `d_out`.
- *`inplace` (Lab-2-Faithful 2-Pass Ghost Tile):* Avoids allocating a second $n times m$ matrix. Pass 1 (`snapshotTileHalosKernel`) saves the 1-pixel perimeter of each disjoint `64 × 64` tile into `d_halos`; the kernel boundary acts as the global barrier; Pass 2 (`convolveInPlaceTileKernel`) loads the tile + saved halo into `__shared__` memory and updates `d_F` directly in-place.

== 2. Space Complexity Comparison (10000 × 10000, $k=3$)

#table(
  columns: (2.3fr, 2fr, 2.3fr, 2fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (center + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Implementation]],
    [#text(fill: white, weight: "bold")[Matrix Buffers]],
    [#text(fill: white, weight: "bold")[Auxiliary Memory]],
    [#text(fill: white, weight: "bold")[Working Footprint]]
  ),
  [Lab 1 CPU (Out-of-Place)], [$F + V$ (800 MB RAM)], [$O(N dot M)$], [800 MB RAM],
  [Lab 2 CPU In-Place ($p=16$)], [$F$ only (400 MB RAM)], [$16 times 4 times M times 4$ B = 2.56 MB], [402.56 MB RAM],
  [CUDA `naive` / `shared`], [`d_in` + `d_out` (800 MB VRAM)], [`__shared__` $< 4.6$ KB/block], [800 MB VRAM (+400 MB Host)],
  [CUDA `inplace` (2-Pass)], [`d_F` only (400 MB VRAM)], [`d_halos`: $24649 times 260 times 4$ B = 25.63 MB], [*425.63 MB VRAM (-46.8%)*]
)

#v(5pt)
== 3. Empirical CUDA Results (Tesla T4, Mean of 10 Runs)

#text(7.8pt, style: "italic")[Measured with `cudaEvent_t` after context warm-up (`cudaFree(0)`). Every run verified 10/10 byte-for-byte via `cmp -s` against `main_cpu`.]

#table(
  columns: (1.5fr, 1fr, 0.9fr, 1.3fr, 1.3fr, 1.3fr, 1.1fr, 1.1fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (center + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Matrix]],
    [#text(fill: white, weight: "bold")[Mode]],
    [#text(fill: white, weight: "bold")[Block]],
    [#text(fill: white, weight: "bold")[Colab CPU Seq]],
    [#text(fill: white, weight: "bold")[Kernel Time]],
    [#text(fill: white, weight: "bold")[E2E (H2D+K+D2H)]],
    [#text(fill: white, weight: "bold")[Kernel Speedup]],
    [#text(fill: white, weight: "bold")[E2E Speedup]]
  ),
  [10×10], [`naive`], [8 / 16 / 32], [1.33 µs], [57.3 / 40.3 / 40.9 µs], [97.7 / 71.3 / 67.3 µs], [0.02–0.03x], [0.01–0.02x],
  [10×10], [`shared`], [8 / 16 / 32], [1.33 µs], [*40.0* / 54.0 / 53.9 µs], [*66.0* / 82.1 / 87.2 µs], [0.02–0.03x], [0.02x],
  [10×10], [`inplace`], [8 / 16 / 32], [1.33 µs], [94.6 / 88.3 / 90.8 µs], [126.8 / 114.4 / 119.6 µs], [0.01–0.02x], [0.01x],
  [1000×1000], [`naive`], [8×8], [4.124 ms], [0.0469 ms], [2.090 ms], [87.93x], [1.97x],
  [1000×1000], [`naive`], [16×16], [4.124 ms], [*0.0455 ms*], [2.107 ms], [*90.64x*], [1.96x],
  [1000×1000], [`naive`], [32×32], [4.124 ms], [0.0498 ms], [2.114 ms], [82.81x], [1.95x],
  [1000×1000], [`shared`], [8×8], [4.124 ms], [0.0599 ms], [2.084 ms], [68.85x], [1.98x],
  [1000×1000], [`shared`], [16×16], [4.124 ms], [0.0642 ms], [*2.067 ms*], [64.24x], [*2.00x*],
  [1000×1000], [`shared`], [32×32], [4.124 ms], [0.0789 ms], [2.156 ms], [52.27x], [1.91x],
  [1000×1000], [`inplace`], [8×8], [4.124 ms], [0.2700 ms], [2.259 ms], [15.27x], [1.83x],
  [1000×1000], [`inplace`], [16×16], [4.124 ms], [0.2431 ms], [2.225 ms], [16.96x], [1.85x],
  [1000×1000], [`inplace`], [32×32], [4.124 ms], [0.2687 ms], [2.253 ms], [15.35x], [1.83x],
  [10000×10000], [`naive`], [8×8], [545.43 ms], [6.982 ms], [191.82 ms], [78.12x], [2.84x],
  [10000×10000], [`naive`], [16×16], [545.43 ms], [*4.152 ms*], [185.51 ms], [*131.36x*], [2.94x],
  [10000×10000], [`naive`], [32×32], [545.43 ms], [5.657 ms], [*185.41 ms*], [96.42x], [*2.94x*],
  [10000×10000], [`shared`], [8×8], [545.43 ms], [7.335 ms], [191.29 ms], [74.36x], [2.85x],
  [10000×10000], [`shared`], [16×16], [545.43 ms], [7.673 ms], [190.11 ms], [71.08x], [2.87x],
  [10000×10000], [`shared`], [32×32], [545.43 ms], [9.474 ms], [195.28 ms], [57.57x], [2.79x],
  [10000×10000], [`inplace`], [8×8], [545.43 ms], [9.650 ms], [196.34 ms], [56.52x], [2.78x],
  [10000×10000], [`inplace`], [16×16], [545.43 ms], [5.520 ms], [186.56 ms], [98.81x], [2.92x],
  [10000×10000], [`inplace`], [32×32], [545.43 ms], [7.637 ms], [189.24 ms], [71.42x], [2.88x],
)

#pagebreak()

== 4. Direct Comparison: CUDA (Tesla T4) vs. Lab 2 (C++ Threads & Java)

The table below directly compares CUDA's best runs against the Lab 2 laptop benchmarks (`L2/Report.md`).

#table(
  columns: (1.2fr, 2.1fr, 1.1fr, 1.4fr, 1.4fr, 1.5fr, 1.5fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (center + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Matrix]],
    [#text(fill: white, weight: "bold")[Implementation]],
    [#text(fill: white, weight: "bold")[Best Config]],
    [#text(fill: white, weight: "bold")[Compute Time]],
    [#text(fill: white, weight: "bold")[E2E Time]],
    [#text(fill: white, weight: "bold")[vs. Lab 2 C++ Seq]],
    [#text(fill: white, weight: "bold")[vs. Lab 2 Best Par]]
  ),
  [10×10], [Lab 2 C++ Seq], [$p=1$], [*5.0 µs*], [5.0 µs], [1.00x], [—],
  [10×10], [Lab 2 C++ Threads], [$p=2$], [331.0 µs], [331.0 µs], [0.02x], [1.00x],
  [10×10], [Lab 2 Java Threads], [$p=1$ / $p=2$], [424 µs / 5.97 ms], [—], [0.01x], [—],
  [10×10], [CUDA `shared`], [8×8], [40.0 µs], [66.0 µs], [0.13x (kernel)], [8.28x vs. C++ $p=2$],
  [1000×1000], [Lab 2 C++ Seq], [$p=1$], [2.71 ms], [2.71 ms], [1.00x], [—],
  [1000×1000], [Lab 2 C++ Threads], [$p=8$], [1.66 ms], [1.66 ms], [1.63x], [1.00x],
  [1000×1000], [Lab 2 Java Threads], [$p=1$ / $p=8$], [8.38 / 25.0 ms], [—], [0.32x / 0.11x], [—],
  [1000×1000], [CUDA `naive`], [16×16], [*0.0455 ms*], [2.11 ms], [*59.56x* (K) / 1.29x (E2E)], [*36.48x* (K) / 0.79x (E2E)],
  [1000×1000], [CUDA `inplace`], [16×16], [0.2431 ms], [2.22 ms], [*11.15x* (K) / 1.22x (E2E)], [*6.83x* (K) / 0.75x (E2E)],
  [10000×10000], [Lab 2 C++ Seq], [$p=1$], [277.49 ms], [277.49 ms], [1.00x], [—],
  [10000×10000], [Lab 2 C++ Threads], [$p=16$], [37.07 ms], [37.07 ms], [7.48x], [1.00x],
  [10000×10000], [Lab 2 Java Threads], [$p=8$], [72.98 ms], [72.98 ms], [3.80x], [0.51x],
  [10000×10000], [CUDA `naive`], [16×16], [*4.15 ms*], [185.51 ms], [*66.83x* (K) / 1.50x (E2E)], [*8.93x* (K) / 0.20x (E2E)],
  [10000×10000], [CUDA `shared`], [8×8 / 16×16], [7.33 / 7.67 ms], [191.29 / 190.11 ms], [*37.83x* (K) / 1.46x (E2E)], [*5.05x* (K) / 0.19x (E2E)],
  [10000×10000], [CUDA `inplace`], [16×16], [*5.52 ms*], [186.56 ms], [*50.27x* (K) / 1.49x (E2E)], [*6.72x* (K) / 0.20x (E2E)],
)

#v(8pt)
== 5. Key Takeaways & Analysis

1. *Compute Throughput vs. PCIe Transfer Bottleneck ($10000 times 10000$):*
   On GPU kernel compute alone, Tesla T4 finishes 100M pixels in *4.15 ms* (`naive b=16`) — *66.8x* faster than Lab 2 C++ sequential (`277.49 ms`) and *8.93x* faster than 16 C++ threads (`37.07 ms`). However, copying 400 MB H2D + 400 MB D2H across PCIe takes ~180 ms (~97% of E2E time), which makes a single-pass E2E GPU run (`185.5 ms`) slower than 16-thread CPU (`37.1 ms`) unless data stays GPU-resident across multiple pipeline stages.

2. *Small Matrices ($10 times 10$):*
   Kernel launch latency (~40 µs) and PCIe transfer overhead dwarf computing 100 pixels (~1.3 µs on CPU), making sequential CPU optimal for tiny inputs.

3. *Why `naive` Beats `shared` on Turing (`sm_75`):*
   For a compact $3 times 3$ stencil, Tesla T4's L1/texture cache already captures spatial locality across neighboring threads. The explicit halo-loading loop and `__syncthreads()` in `shared` add ~3.2 ms overhead at $10000 times 10000$; shared memory tiling yields larger gains for wider kernels ($k >= 7$).

4. *In-Place 2-Pass (`inplace`) Trade-Off:*
   Using `64 × 64` perimeter snapshots achieves *5.52 ms* compute (*50.3x* faster than Lab 2 C++ seq; *6.72x* faster than 16 C++ threads) while cutting GPU VRAM by *46.8%* (`425.63 MB` vs. `800 MB`), faithfully preserving Lab 2's single-matrix constraint.

5. *Block Size Selection (`16 × 16`):*
   `16 × 16` (256 threads/block) gives the best balance of SM occupancy and register/shared-memory usage across $1000 times 1000$ and $10000 times 10000$ matrices.
