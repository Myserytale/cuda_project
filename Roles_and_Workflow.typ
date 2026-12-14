#set page(
  paper: "a4",
  margin: (x: 1.5cm, top: 1.5cm, bottom: 1.5cm),
  header: [
    #text(8pt, fill: luma(100))[
      *Lab 2 → CUDA: Two-Person Roles, File Ownership & Parallel Workflow*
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
      Team Roles & Execution Plan — CUDA 2D Convolution (`Cuda_project`)
    ])
  ]
)

#set text(font: "Liberation Sans", size: 8.5pt)
#set par(justify: true, leading: 0.45em)
#show table.cell: set text(size: 7.5pt)

#align(center)[
  #text(15pt, weight: "bold")[Lab 2 → CUDA: Team Roles & Parallel Workflow] \
  #v(2pt)
  #text(9.5pt, fill: luma(90))[Division of Responsibilities, Shared Interfaces & Lab Defense Split]
]

#v(6pt)

== 1. Parallel Collaboration Strategy

Because the development laptop uses an AMD GPU without local CUDA hardware, both team members work locally in Git and execute/verify on *Google Colab Tesla T4 (`sm_75`)* via `colab-cli` (`colab upload` / `colab exec` / `colab ssh`). To guarantee *zero Git merge conflicts*, all source files and duties are partitioned cleanly by ownership.

== 2. Role & File Ownership Matrix

#table(
  columns: (1.2fr, 2.2fr, 3.6fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (left + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Role]],
    [#text(fill: white, weight: "bold")[Owned Files]],
    [#text(fill: white, weight: "bold")[Primary Responsibilities]]
  ),
  [*Person 1* \ (GPU Kernels)],
  [`cuda_kernels.cuh` \ `test_kernels.cu` \ `.gitignore` \ `cuda_benchmark_results.csv`],
  [
    - Design `__constant__` kernel storage (`d_C[9]`), `CUDA_CHECK`, and clamped border helper (`clampIdx`).
    - Implement all 3 CUDA modes: `naive2DKernel`, `sharedTiled2DKernel`, and Lab-2-faithful 2-pass `inplace` (`snapshotTileHalosKernel` + `convolveInPlaceTileKernel`).
    - Write & run the 54-case unit test suite (`test_kernels.cu`) on T4.
    - Execute the full 10-retry benchmark sweep on Colab T4 and export CSV metrics.
  ],
  [*Person 2* \ (Driver & Docs)],
  [`main.cu` \ `Makefile` \ `benchmark_cuda.py` \ `generate.cpp`, `main_cpu.cpp` \ `Report_CUDA.md/.typ/.pdf`],
  [
    - Implement `main.cu` CLI driver, fast 4 MB buffered `FILE*` I/O matching `L2/main.cpp`, context warm-up, and `cudaEvent_t` kernel + E2E timing.
    - Port `generate.cpp` & `main_cpu.cpp` from `L2/` as the byte-exact verification oracle.
    - Build `Makefile` (`-O3 -arch=sm_75`) and `benchmark_cuda.py` (10 retries + `cmp -s`).
    - Author final CUDA report & Lab 2 vs. CUDA comparative analysis.
  ],
)

#v(6pt)
== 3. Phase-by-Phase Execution Timeline

#table(
  columns: (1.3fr, 1.4fr, 4.3fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (left + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Phase]],
    [#text(fill: white, weight: "bold")[Who]],
    [#text(fill: white, weight: "bold")[Tasks & Exit Criteria]]
  ),
  [*Phase 0* \ Interface Sync], [Both Together], [Agree on wrapper signatures in `cuda_kernels.cuh`, CLI syntax (`./main_cuda <mode> <blockSize> <outputFile>`), and stdout format (`<kernel_us> <e2e_us>`).],
  [*Phase 1A* \ Kernels], [Person 1], [Implement `cuda_kernels.cuh` and `test_kernels.cu`; verify all 54 tests (`1×1` to `1000×1000`, `b = 8, 16, 32`) pass on Colab T4; push to `main`.],
  [*Phase 1B* \ Driver & Harness], [Person 2], [Pull `main`; implement `main.cu`, `Makefile`, `benchmark_cuda.py`, and CPU baselines (`generate.cpp`, `main_cpu.cpp`).],
  [*Phase 2* \ Integration], [Both / Sync], [Compile with `make all`; verify `cmp -s output.txt output_seq.txt` passes on `10×10`, `1000×1000`, and `10000×10000` for all 3 modes.],
  [*Phase 3* \ Sweep & Report], [Person 1 + 2], [Person 1 runs 10-retry full benchmark (`27` configs, all verified `10/10`); Person 2 compiles `Report_CUDA.pdf` & Lab 2 comparison.],
  [*Phase 4* \ Wrap-up], [Both Together], [Verify all PDFs & CSVs are synced, stop Colab GPU session (`colab stop -s cuda_p`) to preserve quota, and push final commit.],
)

#v(6pt)
== 4. Shared Technical Contract

- *Kernel Wrapper API (`cuda_kernels.cuh`):*
  - `uploadKernelToConstant(const int* h_C)`
  - `launchNaive2D(const int* d_in, int* d_out, int n, int m, int blockDimXY)`
  - `launchSharedTiled2D(const int* d_in, int* d_out, int n, int m, int blockDimXY)`
  - `launchInPlaceGhost(int* d_F, int n, int m, int blockDimXY)`
- *CLI Contract (`main.cu`):* `./main_cuda <mode> <blockSize> <outputFile> [inputFile]` where `<mode>` is `naive | shared | inplace` and `<blockSize>` is `8 | 16 | 32`. Prints `<kernel_us> <e2e_us>` to stdout.

#v(6pt)
== 5. Lab Defense / Grading Q&A Split

#table(
  columns: (1.5fr, 5.5fr),
  fill: (col, row) => if row == 0 { rgb(26, 54, 93) } else if calc.odd(row) { rgb(247, 250, 252) } else { none },
  stroke: (col, row) => if row == 0 { none } else { 0.3pt + luma(200) },
  align: (left + horizon),
  table.header(
    [#text(fill: white, weight: "bold")[Member]],
    [#text(fill: white, weight: "bold")[Topics Covered During Presentation / Grading]]
  ),
  [*Person 1* \ (GPU Architecture)], [
    1. 2D grid/block thread mapping `(i, j)` onto flattened 1D `F[i * m + j]` and border clamping. \
    2. `__constant__` memory for $3 times 3$ kernel $C$ and `__shared__` memory halo loading + `__syncthreads()`. \
    3. How the 2-pass `inplace` kernel (`snapshotTileHalosKernel` + `convolveInPlaceTileKernel`) eliminates race conditions while saving 46.8% VRAM (`425.6 MB` vs. `800 MB`). \
    4. Why `naive` beats `shared` on Turing T4 (`L1/texture` cache vs. barrier overhead).
  ],
  [*Person 2* \ (Host, Metrics & Analysis)], [
    1. Host-side buffered `FILE*` I/O (`4 MB` buffer) and CUDA context warm-up (`cudaFree(0)`). \
    2. `cudaEvent_t` timing methodology: separating pure kernel time (`4.15 ms`) from PCIe H2D+D2H transfer time (`~180 ms`). \
    3. Automated correctness verification (`cmp -s output.txt output_seq.txt` on 10/10 trials) via `benchmark_cuda.py`. \
    4. Lab 2 (C++ pthreads / Java) vs. CUDA speedup trade-offs across `10×10`, `1000×1000`, and `10000×10000`.
  ],
)
