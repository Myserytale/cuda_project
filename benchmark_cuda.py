#!/usr/bin/env python3
"""
benchmark_cuda.py
Automated benchmark & verification runner for Lab 2 CUDA (Tesla T4).

Measures kernel-only and end-to-end (H2D + kernel + D2H) times across:
  - Case 1: 10 x 10, k = 3
  - Case 2: 1000 x 1000, k = 3
  - Case 3: 10000 x 10000, k = 3

Modes:
  - naive   (out-of-place global memory)
  - shared  (out-of-place shared memory tiled)
  - inplace (Lab-2-faithful 2-pass ghost-tile in-place)

Block sizes: 8, 16, 32
Verifies every single run against main_cpu sequential baseline using `cmp -s`.
"""

import argparse
import csv
import os
import subprocess
import sys

TEST_CASES = [
    {"id": 1, "n": 10, "m": 10, "k": 3},
    {"id": 2, "n": 1000, "m": 1000, "k": 3},
    {"id": 3, "n": 10000, "m": 10000, "k": 3},
]

MODES = ["naive", "shared", "inplace"]
BLOCK_SIZES = [8, 16, 32]


def compile_binaries():
    print("=" * 72)
    print("Building binaries (make all)...")
    print("=" * 72)
    res = subprocess.run(["make", "all"])
    if res.returncode != 0:
        print("Error: Compilation failed.")
        sys.exit(1)
    print("Build successful.\n")


def get_current_matrix_info():
    if not os.path.exists("date.txt"):
        return None
    try:
        with open("date.txt", "r", encoding="utf-8") as f:
            line1 = f.readline().strip().split()
            if len(line1) != 2:
                return None
            curr_n, curr_m = int(line1[0]), int(line1[1])
            for _ in range(curr_n):
                f.readline()
            curr_k = int(f.readline().strip().split()[0])
        return curr_n, curr_m, curr_k
    except Exception:
        return None


def generate_matrices(n, m, k):
    curr = get_current_matrix_info()
    if curr == (n, m, k):
        print(f"-> Reusing existing date.txt ({n}x{m}, k={k})")
        return
    print(f"-> Generating date.txt ({n}x{m}, k={k})...")
    res = subprocess.run(["./generate", str(n), str(m), str(k)])
    if res.returncode != 0:
        print(f"Error: Matrix generation failed for {n}x{m} k={k}")
        sys.exit(1)


def run_cpu_seq(output_file="output_seq.txt"):
    proc = subprocess.run(
        ["./main_cpu", "1", output_file],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        print(f"CPU execution failed:\n{proc.stderr}")
        sys.exit(1)
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return int(lines[-1])


def run_cuda(mode, block_size, output_file="output.txt"):
    proc = subprocess.run(
        ["./main_cuda", mode, str(block_size), output_file],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        print(f"CUDA execution failed ({mode}, b={block_size}):\n{proc.stderr}")
        sys.exit(1)
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    parts = lines[-1].split()
    return int(parts[0]), int(parts[1])


def verify_output(actual_file, baseline_file):
    res = subprocess.run(["cmp", "-s", actual_file, baseline_file])
    return res.returncode == 0


def main():
    parser = argparse.ArgumentParser(
        description="Run CUDA benchmarks and verification for Lab 2."
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=10,
        help="Repetitions per CUDA configuration (default: 10)",
    )
    parser.add_argument(
        "--seq-retries",
        type=int,
        default=3,
        help="Repetitions for CPU sequential baseline (default: 3)",
    )
    parser.add_argument(
        "--case",
        type=str,
        default="all",
        help="Case IDs (1,2,3 or 'all', default: all)",
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="all",
        help="Comma-separated modes (naive,shared,inplace or 'all')",
    )
    parser.add_argument(
        "--blocks",
        type=str,
        default="all",
        help="Comma-separated block sizes (8,16,32 or 'all')",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cuda_benchmark_results.csv",
        help="CSV output filename (default: cuda_benchmark_results.csv)",
    )
    parser.add_argument(
        "--skip-compile", action="store_true", help="Skip make all step"
    )
    args = parser.parse_args()

    if not args.skip_compile:
        compile_binaries()

    selected_cases = TEST_CASES
    if args.case != "all":
        ids = {int(c.strip()) for c in args.case.split(",")}
        selected_cases = [tc for tc in TEST_CASES if tc["id"] in ids]

    selected_modes = MODES
    if args.modes != "all":
        selected_modes = [m.strip() for m in args.modes.split(",")]

    selected_blocks = BLOCK_SIZES
    if args.blocks != "all":
        selected_blocks = [int(b.strip()) for b in args.blocks.split(",")]

    fieldnames = [
        "case_id",
        "matrix_size",
        "n",
        "m",
        "k",
        "mode",
        "block_size",
        "cpu_seq_us",
        "kernel_us",
        "e2e_us",
        "kernel_speedup",
        "e2e_speedup",
    ]

    with open(args.output, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()

        for tc in selected_cases:
            cid, n, m, k = tc["id"], tc["n"], tc["m"], tc["k"]
            size_label = f"{n}x{m}"

            print("\n" + "=" * 72)
            print(f"TEST CASE {cid}: Matrix {size_label}, Kernel k={k}")
            print("=" * 72)

            generate_matrices(n, m, k)

            print(f"  Running CPU sequential baseline ({args.seq_retries} runs)...")
            seq_times = [run_cpu_seq("output_seq.txt") for _ in range(args.seq_retries)]
            avg_cpu_us = sum(seq_times) / len(seq_times)
            print(f"  CPU Sequential Average: {avg_cpu_us / 1000.0:.4f} ms ({avg_cpu_us:.1f} us)")

            for mode in selected_modes:
                for b in selected_blocks:
                    kernel_times = []
                    e2e_times = []
                    for r in range(args.retries):
                        k_us, e_us = run_cuda(mode, b, "output.txt")
                        if not verify_output("output.txt", "output_seq.txt"):
                            print(
                                f"  FATAL: Verification failed at run {r + 1} "
                                f"for mode={mode}, block={b}!"
                            )
                            sys.exit(1)
                        kernel_times.append(k_us)
                        e2e_times.append(e_us)

                    avg_k_us = sum(kernel_times) / len(kernel_times)
                    avg_e_us = sum(e2e_times) / len(e2e_times)
                    k_speedup = avg_cpu_us / avg_k_us if avg_k_us > 0 else 0.0
                    e_speedup = avg_cpu_us / avg_e_us if avg_e_us > 0 else 0.0

                    print(
                        f"  [{mode:7s} b={b:2d}] "
                        f"Kernel: {avg_k_us / 1000.0:8.4f} ms ({k_speedup:7.2f}x) | "
                        f"E2E: {avg_e_us / 1000.0:8.4f} ms ({e_speedup:6.2f}x) | "
                        f"Verified {args.retries}/{args.retries}"
                    )

                    writer.writerow(
                        {
                            "case_id": cid,
                            "matrix_size": size_label,
                            "n": n,
                            "m": m,
                            "k": k,
                            "mode": mode,
                            "block_size": b,
                            "cpu_seq_us": f"{avg_cpu_us:.2f}",
                            "kernel_us": f"{avg_k_us:.2f}",
                            "e2e_us": f"{avg_e_us:.2f}",
                            "kernel_speedup": f"{k_speedup:.4f}",
                            "e2e_speedup": f"{e_speedup:.4f}",
                        }
                    )
                    csv_file.flush()

    print("\n" + "=" * 72)
    print(f"Benchmarks complete! Results saved to: {args.output}")
    print("=" * 72)


if __name__ == "__main__":
    main()
