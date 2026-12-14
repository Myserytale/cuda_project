#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace std;

// Reusable Barrier for C++11 / C++14 / C++17
class Barrier {
private:
  mutex mtx;
  condition_variable cv;
  int threshold;
  int count;
  int generation;

public:
  explicit Barrier(int count) : threshold(count), count(count), generation(0) {}

  void wait() {
    unique_lock<mutex> lock(mtx);
    int gen = generation;
    if (--count == 0) {
      generation++;
      count = threshold;
      cv.notify_all();
    } else {
      cv.wait(lock, [this, gen] { return gen != generation; });
    }
  }
};

// Compute single pixel in-place given pointers to row_above, row_curr, row_below
inline int computePixelInPlace(int j, int m, const int *row_above,
                               const int *row_curr, const int *row_below,
                               int **C) {
  int sum = 0;
  int left = max(0, j - 1);
  int right = min(m - 1, j + 1);

  // Kernel row 0
  sum += row_above[left] * C[0][0] + row_above[j] * C[0][1] +
         row_above[right] * C[0][2];
  // Kernel row 1
  sum += row_curr[left] * C[1][0] + row_curr[j] * C[1][1] +
         row_curr[right] * C[1][2];
  // Kernel row 2
  sum += row_below[left] * C[2][0] + row_below[j] * C[2][1] +
         row_below[right] * C[2][2];

  return sum;
}

// Sequential in-place convolution using rolling row buffers (Space: O(M))
void convolveSequentialInPlace(int n, int m, int **F, int **C) {
  vector<int> prev_orig(m);
  vector<int> curr_orig(m);

  for (int i = 0; i < n; i++) {
    // Save original row F[i] before modifying it
    for (int j = 0; j < m; j++) {
      curr_orig[j] = F[i][j];
    }

    const int *row_above = (i == 0) ? curr_orig.data() : prev_orig.data();
    const int *row_curr = curr_orig.data();
    const int *row_below = (i == n - 1) ? curr_orig.data() : F[i + 1];

    for (int j = 0; j < m; j++) {
      F[i][j] = computePixelInPlace(j, m, row_above, row_curr, row_below, C);
    }

    // Slide buffer: current row becomes previous row
    prev_orig = curr_orig;
  }
}

// Worker function for parallel in-place convolution
void workerInPlace(int id, int p, int n, int m, int **F, int **C,
                   Barrier &barrier) {
  int base = n / p;
  int rem = n % p;
  int start_row = id * base + min(id, rem);
  int end_row = start_row + base + (id < rem ? 1 : 0);

  if (start_row >= end_row) {
    // If thread has no rows, it must still participate in the barrier
    barrier.wait();
    return;
  }

  // Allocate 1D ghost row vectors (O(M) space per thread)
  vector<int> upper_ghost(m);
  vector<int> lower_ghost(m);

  // Phase 1: Snapshot boundary rows from neighboring threads before any row is written
  if (start_row > 0) {
    for (int j = 0; j < m; j++) {
      upper_ghost[j] = F[start_row - 1][j];
    }
  }
  if (end_row < n) {
    for (int j = 0; j < m; j++) {
      lower_ghost[j] = F[end_row][j];
    }
  }

  // Phase 2: Barrier synchronization - all threads must finish snapshots
  barrier.wait();

  // Phase 3: Rolling buffer in-place convolution inside assigned slice
  vector<int> prev_orig(m);
  vector<int> curr_orig(m);

  for (int i = start_row; i < end_row; i++) {
    for (int j = 0; j < m; j++) {
      curr_orig[j] = F[i][j];
    }

    const int *row_above = (i == 0) ? curr_orig.data()
                           : (i == start_row) ? upper_ghost.data()
                                              : prev_orig.data();
    const int *row_curr = curr_orig.data();
    const int *row_below = (i == n - 1) ? curr_orig.data()
                           : (i == end_row - 1) ? lower_ghost.data()
                                                : F[i + 1];

    for (int j = 0; j < m; j++) {
      F[i][j] = computePixelInPlace(j, m, row_above, row_curr, row_below, C);
    }

    prev_orig = curr_orig;
  }
}

int main(int argc, char **argv) {
  int p = 1;
  string inputFile = "date.txt";
  string outputFile = "output.txt";

  if (argc > 1) {
    p = atoi(argv[1]);
  }
  if (argc > 2) {
    outputFile = argv[2];
  }

  // Read input data from date.txt
  ifstream in(inputFile);
  if (!in.is_open()) {
    cerr << "Error: Could not open " << inputFile << endl;
    return 1;
  }

  int n, m, k;
  in >> n >> m;

  // Dynamic allocation for matrix F
  int **F = new int *[n];
  for (int i = 0; i < n; i++) {
    F[i] = new int[m];
    for (int j = 0; j < m; j++) {
      in >> F[i][j];
    }
  }

  in >> k;
  int **C = new int *[k];
  for (int i = 0; i < k; i++) {
    C[i] = new int[k];
    for (int j = 0; j < k; j++) {
      in >> C[i][j];
    }
  }
  in.close();

  // Measure pure computation time
  long long elapsed_us = 0;
  const auto start = chrono::steady_clock::now();

  if (p == 1) {
    convolveSequentialInPlace(n, m, F, C);
  } else {
    Barrier barrier(p);
    vector<thread> threads;
    threads.reserve(p);
    for (int id = 0; id < p; id++) {
      threads.emplace_back(workerInPlace, id, p, n, m, F, C, ref(barrier));
    }
    for (auto &t : threads) {
      t.join();
    }
  }

  const auto end = chrono::steady_clock::now();
  elapsed_us = chrono::duration_cast<chrono::microseconds>(end - start).count();

  // Print execution time in microseconds for benchmark scripts
  cout << elapsed_us << "\n";

  // Write resulting in-place matrix to output file
  ofstream out(outputFile);
  out << n << " " << m << "\n";
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      if (j > 0)
        out << " ";
      out << F[i][j];
    }
    out << "\n";
  }
  out.close();

  // Deallocate dynamic memory
  for (int i = 0; i < n; i++) {
    delete[] F[i];
  }
  delete[] F;

  for (int i = 0; i < k; i++) {
    delete[] C[i];
  }
  delete[] C;

  return 0;
}
