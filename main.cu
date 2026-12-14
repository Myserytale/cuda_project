#include "cuda_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class FastFileReader {
public:
  explicit FastFileReader(const char *path)
      : fp_(std::fopen(path, "rb")), buf_(4 * 1024 * 1024), pos_(0), len_(0) {}

  ~FastFileReader() {
    if (fp_) {
      std::fclose(fp_);
    }
  }

  bool isOpen() const { return fp_ != nullptr; }

  bool readInt(int &out) {
    int c = nextChar();
    while (c != EOF && c <= ' ') {
      c = nextChar();
    }
    if (c == EOF) {
      return false;
    }
    bool neg = false;
    if (c == '-') {
      neg = true;
      c = nextChar();
    } else if (c == '+') {
      c = nextChar();
    }
    if (c < '0' || c > '9') {
      return false;
    }
    long long val = 0;
    while (c >= '0' && c <= '9') {
      val = val * 10 + (c - '0');
      c = nextChar();
    }
    out = static_cast<int>(neg ? -val : val);
    return true;
  }

private:
  int nextChar() {
    if (pos_ >= len_) {
      len_ = std::fread(buf_.data(), 1, buf_.size(), fp_);
      pos_ = 0;
      if (len_ == 0) {
        return EOF;
      }
    }
    return static_cast<unsigned char>(buf_[pos_++]);
  }

  FILE *fp_;
  std::vector<char> buf_;
  size_t pos_;
  size_t len_;
};

class FastFileWriter {
public:
  explicit FastFileWriter(const char *path)
      : fp_(std::fopen(path, "wb")), buf_(4 * 1024 * 1024), pos_(0) {}

  ~FastFileWriter() {
    flush();
    if (fp_) {
      std::fclose(fp_);
    }
  }

  bool isOpen() const { return fp_ != nullptr; }

  void writeChar(char ch) {
    if (pos_ == buf_.size()) {
      flush();
    }
    buf_[pos_++] = ch;
  }

  void writeInt(int val) {
    if (val == 0) {
      writeChar('0');
      return;
    }
    unsigned int u;
    if (val < 0) {
      writeChar('-');
      u = static_cast<unsigned int>(-(val + 1)) + 1U;
    } else {
      u = static_cast<unsigned int>(val);
    }
    char tmp[16];
    int len = 0;
    while (u > 0) {
      tmp[len++] = static_cast<char>('0' + (u % 10U));
      u /= 10U;
    }
    for (int i = len - 1; i >= 0; --i) {
      writeChar(tmp[i]);
    }
  }

  void flush() {
    if (fp_ && pos_ > 0) {
      std::fwrite(buf_.data(), 1, pos_, fp_);
      pos_ = 0;
    }
  }

private:
  FILE *fp_;
  std::vector<char> buf_;
  size_t pos_;
};

} // namespace

int main(int argc, char **argv) {
  std::string mode = "shared";
  int blockSize = 16;
  std::string outputFile = "output.txt";
  std::string inputFile = "date.txt";

  if (argc > 1) {
    mode = argv[1];
  }
  if (argc > 2) {
    blockSize = std::atoi(argv[2]);
  }
  if (argc > 3) {
    outputFile = argv[3];
  }
  if (argc > 4) {
    inputFile = argv[4];
  }

  if (mode != "naive" && mode != "shared" && mode != "inplace") {
    std::fprintf(stderr,
                 "Error: invalid mode '%s'. Expected naive | shared | inplace.\n",
                 mode.c_str());
    return 1;
  }
  if (blockSize <= 0 || blockSize > 32) {
    std::fprintf(stderr,
                 "Error: invalid blockSize %d. Expected value in [1, 32].\n",
                 blockSize);
    return 1;
  }

  FastFileReader reader(inputFile.c_str());
  if (!reader.isOpen()) {
    std::fprintf(stderr, "Error: Could not open %s\n", inputFile.c_str());
    return 1;
  }

  int n = 0, m = 0, k = 0;
  if (!reader.readInt(n) || !reader.readInt(m) || n <= 0 || m <= 0) {
    std::fprintf(stderr, "Error: Failed to read matrix dimensions from %s\n",
                 inputFile.c_str());
    return 1;
  }

  const size_t total = static_cast<size_t>(n) * m;
  std::vector<int> h_F(total);
  for (size_t idx = 0; idx < total; ++idx) {
    if (!reader.readInt(h_F[idx])) {
      std::fprintf(stderr, "Error: Unexpected EOF reading matrix data.\n");
      return 1;
    }
  }

  if (!reader.readInt(k) || k != 3) {
    std::fprintf(stderr, "Error: Expected kernel size k=3, got %d\n", k);
    return 1;
  }
  int h_C[9];
  for (int i = 0; i < 9; ++i) {
    if (!reader.readInt(h_C[i])) {
      std::fprintf(stderr, "Error: Unexpected EOF reading kernel data.\n");
      return 1;
    }
  }

  // Warm up CUDA context so initialization cost is excluded from kernel/E2E timings
  CUDA_CHECK(cudaFree(0));
  uploadKernelToConstant(h_C);

  const size_t bytes = total * sizeof(int);
  int *d_in = nullptr;
  int *d_out = nullptr;
  int *d_F = nullptr;

  if (mode == "inplace") {
    CUDA_CHECK(cudaMalloc(&d_F, bytes));
  } else {
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
  }

  cudaEvent_t evE2EStart, evKernelStart, evKernelStop, evE2EStop;
  CUDA_CHECK(cudaEventCreate(&evE2EStart));
  CUDA_CHECK(cudaEventCreate(&evKernelStart));
  CUDA_CHECK(cudaEventCreate(&evKernelStop));
  CUDA_CHECK(cudaEventCreate(&evE2EStop));

  CUDA_CHECK(cudaEventRecord(evE2EStart));

  if (mode == "inplace") {
    CUDA_CHECK(cudaMemcpy(d_F, h_F.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(evKernelStart));
    launchInPlaceGhost(d_F, n, m, blockSize);
    CUDA_CHECK(cudaEventRecord(evKernelStop));
    CUDA_CHECK(cudaMemcpy(h_F.data(), d_F, bytes, cudaMemcpyDeviceToHost));
  } else {
    CUDA_CHECK(cudaMemcpy(d_in, h_F.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(evKernelStart));
    if (mode == "naive") {
      launchNaive2D(d_in, d_out, n, m, blockSize);
    } else {
      launchSharedTiled2D(d_in, d_out, n, m, blockSize);
    }
    CUDA_CHECK(cudaEventRecord(evKernelStop));
    CUDA_CHECK(cudaMemcpy(h_F.data(), d_out, bytes, cudaMemcpyDeviceToHost));
  }

  CUDA_CHECK(cudaEventRecord(evE2EStop));
  CUDA_CHECK(cudaEventSynchronize(evE2EStop));

  float kernelMs = 0.0f;
  float e2eMs = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&kernelMs, evKernelStart, evKernelStop));
  CUDA_CHECK(cudaEventElapsedTime(&e2eMs, evE2EStart, evE2EStop));

  const long long kernelUs = std::llround(static_cast<double>(kernelMs) * 1000.0);
  const long long e2eUs = std::llround(static_cast<double>(e2eMs) * 1000.0);
  std::printf("%lld %lld\n", kernelUs, e2eUs);

  CUDA_CHECK(cudaEventDestroy(evE2EStart));
  CUDA_CHECK(cudaEventDestroy(evKernelStart));
  CUDA_CHECK(cudaEventDestroy(evKernelStop));
  CUDA_CHECK(cudaEventDestroy(evE2EStop));

  if (mode == "inplace") {
    CUDA_CHECK(cudaFree(d_F));
  } else {
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
  }

  FastFileWriter writer(outputFile.c_str());
  if (!writer.isOpen()) {
    std::fprintf(stderr, "Error: Could not open output file %s\n",
                 outputFile.c_str());
    return 1;
  }

  writer.writeInt(n);
  writer.writeChar(' ');
  writer.writeInt(m);
  writer.writeChar('\n');
  for (int i = 0; i < n; ++i) {
    const size_t rowOffset = static_cast<size_t>(i) * m;
    for (int j = 0; j < m; ++j) {
      if (j > 0) {
        writer.writeChar(' ');
      }
      writer.writeInt(h_F[rowOffset + j]);
    }
    writer.writeChar('\n');
  }
  writer.flush();

  return 0;
}
