#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop(false);
std::mutex g_log_mutex;

void handle_signal(int) {
  g_stop.store(true);
}

void log_line(const std::string& msg) {
  std::lock_guard<std::mutex> lock(g_log_mutex);
  std::cout << msg << std::endl;
}

void check_cuda(cudaError_t status, const char* expr, const char* file, int line) {
  if (status != cudaSuccess) {
    std::ostringstream oss;
    oss << file << ":" << line << " CUDA call failed: " << expr << ": "
        << cudaGetErrorString(status);
    throw std::runtime_error(oss.str());
  }
}

void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << file << ":" << line << " cuBLAS call failed: " << expr << ": status "
        << static_cast<int>(status);
    throw std::runtime_error(oss.str());
  }
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)
#define CUBLAS_CHECK(expr) check_cublas((expr), #expr, __FILE__, __LINE__)

__global__ void fill_kernel(float* ptr, size_t count, float seed) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = blockDim.x * gridDim.x;
  for (size_t i = idx; i < count; i += stride) {
    ptr[i] = seed + static_cast<float>((i % 1024) + 1) * 0.0001f;
  }
}

struct Options {
  int seconds = 7200;
  std::vector<int> gpus;
  int matrix_size = 0;
  int max_auto_matrix_size = 24576;
  double memory_fraction = 0.98;
  double compute_fraction = 0.30;
  int reserve_memory_mib = 1024;
  bool fill_memory = true;
};

std::vector<int> parse_gpu_list(const std::string& value) {
  if (value == "all") {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::vector<int> gpus;
    for (int i = 0; i < count; ++i) {
      gpus.push_back(i);
    }
    return gpus;
  }

  std::vector<int> gpus;
  std::stringstream ss(value);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      gpus.push_back(std::stoi(item));
    }
  }
  return gpus;
}

void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " [--seconds N] [--gpus all|0,1] "
      << "[--matrix-size N] [--max-auto-matrix-size N] "
      << "[--memory-fraction F] [--compute-fraction F] "
      << "[--reserve-memory-mib N] [--no-fill-memory]\n";
}

Options parse_args(int argc, char** argv) {
  Options opt;
  opt.gpus = parse_gpu_list("all");

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--seconds" && i + 1 < argc) {
      opt.seconds = std::stoi(argv[++i]);
    } else if (arg == "--gpus" && i + 1 < argc) {
      opt.gpus = parse_gpu_list(argv[++i]);
    } else if (arg == "--matrix-size" && i + 1 < argc) {
      opt.matrix_size = std::stoi(argv[++i]);
    } else if (arg == "--max-auto-matrix-size" && i + 1 < argc) {
      opt.max_auto_matrix_size = std::stoi(argv[++i]);
    } else if (arg == "--memory-fraction" && i + 1 < argc) {
      opt.memory_fraction = std::stod(argv[++i]);
    } else if (arg == "--compute-fraction" && i + 1 < argc) {
      opt.compute_fraction = std::stod(argv[++i]);
    } else if (arg == "--reserve-memory-mib" && i + 1 < argc) {
      opt.reserve_memory_mib = std::stoi(argv[++i]);
    } else if (arg == "--no-fill-memory") {
      opt.fill_memory = false;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      print_usage(argv[0]);
      throw std::runtime_error("unknown or incomplete argument: " + arg);
    }
  }

  if (opt.gpus.empty()) {
    throw std::runtime_error("no GPUs selected");
  }
  if (opt.seconds <= 0) {
    throw std::runtime_error("--seconds must be positive");
  }
  if (opt.memory_fraction <= 0.05 || opt.memory_fraction > 0.99) {
    throw std::runtime_error("--memory-fraction must be in (0.05, 0.99]");
  }
  if (opt.compute_fraction <= 0.05 || opt.compute_fraction > 0.90) {
    throw std::runtime_error("--compute-fraction must be in (0.05, 0.90]");
  }
  if (opt.max_auto_matrix_size < 0) {
    throw std::runtime_error("--max-auto-matrix-size must be non-negative");
  }
  if (opt.reserve_memory_mib < 0) {
    throw std::runtime_error("--reserve-memory-mib must be non-negative");
  }
  return opt;
}

struct MemoryPlan {
  int matrix_size = 0;
  size_t free_at_start = 0;
  size_t total = 0;
  size_t target_bytes = 0;
  size_t matrix_bytes = 0;
  size_t reserve_bytes = 0;
};

struct FillBuffers {
  std::vector<void*> buffers;
  size_t bytes = 0;
};

struct MatrixBuffers {
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  int n = 0;
  size_t elems = 0;
  size_t bytes = 0;
};

void free_matrix_buffers(MatrixBuffers& buffers) {
  if (buffers.a != nullptr) {
    cudaFree(buffers.a);
    buffers.a = nullptr;
  }
  if (buffers.b != nullptr) {
    cudaFree(buffers.b);
    buffers.b = nullptr;
  }
  if (buffers.c != nullptr) {
    cudaFree(buffers.c);
    buffers.c = nullptr;
  }
}

MemoryPlan make_memory_plan(int device, const Options& opt) {
  MemoryPlan plan;
  if (opt.matrix_size > 0) {
    plan.matrix_size = opt.matrix_size;
  }

  CUDA_CHECK(cudaSetDevice(device));
  CUDA_CHECK(cudaMemGetInfo(&plan.free_at_start, &plan.total));

  size_t requested_reserve =
      static_cast<size_t>(opt.reserve_memory_mib) * 1024ull * 1024ull;
  plan.reserve_bytes = std::min(requested_reserve, plan.free_at_start / 2);
  size_t fraction_target = static_cast<size_t>(
      static_cast<double>(plan.free_at_start) * opt.memory_fraction);
  size_t reserve_target = plan.free_at_start > plan.reserve_bytes
                              ? plan.free_at_start - plan.reserve_bytes
                              : plan.free_at_start / 2;
  plan.target_bytes = std::min(fraction_target, reserve_target);

  if (plan.matrix_size == 0) {
    double compute_bytes = static_cast<double>(plan.target_bytes) * opt.compute_fraction;
    double elems_per_matrix = compute_bytes / (3.0 * sizeof(float));
    int n = static_cast<int>(std::sqrt(std::max(1.0, elems_per_matrix)));
    n = std::max(1024, (n / 256) * 256);
    if (opt.max_auto_matrix_size > 0) {
      n = std::min(n, (opt.max_auto_matrix_size / 256) * 256);
    }
    plan.matrix_size = n;
  }

  size_t elems = static_cast<size_t>(plan.matrix_size) *
                 static_cast<size_t>(plan.matrix_size);
  plan.matrix_bytes = elems * sizeof(float);
  size_t required = 3 * plan.matrix_bytes;
  if (required > plan.target_bytes) {
    std::ostringstream oss;
    oss << "matrix size " << plan.matrix_size << " requires "
        << std::fixed << std::setprecision(2)
        << (static_cast<double>(required) / (1024.0 * 1024.0 * 1024.0))
        << " GiB, above target allocation";
    throw std::runtime_error(oss.str());
  }
  return plan;
}

MatrixBuffers allocate_matrix_buffers(const MemoryPlan& plan, const Options& opt) {
  int n = plan.matrix_size;
  while (n >= 1024) {
    MatrixBuffers buffers;
    buffers.n = n;
    buffers.elems = static_cast<size_t>(n) * static_cast<size_t>(n);
    buffers.bytes = buffers.elems * sizeof(float);
    size_t required = 3 * buffers.bytes;

    if (required > plan.target_bytes) {
      if (opt.matrix_size > 0) {
        std::ostringstream oss;
        oss << "manual matrix size " << n << " needs "
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(required) / (1024.0 * 1024.0 * 1024.0))
            << " GiB, above safe target";
        throw std::runtime_error(oss.str());
      }
      n -= 256;
      continue;
    }

    cudaError_t status = cudaMalloc(&buffers.a, buffers.bytes);
    if (status == cudaSuccess) {
      status = cudaMalloc(&buffers.b, buffers.bytes);
    }
    if (status == cudaSuccess) {
      status = cudaMalloc(&buffers.c, buffers.bytes);
    }
    if (status == cudaSuccess) {
      return buffers;
    }

    cudaGetLastError();
    free_matrix_buffers(buffers);
    if (opt.matrix_size > 0) {
      std::ostringstream oss;
      oss << "cudaMalloc failed for manual matrix size " << n
          << ": " << cudaGetErrorString(status);
      throw std::runtime_error(oss.str());
    }
    n -= 256;
  }

  throw std::runtime_error("unable to allocate even the minimum 1024x1024 matrix");
}

FillBuffers allocate_fill_buffers(size_t target_extra_bytes) {
  FillBuffers fill;
  if (target_extra_bytes == 0) {
    return fill;
  }

  const size_t min_chunk = 16ull * 1024ull * 1024ull;
  const size_t max_chunk = 1024ull * 1024ull * 1024ull;
  size_t remaining = target_extra_bytes;
  while (remaining >= min_chunk) {
    size_t chunk = std::min(max_chunk, remaining);
    void* ptr = nullptr;

    while (chunk >= min_chunk) {
      cudaError_t status = cudaMalloc(&ptr, chunk);
      if (status == cudaSuccess) {
        status = cudaMemset(ptr, 0xA5, chunk);
        if (status == cudaSuccess) {
          fill.buffers.push_back(ptr);
          fill.bytes += chunk;
          remaining -= chunk;
          break;
        }
        cudaFree(ptr);
        ptr = nullptr;
      }
      cudaGetLastError();
      chunk /= 2;
    }

    if (ptr == nullptr) {
      break;
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  return fill;
}

void worker(int device, Options opt) {
  try {
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    MemoryPlan plan = make_memory_plan(device, opt);
    MatrixBuffers matrix = allocate_matrix_buffers(plan, opt);
    int n = matrix.n;
    size_t elems = matrix.elems;
    size_t bytes = matrix.bytes;

    {
      std::ostringstream oss;
      oss << "[GPU " << device << "] " << prop.name << ", matrix " << n << "x" << n
          << ", matrix allocation " << std::fixed << std::setprecision(2)
          << (3.0 * static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0))
          << " GiB, target allocation "
          << (static_cast<double>(plan.target_bytes) / (1024.0 * 1024.0 * 1024.0))
          << " GiB from free "
          << (static_cast<double>(plan.free_at_start) / (1024.0 * 1024.0 * 1024.0))
          << " GiB, reserve "
          << (static_cast<double>(plan.reserve_bytes) / (1024.0 * 1024.0 * 1024.0))
          << " GiB";
      log_line(oss.str());
    }

    int threads = 256;
    int blocks = 1024;
    fill_kernel<<<blocks, threads>>>(matrix.a, elems, 1.0f);
    fill_kernel<<<blocks, threads>>>(matrix.b, elems, 2.0f);
    fill_kernel<<<blocks, threads>>>(matrix.c, elems, 0.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
#if defined(CUBLAS_TF32_TENSOR_OP_MATH)
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
#endif

    float alpha = 1.001f;
    float beta = 0.999f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             n, n, n,
                             &alpha,
                             matrix.a, n,
                             matrix.b, n,
                             &beta,
                             matrix.c, n));
    CUDA_CHECK(cudaDeviceSynchronize());

    FillBuffers fill;
    size_t free_before_fill = 0;
    size_t total_before_fill = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before_fill, &total_before_fill));
    size_t used_before_fill = plan.free_at_start > free_before_fill
                                  ? plan.free_at_start - free_before_fill
                                  : 0;
    size_t target_extra_bytes = 0;
    if (opt.fill_memory && plan.target_bytes > used_before_fill) {
      target_extra_bytes = plan.target_bytes - used_before_fill;
      size_t max_extra_by_reserve = free_before_fill > plan.reserve_bytes
                                        ? free_before_fill - plan.reserve_bytes
                                        : 0;
      target_extra_bytes = std::min(target_extra_bytes, max_extra_by_reserve);
      fill = allocate_fill_buffers(target_extra_bytes);
    }

    size_t free_after_alloc = 0;
    size_t total_after_alloc = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after_alloc, &total_after_alloc));
    {
      size_t used_bytes = plan.free_at_start > free_after_alloc
                              ? plan.free_at_start - free_after_alloc
                              : 0;
      double filler_gib = static_cast<double>(fill.bytes) /
                          (1024.0 * 1024.0 * 1024.0);
      double used_from_start = static_cast<double>(used_bytes) /
                               (1024.0 * 1024.0 * 1024.0);
      double free_gib =
          static_cast<double>(free_after_alloc) / (1024.0 * 1024.0 * 1024.0);
      std::ostringstream oss;
      oss << "[GPU " << device << "] allocated " << std::fixed << std::setprecision(2)
          << used_from_start << " GiB since start, actual filler "
          << filler_gib << " GiB, free now " << free_gib << " GiB";
      log_line(oss.str());
    }

    long long iterations = 0;
    auto start = std::chrono::steady_clock::now();
    auto deadline = start + std::chrono::seconds(opt.seconds);
    auto last_report = start;
    int sync_interval = (n >= 16384) ? 1 : 10;

    while (!g_stop.load() && std::chrono::steady_clock::now() < deadline) {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               n, n, n,
                               &alpha,
                               matrix.a, n,
                               matrix.b, n,
                               &beta,
                               matrix.c, n));
      ++iterations;

      if (iterations % sync_interval == 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto now = std::chrono::steady_clock::now();
        if (now - last_report >= std::chrono::seconds(10)) {
          double elapsed = std::chrono::duration<double>(now - start).count();
          double tflops = (2.0 * static_cast<double>(n) *
                           static_cast<double>(n) *
                           static_cast<double>(n) *
                           static_cast<double>(iterations)) /
                          elapsed / 1.0e12;
          std::ostringstream oss;
          oss << "[GPU " << device << "] " << iterations << " SGEMMs, "
              << std::fixed << std::setprecision(2) << tflops << " TFLOP/s avg";
          log_line(oss.str());
          last_report = now;
        }
      }
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    double tflops = (2.0 * static_cast<double>(n) *
                     static_cast<double>(n) *
                     static_cast<double>(n) *
                     static_cast<double>(iterations)) /
                    elapsed / 1.0e12;

    CUBLAS_CHECK(cublasDestroy(handle));
    for (void* ptr : fill.buffers) {
      CUDA_CHECK(cudaFree(ptr));
    }
    free_matrix_buffers(matrix);

    std::ostringstream oss;
    oss << "[GPU " << device << "] finished: " << iterations << " SGEMMs in "
        << std::fixed << std::setprecision(1) << elapsed << "s, avg "
        << std::setprecision(2) << tflops << " TFLOP/s";
    log_line(oss.str());
  } catch (const std::exception& ex) {
    std::ostringstream oss;
    oss << "[GPU " << device << "] ERROR: " << ex.what();
    log_line(oss.str());
    g_stop.store(true);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    Options opt = parse_args(argc, argv);
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    for (int gpu : opt.gpus) {
      if (gpu < 0 || gpu >= device_count) {
        std::ostringstream oss;
        oss << "GPU index out of range: " << gpu << " (device count " << device_count << ")";
        throw std::runtime_error(oss.str());
      }
    }

    std::vector<std::thread> threads;
    for (int gpu : opt.gpus) {
      threads.emplace_back(worker, gpu, opt);
    }
    for (auto& t : threads) {
      t.join();
    }

    return g_stop.load() ? 1 : 0;
  } catch (const std::exception& ex) {
    std::cerr << "ERROR: " << ex.what() << std::endl;
    return 1;
  }
}
