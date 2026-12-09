#include <chrono>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;

static std::vector<float> read_f32(const std::string& p, std::size_t n) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::vector<float> v(n * n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(4 * n * n));
    if (!f) throw std::runtime_error("short read " + p);
    return v;
}

static void write_f32(const std::string& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + p);
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
}

// 反优化屏障：通过 volatile 读取，阻止编译器跨迭代消除矩阵计算。
// 块末的 write_f32 负责消费完整 C，这里只需读取两个角即可。
static volatile float g_sink = 0.0f;
static void consume(const std::vector<float>& C) {
    if (C.empty()) return;
    g_sink = C.front() + C.back();   // volatile 写入，避免被优化掉
}

// ijk：C[i,j] 逐格累加；B[k*n+j] 每次跳 N 个 float → cache 不友好
static void matmul_ijk(const float* A, const float* B, float* C, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            float s = 0.0f;
            for (std::size_t k = 0; k < n; ++k) s += A[i*n+k] * B[k*n+j];
            C[i*n+j] = s;
        }
}

// ikj：k 固定时 B 的第 k 行、C 的第 i 行都连续 → 快
static void matmul_ikj(const float* A, const float* B, float* C, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        float* crow = C + i*n;
        for (std::size_t j = 0; j < n; ++j) crow[j] = 0.0f;  // 不清零会重复累加
        for (std::size_t k = 0; k < n; ++k) {
            const float a = A[i*n+k];
            const float* brow = B + k*n;
            for (std::size_t j = 0; j < n; ++j) crow[j] += a * brow[j];
        }
    }
}

// omp：只切最外层 i；每个线程独占自己的 C 行，无需 critical
static void matmul_omp(const float* A, const float* B, float* C, std::size_t n) {
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        float* crow = C + i*n;
        for (std::size_t j = 0; j < n; ++j) crow[j] = 0.0f;
        for (std::size_t k = 0; k < n; ++k) {
            const float a = A[i*n+k];
            const float* brow = B + k*n;
            for (std::size_t j = 0; j < n; ++j) crow[j] += a * brow[j];
        }
    }
}

int main(int argc, char** argv) {
    std::string impl = "ijk", a_path, b_path, out = "C.f32";
    std::size_t n = 0;
    int warmups = 0, reps = 1, threads = 1;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i+1];
        if      (k == "--impl") impl = v;
        else if (k == "--n") n = static_cast<std::size_t>(std::stoull(v));
        else if (k == "--a") a_path = v;
        else if (k == "--b") b_path = v;
        else if (k == "--out") out = v;
        else if (k == "--warmups") warmups = std::stoi(v);
        else if (k == "--reps") reps = std::stoi(v);
        else if (k == "--threads") threads = std::stoi(v);
        else { std::cerr << "unknown option: " << k << "\n"; return 2; }
    }
    if (n == 0 || a_path.empty() || b_path.empty()) {
        std::cerr << "need --n --a --b\n"; return 2;
    }

    const auto A = read_f32(a_path, n);
    const auto B = read_f32(b_path, n);
    std::vector<float> C(n * n);

#ifdef _OPENMP
    omp_set_dynamic(0);              // 关动态调节，否则实际线程数会漂
    omp_set_num_threads(threads);
    std::cerr << "threads_requested=" << threads << "\n";   // 请求值
    #pragma omp parallel
    {
      #pragma omp single
      std::cerr << "omp_threads=" << omp_get_num_threads() << "\n";  // 实测值
    }
#endif

    auto run = [&]() {
        if      (impl == "ijk") matmul_ijk(A.data(), B.data(), C.data(), n);
        else if (impl == "ikj") matmul_ikj(A.data(), B.data(), C.data(), n);
        else if (impl == "omp") matmul_omp(A.data(), B.data(), C.data(), n);
        else throw std::runtime_error("unsupported impl: " + impl);
    };

    // 预热：每次消费一次输出，避免编译器跨迭代消除计算；不计入任何样本。
    for (int i = 0; i < warmups; ++i) {
        run();
        consume(C);
    }

    // 计时边界只包含 run()。写文件与消费都放在边界之外。
    for (int r = 1; r <= reps; ++r) {
        const auto t0 = Clock::now();
        run();
        const auto t1 = Clock::now();
        consume(C);                                // 每迭代的输出消费，在计时边界外
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        std::cout << r << "," << ns << ",\n";      // 三段格式不变；第二段改为 ns 整数
    }
    write_f32(out, C);                             // 块末写一次 C，计时之外
    return 0;
}