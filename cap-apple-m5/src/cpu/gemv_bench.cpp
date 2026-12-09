// GEMV: y = A*x, A is n*n row-major FP32, x and y are n-vectors.
// Same CLI contract and timing format as cpu_bench.cpp.
// Protocol: PROTOCOLO.md E3 (N=128,512,2048,4096; FLOPs ~ 2*N^2).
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

static std::vector<float> read_f32(const std::string& p, std::size_t count) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::vector<float> v(count);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(4 * count));
    if (!f) throw std::runtime_error("short read " + p);
    return v;
}

static void write_f32(const std::string& p, const std::vector<float>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + p);
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
}

// Anti-optimization barrier: volatile write, outside the timed region.
static volatile float g_sink = 0.0f;
static void consume(const std::vector<float>& v) {
    if (v.empty()) return;
    g_sink = v.front() + v.back();
}

// y = A*x; each thread owns its own output row -> no critical section.
static void gemv(const float* A, const float* x, float* y, std::size_t n) {
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n); ++ii) {
        const std::size_t i = static_cast<std::size_t>(ii);
        const float* row = A + i * n;
        float s = 0.0f;
        for (std::size_t j = 0; j < n; ++j) s += row[j] * x[j];
        y[i] = s;
    }
}

int main(int argc, char** argv) {
    std::string a_path, b_path, out = "y.f32";
    std::size_t n = 0;
    int warmups = 0, reps = 1, threads = 1;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i+1];
        if      (k == "--impl") { if (v != "gemv") {
                     std::cerr << "unsupported impl: " << v << "\n"; return 2; } }
        else if (k == "--n") n = static_cast<std::size_t>(std::stoull(v));
        else if (k == "--a") a_path = v;
        else if (k == "--b") b_path = v;   // x vector
        else if (k == "--out") out = v;
        else if (k == "--warmups") warmups = std::stoi(v);
        else if (k == "--reps") reps = std::stoi(v);
        else if (k == "--threads") threads = std::stoi(v);
        else { std::cerr << "unknown option: " << k << "\n"; return 2; }
    }
    if (n == 0 || a_path.empty() || b_path.empty()) {
        std::cerr << "need --n --a --b\n"; return 2;
    }

    const auto A = read_f32(a_path, n * n);   // 4*N*N bytes
    const auto x = read_f32(b_path, n);       // 4*N bytes
    std::vector<float> y(n);

#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    std::cerr << "threads_requested=" << threads << "\n";
    #pragma omp parallel
    {
      #pragma omp single
      std::cerr << "omp_threads=" << omp_get_num_threads() << "\n";
    }
#endif

    auto run = [&]() { gemv(A.data(), x.data(), y.data(), n); };

    for (int i = 0; i < warmups; ++i) { run(); consume(y); }
    for (int r = 1; r <= reps; ++r) {
        const auto t0 = Clock::now();
        run();
        const auto t1 = Clock::now();
        consume(y);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        std::cout << r << "," << ns << ",\n";
    }
    write_f32(out, y);   // block end, outside timing
    return 0;
}
