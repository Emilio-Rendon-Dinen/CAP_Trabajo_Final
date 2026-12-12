// BLIS SGEMM/DGEMM under the same CLI and timing contract as cpu_bench.cpp.
// B3: CPU optimizada. B4: swap library to the AMX port build (same source).
// Protocol: PROTOCOLO.md Fase 1 - "CPU convencional" requires a scalar/NEON
// microkernel with verified hot path (symbols, sampling, disassembly);
// must NOT silently delegate to Accelerate or SME.
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include(<blis/cblas.h>)
#include <blis/cblas.h>
#elif __has_include(<cblas.h>)
#include <cblas.h>
#else
#error "BLIS CBLAS header not found. Point -I at BLIS include dir."
#endif

extern "C" {
#include <blis.h>
}

using Clock = std::chrono::steady_clock;

static volatile double g_sink = 0.0;
template <typename T>
static void consume(const T* p, std::size_t count) {
    if (count) g_sink = p[0] + p[count - 1];
}

template <typename T>
static std::vector<T> read_raw(const std::string& p, std::size_t count) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::vector<T> v(count);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sizeof(T) * count));
    if (!f) throw std::runtime_error("short read " + p);
    return v;
}

template <typename T>
static void write_raw(const std::string& p, const std::vector<T>& v) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + p);
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(T)));
}

int main(int argc, char** argv) {
    std::string impl = "blis", a_path, b_path, out = "C.f32";
    std::size_t n = 0;
    int warmups = 0, reps = 1;
    bool f64 = false;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i+1];
        if      (k == "--impl") {
            if (v == "blis" || v == "blis_sgemm") f64 = false;
            else if (v == "blis64" || v == "blis_dgemm") f64 = true;
            else { std::cerr << "unsupported impl: " << v << "\n"; return 2; }
        }
        else if (k == "--n") n = static_cast<std::size_t>(std::stoull(v));
        else if (k == "--a") a_path = v;
        else if (k == "--b") b_path = v;
        else if (k == "--out") out = v;
        else if (k == "--warmups") warmups = std::stoi(v);
        else if (k == "--reps") reps = std::stoi(v);
        else if (k == "--threads") {
            // BLIS controls threads via BLIS_NUM_THREADS; record the request only.
            std::cerr << "threads_requested=" << v << "\n";
        }
        else { std::cerr << "unknown option: " << k << "\n"; return 2; }
    }
    if (n == 0 || a_path.empty() || b_path.empty()) {
        std::cerr << "need --n --a --b\n"; return 2;
    }

    const char* env = std::getenv("BLIS_NUM_THREADS");
    std::cerr << "blis_threads_env=" << (env ? env : "unset") << "\n";
    std::cerr << "kernel_contract=BLIS_CPU_CONVENTIONAL_NO_ACCELERATE\n";

    if (!f64) {
        const auto A = read_raw<float>(a_path, n * n);
        const auto B = read_raw<float>(b_path, n * n);
        std::vector<float> C(n * n);
        auto run = [&]() {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(n), static_cast<int>(n), static_cast<int>(n),
                        1.0f, A.data(), static_cast<int>(n),
                        B.data(), static_cast<int>(n),
                        0.0f, C.data(), static_cast<int>(n));
        };
        for (int i = 0; i < warmups; ++i) { run(); consume(C.data(), C.size()); }
        for (int r = 1; r <= reps; ++r) {
            const auto t0 = Clock::now();
            run();
            const auto t1 = Clock::now();
            consume(C.data(), C.size());
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            std::cout << r << "," << ns << ",\n";
        }
        write_raw(out, C);
    } else {
        const auto A = read_raw<double>(a_path, n * n);
        const auto B = read_raw<double>(b_path, n * n);
        std::vector<double> C(n * n);
        auto run = [&]() {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(n), static_cast<int>(n), static_cast<int>(n),
                        1.0, A.data(), static_cast<int>(n),
                        B.data(), static_cast<int>(n),
                        0.0, C.data(), static_cast<int>(n));
        };
        for (int i = 0; i < warmups; ++i) { run(); consume(C.data(), C.size()); }
        for (int r = 1; r <= reps; ++r) {
            const auto t0 = Clock::now();
            run();
            const auto t1 = Clock::now();
            consume(C.data(), C.size());
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            std::cout << r << "," << ns << ",\n";
        }
        write_raw(out, C);
    }
    return 0;
}
