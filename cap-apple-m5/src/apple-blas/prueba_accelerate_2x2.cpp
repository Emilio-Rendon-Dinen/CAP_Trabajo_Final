#include <Accelerate/Accelerate.h>

#include <array>
#include <iostream>

int main() {
    constexpr int n = 2;
    constexpr std::array<float, n * n> a = {1, 2, 3, 4};
    constexpr std::array<float, n * n> b = {5, 6, 7, 8};
    constexpr std::array<float, n * n> esperado = {19, 22, 43, 50};
    std::array<float, n * n> c{};

    // C = 1 * A * B + 0 * C. Cada fila ocupa dos elementos.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0f, a.data(), n, b.data(), n, 0.0f, c.data(), n);

    const bool correcto = (c == esperado);
    std::cout << "Accelerate FP32 2x2: " << (correcto ? "PASS" : "FAIL")
              << " [[" << c[0] << ", " << c[1] << "], ["
              << c[2] << ", " << c[3] << "]]\n";
    return correcto ? 0 : 1;
}
