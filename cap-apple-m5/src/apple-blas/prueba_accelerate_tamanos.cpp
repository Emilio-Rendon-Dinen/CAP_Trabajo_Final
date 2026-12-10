#include <Accelerate/Accelerate.h>

#include <charconv>
#include <iostream>
#include <string_view>
#include <system_error>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Uso: prueba_accelerate_tamanos N (entre 3 y 256)\n";
        return 2;
    }
    int n = 0;
    const std::string_view argumento(argv[1]);
    const char* fin = argumento.data() + argumento.size();
    const auto lectura = std::from_chars(argumento.data(), fin, n);
    if (lectura.ec != std::errc{} || lectura.ptr != fin || n < 3 || n > 256) {
        std::cerr << "N debe ser un entero entre 3 y 256.\n";
        return 2;
    }

    std::vector<float> a(n * n), b(n * n), c(n * n);
    // Misma secuencia que valores() en investigacion_m5/piloto_cpu.py para N > 2.
    for (int i = 0; i < n * n; ++i) {
        const int fila = i / n;
        a[i] = (5 * i + fila + 1) % 13 - 6;
        b[i] = (7 * i + fila + 3) % 19 - 9;
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n, 1.0f, a.data(), n, b.data(), n, 0.0f, c.data(), n);

    // Los operandos son enteros pequeños. Hasta N=256, cada suma parcial
    // cabe exactamente en FP32, por lo que podemos exigir igualdad exacta.
    for (int fila = 0; fila < n; ++fila) {
        for (int columna = 0; columna < n; ++columna) {
            int esperado = 0;
            for (int k = 0; k < n; ++k) {
                esperado += static_cast<int>(a[fila * n + k])
                          * static_cast<int>(b[k * n + columna]);
            }
            const float obtenido = c[fila * n + columna];
            if (obtenido != esperado) {
                std::cerr << "FAIL en C[" << fila << "," << columna << "]: esperado "
                          << esperado << ", obtenido " << obtenido << "\n";
                return 1;
            }
        }
    }
    std::cout << "Accelerate FP32 " << n << "x" << n << ": PASS ("
              << c.size() << " valores verificados)\n";
    return 0;
}
