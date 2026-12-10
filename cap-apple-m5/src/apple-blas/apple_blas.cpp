#include <Accelerate/Accelerate.h>

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
struct Opciones {
    std::string impl, a, b, out;
    int n = 0, warmups = 0, reps = 1;
};

int entero(std::string_view texto, int minimo) {
    int valor = 0;
    const auto fin = texto.data() + texto.size();
    const auto resultado = std::from_chars(texto.data(), fin, valor);
    if (resultado.ec != std::errc{} || resultado.ptr != fin || valor < minimo)
        throw std::invalid_argument("Valor entero fuera de rango: " + std::string(texto));
    return valor;
}

Opciones leer_opciones(int argc, char** argv) {
    Opciones o;
    for (int i = 1; i < argc; i += 2) {
        const std::string clave = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("Falta el valor de " + clave);
        const std::string valor = argv[i + 1];
        if (clave == "--impl") o.impl = valor;
        else if (clave == "--a") o.a = valor;
        else if (clave == "--b") o.b = valor;
        else if (clave == "--out") o.out = valor;
        else if (clave == "--n") o.n = entero(valor, 1);
        else if (clave == "--warmups") o.warmups = entero(valor, 0);
        else if (clave == "--reps") o.reps = entero(valor, 1);
        else throw std::invalid_argument("Opción desconocida: " + clave);
    }
    if (o.n == 0 || o.a.empty() || o.b.empty() || o.out.empty() ||
        (o.impl != "accelerate_sgemm" && o.impl != "accelerate_dgemm"))
        throw std::invalid_argument("Uso: apple_blas --impl accelerate_sgemm|accelerate_dgemm"
                                    " --n N --a A --b B --out C [--warmups W] [--reps R]");
    return o;
}

template<typename T>
std::vector<T> leer_matriz(const std::string& ruta, std::size_t elementos) {
    const auto bytes = static_cast<std::streamsize>(elementos * sizeof(T));
    std::ifstream entrada(ruta, std::ios::binary | std::ios::ate);
    if (!entrada || entrada.tellg() != bytes)
        throw std::runtime_error("Archivo ausente o tamaño incompatible con N y precisión: " + ruta);
    entrada.seekg(0);
    std::vector<T> datos(elementos);
    if (!entrada.read(reinterpret_cast<char*>(datos.data()), bytes))
        throw std::runtime_error("Lectura incompleta: " + ruta);
    return datos;
}

template<typename T>
void ejecutar(const Opciones& o) {
    using Reloj = std::chrono::steady_clock;
    const auto n = static_cast<std::size_t>(o.n);
    const auto limite = static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max());
    if (n > limite / sizeof(T) / n) throw std::length_error("Matriz demasiado grande");
    const auto a = leer_matriz<T>(o.a, n * n);
    const auto b = leer_matriz<T>(o.b, n * n);
    std::vector<T> c(n * n);
    const auto multiplicar = [&] {
        if constexpr (std::is_same_v<T, float>)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, o.n, o.n, o.n,
                        1.0f, a.data(), o.n, b.data(), o.n, 0.0f, c.data(), o.n);
        else
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, o.n, o.n, o.n,
                        1.0, a.data(), o.n, b.data(), o.n, 0.0, c.data(), o.n);
    };

    const volatile T* muestra = c.data();
    for (int i = 0; i < o.warmups; ++i) {
        multiplicar();
        (void)muestra[0];
    }
    std::vector<std::chrono::nanoseconds> tiempos(o.reps);
    for (auto& tiempo : tiempos) {
        const auto inicio = Reloj::now();
        multiplicar();
        tiempo = std::chrono::duration_cast<std::chrono::nanoseconds>(Reloj::now() - inicio);
        (void)muestra[0];
    }

    std::ofstream salida(o.out, std::ios::binary);
    salida.write(reinterpret_cast<const char*>(c.data()),
                 static_cast<std::streamsize>(c.size() * sizeof(T)));
    salida.close();
    if (!salida) throw std::runtime_error("Escritura incompleta: " + o.out);
    for (std::size_t i = 0; i < tiempos.size(); ++i)
        std::cout << i + 1 << ',' << tiempos[i].count() << ",\n";
}
}

int main(int argc, char** argv) {
    try {
        const auto opciones = leer_opciones(argc, argv);
        if (std::filesystem::exists(opciones.out) &&
            (std::filesystem::equivalent(opciones.out, opciones.a) ||
             std::filesystem::equivalent(opciones.out, opciones.b)))
            throw std::invalid_argument("C debe escribirse en un archivo distinto de A y B");
        const char* limite_hilos = std::getenv("VECLIB_MAXIMUM_THREADS");
        std::cerr << "backend=Accelerate impl=" << opciones.impl
                  << " thread_policy=framework_default VECLIB_MAXIMUM_THREADS="
                  << (limite_hilos ? limite_hilos : "unset") << '\n';
        if (opciones.impl == "accelerate_sgemm") ejecutar<float>(opciones);
        else ejecutar<double>(opciones);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
