cmake_minimum_required(VERSION 3.16)
project(cap_final LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(cpu_bench src/cpu/cpu_bench.cpp)
target_link_libraries(cpu_bench PRIVATE OpenMP::OpenMP_CXX)

add_executable(gemv_bench src/cpu/gemv_bench.cpp)
target_link_libraries(gemv_bench PRIVATE OpenMP::OpenMP_CXX)