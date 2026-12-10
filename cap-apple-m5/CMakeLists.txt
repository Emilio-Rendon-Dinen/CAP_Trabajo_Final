cmake_minimum_required(VERSION 3.16)
project(cap_final LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE)
    include(CTest)
    add_subdirectory(src/apple-blas)
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(cpu_bench src/cpu/cpu_bench.cpp)
target_link_libraries(cpu_bench PRIVATE OpenMP::OpenMP_CXX)