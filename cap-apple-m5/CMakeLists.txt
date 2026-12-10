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

add_executable(gemv_bench src/cpu/gemv_bench.cpp)
target_link_libraries(gemv_bench PRIVATE OpenMP::OpenMP_CXX)

# B3/B4: BLIS (standard build or the AMX port). Opt-in: pass -DBLIS_ROOT=/path/to/blis
# and -DWITH_BLIS=ON. Without it, the rest of the project still configures.
option(WITH_BLIS "Build the BLIS SGEMM/DGEMM bench" OFF)
if(WITH_BLIS)
  if(NOT DEFINED BLIS_ROOT)
    message(FATAL_ERROR "WITH_BLIS=ON requires -DBLIS_ROOT=/path/to/blis")
  endif()
  add_executable(blis_bench src/cpu/blis_bench.cpp)
  target_include_directories(blis_bench PRIVATE "${BLIS_ROOT}/include")
  find_library(BLIS_LIB NAMES blis PATHS "${BLIS_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(blis_bench PRIVATE "${BLIS_LIB}" OpenMP::OpenMP_CXX)
endif()