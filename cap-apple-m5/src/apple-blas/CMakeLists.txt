find_library(ACCELERATE_FRAMEWORK NAMES Accelerate)
if(NOT ACCELERATE_FRAMEWORK)
    message(FATAL_ERROR "No se encontró el framework Accelerate en el SDK de macOS.")
endif()

foreach(programa IN ITEMS prueba_accelerate_2x2 prueba_accelerate_tamanos apple_blas)
    add_executable(${programa} ${programa}.cpp)
    target_compile_definitions(${programa} PRIVATE ACCELERATE_NEW_LAPACK=1)
    target_link_libraries(${programa} PRIVATE "${ACCELERATE_FRAMEWORK}")
endforeach()

if(BUILD_TESTING)
    add_test(NAME accelerate_fp32_2x2 COMMAND prueba_accelerate_2x2)
    add_test(NAME accelerate_fp32_17x17 COMMAND prueba_accelerate_tamanos 17)
    add_test(NAME accelerate_fp32_256x256 COMMAND prueba_accelerate_tamanos 256)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        foreach(precision IN ITEMS fp32 fp64)
            foreach(n IN ITEMS 2 17 256)
                add_test(NAME accelerate_cli_${precision}_${n}x${n}
                         COMMAND "${Python3_EXECUTABLE}"
                                 "${CMAKE_CURRENT_SOURCE_DIR}/verificar_apple_blas.py"
                                 $<TARGET_FILE:apple_blas> ${precision} ${n})
            endforeach()
        endforeach()
    endif()
endif()
