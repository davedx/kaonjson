cmake_minimum_required(VERSION 3.16)
project(kaonjson LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)

add_library(kaonjson STATIC
    src/core/kj_pool.c
    src/core/kj_number.c
    src/core/kj_str.c
    src/core/kj_read.c
    src/core/kj_write.c
    src/core/kj_stream_read.c
    src/core/kj_stream_write.c
)

target_include_directories(kaonjson
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core
)

target_compile_options(kaonjson PRIVATE
    $<$<CONFIG:Release>:-O3 -flto=thin>
    -Wall -Wextra
)

find_package(Threads REQUIRED)
target_link_libraries(kaonjson PUBLIC Threads::Threads)

enable_testing()
add_executable(test_conformance tests/test_conformance.cpp)
target_link_libraries(test_conformance PRIVATE kaonjson)
target_compile_options(test_conformance PRIVATE $<$<CONFIG:Release>:-O3 -flto=thin>)
add_test(NAME conformance COMMAND test_conformance WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/yyjson/src/yyjson.c")
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(KJ_ADV_VECTORS_H "${CMAKE_CURRENT_BINARY_DIR}/float_adversarial_vectors.h")
    add_custom_command(
        OUTPUT "${KJ_ADV_VECTORS_H}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/gen_float_adversarial.py" "${KJ_ADV_VECTORS_H}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/gen_float_adversarial.py"
        COMMENT "Synthesizing continued-fraction & exact-halfway IEEE-754 float vectors"
    )
    add_executable(test_floats
        tests/test_floats.cpp
        third_party/yyjson/src/yyjson.c
        "${KJ_ADV_VECTORS_H}"
    )
    target_include_directories(test_floats PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/yyjson/src
        ${CMAKE_CURRENT_BINARY_DIR}
    )
    target_link_libraries(test_floats PRIVATE kaonjson)
    target_compile_options(test_floats PRIVATE $<$<CONFIG:Release>:-O3>)
    add_test(NAME float_oracle COMMAND test_floats WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
