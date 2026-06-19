# =============================================================================
# CMakeLists.txt — HDPE Component 1.3 Positional Encoding
# =============================================================================
# Targets
#   hdpe_main   — orchestrator: end-to-end specification verification
#   hdpe_test   — full §4 validation test suite
#
# Options
#   -DHDPE_AVX512=ON    enable AVX-512BW+F microkernels (default: auto-detect)
#   -DHDPE_ASAN=ON      enable AddressSanitizer (debug builds)
#
# Usage (Linux)
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build -j$(nproc)
#   ./build/hdpe_main
#   ./build/hdpe_test
# =============================================================================

cmake_minimum_required(VERSION 3.16)
project(HDPE VERSION 1.0.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Language standard
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD          17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS        OFF)

# ---------------------------------------------------------------------------
# Default build type
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler   : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(HDPE_AVX512 "Enable AVX-512 BW+F microkernels" OFF)
option(HDPE_ASAN   "Enable AddressSanitizer"           OFF)

# Auto-detect AVX-512 support on the build host if not explicitly set
if(NOT HDPE_AVX512)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx512f" COMPILER_SUPPORTS_AVX512F)
    check_cxx_compiler_flag("-mavx512bw" COMPILER_SUPPORTS_AVX512BW)
    if(COMPILER_SUPPORTS_AVX512F AND COMPILER_SUPPORTS_AVX512BW)
        if(EXISTS "/proc/cpuinfo")
            execute_process(
                COMMAND grep -c avx512f /proc/cpuinfo
                OUTPUT_VARIABLE _AVX512_COUNT
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
            if(_AVX512_COUNT GREATER 0)
                set(HDPE_AVX512 ON)
                message(STATUS "Auto-detected AVX-512 capable CPU — enabling SIMD kernels")
            endif()
        endif()
    endif()
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
set(HDPE_WARN_FLAGS
    -Wall -Wextra -Wpedantic
    -Wno-unused-variable
    -Wno-unused-parameter
    -Wno-missing-field-initializers
)

set(HDPE_OPT_FLAGS_RELEASE
    -O3
    -funroll-loops
    -ffast-math
    -march=native
)

set(HDPE_OPT_FLAGS_DEBUG
    -O0 -g3
)

set(HDPE_SIMD_FLAGS "")
if(HDPE_AVX512)
    list(APPEND HDPE_SIMD_FLAGS -mavx512f -mavx512bw)
    message(STATUS "SIMD       : AVX-512 BW+F ENABLED")
else()
    message(STATUS "SIMD       : Scalar fallback (AVX-512 not enabled)")
endif()

set(HDPE_ASAN_FLAGS "")
if(HDPE_ASAN)
    list(APPEND HDPE_ASAN_FLAGS -fsanitize=address -fno-omit-frame-pointer)
    message(STATUS "ASan       : ENABLED")
endif()

# ---------------------------------------------------------------------------
# Compile definitions
# ---------------------------------------------------------------------------
set(HDPE_DEFS "")
if(HDPE_AVX512)
    list(APPEND HDPE_DEFS HDPE_FORCE_AVX512=1)
endif()

# ---------------------------------------------------------------------------
# Helper: apply common settings to a target
# ---------------------------------------------------------------------------
function(hdpe_configure_target target)
    target_compile_options(${target} PRIVATE
        ${HDPE_WARN_FLAGS}
        ${HDPE_SIMD_FLAGS}
        ${HDPE_ASAN_FLAGS}
        $<$<CONFIG:Release>:${HDPE_OPT_FLAGS_RELEASE}>
        $<$<CONFIG:Debug>:${HDPE_OPT_FLAGS_DEBUG}>
    )
    target_compile_definitions(${target} PRIVATE ${HDPE_DEFS})
    if(HDPE_ASAN)
        target_link_options(${target} PRIVATE ${HDPE_ASAN_FLAGS})
    endif()
    target_link_libraries(${target} PRIVATE m)
endfunction()

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------
set(SRC_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests)

# ---------------------------------------------------------------------------
# Target 1: hdpe_main
# Orchestrator — verifies core specification compliance end-to-end.
# Single TU: main.cpp includes core.cpp.
# ---------------------------------------------------------------------------
add_executable(hdpe_main ${SRC_DIR}/main.cpp)
hdpe_configure_target(hdpe_main)
target_include_directories(hdpe_main PRIVATE ${SRC_DIR})

# ---------------------------------------------------------------------------
# Target 2: hdpe_test
# Full §4 validation suite.
# Single TU: test.cpp includes core.cpp.
# ---------------------------------------------------------------------------
add_executable(hdpe_test ${TEST_DIR}/test.cpp)
hdpe_configure_target(hdpe_test)
target_include_directories(hdpe_test PRIVATE ${SRC_DIR})

# ---------------------------------------------------------------------------
# Target 3: gateway_demo
# Unified Input Layer: HFAQE embedding + HDPE positional encoding.
# Single TU: gateway_demo.cpp includes gateway.cpp → both components.
# ---------------------------------------------------------------------------
set(HFAQE_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../Component-1.2_Token-Embedding/src)
add_executable(gateway_demo ${TEST_DIR}/gateway_demo.cpp)
hdpe_configure_target(gateway_demo)
target_include_directories(gateway_demo PRIVATE
    ${SRC_DIR}
    ${HFAQE_SRC_DIR}
)

# ---------------------------------------------------------------------------
# CTest integration
# ---------------------------------------------------------------------------
enable_testing()

add_test(
    NAME  HDPE_Validation_Suite
    COMMAND hdpe_test
)
set_tests_properties(HDPE_Validation_Suite PROPERTIES
    TIMEOUT 600
    PASS_REGULAR_EXPRESSION "0 FAILED"
    FAIL_REGULAR_EXPRESSION  "[1-9][0-9]* FAILED"
)

# ---------------------------------------------------------------------------
# Install targets (optional)
# ---------------------------------------------------------------------------
install(TARGETS hdpe_main hdpe_test gateway_demo
    RUNTIME DESTINATION bin
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "----------------------------------------------------")
message(STATUS "Targets    : hdpe_main  hdpe_test  gateway_demo")
message(STATUS "Install to : ${CMAKE_INSTALL_PREFIX}/bin")
message(STATUS "Run tests  : ctest --test-dir build --output-on-failure")
message(STATUS "Run demo   : ./build/gateway_demo")
message(STATUS "----------------------------------------------------")
