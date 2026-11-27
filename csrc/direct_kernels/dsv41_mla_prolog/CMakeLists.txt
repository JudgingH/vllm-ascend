# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED CONFIG)
project(dsv41_mla_prolog_direct LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CATLASS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/catlass" CACHE PATH "CATLASS source root")
if(NOT CATLASS_ROOT OR NOT EXISTS "${CATLASS_ROOT}/include/catlass/catlass.hpp")
    message(FATAL_ERROR "Set CATLASS_ROOT to the vLLM-Ascend CATLASS checkout")
endif()
if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
if(NOT ASCEND_HOME_PATH)
    message(FATAL_ERROR "Source the CANN set_env.sh first or pass -DASCEND_HOME_PATH")
endif()

set(MLA_PROLOG_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../attention/dsv41_mla_prolog")
set(MLA_PROLOG_KERNEL "${MLA_PROLOG_SOURCE_DIR}/op_kernel/dsv41_mla_prolog.cpp")
set_source_files_properties("${MLA_PROLOG_KERNEL}" PROPERTIES LANGUAGE ASC)
add_library(vllm_ascend_mla_prolog_direct SHARED "${MLA_PROLOG_KERNEL}")

target_include_directories(
    vllm_ascend_mla_prolog_direct PRIVATE
    ${CATLASS_ROOT}/include
    "${MLA_PROLOG_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
# Keep the ASC compiler's AArch64 intrinsics ahead of GCC's host headers.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    execute_process(
        COMMAND "${CMAKE_ASC_COMPILER}" -print-resource-dir
        RESULT_VARIABLE asc_resource_result
        OUTPUT_VARIABLE asc_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(asc_resource_result STREQUAL "0" AND EXISTS "${asc_resource_dir}/include/arm_neon.h")
        target_compile_options(vllm_ascend_mla_prolog_direct PRIVATE
            "SHELL:-isystem \"${asc_resource_dir}/include\"")
    endif()
endif()
# The ASC compiler needs the standard library headers of the host toolchain.
foreach(host_include IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
    target_compile_options(vllm_ascend_mla_prolog_direct PRIVATE "SHELL:-isystem ${host_include}")
endforeach()
target_compile_definitions(
    vllm_ascend_mla_prolog_direct PRIVATE
    CATLASS_ARCH=2201
    _GLIBCXX_USE_CXX11_ABI=1)
target_compile_options(
    vllm_ascend_mla_prolog_direct PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-macro-redefined>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-ignored-attributes>
    $<$<COMPILE_LANGUAGE:ASC>:-Wno-unused-value>
    "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-record-overflow=true>"
    "SHELL:$<$<COMPILE_LANGUAGE:ASC>:-mllvm -cce-aicore-dcci-insert-for-scalar=false>")

target_link_directories(
    vllm_ascend_mla_prolog_direct PRIVATE
    ${ASCEND_HOME_PATH}/lib64
    ${ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/devlib)
target_link_libraries(
    vllm_ascend_mla_prolog_direct PRIVATE
    ascendc_runtime runtime profapi mmpa ascend_dump c_sec error_manager
    ascendcl tiling_api nnopbase platform dl ascend_hal)
if(EXISTS ${ASCEND_HOME_PATH}/lib64/libascendalog.so)
    target_link_libraries(vllm_ascend_mla_prolog_direct PRIVATE ascendalog)
endif()
if(EXISTS ${ASCEND_HOME_PATH}/lib64/libunified_dlog.so)
    target_link_libraries(vllm_ascend_mla_prolog_direct PRIVATE unified_dlog)
endif()
