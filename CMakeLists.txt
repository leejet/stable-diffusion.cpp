cmake_minimum_required(VERSION 3.16)
project("stable-diffusion")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if (MSVC)
    cmake_host_system_information(RESULT SD_PHYSICAL_CORES QUERY NUMBER_OF_PHYSICAL_CORES)
    set(SD_DEFAULT_MSVC_MP_COUNT "${SD_PHYSICAL_CORES}")
    if (NOT SD_DEFAULT_MSVC_MP_COUNT GREATER 0)
        set(SD_DEFAULT_MSVC_MP_COUNT 1)
    endif()
    set(SD_MSVC_MP_COUNT "${SD_DEFAULT_MSVC_MP_COUNT}" CACHE STRING "Maximum parallel MSVC compilations per project")
    if (NOT SD_MSVC_MP_COUNT MATCHES "^[1-9][0-9]*$" OR SD_MSVC_MP_COUNT GREATER 65536)
        message(FATAL_ERROR "SD_MSVC_MP_COUNT must be an integer between 1 and 65536")
    endif()
    message("-- SD_MSVC_MP_COUNT: ${SD_MSVC_MP_COUNT}")
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_definitions(_SILENCE_CXX17_CODECVT_HEADER_DEPRECATION_WARNING)
    # /MP is MSVC-only: icx rejects it outright once offloading is enabled.
    add_compile_options(
        $<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/MP${SD_MSVC_MP_COUNT}>
        $<$<COMPILE_LANGUAGE:C>:/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/MP${SD_MSVC_MP_COUNT}>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
endif()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(APPLE)
    function(sd_set_macos_rpaths target)
        get_target_property(target_type ${target} TYPE)
        if(target_type STREQUAL "EXECUTABLE")
            set(runtime_paths "@executable_path" "@executable_path/../lib")
        elseif(target_type STREQUAL "SHARED_LIBRARY" OR target_type STREQUAL "MODULE_LIBRARY")
            set(runtime_paths "@loader_path" "@loader_path/../lib")
            set_target_properties(${target} PROPERTIES
                MACOSX_RPATH ON
                INSTALL_NAME_DIR "@rpath"
                BUILD_WITH_INSTALL_NAME_DIR ON
            )
        else()
            return()
        endif()

        # Release artifacts zip the build output directly, so keep macOS rpaths relocatable.
        set_target_properties(${target} PROPERTIES
            BUILD_RPATH "${runtime_paths}"
            INSTALL_RPATH "${runtime_paths}"
            BUILD_WITH_INSTALL_RPATH ON
        )
    endfunction()
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(SD_STANDALONE ON)
else()
    set(SD_STANDALONE OFF)
endif()

set(SD_SUBMODULE_WEBP FALSE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libwebp/CMakeLists.txt")
    set(SD_SUBMODULE_WEBP TRUE)
endif()
if(SD_SUBMODULE_WEBP)
    set(SD_WEBP_DEFAULT ON)
else()
    set(SD_WEBP_DEFAULT ${SD_USE_SYSTEM_WEBP})
endif()

set(SD_SUBMODULE_WEBM FALSE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/libwebm/CMakeLists.txt")
    set(SD_SUBMODULE_WEBM TRUE)
endif()
if(SD_SUBMODULE_WEBM)
    set(SD_WEBM_DEFAULT ON)
else()
    set(SD_WEBM_DEFAULT ${SD_USE_SYSTEM_WEBM})
endif()

set(SD_SUBMODULE_OPUS FALSE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/opus/CMakeLists.txt")
    set(SD_SUBMODULE_OPUS TRUE)
endif()
if(SD_SUBMODULE_OPUS)
    set(SD_OPUS_DEFAULT ON)
else()
    set(SD_OPUS_DEFAULT ${SD_USE_SYSTEM_OPUS})
endif()

#
# Option list
#

# general
#option(SD_BUILD_TESTS                "sd: build tests"    ${SD_STANDALONE})
option(SD_BUILD_EXAMPLES             "sd: build examples" ${SD_STANDALONE})
option(SD_OPENSSL                    "sd: enable OpenSSL support in the CLI and server" ON)
option(SD_BUILD_BORINGSSL            "sd: build static BoringSSL for OpenSSL-compatible TLS" OFF)
option(SD_BUILD_PCH                  "sd: use a C++ precompiled header for the library" ON)
option(SD_WEBP                       "sd: enable WebP image I/O support" ${SD_WEBP_DEFAULT})
option(SD_USE_SYSTEM_WEBP            "sd: link against system libwebp" OFF)
option(SD_WEBM                       "sd: enable WebM video I/O support" ${SD_WEBM_DEFAULT})
option(SD_USE_SYSTEM_WEBM            "sd: link against system libwebm" OFF)
include(CMakeDependentOption)
cmake_dependent_option(SD_OPUS       "sd: enable built-in Opus audio in WebM" "${SD_OPUS_DEFAULT}" "SD_WEBM" OFF)
option(SD_USE_SYSTEM_OPUS            "sd: link against system libopus" OFF)
option(SD_CUDA                       "sd: cuda backend" OFF)
option(SD_HIPBLAS                    "sd: rocm backend" OFF)
option(SD_METAL                      "sd: metal backend" OFF)
option(SD_VULKAN                     "sd: vulkan backend" OFF)
option(SD_OPENCL                     "sd: opencl backend" OFF)
option(SD_SYCL                       "sd: sycl backend" OFF)
option(SD_MUSA                       "sd: musa backend" OFF)
option(SD_BUILD_SHARED_LIBS          "sd: build shared libs" OFF)
option(SD_BUILD_SHARED_GGML_LIB      "sd: build ggml as a separate shared lib" OFF)
option(SD_USE_SYSTEM_GGML            "sd: use system-installed GGML library" OFF)
option(SD_USE_UPSTREAM_GGML          "sd: build with upstream GGML instead of the patched GGML extensions" OFF)
option(SD_USE_EMBED                  "sd: build tokenizers with #embed directive, needs -std=c++26 and Python 3 support" OFF)
set(SD_GGML_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ggml" CACHE PATH "sd: ggml source directory (also supplies private headers for system ggml)")
#option(SD_BUILD_SERVER               "sd: build server example"                           ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED true)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED true)

if(SD_CUDA)
    message("-- Use CUDA as backend stable-diffusion")
    set(GGML_CUDA ON)
endif()

if(SD_METAL)
    if(NOT SD_USE_UPSTREAM_GGML)
        enable_language(OBJC OBJCXX)
    endif()
    message("-- Use Metal as backend stable-diffusion")
    set(GGML_METAL ON)
endif()

if (SD_VULKAN)
    message("-- Use Vulkan as backend stable-diffusion")
    set(GGML_VULKAN ON)
endif ()

if (SD_OPENCL)
    message("-- Use OpenCL as backend stable-diffusion")
    set(GGML_OPENCL ON)
endif ()

if (SD_HIPBLAS)
    message("-- Use HIPBLAS as backend stable-diffusion")
    set(GGML_HIP ON)
    # ggml-hip's device-stub objects must be position-independent, or the
    # default-PIE sd-cli link fails with `relocation R_X86_64_32 ... cannot be
    # used when making a PIE object` on distros that default to PIE
    # (Ubuntu 24.04, Fedora 40+, Debian 12+). The shared-library branch below
    # already sets this; the static build (the HIP default) did not.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif ()

if(SD_MUSA)
    message("-- Use MUSA as backend stable-diffusion")
    set(GGML_MUSA ON)
endif()

if(SD_WEBP)
    if(NOT SD_SUBMODULE_WEBP AND NOT SD_USE_SYSTEM_WEBP)
        message(FATAL_ERROR "WebP support enabled but no source found.
          Either initialize the submodule:\n  git submodule update --init thirdparty/libwebp\n\n"
          "Or link against system library:\n  cmake (...) -DSD_USE_SYSTEM_WEBP=ON")
    endif()
    if(SD_USE_SYSTEM_WEBP)
        find_package(WebP)
        if(WebP_FOUND)
            add_library(webp ALIAS WebP::webp)
            # libwebp CMake target naming is not consistent across versions/distros.
            # Some export WebP::libwebpmux, others export WebP::webpmux.
            if(TARGET WebP::libwebpmux)
                add_library(libwebpmux ALIAS WebP::libwebpmux)
            elseif(TARGET WebP::webpmux)
                add_library(libwebpmux ALIAS WebP::webpmux)
            else()
                message(FATAL_ERROR
                    "Could not find a compatible webpmux target in system WebP package. "
                    "Expected WebP::libwebpmux or WebP::webpmux."
                )
            endif()
            if(TARGET WebP::webpdemux)
                add_library(webpdemux ALIAS WebP::webpdemux)
            elseif(TARGET WebP::libwebpdemux)
                add_library(webpdemux ALIAS WebP::libwebpdemux)
            else()
                message(FATAL_ERROR "System WebP package must provide WebP::webpdemux or WebP::libwebpdemux.")
            endif()
        else()
            find_package(PkgConfig REQUIRED)
            pkg_check_modules(WebP REQUIRED IMPORTED_TARGET GLOBAL libwebp)
            pkg_check_modules(WebPMux REQUIRED IMPORTED_TARGET GLOBAL libwebpmux)
            pkg_check_modules(WebPDemux REQUIRED IMPORTED_TARGET GLOBAL libwebpdemux)
            add_library(webp ALIAS PkgConfig::WebP)
            add_library(libwebpmux ALIAS PkgConfig::WebPMux)
            add_library(webpdemux ALIAS PkgConfig::WebPDemux)
        endif()
    endif()
endif()

if(SD_WEBM)
    if(NOT SD_WEBP)
        message(FATAL_ERROR "SD_WEBM requires SD_WEBP because WebM output reuses libwebp VP8 encoding.")
    endif()
    if(NOT SD_SUBMODULE_WEBM AND NOT SD_USE_SYSTEM_WEBM)
        message(FATAL_ERROR "WebM support enabled but no source found.
          Either initialize the submodule:\n  git submodule update --init thirdparty/libwebm\n\n"
          "Or link against system library:\n  cmake (...) -DSD_USE_SYSTEM_WEBM=ON")
    endif()
    if(SD_USE_SYSTEM_WEBM)
        find_package(PkgConfig)
        if(PkgConfig_FOUND)
            pkg_check_modules(WebM REQUIRED IMPORTED_TARGET GLOBAL libwebm)
        endif()
        if(PkgConfig_FOUND AND WebM_FOUND)
            add_library(webm ALIAS PkgConfig::WebM)
        else()
            find_path(WEBM_INCLUDE_DIR
                NAMES mkvmuxer/mkvmuxer.h mkvparser/mkvparser.h common/webmids.h
                PATH_SUFFIXES webm
                REQUIRED)
            find_library(WEBM_LIBRARY
                NAMES webm libwebm
                REQUIRED)

            add_library(webm UNKNOWN IMPORTED)
            set_target_properties(webm PROPERTIES
                IMPORTED_LOCATION "${WEBM_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${WEBM_INCLUDE_DIR}")
        endif()
    endif()
endif()

if(SD_OPUS)
    if(NOT SD_SUBMODULE_OPUS AND NOT SD_USE_SYSTEM_OPUS)
        message(FATAL_ERROR "Opus support enabled but no source found.
          Either initialize the submodule:\n  git submodule update --init thirdparty/opus\n\n"
          "Or link against system library:\n  cmake (...) -DSD_USE_SYSTEM_OPUS=ON")
    endif()
    if(SD_USE_SYSTEM_OPUS)
        find_package(Opus CONFIG QUIET)
        if(TARGET Opus::opus)
            add_library(opus ALIAS Opus::opus)
        else()
            find_package(PkgConfig REQUIRED)
            pkg_check_modules(Opus REQUIRED IMPORTED_TARGET GLOBAL opus)
            add_library(opus ALIAS PkgConfig::Opus)
        endif()
    endif()
endif()

if (SD_RPC)
    message("-- Use RPC as backend stable-diffusion")
    set(GGML_RPC ON)
    add_definitions(-DSD_USE_RPC)
endif ()

set(SD_LIB stable-diffusion)

file(GLOB SD_API_TEMPLATES CONFIGURE_DEPENDS "src/api/templates/*.dgl")
set(SD_API_TEMPLATE_CONTENT "#ifndef __SD_API_TEMPLATES_H__\n#define __SD_API_TEMPLATES_H__\n#include <map>\n#include <string>\n#include <string_view>\nnamespace sd::api::templates {\ninline const std::map<std::string, std::string_view> sources = {\n")
foreach(SD_API_TEMPLATE IN LISTS SD_API_TEMPLATES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SD_API_TEMPLATE}")
    get_filename_component(SD_API_TEMPLATE_NAME "${SD_API_TEMPLATE}" NAME_WE)
    file(READ "${SD_API_TEMPLATE}" SD_API_TEMPLATE_TEXT)
    string(APPEND SD_API_TEMPLATE_CONTENT "{\"${SD_API_TEMPLATE_NAME}\", R\"SD_DGL(${SD_API_TEMPLATE_TEXT})SD_DGL\"},\n")
endforeach()
string(APPEND SD_API_TEMPLATE_CONTENT "};\n}\n#endif\n")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/api_templates.h" CONTENT "${SD_API_TEMPLATE_CONTENT}")

file(GLOB SD_LIB_SOURCES CONFIGURE_DEPENDS
    "src/*.h"
    "src/*.cpp"
    "src/*.hpp"
    "src/api/*.h"
    "src/api/*.cpp"
    "src/conditioning/*.h"
    "src/conditioning/*.cpp"
    "src/conditioning/*.hpp"
    "src/core/*.h"
    "src/core/*.cpp"
    "src/core/*.hpp"
    "src/core/cpu/*.h"
    "src/core/cpu/*.cpp"
    "src/core/probe/*.h"
    "src/core/probe/*.cpp"
    "src/extensions/*.h"
    "src/extensions/*.cpp"
    "src/extensions/*.hpp"
    "src/dgl/*.h"
    "src/dgl/*.cpp"
    "src/dgl/syntax/*.h"
    "src/dgl/syntax/*.cpp"
    "src/dgl/bindings/*.h"
    "src/dgl/bindings/*.cpp"
    "src/dgl/models/*.h"
    "src/dgl/models/*.cpp"
    "src/dgl/ops/*.h"
    "src/dgl/ops/*.cpp"
    "src/model/*/*.h"
    "src/model/*/*.cpp"
    "src/model/*/*.hpp"
    "src/runtime/*.h"
    "src/runtime/*.cpp"
    "src/runtime/*.hpp"
    "src/model_io/*.h"
    "src/model_io/*.cpp"
    "src/tokenizers/*.h"
    "src/tokenizers/*.cpp"
    "src/tokenizers/vocab/*.h"
    "src/tokenizers/vocab/*.cpp"
    "src/weights/*.h"
    "src/weights/*.cpp"
)

if(SD_USE_EMBED)
    #using #embed for tokenizers to save ~2GB of preprocessor RAM
    if (NOT Python3_EXECUTABLE)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        if (NOT Python3_EXECUTABLE)
            message(FATAL_ERROR "Python 3 is needed for decoding.")
        endif()
    endif()
    file(GLOB SD_TOKENIZER_HPPS CONFIGURE_DEPENDS
        "src/tokenizers/vocab/*.hpp"
    )
    set(SD_TOKENIZER_EMBEDS "")
    set(SD_TOKENIZER_DEFINES "")
    set(SD_TOKENIZER_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/scripts/convert_hpp_to_bin.py")
    foreach(HPP_FILE ${SD_TOKENIZER_HPPS})
        get_filename_component(HPP_NAME ${HPP_FILE} NAME)
        set(BIN_NAME ${HPP_NAME}.bin)
        set(BIN_FILE ${CMAKE_BINARY_DIR}/${BIN_NAME})
        file(RELATIVE_PATH BIN_RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizers/vocab/" "${BIN_FILE}")
        # currently, all *.hpp have 1 array per file
        set(DEF_NAME "${BIN_NAME}_ARRAY_FILE")
        string(REPLACE "." "_" DEF_NAME ${DEF_NAME})
        string(TOUPPER ${DEF_NAME} DEF_NAME)
        add_custom_command(
            COMMAND ${Python3_EXECUTABLE} "${SD_TOKENIZER_SCRIPT}" -i "${HPP_FILE}" -o "${BIN_FILE}"
            OUTPUT ${BIN_FILE}
            DEPENDS ${HPP_FILE} ${SD_TOKENIZER_SCRIPT}
            VERBATIM)
        list(APPEND SD_TOKENIZER_EMBEDS ${BIN_FILE})
        list(APPEND SD_TOKENIZER_DEFINES "${DEF_NAME}=\"${BIN_RELATIVE}\"")
    endforeach()
    list(PREPEND SD_LIB_SOURCES "${SD_TOKENIZER_EMBEDS}")
    message(STATUS "SD_TOKENIZER_DEFINES:")
    foreach(SD_TOKENIZER ${SD_TOKENIZER_DEFINES})
        message(STATUS "${SD_TOKENIZER}")
    endforeach()
endif()

if(CMAKE_GENERATOR MATCHES "^Ninja")
    # Compile the vocabulary data alongside PCH generation to shorten the build tail.
    set(SD_VOCAB_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizers/vocab/vocab.cpp")
    list(REMOVE_ITEM SD_LIB_SOURCES "${SD_VOCAB_SOURCE}")
    list(PREPEND SD_LIB_SOURCES "${SD_VOCAB_SOURCE}")
    set_source_files_properties("${SD_VOCAB_SOURCE}" PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
endif()

find_program(GIT_EXE NAMES git git.exe NO_CMAKE_FIND_ROOT_PATH)
if(GIT_EXE)
    execute_process(COMMAND ${GIT_EXE} describe --tags --abbrev=7 --dirty=+
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE SDCPP_BUILD_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    execute_process(COMMAND ${GIT_EXE} rev-parse --short HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE SDCPP_BUILD_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
endif()

if(NOT SDCPP_BUILD_VERSION)
    set(SDCPP_BUILD_VERSION unknown)
endif()
message(STATUS "stable-diffusion.cpp version ${SDCPP_BUILD_VERSION}")

if(NOT SDCPP_BUILD_COMMIT)
    set(SDCPP_BUILD_COMMIT unknown)
endif()
message(STATUS "stable-diffusion.cpp commit ${SDCPP_BUILD_COMMIT}")

set_property(
  SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/src/version.cpp
  APPEND PROPERTY COMPILE_DEFINITIONS
  SDCPP_BUILD_COMMIT=${SDCPP_BUILD_COMMIT} SDCPP_BUILD_VERSION=${SDCPP_BUILD_VERSION}
)

if(SD_BUILD_SHARED_LIBS)
    message("-- Build shared library")
    message(${SD_LIB_SOURCES})
    if(NOT SD_BUILD_SHARED_GGML_LIB)
        set(BUILD_SHARED_LIBS OFF)
    endif()
    add_library(${SD_LIB} SHARED ${SD_LIB_SOURCES})
    add_definitions(-DSD_BUILD_SHARED_LIB)
    target_compile_definitions(${SD_LIB} PRIVATE -DSD_BUILD_DLL)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
else()
    message("-- Build static library")
    if(NOT SD_BUILD_SHARED_GGML_LIB)
        set(BUILD_SHARED_LIBS OFF)
    endif()
    add_library(${SD_LIB} STATIC ${SD_LIB_SOURCES})
endif()

if(SD_USE_EMBED)
    target_compile_definitions(${SD_LIB} PRIVATE -DSD_USE_EMBED_FOR_TOKENIZERS)
    target_compile_definitions(${SD_LIB} PRIVATE ${SD_TOKENIZER_DEFINES})
endif()

if(MSVC)
    target_compile_options(${SD_LIB} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
    # ggml backends can throw C++ exceptions through their C API.
    target_compile_options(${SD_LIB} PRIVATE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/EHsc->)
endif()

if(APPLE)
    sd_set_macos_rpaths(${SD_LIB})
endif()

if(SD_SYCL)
    message("-- Use SYCL as backend stable-diffusion")
    set(GGML_SYCL ON)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-narrowing -fsycl")
    # disable fast-math on host, see:
    # https://www.intel.com/content/www/us/en/docs/cpp-compiler/developer-guide-reference/2021-10/fp-model-fp.html
    if (WIN32)
        set(SYCL_COMPILE_OPTIONS /fp:precise)
    else()
        set(SYCL_COMPILE_OPTIONS -fp-model=precise)
    endif()
    message("-- Turn off fast-math for host in SYCL backend")
    target_compile_options(${SD_LIB} PRIVATE ${SYCL_COMPILE_OPTIONS})
endif()

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

if (NOT SD_USE_SYSTEM_GGML)
    # see https://github.com/ggerganov/ggml/pull/682
    add_definitions(-DGGML_MAX_NAME=160)
endif()

# deps
include(cmake/ggml.cmake)

function(sd_add_thirdparty)
    set(BUILD_SHARED_LIBS OFF)
    add_subdirectory(thirdparty)
endfunction()
sd_add_thirdparty()

target_sources(${SD_LIB} PRIVATE $<TARGET_OBJECTS:zip>)
target_link_libraries(${SD_LIB} PUBLIC ggml)
find_package(Threads REQUIRED)
target_link_libraries(${SD_LIB} PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(${SD_LIB} PRIVATE advapi32)
endif()
target_link_libraries(${SD_LIB} PRIVATE onig sd-utf8proc)
if(SD_WEBP)
    target_compile_definitions(${SD_LIB} PRIVATE SD_USE_WEBP)
    target_link_libraries(${SD_LIB} PRIVATE webp webpdemux libwebpmux)
endif()
if(SD_WEBM)
    target_compile_definitions(${SD_LIB} PRIVATE SD_USE_WEBM)
    target_link_libraries(${SD_LIB} PRIVATE webm)
endif()
if(SD_OPUS)
    target_compile_definitions(${SD_LIB} PRIVATE SD_USE_OPUS)
    target_link_libraries(${SD_LIB} PRIVATE opus)
endif()
if (SD_CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Keep the driver stub on downstream link lines when no driver is installed.
    target_link_libraries(${SD_LIB} PUBLIC CUDA::cuda_driver)
    set_property(SOURCE src/core/ggml_extend_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_CUDA)
    if (NOT SD_USE_UPSTREAM_GGML)
        include(cmake/cutlass.cmake)
        if (TARGET ggml-cuda)
            # ggml resolves CUDA architectures in a child directory scope.
            get_target_property(CMAKE_CUDA_ARCHITECTURES ggml-cuda CUDA_ARCHITECTURES)
        endif()
        enable_language(CUDA)
        set_target_properties(${SD_LIB} PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
        if (SD_CUDA_CUTLASS_PATH)
            target_sources(${SD_LIB} PRIVATE src/core/cuda/cute_attention.cu src/core/cuda/i8_projection.cu src/core/cuda/i8_gated_residual.cu src/core/cuda/i8_gemm.cu src/core/cuda/bf16_gemm.cu)
            set_source_files_properties(src/core/cuda/cute_attention.cu src/core/cuda/i8_projection.cu src/core/cuda/i8_gated_residual.cu src/core/cuda/i8_gemm.cu src/core/cuda/bf16_gemm.cu PROPERTIES
                INCLUDE_DIRECTORIES "${SD_CUDA_CUTLASS_PATH}/include"
                COMPILE_OPTIONS "--use_fast_math;--extended-lambda;--expt-relaxed-constexpr")
            if (MSVC)
                set_property(SOURCE src/core/cuda/cute_attention.cu src/core/cuda/i8_projection.cu src/core/cuda/i8_gated_residual.cu src/core/cuda/i8_gemm.cu src/core/cuda/bf16_gemm.cu APPEND PROPERTY COMPILE_OPTIONS -Xcompiler=/Zc:preprocessor,/Zc:__cplusplus)
            endif()
            if (GGML_CUDA_FORCE_CUBLAS)
                set_property(SOURCE src/core/cuda/i8_projection.cu src/core/cuda/i8_gated_residual.cu src/core/cuda/i8_gemm.cu src/core/cuda/bf16_gemm.cu APPEND PROPERTY COMPILE_DEFINITIONS SD_CUDA_FORCE_CUBLAS)
            endif()
        endif()
    endif()
endif()
set(SD_BACKEND_REGISTRATIONS)
if (SD_METAL AND NOT SD_USE_UPSTREAM_GGML)
    add_subdirectory(src/core/metal)
    target_link_libraries(${SD_LIB} PRIVATE "-framework Foundation" "-framework Metal")
    list(APPEND SD_BACKEND_REGISTRATIONS sd_ggml_register_metal_i8 sd_ggml_register_metal_im2col sd_ggml_register_metal_copy sd_ggml_register_metal_rope)
endif()
if (NOT SD_USE_UPSTREAM_GGML AND (SD_CUDA OR SD_HIPBLAS OR SD_MUSA))
    if(SD_HIPBLAS)
        include(cmake/hip.cmake)
        set_property(SOURCE src/core/ggml_extensions.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_HIP)
    endif()
    add_subdirectory(src/core/cuda)
    if(SD_HIPBLAS AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_property(SOURCE src/weights/weight_transfer.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_HIP_HOST_UPLOAD)
    endif()
    foreach(VENDOR CUDA HIP MUSA)
        if(SD_${VENDOR} OR (VENDOR STREQUAL "HIP" AND SD_HIPBLAS))
            set_property(SOURCE src/model/vae/vae_tiling.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_${VENDOR})
            string(TOLOWER "${VENDOR}" NAMESPACE)
            list(APPEND SD_BACKEND_REGISTRATIONS "sd_${NAMESPACE}::register_extensions")
        endif()
    endforeach()
endif()
if (SD_VULKAN AND NOT SD_USE_UPSTREAM_GGML)
    add_subdirectory(src/core/vulkan)
    set_property(SOURCE src/core/ggml_extensions.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_VULKAN)
    set_property(SOURCE src/model/vae/vae_tiling.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_VULKAN)
    list(APPEND SD_BACKEND_REGISTRATIONS sd_ggml_register_vulkan_rope sd_ggml_register_vulkan_i8 sd_ggml_register_vulkan_bf16 sd_ggml_register_vulkan_modulate sd_ggml_register_vulkan_rms_affine sd_ggml_register_vulkan_vae)
endif()
if(SD_BACKEND_REGISTRATIONS)
    string(REPLACE ";" ",\n    " SD_BACKEND_REGISTRATIONS "${SD_BACKEND_REGISTRATIONS}")
    configure_file(cmake/backend_extensions.h.in generated/sd_backend_extensions.h @ONLY)
    set_property(SOURCE src/core/ggml_extensions.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set_property(SOURCE src/core/ggml_extensions.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_BACKEND_EXTENSIONS)
endif()
if (SD_HIPBLAS)
    find_package(hip REQUIRED CONFIG HINTS "$ENV{ROCM_PATH}" /opt/rocm)
    target_link_libraries(${SD_LIB} PRIVATE hip::host)
    set_property(SOURCE src/core/ggml_extend_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_USE_HIP)
    if (GGML_HIP_MMQ_MFMA)
        set_property(SOURCE src/core/ggml_extend_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS SD_HIP_MFMA)
    endif()
endif()
target_include_directories(${SD_LIB} PUBLIC include)
target_include_directories(${SD_LIB} PRIVATE src src/core "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(${SD_LIB} PUBLIC thirdparty)
target_compile_features(${SD_LIB} PUBLIC c_std_11 cxx_std_17)
# oneAPI 2025.x cannot bundle precompiled headers when -fsycl is enabled.
if(SD_BUILD_PCH AND NOT SD_SYCL)
    set(SD_PCH_HEADERS ${SD_LIB_SOURCES})
    list(FILTER SD_PCH_HEADERS INCLUDE REGEX "[.]hpp$")
    list(FILTER SD_PCH_HEADERS EXCLUDE REGEX "/tokenizers/vocab/")
    list(TRANSFORM SD_PCH_HEADERS PREPEND "$<$<COMPILE_LANGUAGE:CXX>:")
    list(TRANSFORM SD_PCH_HEADERS APPEND ">")
    target_precompile_headers(${SD_LIB} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:<json.hpp$<ANGLE-R>>"
        ${SD_PCH_HEADERS})
endif()
set_target_properties(${SD_LIB} PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)


if (SD_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()




#
# install
#

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

set(SD_INSTALL_VERSION "${SDCPP_BUILD_VERSION}")
set(SD_INSTALL_COMMIT  "${SDCPP_BUILD_COMMIT}")
set(SD_SHARED_LIB      ${SD_BUILD_SHARED_LIBS})

set(SD_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(SD_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(SD_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

set_target_properties(${SD_LIB}
    PROPERTIES
        PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/include/stable-diffusion.h")


install(TARGETS ${SD_LIB}
        ARCHIVE
        LIBRARY
        RUNTIME
        PUBLIC_HEADER)


configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/stable-diffusion-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/stable-diffusion
    PATH_VARS SD_INCLUDE_INSTALL_DIR
              SD_LIB_INSTALL_DIR
              SD_BIN_INSTALL_DIR )

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion-version.cmake
    VERSION ${SD_INSTALL_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/stable-diffusion)

configure_file(cmake/stable-diffusion.pc.in
        "${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion.pc"
        @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/stable-diffusion.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
