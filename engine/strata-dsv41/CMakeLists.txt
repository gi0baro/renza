find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Strata v0.2.41's engine/CMakeLists.txt declares project(strata VERSION 0.1.93).
add_compile_definitions(STRATA_VERSION="0.1.93")
if(NOT STRATA_BUILD_ID AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID")
    file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID" STRATA_BUILD_ID LIMIT_COUNT 1)
endif()
if(NOT STRATA_BUILD_ID)
    execute_process(COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse --short=9 HEAD
        OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT STRATA_BUILD_ID)
    set(STRATA_BUILD_ID "dsv41")
endif()
set_source_files_properties(src/dsv41/ds4_main.cpp src/dsv41/ds4_options.cpp
    PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")

set(quant_sources
    src/quant/types.cpp
    src/quant/isa.cpp
    src/quant/dispatch.cpp
    src/quant/selfcheck.cpp
    src/quant/act_ref.cpp
    src/quant/dot_generic.cpp
    src/quant/dequant.cpp
    src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp
    src/quant/x86/dot_avx.cpp src/quant/x86/act_avx.cpp
    src/quant/x86/dot_avx512.cpp src/quant/x86/act_avx512.cpp
    src/quant/sk_dispatch.cpp src/quant/sk_codecs_base.cpp
    src/quant/x86/sk_codecs_avx2.cpp src/quant/x86/sk_codecs_avx512.cpp)
set_source_files_properties(${quant_sources}
    PROPERTIES COMPILE_DEFINITIONS "STRATA_QUANT_X86_TIERS=1;STRATA_SK_X86_TIERS=1")

set_source_files_properties(src/quant/dot_generic.cpp src/quant/act_ref.cpp src/dsv41/ds4_q10_cpu.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(src/quant/sk_codecs_base.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties(src/quant/x86/sk_codecs_avx2.cpp src/dsv41/ds4_q10_cpu_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(src/quant/x86/sk_codecs_avx512.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(src/dsv41/ds4_q10_cpu_avx512.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
set_source_files_properties(src/quant/x86/dot_avx.cpp src/quant/x86/act_avx.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
set_source_files_properties(src/quant/x86/dot_avx512.cpp src/quant/x86/act_avx512.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")

# Shared by the engine and the adapter tests' CPU fake.
add_library(renza_dsv41_common OBJECT EXCLUDE_FROM_ALL
    src/dsv41/ds4_options.cpp src/dsv41/ds4_round.cpp src/platform/io_priority.cpp)
target_include_directories(renza_dsv41_common PUBLIC src/dsv41 PRIVATE include)

# renza: share the same quant objects with Qwen, keeping their original compile environment.
add_library(strata_quant STATIC EXCLUDE_FROM_ALL ${quant_sources})
target_include_directories(strata_quant PUBLIC include PRIVATE src/dsv41 src/quant src/prefill)
target_include_directories(strata_quant SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})

add_library(renza_strata_dsv41 STATIC EXCLUDE_FROM_ALL
    src/dsv41/ds4_q10_cpu.cpp
    src/dsv41/ds4_q10_cpu_avx2.cpp
    src/dsv41/ds4_q10_cpu_avx512.cpp
    src/dsv41/ds4_gg_cpu.cpp
    src/dsv41/ds4_iq_cpu.cpp
    src/dsv41/ds4_direct_gguf.cpp
    src/dsv41/vendor/exl3.cu
    src/dsv41/vendor/sampler.cu
    src/dsv41/vendor/moe_win.cu
    src/dsv41/vendor/exl3_cpu.cpp
    src/dsv41/vendor/exl3_legacy.cu
    src/dsv41/ds4_model.cu
    src/dsv41/ds4_kernels.cu
    src/dsv41/ds4_vision.cu
    src/dsv41/ds4_gguf.cu
    src/dsv41/ds4_gguf_cpu.cpp
    src/dsv41/ds4_iq.cu
    src/dsv41/ds4_packinfo.cpp)
target_include_directories(renza_strata_dsv41 PRIVATE include src/dsv41 src/quant src/prefill)
target_compile_options(renza_strata_dsv41 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_libraries(renza_strata_dsv41 PUBLIC CUDA::cudart PRIVATE strata_quant renza_dsv41_common CUDA::cublas Threads::Threads ${CMAKE_DL_LIBS})

add_executable(renza-dsv41-engine EXCLUDE_FROM_ALL src/dsv41/ds4_main.cpp)
target_link_libraries(renza-dsv41-engine PRIVATE renza_strata_dsv41)

add_executable(renza-dsv41-nll EXCLUDE_FROM_ALL renza_dsv41_nll.cpp)
target_include_directories(renza-dsv41-nll PRIVATE src/dsv41)
target_link_libraries(renza-dsv41-nll PRIVATE renza_strata_dsv41)
