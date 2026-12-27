find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(nc src/nemochonk)
set(ncx ${nc}/ncx)
set(zd third_party/zstd-dec)

# Only these two members of Strata's nemochonk_core archive are used by ncx.
add_library(renza_ncx_core OBJECT EXCLUDE_FROM_ALL ${nc}/nc_kernels.cu ${nc}/nc_kquant_kernels.cu)
target_include_directories(renza_ncx_core PUBLIC ${nc} include ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(renza_ncx_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
target_compile_options(renza_ncx_core PRIVATE -O3 --use_fast_math --expt-relaxed-constexpr)
target_link_libraries(renza_ncx_core PUBLIC CUDA::cudart CUDA::cublas Threads::Threads)

add_library(renza_ncx_zstd OBJECT EXCLUDE_FROM_ALL
    ${zd}/common/debug.c ${zd}/common/entropy_common.c ${zd}/common/error_private.c
    ${zd}/common/fse_decompress.c ${zd}/common/xxhash.c ${zd}/common/zstd_common.c
    ${zd}/decompress/huf_decompress.c ${zd}/decompress/zstd_ddict.c
    ${zd}/decompress/zstd_decompress.c ${zd}/decompress/zstd_decompress_block.c)
target_include_directories(renza_ncx_zstd PUBLIC ${zd} ${zd}/common ${zd}/decompress)
target_compile_definitions(renza_ncx_zstd PRIVATE ZSTD_DISABLE_ASM=1)

set(avx2_sources ${ncx}/ncx_cpu_expert_avx2.cpp ${ncx}/ncx_cpu_expert_avx2q.cpp ${ncx}/ncx_cpu_expert_iq_avx2.cpp)
set_source_files_properties(${avx2_sources} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
add_library(renza_ncx_cpuexp OBJECT EXCLUDE_FROM_ALL
    ${ncx}/ncx_cpu_expert.cpp ${avx2_sources})
target_include_directories(renza_ncx_cpuexp PUBLIC ${ncx} include)
target_compile_definitions(renza_ncx_cpuexp PRIVATE NCX_CPUX_HAVE_X86=1)
target_compile_options(renza_ncx_cpuexp PRIVATE -O3)
target_link_libraries(renza_ncx_cpuexp PUBLIC Threads::Threads)

add_library(renza_ncx_pack OBJECT EXCLUDE_FROM_ALL ${ncx}/ncx_pack.cpp renza_mistral5_pack.cpp)
target_include_directories(renza_ncx_pack PUBLIC ${nc} ${ncx} ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${zd})

add_library(renza_strata_ncx STATIC EXCLUDE_FROM_ALL
    renza_ncx_unit.cu ${ncx}/ncx_kernels.cu)
target_include_directories(renza_strata_ncx PRIVATE ${ncx})
# Strata v0.2.44's engine/CMakeLists.txt declares project(strata VERSION 0.1.96).
target_compile_definitions(renza_strata_ncx PRIVATE NCX_VERSION="0.1.96")
target_compile_options(renza_strata_ncx PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -lineinfo>)
target_link_libraries(renza_strata_ncx PRIVATE renza_ncx_core renza_ncx_zstd renza_ncx_cpuexp renza_ncx_pack)

add_executable(renza-ncx-mxfp4-test EXCLUDE_FROM_ALL renza_mxfp4_test.cpp)
target_link_libraries(renza-ncx-mxfp4-test PRIVATE renza_ncx_cpuexp renza_ncx_pack renza_ncx_zstd)

add_executable(renza-ncx-check EXCLUDE_FROM_ALL renza_mistral5_check.cpp)
target_link_libraries(renza-ncx-check PRIVATE renza_ncx_pack renza_ncx_zstd Threads::Threads)

add_executable(renza-ncx-engine EXCLUDE_FROM_ALL renza_ncx_main.cpp)
target_link_libraries(renza-ncx-engine PRIVATE renza_strata_ncx)

add_executable(renza-ncx-nll EXCLUDE_FROM_ALL renza_ncx_nll.cpp)
target_link_libraries(renza-ncx-nll PRIVATE renza_strata_ncx)
