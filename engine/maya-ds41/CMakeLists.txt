find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(maya_version_file "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${maya_version_file}")
file(STRINGS "${maya_version_file}" maya_version LIMIT_COUNT 1)
string(STRIP "${maya_version}" maya_version)

add_library(renza_maya_ds41 STATIC EXCLUDE_FROM_ALL
    src/ds4/ds4_model.cu
    src/ds4/ds4_options.cpp
    src/ds4/ds4_round.cpp
    src/ds4/ds4_kernels.cu
    src/ds4/ds4_vision.cu
    src/ds4/ds4_gguf.cu
    src/ds4/ds4_gguf_cpu.cpp
    src/ds4/ds4_iq.cu
    src/ds4/ds4_iq_cpu.cpp
    src/kernels/cuda/sampler.cu
    src/kernels/cuda/exl3.cu
    src/kernels/cuda/exl3_legacy.cu
    src/kernels/cpu/expert_layout.cpp
    src/kernels/cpu/native_expert.cpp
    src/kernels/cpu/iq_avx2.cpp
    src/kernels/cpu/iq2v_rows.cpp
    src/kernels/cpu/iq3v_rows.cpp
    src/kernels/cpu/lane_row4.cpp
    src/kernels/cpu/lane_row4_avx2.cpp
    src/spec/draft_policy.cpp
    src/spec/suffix_drafter.cpp)
target_include_directories(renza_maya_ds41 PUBLIC include src/ds4
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../strata/third_party/ggml")
target_compile_definitions(renza_maya_ds41 PUBLIC MAYA_NATIVE_EXPERTS=1 PRIVATE MAYA_VERSION="${maya_version}")
target_compile_features(renza_maya_ds41 PUBLIC cxx_std_20)
set_target_properties(renza_maya_ds41 PROPERTIES CXX_EXTENSIONS OFF)
target_compile_options(renza_maya_ds41 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>")
target_link_libraries(renza_maya_ds41 PUBLIC CUDA::cudart PRIVATE CUDA::cublas ggml-cpu ggml-base Threads::Threads)

set_source_files_properties(
    src/kernels/cpu/iq2v_rows.cpp
    src/kernels/cpu/iq3v_rows.cpp
    src/kernels/cpu/lane_row4.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/lane_row4_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(src/kernels/cpu/lane_row4.cpp src/kernels/cpu/lane_row4_avx2.cpp
    PROPERTIES COMPILE_DEFINITIONS MAYA_LANE_ROW4_KERNELS=1)

set(MAYA_BUILD_ID "" CACHE STRING "Maya build id override (empty: the pinned source archive's BUILD_ID)")
set(maya_build_header "${CMAKE_CURRENT_BINARY_DIR}/generated/maya_build_id.h")
add_custom_target(renza_maya_build_id
    COMMAND ${CMAKE_COMMAND} "-DSRC=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUT=${maya_build_header}"
        "-DID=${MAYA_BUILD_ID}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake"
    BYPRODUCTS "${maya_build_header}"
    VERBATIM)

add_executable(renza-maya-engine EXCLUDE_FROM_ALL src/ds4/ds4_main.cpp)
add_dependencies(renza-maya-engine renza_maya_build_id)
target_include_directories(renza-maya-engine PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(renza-maya-engine PRIVATE MAYA_VERSION="${maya_version}")
target_compile_options(renza-maya-engine PRIVATE -Wall -Wextra)
set_target_properties(renza-maya-engine PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(renza-maya-engine PRIVATE renza_maya_ds41)
