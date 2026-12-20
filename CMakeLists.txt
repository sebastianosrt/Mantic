# Mantic: DS4.1 on RTX 3090 + Radeon 8060S.
cmake_minimum_required(VERSION 3.24)
project(mantic VERSION 0.2.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  message(FATAL_ERROR "Mantic requires the supported Linux x86_64 host")
endif()
option(MANTIC_ENABLE_CUDA "Build the native engine and HIP lane" ON)
option(MANTIC_BUILD_TESTS "Build retained DS4.1 checks" ON)
option(MANTIC_WERROR "Treat compiler warnings as errors" OFF)
foreach(unsupported MANTIC_ENABLE_HIP MANTIC_ENABLE_NPU MANTIC_ENABLE_NPU_SHADOW MANTIC_PORTABLE)
  if(${unsupported})
    message(FATAL_ERROR "${unsupported} is outside Mantic's hardware contract")
  endif()
endforeach()
set(MANTIC_IGPU_ARCH gfx1151 CACHE STRING "Required Radeon architecture")
if(NOT MANTIC_IGPU_ARCH STREQUAL "gfx1151")
  message(FATAL_ERROR "Mantic requires gfx1151")
endif()
set(MANTIC_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "Owned GGML checkout")
if(NOT MANTIC_GGML_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
  message(FATAL_ERROR "Use Mantic's pinned third_party/llama.cpp")
endif()
find_package(Git REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckDependency.cmake")
mantic_check_dependency("${MANTIC_GGML_DIR}" "3cf03257f219afbe7334045ff7c6a06ac68c627d"
  "f4bf7bcc1bac4a00b5ef7df09b3762844b007baa0488785de60f57dc9064adef")
add_compile_definitions(MANTIC_VERSION="${PROJECT_VERSION}")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
file(SHA256 "${MANTIC_GGML_DIR}/ggml/src/ggml-common.h" MANTIC_CODEBOOK_SHA256)
if(MANTIC_BUILD_TESTS)
  enable_testing()
endif()
if(MANTIC_ENABLE_CUDA)
  if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "The extracted native dependency closure currently requires Release")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Required NVIDIA architecture")
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "86")
    message(FATAL_ERROR "Mantic requires sm_86")
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(_mantic_gpu_runtime_target CUDA::cudart)
  set(_mantic_gpu_blas_target CUDA::cublas)
  set(_mantic_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()
add_library(mantic_warnings INTERFACE)
target_compile_options(mantic_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(MANTIC_WERROR)
  target_compile_options(mantic_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

add_library(mantic_artifact INTERFACE)
target_include_directories(mantic_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mantic_artifact INTERFACE mantic_warnings)

add_executable(mantic-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(mantic-gguf PRIVATE mantic_artifact)

add_executable(mantic-dequant src/artifact/dequant.cpp)
target_link_libraries(mantic-dequant PRIVATE mantic_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(mantic-dequant PRIVATE MANTIC_DEQUANT_SELFTEST)
if(MANTIC_BUILD_TESTS)
  add_executable(logpos_writer_test tests/logpos_writer_test.cpp)
  target_include_directories(logpos_writer_test PRIVATE include)
  target_compile_options(logpos_writer_test PRIVATE -UNDEBUG)
  add_test(NAME logpos_writer_test COMMAND logpos_writer_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE mantic_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
endif()

add_library(mantic_plan INTERFACE)
target_include_directories(mantic_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mantic_plan INTERFACE mantic_warnings)

if(MANTIC_ENABLE_CUDA)
  add_library(mantic_core STATIC src/runtime/graph.cpp)
  target_include_directories(mantic_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(mantic_core PUBLIC mantic_plan mantic_warnings ${_mantic_gpu_runtime_target})

  add_library(mantic_kernels STATIC
    src/kernels/cuda/attention.cu
    src/kernels/cuda/attention_common.cu
    src/kernels/cuda/batch.cu
    src/kernels/cuda/dequant_bf16.cu
    src/kernels/cuda/row_conversion.cu
    src/kernels/cuda/fast.cu
    src/kernels/cuda/iq_kernels.cu
    src/kernels/cuda/native_f16.cu
    src/kernels/cuda/native_mmvq.cu
    src/kernels/cuda/sampler.cu
  )
  target_link_libraries(mantic_kernels PUBLIC mantic_core mantic_artifact)
  if(MANTIC_BUILD_TESTS AND MANTIC_ENABLE_CUDA)
    add_executable(native_f16_test tests/native_f16_test.cu)
    target_link_libraries(native_f16_test PRIVATE mantic_kernels CUDA::cublas ${_mantic_gpu_runtime_target})
    target_include_directories(native_f16_test PRIVATE third_party/ggml)
    add_test(NAME native_f16_test COMMAND native_f16_test)
    add_test(NAME native_f16_tile64_test COMMAND native_f16_test --tile64)
    set_tests_properties(native_f16_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    set_tests_properties(native_f16_tile64_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_indexer_test tests/ds41_indexer_test.cu)
    target_link_libraries(ds41_indexer_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_executable(replay_ds41_index tools/replay_ds41_index.cu)
    target_link_libraries(replay_ds41_index PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_executable(ds41_window_test tests/ds41_window_test.cu)
    target_link_libraries(ds41_window_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_executable(ds41_combine_test tests/ds41_combine_test.cu)
    target_link_libraries(ds41_combine_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_combine_test COMMAND ds41_combine_test)
    set_tests_properties(ds41_combine_test PROPERTIES TIMEOUT 30 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_test(NAME ds41_window_test COMMAND ds41_window_test)
    add_test(NAME ds41_window_refined_test COMMAND ds41_window_test)
    set_tests_properties(ds41_window_refined_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu
      ENVIRONMENT "MANTIC_DS4_IDX=0;MANTIC_DS4_IDX32_MMA=0;MANTIC_DS41_INDEX_MODE=mma-refine")
    set_tests_properties(ds41_window_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu
      ENVIRONMENT "MANTIC_DS4_IDX=0;MANTIC_DS4_ATTN=0;MANTIC_DS4_OQ_FUSE=1")
    foreach(mode tile32 tile16)
      add_test(NAME ds41_attention_${mode}_test COMMAND ds41_window_test --prefill)
      set_tests_properties(ds41_attention_${mode}_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu
        ENVIRONMENT "MANTIC_DS4_ATTN=0;MANTIC_DS41_PREFILL_ATTN=${mode}")
    endforeach()
    add_test(NAME ds41_indexer_test COMMAND ds41_indexer_test)
    add_test(NAME ds41_indexer_mma_tiles_test COMMAND ds41_indexer_test --mma-tiles)
    add_test(NAME ds41_indexer_ratio1_refine_test COMMAND ds41_indexer_test --ratio1-refine)
    set_tests_properties(ds41_indexer_ratio1_refine_test PROPERTIES
      SKIP_RETURN_CODE 77 TIMEOUT 300 RESOURCE_LOCK mantic_gpu)
    set_tests_properties(ds41_indexer_mma_tiles_test PROPERTIES
      SKIP_RETURN_CODE 77 TIMEOUT 300 RESOURCE_LOCK mantic_gpu ENVIRONMENT "MANTIC_DS41_INDEX_MODE=mma-refine")
    add_test(NAME ds41_indexer_scalar_test COMMAND ds41_indexer_test --scalar)
    add_test(NAME ds41_indexer_mma32_test COMMAND ds41_indexer_test)
    foreach(mode fp32-16x32 fp32-16x64 mma-ordered mma-refine)
      add_test(NAME ds41_indexer_${mode}_test COMMAND ds41_indexer_test)
      set_tests_properties(ds41_indexer_${mode}_test PROPERTIES
        ENVIRONMENT "MANTIC_DS4_IDX=0;MANTIC_DS4_IDX32_MMA=0;MANTIC_DS41_INDEX_MODE=${mode}"
        TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    endforeach()
    set_tests_properties(ds41_indexer_test ds41_indexer_scalar_test ds41_indexer_mma32_test PROPERTIES
                         TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    set_tests_properties(ds41_indexer_test PROPERTIES ENVIRONMENT "MANTIC_DS4_IDX=0;MANTIC_DS4_IDX32_MMA=0")
    set_tests_properties(ds41_indexer_mma32_test PROPERTIES ENVIRONMENT "MANTIC_DS4_IDX=0;MANTIC_DS4_IDX32_MMA=1")
    set_tests_properties(ds41_indexer_scalar_test PROPERTIES ENVIRONMENT "MANTIC_DS4_IDX32_MMA=1")
    add_executable(ds41_decode_index_test tests/ds41_decode_index_test.cu)
    target_link_libraries(ds41_decode_index_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_decode_index_test COMMAND ds41_decode_index_test)
    set_tests_properties(ds41_decode_index_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    # device memory whose backing changes places (src/core/device_map.hpp: the driver's virtual memory calls)
    add_executable(device_map_test tests/device_map_test.cu)
    target_link_libraries(device_map_test PRIVATE CUDA::cuda_driver CUDA::cublas ${_mantic_gpu_runtime_target})
    add_test(NAME device_map_test COMMAND device_map_test)
    set_tests_properties(device_map_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_hc_cols_test tests/ds41_hc_cols_test.cu)
    target_link_libraries(ds41_hc_cols_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_hc_cols_test COMMAND ds41_hc_cols_test)
    set_tests_properties(ds41_hc_cols_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_sample_info_test tests/ds41_sample_info_test.cu)
    target_link_libraries(ds41_sample_info_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_sample_info_test COMMAND ds41_sample_info_test)
    set_tests_properties(ds41_sample_info_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_sampler_whole_test tests/ds41_sampler_whole_test.cu)
    target_link_libraries(ds41_sampler_whole_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_sampler_whole_test COMMAND ds41_sampler_whole_test)
    set_tests_properties(ds41_sampler_whole_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_hc3_test tests/ds41_hc3_test.cu)
    target_link_libraries(ds41_hc3_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_hc3_test COMMAND ds41_hc3_test)
    set_tests_properties(ds41_hc3_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_prompt_route_test tests/ds41_prompt_route_test.cu)
    target_link_libraries(ds41_prompt_route_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_prompt_route_test COMMAND ds41_prompt_route_test)
    set_tests_properties(ds41_prompt_route_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_route_cols_test tests/ds41_route_cols_test.cu)
    target_link_libraries(ds41_route_cols_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_route_cols_test COMMAND ds41_route_cols_test)
    set_tests_properties(ds41_route_cols_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_candidates_test tests/dsv41_candidates_test.cu)
    target_link_libraries(ds41_candidates_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_candidates_test COMMAND ds41_candidates_test)
    set_tests_properties(ds41_candidates_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_publish_test tests/dsv41_publish_test.cu)
    target_link_libraries(ds41_publish_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_publish_test COMMAND ds41_publish_test)
    set_tests_properties(ds41_publish_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
    add_executable(ds41_prefill_layout_test tests/dsv41_prefill_layout_test.cpp)
    target_include_directories(ds41_prefill_layout_test PRIVATE include)
    add_test(NAME ds41_prefill_layout_test COMMAND ds41_prefill_layout_test)
    add_executable(ds41_engram_compact_test tests/engram_compact_test.cpp)
    target_include_directories(ds41_engram_compact_test PRIVATE include)
    add_test(NAME ds41_engram_compact_test COMMAND ds41_engram_compact_test)
    if(UNIX)
      add_executable(ds41_engram_staging_test tests/engram_staging_test.cpp)
      target_include_directories(ds41_engram_staging_test PRIVATE include)
      target_compile_options(ds41_engram_staging_test PRIVATE -UNDEBUG)
      add_test(NAME ds41_engram_staging_test COMMAND ds41_engram_staging_test)
      add_executable(ds41_prefill_drain_test tests/prefill_drain_test.cpp)
      add_test(NAME ds41_prefill_drain_test COMMAND ds41_prefill_drain_test)
      set_tests_properties(ds41_prefill_drain_test PROPERTIES TIMEOUT 30)
    endif()
    add_executable(ds41_unique_rows_test tests/prefill_unique_rows_test.cpp)
    target_include_directories(ds41_unique_rows_test PRIVATE include)
    target_compile_options(ds41_unique_rows_test PRIVATE -UNDEBUG)
    add_test(NAME ds41_unique_rows_test COMMAND ds41_unique_rows_test)
    add_executable(ds41_route_profile_test tests/prefill_route_profile_test.cpp)
    add_executable(ds41_host_cost_test tests/prefill_host_cost_test.cpp)
    target_include_directories(ds41_host_cost_test PRIVATE include)
    target_compile_options(ds41_host_cost_test PRIVATE -UNDEBUG)
    add_test(NAME ds41_host_cost_test COMMAND ds41_host_cost_test)
    add_executable(ds41_executor_test tests/prefill_executor_test.cpp)
    target_include_directories(ds41_executor_test PRIVATE include)
    target_compile_options(ds41_executor_test PRIVATE -UNDEBUG)
    target_link_libraries(ds41_executor_test PRIVATE Threads::Threads)
    add_test(NAME ds41_executor_test COMMAND ds41_executor_test)
    set_tests_properties(ds41_executor_test PROPERTIES TIMEOUT 30)
    add_executable(ds41_disk_ring_test tests/prefill_disk_ring_test.cpp)
    target_include_directories(ds41_disk_ring_test PRIVATE include)
    target_compile_options(ds41_disk_ring_test PRIVATE -UNDEBUG)
    target_link_libraries(ds41_disk_ring_test PRIVATE Threads::Threads)
    add_test(NAME ds41_disk_ring_test COMMAND ds41_disk_ring_test)
    set_tests_properties(ds41_disk_ring_test PROPERTIES TIMEOUT 30)
    target_include_directories(ds41_route_profile_test PRIVATE include)
    target_compile_options(ds41_route_profile_test PRIVATE -UNDEBUG)
    add_test(NAME ds41_route_profile_test COMMAND ds41_route_profile_test)
    add_executable(ds41_engram_profile_test tests/engram_profile_test.cpp)
    target_link_libraries(ds41_engram_profile_test PRIVATE Threads::Threads)
    add_test(NAME ds41_engram_profile_test COMMAND ds41_engram_profile_test)
    add_executable(prefill_profile_test tests/prefill_profile_test.cpp)
    add_test(NAME prefill_profile_test COMMAND prefill_profile_test)
    add_executable(native_request_profile_test tests/native_request_profile_test.cpp)
    target_include_directories(native_request_profile_test PRIVATE include)
    add_test(NAME native_request_profile_test COMMAND native_request_profile_test)
    add_executable(ds41_engram_rows_test tests/cuda/engram_rows_test.cu)
    target_link_libraries(ds41_engram_rows_test PRIVATE ggml-base ${_mantic_gpu_runtime_target})
    add_test(NAME ds41_engram_rows_test COMMAND ds41_engram_rows_test)
    set_tests_properties(ds41_engram_rows_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu)
    add_executable(layer_graph_test tests/layer_graph_test.cu)
    target_link_libraries(layer_graph_test PRIVATE mantic_kernels ${_mantic_gpu_runtime_target})
    add_test(NAME layer_graph_test COMMAND layer_graph_test)
    set_tests_properties(layer_graph_test PROPERTIES TIMEOUT 60)
  endif()
  target_include_directories(mantic_kernels PRIVATE third_party/ggml)
  set_source_files_properties(src/kernels/cuda/native_mmvq.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  add_library(mantic_engine STATIC
    src/core/model.cu src/core/cache.cu src/core/engram.cu src/core/experts.cu src/core/decode.cu src/core/prefill.cu src/core/attention.cu
    src/core/verify.cu src/core/dspark.cu src/core/abl.cu src/core/shard_io.cpp)
  target_include_directories(mantic_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(mantic_engine PRIVATE MANTIC_CODEBOOK_SHA256="${MANTIC_CODEBOOK_SHA256}")
  target_link_libraries(mantic_engine PUBLIC mantic_core mantic_kernels mantic_kernels_cpu OpenSSL::Crypto ${_mantic_gpu_runtime_target})
  # the driver API beside the runtime: the pool's tail and the attention cache's rows are address ranges whose
  # memory changes places (src/core/device_map.hpp: cuMemAddressReserve / cuMemCreate / cuMemMap)
  target_link_libraries(mantic_engine PUBLIC CUDA::cuda_driver)
  add_executable(mantic src/program/main.cpp)
  target_include_directories(mantic PRIVATE ${_mantic_gpu_include_directories})
  target_link_libraries(mantic PRIVATE mantic_engine mantic_spec ${_mantic_gpu_runtime_target})
  set_target_properties(mantic PROPERTIES OUTPUT_NAME mantic-engine)
  target_link_options(mantic PRIVATE "-Wl,-Map=${CMAKE_BINARY_DIR}/mantic.map")
  set(MANTIC_IGPU_LANE ON)
  set(MANTIC_IGPU_ARCH "gfx1151" CACHE STRING "The iGPU lane's HIP target (gfx1151: Ryzen AI Max / Radeon 8060S)")
  if((MANTIC_ENABLE_CUDA OR MANTIC_ENABLE_HIP) AND MANTIC_IGPU_LANE AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(MANTIC_HIPCC hipcc HINTS $ENV{ROCM_PATH}/bin /opt/rocm/bin)
    if(MANTIC_HIPCC)
      get_filename_component(_mantic_rocm_bin "${MANTIC_HIPCC}" DIRECTORY)
      get_filename_component(_mantic_rocm "${_mantic_rocm_bin}" DIRECTORY)
      set(_mantic_igpu_so "${CMAKE_CURRENT_BINARY_DIR}/libmantic_igpu.so")
      # a HIP engine's GPU is visible to the lane's HIP too, and HIP refuses a library's kernels on every device
      # when one visible device has no code object in it: the engine's targets as well (only the iGPU runs them)
      set(_mantic_igpu_archs ${MANTIC_IGPU_ARCH})
      if(MANTIC_ENABLE_HIP)
        list(APPEND _mantic_igpu_archs ${CMAKE_HIP_ARCHITECTURES})
        list(REMOVE_DUPLICATES _mantic_igpu_archs)
      endif()
      list(TRANSFORM _mantic_igpu_archs PREPEND "--offload-arch=" OUTPUT_VARIABLE _mantic_igpu_offload)
      add_custom_command(OUTPUT "${_mantic_igpu_so}"
        COMMAND "${MANTIC_HIPCC}" -O3 -std=c++20 ${_mantic_igpu_offload} -fPIC -shared -fvisibility=hidden
                -Wl,-Bsymbolic -Wl,--no-undefined "-Wl,-rpath,${_mantic_rocm}/lib"
                -DMANTIC_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1
                -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml -I${CMAKE_CURRENT_SOURCE_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR}/src
                -I${CMAKE_CURRENT_SOURCE_DIR}/include/mantic/hip_compat
                -include ${CMAKE_CURRENT_SOURCE_DIR}/include/mantic/hip_compat/cuda_runtime.h
                -x hip ${CMAKE_CURRENT_SOURCE_DIR}/src/igpu/lane.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/igpu/fused.cu
                ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/row_conversion.cu
                -o "${_mantic_igpu_so}"
        DEPENDS src/igpu/lane.cpp src/igpu/fused.cu src/igpu/fused.h src/kernels/cuda/fast.cu src/kernels/cuda/fast.hpp
                src/kernels/cuda/row_conversion.cu src/kernels/cuda/row_conversion.hpp
                include/mantic/igpu_lane.h src/igpu/rows_call.hpp
        COMMENT "Building the iGPU lane (libmantic_igpu.so, ${_mantic_igpu_archs})"
        VERBATIM)
      add_custom_target(mantic_igpu ALL DEPENDS "${_mantic_igpu_so}")
      if(MANTIC_BUILD_TESTS AND UNIX)
        add_executable(ds41_igpu_rows_test tests/hip/igpu_rows_parity.cpp)
        target_include_directories(ds41_igpu_rows_test PRIVATE include third_party/ggml)
        target_link_libraries(ds41_igpu_rows_test PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(ds41_igpu_rows_test mantic_igpu)
        add_executable(ds41_igpu_rows_call_test tests/igpu_rows_call_test.cpp)
        target_include_directories(ds41_igpu_rows_call_test PRIVATE include)
        target_compile_options(ds41_igpu_rows_call_test PRIVATE -UNDEBUG)
        add_test(NAME ds41_igpu_rows_call_test COMMAND ds41_igpu_rows_call_test)
        add_executable(ds41_igpu_async_test tests/hip/igpu_rows_async.cpp)
        target_include_directories(ds41_igpu_async_test PRIVATE include third_party/ggml)
        target_link_libraries(ds41_igpu_async_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
        add_dependencies(ds41_igpu_async_test mantic_igpu)
        add_test(NAME ds41_igpu_async_rows_test COMMAND ds41_igpu_async_test "${_mantic_igpu_so}")
        add_test(NAME ds41_igpu_async_fused_test COMMAND ds41_igpu_async_test "${_mantic_igpu_so}")
        set_tests_properties(ds41_igpu_async_rows_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=0")
        set_tests_properties(ds41_igpu_async_fused_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=1")
        add_test(NAME ds41_igpu_rows_test COMMAND ds41_igpu_rows_test "${_mantic_igpu_so}")
        set_tests_properties(ds41_igpu_rows_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=0")
        add_test(NAME ds41_igpu_fused_test COMMAND ds41_igpu_rows_test "${_mantic_igpu_so}")
        set_tests_properties(ds41_igpu_fused_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=1")
        set(_mantic_igpu_ref "${CMAKE_CURRENT_BINARY_DIR}/ds41_igpu_fused_reference")
        add_custom_command(OUTPUT "${_mantic_igpu_ref}"
          COMMAND "${MANTIC_HIPCC}" -O3 -std=c++20 ${_mantic_igpu_offload}
                  "-Wl,-rpath,${_mantic_rocm}/lib" -DMANTIC_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1
                  -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml -I${CMAKE_CURRENT_SOURCE_DIR}/include -I${CMAKE_CURRENT_SOURCE_DIR}/src
                  -I${CMAKE_CURRENT_SOURCE_DIR}/include/mantic/hip_compat
                  -include ${CMAKE_CURRENT_SOURCE_DIR}/include/mantic/hip_compat/cuda_runtime.h
                  -x hip ${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/igpu_fused_reference.cu
                  ${CMAKE_CURRENT_SOURCE_DIR}/src/igpu/fused.cu
                  ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/row_conversion.cu
                  -o "${_mantic_igpu_ref}"
          DEPENDS tests/hip/igpu_fused_reference.cu src/igpu/fused.cu src/igpu/fused.h src/core/tile64.hpp
                  src/kernels/cuda/fast.cu src/kernels/cuda/row_conversion.cu
          VERBATIM)
        add_custom_target(ds41_igpu_fused_reference_build ALL DEPENDS "${_mantic_igpu_ref}")
        add_test(NAME ds41_igpu_fused_reference COMMAND "${_mantic_igpu_ref}")
        add_test(NAME ds41_igpu_tile64_reference COMMAND "${_mantic_igpu_ref}" --tile64)
        set_tests_properties(ds41_igpu_fused_reference PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=1")
        set_tests_properties(ds41_igpu_tile64_reference PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu
                             ENVIRONMENT "MANTIC_IGPU_FUSED=1")
      endif()
      add_dependencies(mantic mantic_igpu)   # (./abyss.sh builds the mantic target)
    else()
      message(FATAL_ERROR "hipcc is required for Mantic's gfx1151 lane")
    endif()
  endif()

endif()
add_library(mantic_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(mantic_spec PUBLIC include)
if(MANTIC_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE mantic_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE mantic_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE mantic_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  # Tuning-file identity checks do not need HIP or a GPU.
  add_executable(hipblaslt_tuning_test tests/hipblaslt_tuning_test.cpp)
  target_include_directories(hipblaslt_tuning_test PRIVATE src/prefill)
  add_test(NAME hipblaslt_tuning_test COMMAND hipblaslt_tuning_test)
  add_executable(ds41_policy_test tests/ds41_policy_test.cpp)
  target_include_directories(ds41_policy_test PRIVATE include)
  add_test(NAME ds41_policy_test COMMAND ds41_policy_test)
  if(UNIX)
    add_executable(expert_policy_test tests/expert_policy_test.cpp)
    target_compile_options(expert_policy_test PRIVATE -UNDEBUG)
    add_test(NAME expert_policy_test COMMAND expert_policy_test)

    add_executable(prefill_executor_v2_test tests/prefill_executor_v2_test.cpp)
    target_include_directories(prefill_executor_v2_test PRIVATE include)
    target_compile_options(prefill_executor_v2_test PRIVATE -UNDEBUG)
    add_test(NAME prefill_executor_v2_test COMMAND prefill_executor_v2_test)
    add_executable(prefill_join_cut_test tests/prefill_join_cut_test.cpp)
    target_include_directories(prefill_join_cut_test PRIVATE include)
    target_compile_options(prefill_join_cut_test PRIVATE -UNDEBUG)
    add_test(NAME prefill_join_cut_test COMMAND prefill_join_cut_test)
    add_executable(prefill_tail_state_test tests/prefill_tail_state_test.cpp)
    target_include_directories(prefill_tail_state_test PRIVATE include)
    target_compile_options(prefill_tail_state_test PRIVATE -UNDEBUG)
    add_test(NAME prefill_tail_state_test COMMAND prefill_tail_state_test)
    add_executable(igpu_bounded_wait_test tests/igpu_bounded_wait_test.cpp)
    target_include_directories(igpu_bounded_wait_test PRIVATE include)
    target_compile_options(igpu_bounded_wait_test PRIVATE -UNDEBUG)
    add_test(NAME igpu_bounded_wait_test COMMAND igpu_bounded_wait_test)
    add_executable(ds41_engram_coordinator_test tests/engram_coordinator_test.cpp)
    target_link_libraries(ds41_engram_coordinator_test PRIVATE Threads::Threads)
    target_compile_options(ds41_engram_coordinator_test PRIVATE -UNDEBUG)
    add_test(NAME ds41_engram_coordinator_test COMMAND ds41_engram_coordinator_test)
    # the resident sequences' extents in the attention cache, and the serve loop's baton (both header-only)
    add_executable(seq_arena_test tests/seq_arena_test.cpp)
    target_compile_options(seq_arena_test PRIVATE -UNDEBUG)
    add_test(NAME seq_arena_test COMMAND seq_arena_test)
    # the granules the conversations' rows need and what the pool's tail keeps (header-only)
    add_executable(elastic_test tests/elastic_test.cpp)
    target_compile_options(elastic_test PRIVATE -UNDEBUG)
    add_test(NAME elastic_test COMMAND elastic_test)
    add_executable(scheduler_test tests/scheduler_test.cpp)
    target_link_libraries(scheduler_test PRIVATE Threads::Threads)
    target_compile_options(scheduler_test PRIVATE -UNDEBUG)
    add_test(NAME scheduler_test COMMAND scheduler_test)
    add_executable(session_choice_test tests/session_choice_test.cpp)
    target_compile_options(session_choice_test PRIVATE -UNDEBUG)
    add_test(NAME session_choice_test COMMAND session_choice_test)
    # a request's image rows: the files, the prompt's image positions, the row at a position (header-only)
    add_executable(image_rows_test tests/image_rows_test.cpp)
    target_compile_options(image_rows_test PRIVATE -UNDEBUG)
    add_test(NAME image_rows_test COMMAND image_rows_test)
    add_executable(score_reference_test tests/score_reference_test.cpp)
    target_compile_options(score_reference_test PRIVATE -UNDEBUG)
    add_test(NAME score_reference_test COMMAND score_reference_test)
    add_executable(token_list_test tests/token_list_test.cpp)
    target_compile_options(token_list_test PRIVATE -UNDEBUG)
    add_test(NAME token_list_test COMMAND token_list_test)
    add_executable(pool_admission_test tests/pool_admission_test.cpp)
    target_link_libraries(pool_admission_test PRIVATE Threads::Threads)
    target_compile_options(pool_admission_test PRIVATE -UNDEBUG)
    add_test(NAME pool_admission_test COMMAND pool_admission_test)
  endif()
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
endif()

add_library(mantic_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
            src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp)
target_include_directories(mantic_kernels_cpu PUBLIC include)
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
find_package(Threads REQUIRED)
target_link_libraries(mantic_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DMANTIC_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
set(MANTIC_NATIVE_EXPERTS ON)
set(MANTIC_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(MANTIC_PREFILL_MMQ AND NOT MANTIC_NATIVE_EXPERTS)
  message(FATAL_ERROR "MANTIC_PREFILL_MMQ requires MANTIC_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(MANTIC_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  add_subdirectory(${MANTIC_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  # part of mantic_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(mantic_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/iq_avx512.cpp
                                           src/kernels/cpu/iq_avx512_vbmi.cpp src/kernels/cpu/iq_avx2.cpp
                                           src/kernels/cpu/kq_avx512.cpp)
  target_include_directories(mantic_kernels_cpu PRIVATE third_party/ggml)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    # (no VNNI / VBMI needed - cpu_avx512bw_ok() is enough to run them; no FP contraction: their sums must take
    # ggml-cpu's float steps exactly, see iq_avx512.cpp)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # (the register-lookup rows: VNNI and VBMI too - cpu_avx512_ok() picks them; no FP contraction, as above)
    set_source_files_properties(src/kernels/cpu/iq_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma;-ffp-contract=off")
    # (AVX-512F/BW only: Skylake-SP Xeons have no VNNI, and this kernel does not need it)
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  target_link_libraries(mantic_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(mantic_kernels_cpu PUBLIC MANTIC_NATIVE_EXPERTS=1)
  if(MANTIC_BUILD_TESTS)
    # GLM's split-base expert rows (the CPU lane on a GGUF's own gate/up/down tensors) vs the contiguous blob path
    add_executable(native_split_test src/kernels/cpu/native_split_test.cpp)
    target_link_libraries(native_split_test PRIVATE mantic_kernels_cpu)
    add_test(NAME native_split_test COMMAND native_split_test)
    # the multi-token expert rows (iq_avx512 / iq_avx2) bit for bit against ggml-cpu's dot, and GLM's split rows for a
    # window of tokens against the same tokens one at a time
    add_executable(native_rows_exact_test src/kernels/cpu/native_rows_exact_test.cpp)
    target_link_libraries(native_rows_exact_test PRIVATE mantic_kernels_cpu)
    add_test(NAME native_rows_exact_test COMMAND native_rows_exact_test)
  endif()
  if(MANTIC_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(MANTIC_GGML_DIR)
      set(_mantic_gg ${MANTIC_GGML_DIR}/ggml)
    else()
      set(_mantic_gg ${mantic_llamacpp_SOURCE_DIR}/ggml)
    endif()
    # The MMQ sources are a copy of the checkout's ggml-cuda in the build tree with third_party/ggml/mmq-fused-swiglu.patch
    # applied (the experts' SwiGLU in the gate/up product's write-back, on the MoE path; the checkout
    # stays untouched).  The copy is redone when the checkout, its mmq.cuh or the patch changes.  A checkout the patch
    # does not apply to builds from its own sources, and the prompt path keeps the separate SwiGLU kernel.
    set(_mantic_mmq_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-fused-swiglu.patch)
    set(_mantic_mmq_copy ${CMAKE_BINARY_DIR}/mantic-ggml-cuda)
    file(SHA256 ${_mantic_mmq_patch} _mantic_mmq_patch_sha)
    file(SHA256 ${_mantic_gg}/src/ggml-cuda/mmq.cuh _mantic_mmq_src_sha)
    set(_mantic_mmq_stamp "${_mantic_gg}|${_mantic_mmq_src_sha}|${_mantic_mmq_patch_sha}")
    set(_mantic_mmq_done "")
    if(EXISTS ${_mantic_mmq_copy}/.mantic-stamp)
      file(READ ${_mantic_mmq_copy}/.mantic-stamp _mantic_mmq_done)
    endif()
    set(_mantic_mmq_glu ON)
    if(NOT _mantic_mmq_done STREQUAL _mantic_mmq_stamp)
      find_package(Git)
    endif()
    if(NOT _mantic_mmq_done STREQUAL _mantic_mmq_stamp AND NOT GIT_FOUND)
      # (a source zip without git - docs/WINDOWS.md offers one: the checkout's own MMQ sources, as for a patch that
      # does not apply)
      message(WARNING "git was not found to apply third_party/ggml/mmq-fused-swiglu.patch: the pinned MMQ sources are "
                      "built as they are, and the prompt path keeps the separate SwiGLU kernel")
      set(_mantic_mmq_glu OFF)
    elseif(NOT _mantic_mmq_done STREQUAL _mantic_mmq_stamp)
      file(REMOVE_RECURSE ${_mantic_mmq_copy})
      file(COPY ${_mantic_gg}/src/ggml-cuda/ DESTINATION ${_mantic_mmq_copy})
      # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
      # build tree)
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_mantic_mmq_patch}
                      WORKING_DIRECTORY ${_mantic_mmq_copy} RESULT_VARIABLE _mantic_mmq_rc ERROR_VARIABLE _mantic_mmq_err)
      if(_mantic_mmq_rc EQUAL 0)
        file(WRITE ${_mantic_mmq_copy}/.mantic-stamp "${_mantic_mmq_stamp}")
      else()
        message(WARNING "third_party/ggml/mmq-fused-swiglu.patch (made for the pinned ggml, third_party/ggml/VERSION.txt) "
                        "does not apply to ${_mantic_gg}/src/ggml-cuda - its own MMQ sources are built and "
                        "the prompt path keeps the separate SwiGLU kernel:\n${_mantic_mmq_err}")
        file(REMOVE_RECURSE ${_mantic_mmq_copy})
        set(_mantic_mmq_glu OFF)
      endif()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_mantic_mmq_patch} ${_mantic_gg}/src/ggml-cuda/mmq.cuh)
    if(_mantic_mmq_glu)
      set(_mantic_mmq ${_mantic_mmq_copy})
    else()
      set(_mantic_mmq ${_mantic_gg}/src/ggml-cuda)
    endif()
    add_library(mantic_mmq STATIC src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu ${_mantic_mmq}/quantize.cu)
    if(_mantic_mmq_glu)
      target_compile_definitions(mantic_mmq PRIVATE MANTIC_MMQ_GLU=1)
    endif()
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 iq1_s q2_k q3_k q4_k q5_k q6_k mxfp4)   # mxfp4: deepseek4 experts; q8_0: the drafter's matrices (E-9); iq1_s, k-quants: GLM experts (docs/maya/QUANT-PLAN.md)
      target_sources(mantic_mmq PRIVATE ${_mantic_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(mantic_mmq PRIVATE ${_mantic_gg}/include ${_mantic_gg}/src ${_mantic_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(mantic_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(mantic_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(mantic_mmq PUBLIC ggml-base ${_mantic_gpu_runtime_target})
    # the GLM fast path's prompt path (src/core/prefill.cu) multiplies its experts with MMQ too
    target_link_libraries(mantic_engine PUBLIC mantic_mmq ${_mantic_gpu_blas_target})
    # DS4.1 mixed IQ1_M/IQ2 projections, opt-in independently from native FP16 experts.
    add_library(mantic_projection STATIC src/prefill/expert_projection.cu)
    target_link_libraries(mantic_projection PUBLIC mantic_mmq mantic_kernels CUDA::cublas ${_mantic_gpu_runtime_target})
    target_compile_definitions(mantic_projection INTERFACE MANTIC_PROJECTION_SPLIT=1)
    target_link_libraries(mantic_engine PUBLIC mantic_projection)
    if(MANTIC_BUILD_TESTS)
      add_executable(expert_projection_test tests/expert_projection_test.cu)
      target_include_directories(expert_projection_test PRIVATE third_party/ggml)
      target_link_libraries(expert_projection_test PRIVATE mantic_projection)
      add_test(NAME expert_projection_test COMMAND expert_projection_test)
      add_test(NAME expert_projection_error_test COMMAND expert_projection_test --pending-error)
      set_tests_properties(expert_projection_test expert_projection_error_test
                           PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77 RESOURCE_LOCK mantic_gpu)
      # the fused gate/up + SwiGLU product against the plain product + the SwiGLU kernel, bit for bit (synthetic
      # weights from ggml's quantizers)
      add_executable(mmq_glu_test tests/mmq_glu_test.cu)
      target_include_directories(mmq_glu_test PRIVATE ${_mantic_gpu_include_directories})
      target_link_libraries(mmq_glu_test PRIVATE mantic_mmq mantic_kernels ggml-base ${_mantic_gpu_runtime_target})
      add_test(NAME mmq_glu_test COMMAND mmq_glu_test)
      set_tests_properties(mmq_glu_test PROPERTIES TIMEOUT 300)
      add_test(NAME ds41_mmq_down_test COMMAND mmq_glu_test --ds41-down)
      set_tests_properties(ds41_mmq_down_test PROPERTIES TIMEOUT 300 RESOURCE_LOCK mantic_gpu)
    endif()
  endif()
endif()

# Every retained native test keeps assertions enabled in Release builds.
if(MANTIC_BUILD_TESTS)
  get_property(local_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS local_targets)
    if(target MATCHES "_test$")
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-UNDEBUG>
        $<$<COMPILE_LANGUAGE:CUDA>:-UNDEBUG>)
    endif()
  endforeach()
endif()
