add_executable(mantic-nemochonk main.cpp protocol.cpp engine.cu dmtp.cu s8.cu dflash.cu shards.cpp sampling.cpp experts.cpp strata/nc_kernels.cu)
set_target_properties(mantic-nemochonk PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
target_link_libraries(mantic-nemochonk PRIVATE CUDA::cudart CUDA::cublas Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(mantic-nemochonk PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
target_compile_options(mantic-nemochonk PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-fopenmp>")
set_source_files_properties(experts.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vbmi;-mfma")
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(mantic-nemochonk PRIVATE OpenMP::OpenMP_CXX)
find_program(NEMO_HIPCC hipcc HINTS /opt/rocm/bin REQUIRED)
set(helper "${CMAKE_CURRENT_BINARY_DIR}/libmantic_nemo_hip.so")
add_custom_command(OUTPUT "${helper}"
  COMMAND "${NEMO_HIPCC}" -std=c++20 -O3 -fPIC -shared -fvisibility=hidden --offload-arch=gfx1151
          "${CMAKE_CURRENT_SOURCE_DIR}/helper.hip" -o "${helper}"
  DEPENDS helper.hip expert_kernel.cuh experts.hpp VERBATIM)
add_custom_target(nemo_hip DEPENDS "${helper}")
add_dependencies(mantic-nemochonk nemo_hip)
set_property(TARGET mantic-nemochonk APPEND PROPERTY LINK_DEPENDS
  "${helper}" "${CMAKE_CURRENT_SOURCE_DIR}/stage.cmake")
add_custom_command(TARGET mantic-nemochonk POST_BUILD
  COMMAND "${CMAKE_COMMAND}" "-Dengine=$<TARGET_FILE:mantic-nemochonk>" "-Dhelper=${helper}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/stage.cmake"
  BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/BUILD.json" VERBATIM)
# Match the math used for the wide residual and decay factors baked into this GGUF.
set_source_files_properties(strata/nc_kernels.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")

if(MANTIC_BUILD_TESTS)
  add_executable(nemochonk_host_test host_test.cpp protocol.cpp sampling.cpp experts.cpp shards.cpp shards_test.cpp)
  target_include_directories(nemochonk_host_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
  target_link_libraries(nemochonk_host_test PRIVATE OpenMP::OpenMP_CXX)
  target_compile_options(nemochonk_host_test PRIVATE -UNDEBUG)
  add_test(NAME nemochonk_host_test COMMAND nemochonk_host_test)

  # Explicit target only. The normal host suite may run during serving.
  add_executable(nemochonk_device_test EXCLUDE_FROM_ALL device_test.cu experts.cpp s8.cu dflash.cu strata/nc_kernels.cu)
  set_target_properties(nemochonk_device_test PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED YES)
  target_include_directories(nemochonk_device_test PRIVATE ${PROJECT_SOURCE_DIR}/third_party)
  target_compile_options(nemochonk_device_test PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>")
  add_dependencies(nemochonk_device_test nemo_hip)
  target_link_libraries(nemochonk_device_test PRIVATE CUDA::cudart CUDA::cublas OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
endif()
