# mantic-vision: the image encoder helper (src/vision/mantic_vision.cpp).
#
# A project of its own, configured apart from the engine (tools/build.sh): it is built from a SECOND pinned
# llama.cpp checkout, third_party/llama.cpp-mtmd, whose mtmd library reads DeepSeek V4.1's projector.  The engine
# keeps its own pin (third_party/llama.cpp); two ggml trees cannot be targets of one CMake build.
cmake_minimum_required(VERSION 3.22)
project(mantic_vision LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(MANTIC_MTMD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/llama.cpp-mtmd")
find_package(Git REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/CheckDependency.cmake")
mantic_check_dependency("${MANTIC_MTMD_DIR}" "a074215352c382e66a108597bcf7f4f31e00d111"
  "0ab4d50fe80f0ab0e5d86d875c824f564d910c17be98f6bb9d4659f8f17f4458")

# CPU only, static, nothing but the libraries the helper links
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
add_subdirectory(${MANTIC_MTMD_DIR} ${CMAKE_BINARY_DIR}/llama.cpp-mtmd EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_executable(mantic-vision mantic_vision.cpp)
target_include_directories(mantic-vision PRIVATE ${MANTIC_MTMD_DIR}/tools/mtmd ${MANTIC_MTMD_DIR}/include
                                                 ${MANTIC_MTMD_DIR}/ggml/include)
target_link_libraries(mantic-vision PRIVATE mtmd llama ggml Threads::Threads)
set_target_properties(mantic-vision PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
