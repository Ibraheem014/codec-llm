cmake_minimum_required(VERSION 3.24)
project(cvllm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)

# CCCL headers + MSVC need the conforming preprocessor; host code must not use
# AVX-512 on this machine (default MSVC arch is fine).
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler /Zc:preprocessor -Xcompiler /O2")

find_package(CUDAToolkit REQUIRED)

add_executable(cvllm
    src/main.cpp
    src/engine.cpp
    src/kernels.cu)

target_include_directories(cvllm PRIVATE src "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(cvllm PRIVATE CUDA::cudart)
