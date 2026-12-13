cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES 89-real CACHE STRING "Native Ada target")
project(QGEMV LANGUAGES CXX CUDA)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(qgemv src/main.cpp src/cpu/gemv_sequential.cpp src/cpu/reference.cpp src/cpu/gemv_openmp.cpp
  tests/cpu_tests.cpp src/benchmark/cpu_benchmark.cpp src/cuda/device_info.cu src/cuda/vector_add.cu
  src/cuda/gemv_basic.cu src/cuda/gemv_optimized.cu src/benchmark/benchmark.cu src/benchmark/suite.cu src/benchmark/profile.cu
  src/quantization/quantize_int8.cpp src/cuda/gemv_int8.cu tests/quantization_tests.cpp tests/int8_tests.cu)
target_include_directories(qgemv PRIVATE include)
target_compile_features(qgemv PRIVATE cxx_std_17 cuda_std_17)
target_link_libraries(qgemv PRIVATE OpenMP::OpenMP_CXX)
enable_testing()
foreach(mode device-info vector-add openmp cpu-test omp-test basic-test optimized-test quantization-test int8-test profile)
  add_test(NAME ${mode} COMMAND qgemv --${mode})
endforeach()

add_library(qgemv_native SHARED bindings/qgemv.cu src/cuda/gemv_int8.cu
  src/quantization/quantize_int8.cpp)
target_include_directories(qgemv_native PRIVATE include)
target_compile_features(qgemv_native PRIVATE cxx_std_17 cuda_std_17)
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
  add_test(NAME native-binding COMMAND "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe"
           "${CMAKE_SOURCE_DIR}/python/test_native.py")
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe")
  add_test(NAME quantized-linear COMMAND "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe"
           "${CMAKE_SOURCE_DIR}/python/test_linear.py")
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe" AND
   EXISTS "${CMAKE_SOURCE_DIR}/models/SmolLM2-135M/model.safetensors")
  foreach(mode baseline int8)
    add_test(NAME llm-${mode} COMMAND "${CMAKE_SOURCE_DIR}/.venv/Scripts/python.exe"
             "${CMAKE_SOURCE_DIR}/python/generate.py" --mode ${mode}
             --prompt "Once upon a time, in a small village" --max-new-tokens 4)
    set_tests_properties(llm-${mode} PROPERTIES
      ENVIRONMENT "HF_HUB_OFFLINE=1;HF_HUB_DISABLE_PROGRESS_BARS=1"
      RESOURCE_LOCK qgemv_llm)
  endforeach()
  set_tests_properties(llm-int8 PROPERTIES FAIL_REGULAR_EXPRESSION "Custom CUDA GEMV launches: 0")
endif()

