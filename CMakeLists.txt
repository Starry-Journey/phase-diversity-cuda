cmake_minimum_required(VERSION 3.20)
project(phase_diversity_cuda VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

option(PD_BUILD_TESTS   "Build the test suite"                                  ON)
option(PD_BUILD_APPS    "Build the CLI applications"                            ON)
option(PD_BUILD_CUDA    "Build CUDA targets when a CUDA toolchain is available" ON)
option(PD_WITH_FFTW     "Use FFTW when available (falls back to built-in FFT)"  ON)
option(PD_WITH_NLOPT    "Use NLopt for BOBYQA refinement when available"        ON)
option(PD_SANITIZE      "Build with AddressSanitizer + UBSan"                   OFF)

# ---------------------------------------------------------------------------
# Warnings (kept in one place so every target inherits them)
# ---------------------------------------------------------------------------
add_library(pd_warnings INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(pd_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

if(PD_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Core library: no CUDA, no OpenCV, no GUI.  Everything else links this.
# ---------------------------------------------------------------------------
add_library(pd_core STATIC
  src/core/build_info.cpp
  src/core/status.cpp
  src/core/zernike.cpp
  src/core/pupil.cpp
  src/core/fft.cpp
  src/core/forward.cpp
  src/core/rng.cpp
  src/core/observation.cpp
  src/core/cost.cpp
  src/core/problem.cpp
  src/core/io.cpp
  src/core/evaluator_cpu.cpp
  src/core/solver.cpp
)
target_include_directories(pd_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(pd_core PRIVATE PD_VERSION="${PROJECT_VERSION}")
target_link_libraries(pd_core PUBLIC pd_warnings)

find_package(Threads REQUIRED)
target_link_libraries(pd_core PUBLIC Threads::Threads)

# ---- optional: OpenMP (otherwise the CPU backend runs single threaded) -----
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(pd_core PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "pd: OpenMP enabled")
else()
  message(STATUS "pd: OpenMP not found -> single threaded CPU backend")
endif()

# ---- optional: FFTW (otherwise the built-in radix-2 FFT is used) ----------
if(PD_WITH_FFTW)
  find_path(FFTW3_INCLUDE_DIR fftw3.h)
  find_library(FFTW3_LIBRARY NAMES fftw3)
  if(FFTW3_INCLUDE_DIR AND FFTW3_LIBRARY)
    target_compile_definitions(pd_core PUBLIC PD_WITH_FFTW=1)
    target_include_directories(pd_core PRIVATE ${FFTW3_INCLUDE_DIR})
    target_link_libraries(pd_core PUBLIC ${FFTW3_LIBRARY})
    message(STATUS "pd: FFTW enabled (${FFTW3_LIBRARY})")
  else()
    message(STATUS "pd: FFTW not found -> built-in radix-2 FFT")
  endif()
endif()

# ---- optional: NLopt (otherwise pd_solve runs screen-only) -----------------
if(PD_WITH_NLOPT)
  find_path(NLOPT_INCLUDE_DIR nlopt.hpp)
  find_library(NLOPT_LIBRARY NAMES nlopt)
  if(NLOPT_INCLUDE_DIR AND NLOPT_LIBRARY)
    target_compile_definitions(pd_core PUBLIC PD_WITH_NLOPT=1)
    target_include_directories(pd_core PRIVATE ${NLOPT_INCLUDE_DIR})
    target_link_libraries(pd_core PUBLIC ${NLOPT_LIBRARY})
    message(STATUS "pd: NLopt enabled (${NLOPT_LIBRARY})")
  else()
    message(STATUS "pd: NLopt not found -> refinement stage disabled")
  endif()
endif()

# ---------------------------------------------------------------------------
# Optional CUDA.  Auto-detected; the architecture is NOT hardcoded.
# ---------------------------------------------------------------------------
if(PD_BUILD_CUDA)
  include(CheckLanguage)
  if(NOT CMAKE_CUDA_COMPILER)
    # "Installed but not on PATH" is common; look in the usual places first.
    find_program(PD_NVCC nvcc
      PATHS /usr/local/cuda/bin /usr/local/cuda-12/bin /usr/local/cuda-11/bin
      NO_DEFAULT_PATH)
    if(PD_NVCC)
      set(CMAKE_CUDA_COMPILER "${PD_NVCC}" CACHE FILEPATH "CUDA compiler")
    endif()
  endif()
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Must be decided BEFORE enable_language(): that call fills the variable
    # with nvcc's default architecture (52), which would otherwise win and
    # silently drop the "detect the local GPU" behaviour.
    # native = build for the GPU of this machine.  Override for cross builds or
    # CI runners without a GPU, e.g. -DCMAKE_CUDA_ARCHITECTURES=75
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Toolchain smoke target only; the batch backend lands in M2.
    add_executable(pd_device_query src/cuda/device_query.cu)
    target_link_libraries(pd_device_query PRIVATE CUDA::cudart)
    set_target_properties(pd_device_query PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "pd: CUDA enabled (arch=${CMAKE_CUDA_ARCHITECTURES})")
  else()
    message(STATUS "pd: CUDA toolchain not found -> CPU-only build")
  endif()
endif()

# ---------------------------------------------------------------------------
# Applications
# ---------------------------------------------------------------------------
if(PD_BUILD_APPS)
  foreach(app pd_sim pd_solve pd_bench pd_dump)
    add_executable(${app} apps/${app}.cpp)
    target_link_libraries(${app} PRIVATE pd_core)
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(PD_BUILD_TESTS)
  enable_testing()
  file(GLOB PD_TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cpp)
  add_executable(pd_tests ${PD_TEST_SOURCES})
  target_link_libraries(pd_tests PRIVATE pd_core)
  target_include_directories(pd_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(pd_tests PRIVATE
    PD_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
    PD_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_tmp")
  add_test(NAME pd_unit COMMAND pd_tests)

  # The reference check drives the CLI apps, so it needs them.
  if(PD_BUILD_APPS)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(NAME pd_reference_check
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/tools/verify_reference.py
                --pd-dump $<TARGET_FILE:pd_dump>
                --pd-sim $<TARGET_FILE:pd_sim>
                --pd-solve $<TARGET_FILE:pd_solve>
                --config ${CMAKE_CURRENT_SOURCE_DIR}/configs/screen_only.cfg
                --work-dir ${CMAKE_CURRENT_BINARY_DIR}/reference_check
                --report ${CMAKE_CURRENT_BINARY_DIR}/reference_check.json)
      set_tests_properties(pd_reference_check PROPERTIES
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python")
    endif()
  endif()
endif()

message(STATUS "pd: build type = ${CMAKE_BUILD_TYPE}")
