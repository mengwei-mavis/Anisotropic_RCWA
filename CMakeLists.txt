cmake_minimum_required(VERSION 3.20)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps.cmake)
project(sRCWA LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(_rcwa_top_level ON)
else()
    set(_rcwa_top_level OFF)
endif()
option(
    RCWA_ENABLE_PYTHON_BINDINGS
    "Build Python extension bindings (defaults to ON only for a top-level build)"
    ${_rcwa_top_level})
option(RCWA_SINGLE_PRECISION "Build the solver with float/complex-float arithmetic" OFF)
option(RCWA_ENABLE_IPO "Enable interprocedural optimization for release builds when available" ON)
option(RCWA_ENABLE_WARNINGS "Enable compiler warnings for project implementation targets" ${_rcwa_top_level})
option(
    RCWA_BUILD_TESTING
    "Build RCWA tests (defaults to ON only for a top-level build)"
    ${_rcwa_top_level})
set(RCWA_REQUIRE_FFTW ON)

rcwa_add_mkl()
rcwa_add_fftw()
if(RCWA_BUILD_TESTING)
    rcwa_add_catch2()
endif()

# Sources grouped by responsibility; all groups form one native library.
set(RCWA_SOURCES
    # Numerical kernels and execution/storage resources.
    src/rcwa/matrix.cpp
    src/rcwa/sparse.cpp
    src/rcwa/computation.cpp
    src/rcwa/modal_cache.cpp

    # Constitutive models and propagation conventions.
    src/rcwa/material.cpp
    src/rcwa/physics.cpp

    # Geometric descriptions and Fourier material operators.
    src/rcwa/pattern.cpp
    src/rcwa/geometry.cpp
    src/rcwa/fourier.cpp
    src/rcwa/li_factorization.cpp

    # Layer/cell modes, conductor apertures, symmetry and band tracking.
    src/rcwa/layer.cpp
    src/rcwa/modes.cpp
    src/rcwa/conductor.cpp
    src/rcwa/symmetry.cpp
    src/rcwa/bands.cpp
    src/rcwa/pwem.cpp

    # Stack scattering and exact uniform-scalar specialization.
    src/rcwa/smatrix.cpp
    src/rcwa/scalar_stack.cpp

    # Excitation, field observables and spectral scans/analysis.
    src/rcwa/excitation.cpp
    src/rcwa/field.cpp
    src/rcwa/spectrum.cpp

    # Public state, solve orchestration, prepared reuse and result assembly.
    src/rcwa/solver.cpp
    src/rcwa/engine.cpp
    src/rcwa/prepared.cpp
    src/rcwa/results.cpp
)

add_library(rcwa STATIC ${RCWA_SOURCES})
add_library(rcwa::rcwa ALIAS rcwa)
target_compile_features(rcwa PUBLIC cxx_std_20)

function(rcwa_enable_warnings target_name)
    if(RCWA_ENABLE_WARNINGS)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /W4)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        endif()
    endif()
endfunction()
rcwa_enable_warnings(rcwa)
# Persistent modes must be invalidated when any solver implementation changes,
# including an incremental rebuild which does not recompile modal_cache.cpp.
file(GLOB _rcwa_cache_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/rcwa/*.hpp")
set(_rcwa_cache_inputs ${RCWA_SOURCES} ${_rcwa_cache_headers}
    "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/deps.cmake")
set(_rcwa_cache_signature "${CMAKE_CXX_COMPILER_ID}:${CMAKE_CXX_COMPILER_VERSION}:${CMAKE_BUILD_TYPE}:${CMAKE_CXX_FLAGS}:${CMAKE_CXX_FLAGS_RELEASE}:${RCWA_SINGLE_PRECISION}")
foreach(_rcwa_cache_input IN LISTS _rcwa_cache_inputs)
    get_filename_component(_rcwa_cache_input "${_rcwa_cache_input}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rcwa_cache_input}")
    file(SHA256 "${_rcwa_cache_input}" _rcwa_cache_digest)
    string(APPEND _rcwa_cache_signature ":${_rcwa_cache_digest}")
endforeach()
string(SHA256 _rcwa_cache_build_id "${_rcwa_cache_signature}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/rcwa_cache_build_id.hpp"
    CONTENT "#pragma once\n#define RCWA_CACHE_BUILD_ID \"${_rcwa_cache_build_id}\"\n" @ONLY)
target_include_directories(rcwa PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(rcwa PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
set_target_properties(rcwa PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(_rcwa_ipo_supported OFF)
if(RCWA_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _rcwa_ipo_supported OUTPUT _rcwa_ipo_error)
    if(NOT _rcwa_ipo_supported)
        message(STATUS "RCWA: IPO/LTO unavailable: ${_rcwa_ipo_error}")
    endif()
endif()

function(rcwa_enable_release_ipo target_name)
    if(_rcwa_ipo_supported)
        set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE)
        set_property(TARGET ${target_name} PROPERTY INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL TRUE)
    endif()
endfunction()

rcwa_enable_release_ipo(rcwa)

function(rcwa_collect_windows_runtime_dirs out_var)
    set(_runtime_dirs)
    if(WIN32)
        if(MKL_INCLUDE_DIR)
            get_filename_component(_rcwa_mkl_root "${MKL_INCLUDE_DIR}" DIRECTORY)
            list(APPEND _runtime_dirs "${_rcwa_mkl_root}/bin")
        endif()

        list(APPEND _runtime_dirs "${RCWA_MKL_BIN}" "${RCWA_MINGW_BIN}")
        set(_rcwa_compiler_bins "${RCWA_COMPILER_BIN}")
        foreach(_rcwa_oneapi_root IN LISTS RCWA_ONEAPI_ROOTS)
            list(APPEND _rcwa_compiler_bins "${_rcwa_oneapi_root}/compiler/latest/bin")
        endforeach()
        foreach(_rcwa_compiler_bin IN LISTS _rcwa_compiler_bins)
            if(EXISTS "${_rcwa_compiler_bin}")
                list(APPEND _runtime_dirs "${_rcwa_compiler_bin}")
            endif()
        endforeach()

        if(CMAKE_CXX_COMPILER)
            get_filename_component(_rcwa_cxx_runtime_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            list(APPEND _runtime_dirs "${_rcwa_cxx_runtime_dir}")
        endif()

        list(FILTER _runtime_dirs INCLUDE REGEX ".+")
        list(REMOVE_DUPLICATES _runtime_dirs)
    endif()
    set(${out_var} "${_runtime_dirs}" PARENT_SCOPE)
endfunction()

function(rcwa_add_test_with_runtime test_name target_name)
    rcwa_collect_windows_runtime_dirs(_rcwa_runtime_dirs)
    if(WIN32 AND _rcwa_runtime_dirs)
        cmake_path(CONVERT "${_rcwa_runtime_dirs}" TO_NATIVE_PATH_LIST _rcwa_runtime_path NORMALIZE)
        string(REPLACE ";" "\\;" _rcwa_runtime_path "${_rcwa_runtime_path}")
        string(REPLACE ";" "\\;" _rcwa_host_path "$ENV{PATH}")
        add_test(
            NAME ${test_name}
            COMMAND "${CMAKE_COMMAND}" -E env
                "PATH=${_rcwa_runtime_path}\;${_rcwa_host_path}"
                "$<TARGET_FILE:${target_name}>" ${ARGN})
    else()
        add_test(NAME ${test_name} COMMAND ${target_name} ${ARGN})
    endif()
    set_tests_properties(${test_name} PROPERTIES
        ENVIRONMENT "MKL_NUM_THREADS=1;OMP_NUM_THREADS=1;MKL_THREADING_LAYER=SEQUENTIAL"
        TIMEOUT 300)
endfunction()

if(RCWA_SINGLE_PRECISION)
    target_compile_definitions(rcwa PUBLIC RCWA_SINGLE_PRECISION=1)
endif()

if(RCWA_HAS_LAPACKE)
    target_compile_definitions(rcwa PUBLIC RCWA_HAS_LAPACKE=1)
    if(NOT RCWA_SINGLE_PRECISION)
        target_compile_definitions(rcwa PRIVATE LAPACK_COMPLEX_STRUCTURE=1)
    endif()
    target_link_libraries(rcwa PRIVATE ${RCWA_LAPACKE_TARGET})
else()
    message(FATAL_ERROR "RCWA: LAPACKE/BLAS/LAPACK backend is required")
endif()

if(RCWA_HAS_FFTW)
    target_compile_definitions(rcwa PRIVATE RCWA_HAS_FFTW=1)
    if(RCWA_FFTW_INCLUDE_DIR)
        target_include_directories(rcwa PRIVATE ${RCWA_FFTW_INCLUDE_DIR})
    endif()
    target_link_libraries(rcwa PRIVATE ${RCWA_FFTW_TARGET})
else()
    message(FATAL_ERROR "RCWA: FFTW3 backend is required")
endif()

# Tests

if(RCWA_BUILD_TESTING)
    enable_testing()

    add_executable(rcwaTests
        tests/rcwaTests.cpp
        tests/conductorTests.cpp
        tests/excitationTests.cpp
        tests/bandTests.cpp
        tests/preparedTests.cpp
        tests/continuousTests.cpp)
    add_executable(rcwaKernelTests tests/pwemTests.cpp tests/numericalKernelTests.cpp)
    foreach(_rcwa_test_target rcwaTests rcwaKernelTests)
        target_link_libraries(${_rcwa_test_target} PRIVATE rcwa Catch2::Catch2WithMain)
        rcwa_add_test_with_runtime(${_rcwa_test_target} ${_rcwa_test_target})
        set_tests_properties(${_rcwa_test_target} PROPERTIES LABELS "native")
    endforeach()
    set_tests_properties(rcwaKernelTests PROPERTIES LABELS "native;kernels")
endif()

# Python bindings

if(RCWA_ENABLE_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development.Module NumPy REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE RCWA_PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE RCWA_PYBIND11_CMAKE_DIR_RESULT
    )
    if(RCWA_PYBIND11_CMAKE_DIR_RESULT EQUAL 0 AND EXISTS "${RCWA_PYBIND11_CMAKE_DIR}")
        list(APPEND CMAKE_PREFIX_PATH "${RCWA_PYBIND11_CMAKE_DIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(rcwa_cpp
        bindings/rcwaCpp.cpp
        bindings/rcwaBindingUtils.cpp
        bindings/rcwaSimulation.cpp
        bindings/rcwaSparse.cpp
        bindings/rcwaModes.cpp
        bindings/rcwaAnalysis.cpp
        bindings/rcwaPwem.cpp
    )

    rcwa_enable_release_ipo(rcwa_cpp)
    rcwa_enable_warnings(rcwa_cpp)
    target_link_libraries(rcwa_cpp PRIVATE rcwa Python3::NumPy)
    set(_rcwa_python_output_dir "${CMAKE_CURRENT_BINARY_DIR}/python")
    set_target_properties(rcwa_cpp PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${_rcwa_python_output_dir}"
        RUNTIME_OUTPUT_DIRECTORY "${_rcwa_python_output_dir}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    )
    foreach(_rcwa_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(rcwa_cpp PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY_${_rcwa_config} "${_rcwa_python_output_dir}"
            RUNTIME_OUTPUT_DIRECTORY_${_rcwa_config} "${_rcwa_python_output_dir}"
        )
    endforeach()

    if(RCWA_BUILD_TESTING)
        add_test(NAME rcwaArchitecture
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_architecture.py")
        set_tests_properties(rcwaArchitecture PROPERTIES LABELS "architecture" TIMEOUT 30)
        rcwa_add_test_with_runtime(rcwaPythonTests Python3::Interpreter
            -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p "test_*.py")
        set_tests_properties(rcwaPythonTests PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            LABELS "python")
        # Always test this build's extension, including out-of-tree builds;
        # config.json can otherwise silently select a stale build/python.
        set_property(TEST rcwaPythonTests APPEND PROPERTY ENVIRONMENT
            "RCWA_CONFIG_FILE=${RCWA_CONFIG_FILE}"
            "RCWA_EXTENSION_DIR=$<TARGET_FILE_DIR:rcwa_cpp>"
            "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}"
            "MPLBACKEND=Agg")
    endif()

    install(TARGETS rcwa_cpp
        LIBRARY DESTINATION sRCWA
        RUNTIME DESTINATION sRCWA
        ARCHIVE DESTINATION sRCWA
    )
    string(JSON _rcwa_package_config SET "${_rcwa_config_json}" paths rcwa_materials_dir "\"materials\"")
    string(JSON _rcwa_package_config SET "${_rcwa_package_config}" paths rcwa_public_data_dir "\"public_data\"")
    foreach(_rcwa_source_path rcwa_build_dir rcwa_extension_dir
            fetchcontent_source_dir_fftw3 fetchcontent_source_dir_catch2)
        string(JSON _rcwa_package_config SET "${_rcwa_package_config}" paths ${_rcwa_source_path} null)
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/package/config.json" CONTENT "${_rcwa_package_config}\n")
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/package/config.json" DESTINATION sRCWA)
    install(DIRECTORY "${RCWA_MATERIALS_DIR}/"
        DESTINATION sRCWA/materials
        FILES_MATCHING PATTERN "*.txt")
    install(DIRECTORY "${RCWA_PUBLIC_DATA_DIR}/"
        DESTINATION sRCWA/public_data
        FILES_MATCHING PATTERN "*.txt")

endif()
