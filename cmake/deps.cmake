if(NOT RCWA_CONFIG_FILE)
    if(DEFINED ENV{RCWA_CONFIG_FILE} AND NOT "$ENV{RCWA_CONFIG_FILE}" STREQUAL "")
        set(RCWA_CONFIG_FILE "$ENV{RCWA_CONFIG_FILE}")
    else()
        set(RCWA_CONFIG_FILE "${CMAKE_CURRENT_LIST_DIR}/../config.json")
    endif()
endif()
get_filename_component(RCWA_CONFIG_FILE "${RCWA_CONFIG_FILE}" ABSOLUTE)
get_filename_component(_rcwa_config_dir "${RCWA_CONFIG_FILE}" DIRECTORY)
file(READ "${RCWA_CONFIG_FILE}" _rcwa_config_json)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${RCWA_CONFIG_FILE}")

function(rcwa_config_value out_var section name)
    string(TOLOWER "${name}" _key)
    string(JSON _value ERROR_VARIABLE _error GET "${_rcwa_config_json}" "${section}" "${_key}")
    if(_error)
        string(TOUPPER "${name}" _key)
        string(JSON _value ERROR_VARIABLE _error GET "${_rcwa_config_json}" "${section}" "${_key}")
    endif()
    if(_error)
        message(FATAL_ERROR "RCWA: invalid ${section}.${name} in ${RCWA_CONFIG_FILE}: ${_error}")
    endif()
    set(${out_var} "${_value}" PARENT_SCOPE)
endfunction()

function(rcwa_config_path out_var name)
    rcwa_config_value(_value paths "${name}")
    if(DEFINED ENV{${name}} AND NOT "$ENV{${name}}" STREQUAL "")
        set(_value "$ENV{${name}}")
        set(_base "${CMAKE_SOURCE_DIR}")
    else()
        set(_base "${_rcwa_config_dir}")
    endif()
    if(NOT "${_value}" STREQUAL "")
        get_filename_component(_value "${_value}" ABSOLUTE BASE_DIR "${_base}")
        file(TO_CMAKE_PATH "${_value}" _value)
    endif()
    set(${out_var} "${_value}" PARENT_SCOPE)
endfunction()

function(rcwa_config_paths out_var name)
    rcwa_config_value(_values search_paths "${name}")
    string(JSON _length LENGTH "${_values}")
    set(_paths)
    if(_length GREATER 0)
        math(EXPR _last "${_length} - 1")
        foreach(_index RANGE 0 ${_last})
            string(JSON _value GET "${_values}" ${_index})
            get_filename_component(_value "${_value}" ABSOLUTE BASE_DIR "${_rcwa_config_dir}")
            file(TO_CMAKE_PATH "${_value}" _value)
            list(APPEND _paths "${_value}")
        endforeach()
    endif()
    set(${out_var} "${_paths}" PARENT_SCOPE)
endfunction()

rcwa_config_path(RCWA_MKL_ROOT MKLROOT)
rcwa_config_path(RCWA_MKL_BIN RCWA_ONEAPI_MKL_BIN)
rcwa_config_path(RCWA_COMPILER_BIN RCWA_ONEAPI_COMPILER_BIN)
rcwa_config_path(RCWA_MINGW_BIN RCWA_MINGW_BIN)
rcwa_config_path(RCWA_PYTHON_EXECUTABLE RCWA_PYTHON_EXECUTABLE)
rcwa_config_path(RCWA_MATERIALS_DIR RCWA_MATERIALS_DIR)
rcwa_config_path(RCWA_PUBLIC_DATA_DIR RCWA_PUBLIC_DATA_DIR)
rcwa_config_paths(RCWA_ONEAPI_ROOTS oneapi_roots)
rcwa_config_paths(RCWA_FFTW_ROOTS fftw_roots)
if(DEFINED ENV{ONEAPI_ROOT} AND NOT "$ENV{ONEAPI_ROOT}" STREQUAL "")
    list(PREPEND RCWA_ONEAPI_ROOTS "$ENV{ONEAPI_ROOT}")
endif()
foreach(_dependency FFTW3 CATCH2)
    rcwa_config_path(FETCHCONTENT_SOURCE_DIR_${_dependency} "FETCHCONTENT_SOURCE_DIR_${_dependency}")
endforeach()
if(NOT DEFINED Python3_EXECUTABLE AND EXISTS "${RCWA_PYTHON_EXECUTABLE}")
    set(Python3_EXECUTABLE "${RCWA_PYTHON_EXECUTABLE}")
endif()
if(CMAKE_HOST_WIN32)
    if(NOT DEFINED CMAKE_C_COMPILER AND EXISTS "${RCWA_MINGW_BIN}/gcc.exe")
        set(CMAKE_C_COMPILER "${RCWA_MINGW_BIN}/gcc.exe")
    endif()
    if(NOT DEFINED CMAKE_CXX_COMPILER AND EXISTS "${RCWA_MINGW_BIN}/g++.exe")
        set(CMAKE_CXX_COMPILER "${RCWA_MINGW_BIN}/g++.exe")
    endif()
endif()

function(rcwa_add_mkl)
    set(RCWA_HAS_LAPACKE OFF PARENT_SCOPE)
    set(RCWA_LAPACKE_TARGET "" PARENT_SCOPE)

    set(_rcwa_mkl_roots "${RCWA_MKL_ROOT}")
    foreach(_rcwa_oneapi_root IN LISTS RCWA_ONEAPI_ROOTS)
        list(APPEND _rcwa_mkl_roots "${_rcwa_oneapi_root}/mkl/latest")
    endforeach()
    find_path(MKL_INCLUDE_DIR
        NAMES mkl_lapacke.h mkl_cblas.h
        HINTS ${_rcwa_mkl_roots}
        PATH_SUFFIXES include
    )
    find_library(MKL_RT_LIBRARY
        NAMES mkl_rt
        HINTS ${_rcwa_mkl_roots}
        PATH_SUFFIXES lib lib/intel64
    )
    if(NOT MKL_INCLUDE_DIR OR NOT MKL_RT_LIBRARY)
        message(FATAL_ERROR
            "RCWA: Intel oneAPI MKL is the only supported dense numerical backend. "
            "Configure paths.mklroot in config.json or set MKLROOT so mkl_lapacke.h, mkl_cblas.h, and mkl_rt are available.")
    endif()

    add_library(RCWA::LAPACKE INTERFACE IMPORTED GLOBAL)
    target_compile_definitions(RCWA::LAPACKE INTERFACE RCWA_HAS_MKL=1 RCWA_HAS_CBLAS=1)
    target_include_directories(RCWA::LAPACKE INTERFACE ${MKL_INCLUDE_DIR})
    target_link_libraries(RCWA::LAPACKE INTERFACE ${MKL_RT_LIBRARY})
    set(RCWA_HAS_LAPACKE ON PARENT_SCOPE)
    set(RCWA_LAPACKE_TARGET RCWA::LAPACKE PARENT_SCOPE)
    message(STATUS "RCWA: using Intel oneAPI MKL LAPACKE/CBLAS")
endfunction()

function(rcwa_add_fftw)
    set(RCWA_HAS_FFTW OFF PARENT_SCOPE)
    set(RCWA_FFTW_TARGET "" PARENT_SCOPE)
    set(RCWA_FFTW_INCLUDE_DIR "" PARENT_SCOPE)

    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        if(RCWA_SINGLE_PRECISION)
            pkg_check_modules(FFTW3 QUIET IMPORTED_TARGET fftw3f)
        else()
            pkg_check_modules(FFTW3 QUIET IMPORTED_TARGET fftw3)
        endif()
    endif()
    if(TARGET PkgConfig::FFTW3)
        set(RCWA_HAS_FFTW ON PARENT_SCOPE)
        set(RCWA_FFTW_TARGET PkgConfig::FFTW3 PARENT_SCOPE)
        message(STATUS "RCWA: using system FFTW3 from pkg-config")
        return()
    endif()

    # CMake find_* results are cached. A moved/uninstalled package must not
    # remain truthy and produce an imported target with nonexistent paths.
    foreach(_rcwa_fftw_cached_path FFTW3_INCLUDE_DIR FFTW3_LIBRARY)
        if(DEFINED ${_rcwa_fftw_cached_path} AND
           NOT "${${_rcwa_fftw_cached_path}}" STREQUAL "" AND
           NOT "${${_rcwa_fftw_cached_path}}" MATCHES "-NOTFOUND$" AND
           NOT EXISTS "${${_rcwa_fftw_cached_path}}")
            message(STATUS
                "RCWA: discarding stale ${_rcwa_fftw_cached_path}="
                "${${_rcwa_fftw_cached_path}}")
            unset(${_rcwa_fftw_cached_path} CACHE)
            unset(${_rcwa_fftw_cached_path})
        endif()
    endforeach()

    find_path(FFTW3_INCLUDE_DIR
        NAMES fftw3.h
        HINTS ${RCWA_FFTW_ROOTS}
        PATH_SUFFIXES include
    )
    if(RCWA_SINGLE_PRECISION)
        set(_rcwa_fftw_names fftw3f libfftw3f)
        set(_rcwa_fftw_target FFTW3::fftw3f)
    else()
        set(_rcwa_fftw_names fftw3 libfftw3)
        set(_rcwa_fftw_target FFTW3::fftw3)
    endif()
    find_library(FFTW3_LIBRARY
        NAMES ${_rcwa_fftw_names}
        HINTS ${RCWA_FFTW_ROOTS}
        PATH_SUFFIXES lib
    )
    if(FFTW3_INCLUDE_DIR AND FFTW3_LIBRARY)
        add_library(${_rcwa_fftw_target} UNKNOWN IMPORTED GLOBAL)
        set_target_properties(${_rcwa_fftw_target} PROPERTIES
            IMPORTED_LOCATION "${FFTW3_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${FFTW3_INCLUDE_DIR}"
        )
        set(RCWA_HAS_FFTW ON PARENT_SCOPE)
        set(RCWA_FFTW_TARGET ${_rcwa_fftw_target} PARENT_SCOPE)
        message(STATUS "RCWA: using system FFTW3")
        return()
    endif()

    # Do not leave half of an old system installation cached while using the
    # fetched target. On a later configure that could be paired accidentally
    # with an unrelated header or library found elsewhere.
    if(FFTW3_INCLUDE_DIR OR FFTW3_LIBRARY)
        message(STATUS "RCWA: discarding incomplete cached system FFTW3 pair")
    endif()
    unset(FFTW3_INCLUDE_DIR CACHE)
    unset(FFTW3_INCLUDE_DIR)
    unset(FFTW3_LIBRARY CACHE)
    unset(FFTW3_LIBRARY)

    if(NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_FFTW3}/CMakeLists.txt" OR
       NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_FFTW3}/api/fftw3.h")
        message(FATAL_ERROR
            "RCWA: local FFTW3 source is missing at '${FETCHCONTENT_SOURCE_DIR_FFTW3}'. "
            "Set paths.fetchcontent_source_dir_fftw3 in ${RCWA_CONFIG_FILE} to an existing source directory. "
            "Automatic downloads are disabled.")
    endif()
    message(STATUS "RCWA: using local FFTW3 source: ${FETCHCONTENT_SOURCE_DIR_FFTW3}")
    set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(BUILD_SHARED_LIBS OFF)
    if(RCWA_SINGLE_PRECISION)
        set(ENABLE_FLOAT ON)
    else()
        set(ENABLE_FLOAT OFF)
    endif()
    set(ENABLE_LONG_DOUBLE OFF)
    set(ENABLE_QUAD_PRECISION OFF)
    set(ENABLE_THREADS OFF)
    set(ENABLE_OPENMP OFF)
    set(DISABLE_FORTRAN ON)
    set(BUILD_TESTS OFF)
    add_subdirectory("${FETCHCONTENT_SOURCE_DIR_FFTW3}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/fftw3-build")
    if(MSVC)
        foreach(_rcwa_fftw_built_target fftw3 fftw3f)
            if(TARGET ${_rcwa_fftw_built_target})
                foreach(_rcwa_fftw_link_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
                    get_target_property(_rcwa_fftw_link_libs ${_rcwa_fftw_built_target} ${_rcwa_fftw_link_prop})
                    if(_rcwa_fftw_link_libs)
                        list(REMOVE_ITEM _rcwa_fftw_link_libs m)
                        set_target_properties(${_rcwa_fftw_built_target} PROPERTIES
                            ${_rcwa_fftw_link_prop} "${_rcwa_fftw_link_libs}"
                        )
                    endif()
                endforeach()
            endif()
        endforeach()
    endif()
    if(RCWA_SINGLE_PRECISION AND TARGET fftw3f)
        set(RCWA_HAS_FFTW ON PARENT_SCOPE)
        set(RCWA_FFTW_TARGET fftw3f PARENT_SCOPE)
        set(RCWA_FFTW_INCLUDE_DIR "${FETCHCONTENT_SOURCE_DIR_FFTW3}/api" PARENT_SCOPE)
    elseif((NOT RCWA_SINGLE_PRECISION) AND TARGET fftw3)
        set(RCWA_HAS_FFTW ON PARENT_SCOPE)
        set(RCWA_FFTW_TARGET fftw3 PARENT_SCOPE)
        set(RCWA_FFTW_INCLUDE_DIR "${FETCHCONTENT_SOURCE_DIR_FFTW3}/api" PARENT_SCOPE)
    elseif(RCWA_REQUIRE_FFTW)
        message(FATAL_ERROR "RCWA: the configured local FFTW3 source did not provide the required target")
    endif()
endfunction()

function(rcwa_add_catch2)
    find_package(Catch2 3 QUIET)
    if(NOT Catch2_FOUND)
        if(NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_CATCH2}/CMakeLists.txt" OR
           NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_CATCH2}/src/catch2/catch_all.hpp")
            message(FATAL_ERROR
                "RCWA: local Catch2 source is missing at '${FETCHCONTENT_SOURCE_DIR_CATCH2}'. "
                "Set paths.fetchcontent_source_dir_catch2 in ${RCWA_CONFIG_FILE} to an existing source directory. "
                "Automatic downloads are disabled.")
        endif()
        message(STATUS "RCWA: using local Catch2 source: ${FETCHCONTENT_SOURCE_DIR_CATCH2}")
        add_subdirectory("${FETCHCONTENT_SOURCE_DIR_CATCH2}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/catch2-build")
    endif()
endfunction()
