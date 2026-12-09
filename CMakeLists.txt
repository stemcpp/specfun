cmake_minimum_required(VERSION 3.21)
project(stem_specfun VERSION 1.1.0 LANGUAGES CXX)

option(STEM_SPECFUN_WITH_HIGHWAY "Enable Google Highway SIMD acceleration in stem_specfun" ON)
option(STEM_SPECFUN_WITH_THREADS "Enable multi-threaded parallel execution via keel::parallel_for" ON)
option(STEM_SPECFUN_NO_EXCEPTIONS_RTTI "Compile stem_specfun without C++ exceptions and RTTI" OFF)
option(STEM_SPECFUN_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in stem_specfun" ${PROJECT_IS_TOP_LEVEL})
option(STEM_SPECFUN_BUILD_TESTS "Build stem_specfun unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(STEM_SPECFUN_BUILD_TESTS)
    enable_testing()
endif()

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/keel" CACHE PATH "Local keel checkout")
    endif()
    if(STEM_SPECFUN_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        02202e9f389157740048dea77bf31900fdf70337
    )
    FetchContent_MakeAvailable(keel)
endif()

if(STEM_SPECFUN_WITH_HIGHWAY)
    if(NOT TARGET hwy)
        find_package(hwy QUIET CONFIG)
        if(TARGET hwy::hwy AND NOT TARGET hwy)
            add_library(hwy ALIAS hwy::hwy)
        endif()
    endif()
    if(NOT TARGET hwy)
        include(FetchContent)
        if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_HIGHWAY)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/fft/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/compress/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/compress/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/build/_deps/highway-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_HIGHWAY "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/linalg/build/_deps/highway-src" CACHE PATH "Local Highway checkout")
            endif()
        endif()
        set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
        set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
        set(_stem_specfun_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
        set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            highway
            GIT_REPOSITORY https://github.com/google/highway.git
            GIT_TAG        1.2.0
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(highway)
        if(DEFINED _stem_specfun_saved_warn_deprecated AND NOT "${_stem_specfun_saved_warn_deprecated}" STREQUAL "")
            set(CMAKE_WARN_DEPRECATED "${_stem_specfun_saved_warn_deprecated}" CACHE BOOL "" FORCE)
        endif()
    endif()
endif()

set(STEM_SPECFUN_SOURCES
    src/specfun.cpp
    src/bessel.cpp
    src/combinatorics.cpp
)
if(STEM_SPECFUN_WITH_HIGHWAY)
    list(APPEND STEM_SPECFUN_SOURCES src/specfun_highway.cpp)
else()
    list(APPEND STEM_SPECFUN_SOURCES src/specfun_portable.cpp)
endif()

add_library(stem_specfun STATIC ${STEM_SPECFUN_SOURCES})
add_library(stem::specfun ALIAS stem_specfun)

target_link_libraries(stem_specfun PUBLIC keel::keel)
if(STEM_SPECFUN_WITH_HIGHWAY)
    target_link_libraries(stem_specfun PRIVATE hwy)
    target_compile_definitions(stem_specfun PRIVATE STEM_SPECFUN_WITH_HIGHWAY=1)
    get_target_property(_stem_specfun_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
    if(_stem_specfun_hwy_inc)
        target_include_directories(stem_specfun SYSTEM PRIVATE ${_stem_specfun_hwy_inc})
    endif()
endif()
if(STEM_SPECFUN_WITH_THREADS)
    target_compile_definitions(stem_specfun PRIVATE STEM_SPECFUN_WITH_THREADS=1)
endif()

target_compile_features(stem_specfun PUBLIC cxx_std_20)
set_target_properties(stem_specfun PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(stem_specfun
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(MSVC)
    if(STEM_SPECFUN_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(stem_specfun PUBLIC /EHs-c- /GR-)
        target_compile_definitions(stem_specfun PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    if(STEM_SPECFUN_NO_EXCEPTIONS_RTTI)
        target_compile_options(stem_specfun PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

keel_enforce_guidelines(stem_specfun
    SCOPE ALL
    BAN_STL ON
    BAN_RAW_INTS ALL
    BAN_RAW_FLOATS ALL
    BAN_ARITHMETIC_STATIC_CAST ALL
    ALLOW_STDEXCEPT OFF
    HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
    SCAN_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/src"
    ALLOWED_ANGLE_PREFIXES "keel/" "stem/" "hwy/"
    STANDALONE_HEADERS ${STEM_SPECFUN_BUILD_TESTS}
    TEST_NAME test_guidelines_headers
    WARNINGS ON
    WARNINGS_AS_ERRORS ${STEM_SPECFUN_WARNINGS_AS_ERRORS}
)

include(CMakePackageConfigHelpers)
install(TARGETS stem_specfun EXPORT stem_specfunTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/stem DESTINATION include)
install(EXPORT stem_specfunTargets
    FILE stem_specfunTargets.cmake
    NAMESPACE stem::
    DESTINATION lib/cmake/stem_specfun
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stem_specfunConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_specfunConfig.cmake"
    INSTALL_DESTINATION lib/cmake/stem_specfun
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/stem_specfunConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/stem_specfunConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/stem_specfunConfigVersion.cmake"
    DESTINATION lib/cmake/stem_specfun
)

if(STEM_SPECFUN_BUILD_TESTS)
    enable_testing()

    add_executable(test_specfun tests/test_specfun.cpp)
    target_link_libraries(test_specfun PRIVATE stem::specfun)
    keel_enforce_guidelines(test_specfun
        SCOPE ALL
        BAN_STL ON
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        BAN_ARITHMETIC_STATIC_CAST ALL
        ALLOW_STDEXCEPT OFF
        ALLOWED_ANGLE_PREFIXES "keel/" "stem/" "hwy/"
        WARNINGS ON
        WARNINGS_AS_ERRORS ${STEM_SPECFUN_WARNINGS_AS_ERRORS}
    )
    add_test(NAME test_specfun COMMAND test_specfun)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
