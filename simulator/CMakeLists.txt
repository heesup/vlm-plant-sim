# Helios standard CMakeLists.txt file version 1.8
if ( WIN32 )
    cmake_minimum_required(VERSION 3.15)
else()
    cmake_minimum_required(VERSION 3.15)
endif()

project(helios)

# CUDA 디버그 플래그 추가
if(CMAKE_BUILD_TYPE MATCHES Debug)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -g -G -O0")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0")
endif()

#-------- USER INPUTS ---------#

# Provide the path to the Helios base directory, either as an absolute path or a
# path relative to the location of this file:
#     cmake -S simulator -B build_release -DHELIOS_DIR=/path/to/Helios
# When it is not given it is auto-detected in this order:
#     1. <this directory>/third_party/Helios
#     2. <this directory>/../Digital-Crops/libs/Helios
set( HELIOS_DIR "" CACHE PATH "Path to the Helios base directory (contains core/CMake_project.txt)" )

if ( NOT HELIOS_DIR )
    if ( EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Helios/core/CMake_project.txt" )
        set( HELIOS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Helios" )
    elseif ( EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Digital-Crops/libs/Helios/core/CMake_project.txt" )
        set( HELIOS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Digital-Crops/libs/Helios" )
    else()
        message( FATAL_ERROR
            "Helios was not found.\n"
            "Provide it in one of the following ways:\n"
            "  1. Clone the upstream Helios repository into simulator/third_party/Helios:\n"
            "       git clone https://github.com/heesup/Helios.git simulator/third_party/Helios\n"
            "       git -C simulator/third_party/Helios checkout a7f059db7015ff52da8fe1d55577e63e07347fd4\n"
            "     (that fork tracks PlantSimulationLab/Helios v1.3.82 plus 2 XML-reload fidelity\n"
            "      commits; the upstream https://github.com/PlantSimulationLab/Helios.git also works)\n"
            "  2. Or point the build at an existing checkout:\n"
            "       cmake -S simulator -B build_release -DHELIOS_DIR=/path/to/Helios\n" )
    endif()
endif()

get_filename_component( HELIOS_DIR "${HELIOS_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" )

# Helios' own CMake project file uses BASE_DIRECTORY to locate its sources.
set( BASE_DIRECTORY "${HELIOS_DIR}" )

# Provide the path to a local yaml-cpp source tree, either as an absolute path or
# a path relative to the location of this file:
#     cmake -S simulator -B build_release -DYAML_CPP_DIR=/path/to/yaml-cpp
# When it is not given it is auto-detected in this order:
#     1. <this directory>/third_party/yaml-cpp
#     2. <this directory>/../Digital-Crops/libs/yaml-cpp
# If no local copy is found, an installed yaml-cpp is used, and otherwise yaml-cpp
# is fetched from its upstream repository.
set( YAML_CPP_DIR "" CACHE PATH "Path to a local yaml-cpp source tree (contains CMakeLists.txt)" )

if ( NOT YAML_CPP_DIR )
    if ( EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/yaml-cpp/CMakeLists.txt" )
        set( YAML_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/yaml-cpp" )
    elseif ( EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../Digital-Crops/libs/yaml-cpp/CMakeLists.txt" )
        set( YAML_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../Digital-Crops/libs/yaml-cpp" )
    endif()
endif()

if ( YAML_CPP_DIR )
    get_filename_component( YAML_CPP_DIR "${YAML_CPP_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" )
    # Add the yaml-cpp source tree to the project with a binary directory
    add_subdirectory( "${YAML_CPP_DIR}" "${CMAKE_BINARY_DIR}/yaml-cpp" )
else()
    find_package( yaml-cpp QUIET )
    if ( TARGET yaml-cpp::yaml-cpp AND NOT TARGET yaml-cpp )
        # Older installed yaml-cpp packages only export the namespaced target.
        if ( CMAKE_VERSION VERSION_GREATER_EQUAL "3.18" )
            add_library( yaml-cpp ALIAS yaml-cpp::yaml-cpp )
        endif()
    elseif ( NOT yaml-cpp_FOUND AND NOT TARGET yaml-cpp )
        include( FetchContent )
        FetchContent_Declare( yaml-cpp
            GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
            GIT_TAG yaml-cpp-0.7.0
        )
        FetchContent_MakeAvailable( yaml-cpp )
    endif()
endif()

#define the name of the executable to be created
set( EXECUTABLE_NAME "main" )

#provide name of source file(s) (separate multiple file names with semicolon)
#set( SOURCE_FILES "main_cowpea_yaml_grow.cpp" )
set( SOURCE_FILES "main.cpp;utils.cpp;field.cpp" )

#specify which plug-ins to use (separate plug-in names with semicolon)
set( PLUGINS "visualizer;canopygenerator;syntheticannotation;solarposition;plantarchitecture;leafoptics;radiation;energybalance;photosynthesis;stomatalconductance;boundarylayerconductance")

include_directories("${BASE_DIRECTORY}/plugins/radiation/include")
include_directories("${BASE_DIRECTORY}/plugins/radiation/lib/json")
include_directories("${BASE_DIRECTORY}/plugins/energybalance/include")
include_directories("${BASE_DIRECTORY}/plugins/boundarylayerconductance/include")
include_directories("${BASE_DIRECTORY}/plugins/stomatalconductance/include")
include_directories("${BASE_DIRECTORY}/plugins/photosynthesis/include")


#-------- DO NOT MODIFY ---------#
include( "${BASE_DIRECTORY}/core/CMake_project.txt" )

target_link_libraries(main PRIVATE "yaml-cpp")

if(APPLE)
    find_library(IOSURFACE_FRAMEWORK IOSurface REQUIRED)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    target_link_libraries(main PRIVATE
        ${IOSURFACE_FRAMEWORK}
        ${METAL_FRAMEWORK}
        ${QUARTZCORE_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
    )
endif()
