cmake_minimum_required(VERSION 3.20)
project(cpp_viz VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Enable automatic MOC for Qt classes
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_AUTOUIC ON)

# MSVC-specific: Enable proper __cplusplus macro and permissive mode for Qt
if(MSVC)
    add_compile_options(/Zc:__cplusplus /permissive-)
endif()

# Find Python
find_package(Python3 REQUIRED COMPONENTS NumPy Development)

# Find pybind11
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; import os; print(os.path.dirname(pybind11.__file__))"
    OUTPUT_VARIABLE PYBIND11_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(EXISTS "${PYBIND11_PATH}/share/cmake/pybind11")
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_PATH}/share/cmake")
endif()
find_package(pybind11 REQUIRED)

# Find Qt6
# Try to find Qt6 - check common installation paths and environment variables
set(QT6_ROOT $ENV{QT6_ROOT})
if(NOT QT6_ROOT)
    # Try common Windows installation paths
    if(WIN32)
        set(QT6_POSSIBLE_PATHS
            "C:/Qt/6.10.1/msvc2022_64"
            "C:/Qt/6.9.0/msvc2022_64"
            "C:/Qt/6.8.0/msvc2022_64"
            "C:/Qt/6.7.0/msvc2022_64"
            "$ENV{QTDIR}"
            "$ENV{QT_DIR}"
        )
        foreach(POSSIBLE_PATH ${QT6_POSSIBLE_PATHS})
            if(EXISTS "${POSSIBLE_PATH}/lib/cmake/Qt6")
                set(QT6_ROOT "${POSSIBLE_PATH}")
                break()
            endif()
        endforeach()
    endif()
endif()

if(QT6_ROOT)
    list(APPEND CMAKE_PREFIX_PATH "${QT6_ROOT}")
    message(STATUS "Using Qt6 from: ${QT6_ROOT}")
endif()

find_package(Qt6 QUIET COMPONENTS Core Widgets Charts OpenGL OpenGLWidgets)
if(NOT Qt6_FOUND)
    message(WARNING "Qt6 not found. The C++ visualization library requires Qt6.")
    message(WARNING "Please install Qt6 or set QT6_ROOT environment variable to your Qt6 installation path.")
    message(WARNING "Example: set QT6_ROOT=C:/Qt/6.10.1/msvc2022_64")
    message(FATAL_ERROR "Cannot build without Qt6. Install Qt6 from https://www.qt.io/download or set QT6_ROOT.")
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Python3_INCLUDE_DIRS}
    ${pybind11_INCLUDE_DIRS}
)

# Source files
set(VIZ_ENGINE_SOURCES
    src/viz_engine.cpp
    src/charts/chart_properties.cpp
    src/charts/scatter_chart.cpp
    src/charts/roc_curve_chart.cpp
    src/charts/pr_curve_chart.cpp
    src/charts/confusion_matrix_chart.cpp
    src/charts/feature_distribution_chart.cpp
    src/charts/correlation_heatmap_chart.cpp
    src/charts/loss_curve_chart.cpp
    src/charts/interactive_chart_view.cpp
    src/charts/interactive_chart_view.h
    # Core engine components (new modern renderer)
    src/core/scene_node.cpp
    src/core/animation_system.cpp
    src/core/renderer.cpp
    src/core/interaction_manager.cpp
    # Modern chart components
    src/charts/modern_chart_node.cpp
    src/charts/modern_chart_widget.cpp
)

set(BINDING_SOURCES
    src/bindings/pybind11_module.cpp
)

# Create shared library for Python module
pybind11_add_module(cpp_viz ${VIZ_ENGINE_SOURCES} ${BINDING_SOURCES})

# Link libraries
target_link_libraries(cpp_viz PRIVATE
    Qt6::Core
    Qt6::Widgets
    Qt6::Charts
    Qt6::OpenGL
    Qt6::OpenGLWidgets
    Python3::NumPy
)

# Set output directory
if(WIN32)
    set_target_properties(cpp_viz PROPERTIES
        OUTPUT_NAME "cpp_viz"
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../ml_builder/core
        CXX_VISIBILITY_PRESET "hidden"
        SUFFIX ".pyd"
    )
elseif(APPLE)
    set_target_properties(cpp_viz PROPERTIES
        OUTPUT_NAME "cpp_viz"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../ml_builder/core
        CXX_VISIBILITY_PRESET "hidden"
        SUFFIX ".so"
    )
else()
    set_target_properties(cpp_viz PROPERTIES
        OUTPUT_NAME "cpp_viz"
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../ml_builder/core
        CXX_VISIBILITY_PRESET "hidden"
        SUFFIX ".so"
    )
endif()



