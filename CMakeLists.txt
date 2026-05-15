cmake_minimum_required(VERSION 3.18)
project(byte)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Torch REQUIRED)

add_executable(byte src/main.cpp)

target_link_libraries(byte PRIVATE "${TORCH_LIBRARIES}")

target_include_directories(byte PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
)

# =========================
# CMake Calculator
# =========================

# Usage:
# cmake -DA=10 -DB=5 -DOP="+" ..

if(NOT DEFINED A)
    message(FATAL_ERROR "Missing variable A")
endif()

if(NOT DEFINED B)
    message(FATAL_ERROR "Missing variable B")
endif()

if(NOT DEFINED OP)
    message(FATAL_ERROR "Missing variable OP")
endif()

message(STATUS "User entered:")
message(STATUS "A  = ${A}")
message(STATUS "B  = ${B}")
message(STATUS "OP = ${OP}")

if("${OP}" STREQUAL "+")
    math(EXPR RESULT "${A} + ${B}")

elseif("${OP}" STREQUAL "-")
    math(EXPR RESULT "${A} - ${B}")

elseif("${OP}" STREQUAL "*")
    math(EXPR RESULT "${A} * ${B}")

elseif("${OP}" STREQUAL "/")
    math(EXPR RESULT "${A} / ${B}")

else()
    message(FATAL_ERROR "Unsupported operator: ${OP}")
endif()

message(STATUS "Result = ${RESULT}")
