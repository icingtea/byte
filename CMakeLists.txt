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