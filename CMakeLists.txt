cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(peach_random LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(GNUInstallDirs)

add_library(peach_random INTERFACE)
add_library(peach_random::peach_random ALIAS peach_random)

target_include_directories(peach_random INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(peach_random INTERFACE cxx_std_20 cuda_std_20)

install(TARGETS peach_random
  EXPORT peach_randomTargets
)
install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT peach_randomTargets
  FILE peach_randomConfig.cmake
  NAMESPACE peach_random::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/peach_random
)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)

  add_executable(peach_random_tests
    tests/random.cu
  )
  target_include_directories(peach_random_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(peach_random_tests PRIVATE peach_random::peach_random GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(peach_random_tests)
endif()
