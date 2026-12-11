add_executable(unit_tests
  test_platform.cpp
  test_fp.cpp
  test_ring.cpp
  test_mbo.cpp
  test_queue.cpp
  test_fast.cpp)
target_link_libraries(unit_tests PRIVATE hp_core hp_third_party Catch2::Catch2WithMain)
target_compile_definitions(unit_tests PRIVATE HOTPATH_MODELS_DIR="${HOTPATH_MODELS_DIR}")

include(Catch)
catch_discover_tests(unit_tests)
