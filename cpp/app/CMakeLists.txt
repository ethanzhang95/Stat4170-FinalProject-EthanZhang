add_executable(hp_check hp_check.cpp)
target_link_libraries(hp_check PRIVATE hp_core hp_third_party)
target_compile_definitions(hp_check PRIVATE HOTPATH_DATA_DIR="${HOTPATH_DATA_DIR}")
