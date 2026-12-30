# All C++ test/tool executables in this directory get the tcmalloc allocator
# (no-op when USE_TCMALLOC=OFF). Applies to every target defined below.
link_libraries(pipeann_tcmalloc)

add_executable(build_disk_index build_disk_index.cpp)
target_link_libraries(build_disk_index ${PROJECT_NAME})

add_executable(build_memory_index build_memory_index.cpp)
target_link_libraries(build_memory_index ${PROJECT_NAME})

add_executable(overall_performance overall_performance.cpp)
target_link_libraries(overall_performance ${PROJECT_NAME})

add_executable(test_insert_search test_insert_search.cpp)
target_link_libraries(test_insert_search ${PROJECT_NAME})

add_executable(overall_perf_mem overall_perf_mem.cpp)
target_link_libraries(overall_perf_mem ${PROJECT_NAME})

add_executable(search_disk_index search_disk_index.cpp)
target_link_libraries(search_disk_index ${PROJECT_NAME})

add_executable(search_disk_index_mem search_disk_index_mem.cpp)
target_link_libraries(search_disk_index_mem ${PROJECT_NAME})

add_executable(pad_partition pad_partition.cpp)
target_link_libraries(pad_partition ${PROJECT_NAME})

add_executable(normalize_data normalize_data.cpp)
target_link_libraries(normalize_data ${PROJECT_NAME})

add_executable(build_disk_index_filtered build_disk_index_filtered.cpp)
target_link_libraries(build_disk_index_filtered ${PROJECT_NAME})

add_executable(search_disk_index_filtered search_disk_index_filtered.cpp)
target_link_libraries(search_disk_index_filtered ${PROJECT_NAME})

# The filter compiler references CityHash through string selectors. No disk I/O engine is needed.
find_package(Threads REQUIRED)
add_executable(test_range_quantize test_range_quantize.cpp ../src/utils/cityhash.cpp)
target_link_libraries(test_range_quantize Threads::Threads)
add_test(NAME range_quantize COMMAND test_range_quantize)
