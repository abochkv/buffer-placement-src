cmake_minimum_required(VERSION 3.20)
project(buffer_placement CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clangd in the editor
# Intel CPUs up to Cascade Lake run jumps across a 32-byte boundary slower (JCC erratum). Without this option,
# the runtime of a variant changes by up to 25% when another file is added, because its code moves.
add_compile_options(-Wa,-mbranches-within-32B-boundaries)

include(FetchContent)
FetchContent_Declare(perfevent GIT_REPOSITORY https://github.com/viktorleis/perfevent.git
                     GIT_TAG 07cd0506b819c0117d6549e481daf5d60f975d8f)
FetchContent_MakeAvailable(perfevent)

# one program per query
add_executable(q1_compute q1_compute/main.cpp q1_compute/fused.cpp q1_compute/vectorized.cpp q1_compute/vectorized_simd_sel.cpp
               q1_compute/vectorized_simd_compact.cpp q1_compute/fused_simd.cpp q1_compute/rof.cpp)
add_executable(q2_join q2_join/main.cpp q2_join/fused.cpp q2_join/vectorized.cpp q2_join/rof.cpp)
add_executable(q3_star_join q3_star_join/main.cpp q3_star_join/fused.cpp q3_star_join/vectorized.cpp q3_star_join/rof.cpp
               q3_star_join/optimal.cpp)
add_executable(q4_star_join q4_star_join/main.cpp q4_star_join/fused.cpp q4_star_join/fused_parallel_lookups.cpp
               q4_star_join/vectorized.cpp q4_star_join/vectorized_prefetch.cpp q4_star_join/rof_no_prefetch.cpp
               q4_star_join/rof.cpp)
add_executable(q5_star_join q5_star_join/main.cpp q5_star_join/fused.cpp q5_star_join/vectorized.cpp)
add_executable(hashtable_build hashtable_build/main.cpp hashtable_build/no_prefetch.cpp hashtable_build/prefetch.cpp)
foreach(query q1_compute q2_join q3_star_join q4_star_join q5_star_join hashtable_build)
    target_include_directories(${query} SYSTEM PRIVATE ${perfevent_SOURCE_DIR})
    # no auto-vectorization, as in the main project: SIMD is only used where the code asks for it
    target_compile_options(${query} PRIVATE -O3 -march=native -fno-tree-vectorize -fno-tree-slp-vectorize -Wall -Wextra)
endforeach()

# q1_compute/vectorized.cpp a second time, with auto-vectorization, as the function q1_vectorized_autovec
add_library(autovec OBJECT q1_compute/vectorized.cpp)
target_compile_definitions(autovec PRIVATE q1_vectorized=q1_vectorized_autovec)
target_compile_options(autovec PRIVATE -O3 -march=native -Wall -Wextra)

# q1_compute/vectorized_simd_sel.cpp a second time, with ordinary loads, as the function q1_vectorized_simd_sel_nogather
add_library(nogather OBJECT q1_compute/vectorized_simd_sel.cpp)
target_compile_definitions(nogather PRIVATE NO_GATHER q1_vectorized_simd_sel=q1_vectorized_simd_sel_nogather)
target_compile_options(nogather PRIVATE -O3 -march=native -fno-tree-vectorize -fno-tree-slp-vectorize -Wall -Wextra)

target_link_libraries(q1_compute PRIVATE autovec nogather)
