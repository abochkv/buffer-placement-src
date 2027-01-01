#include "../database.hpp"

#include <PerfEvent.hpp>
#include <sched.h>

#include <fstream>
#include <functional>
#include <iostream>

Tuple* q1_fused(const Database& db, uint64_t condition);
Tuple* q1_fused_simd(const Database& db, uint64_t condition);
Tuple* q1_vectorized(const Database& db, uint64_t condition, uint64_t vector_size);
Tuple* q1_vectorized_autovec(const Database& db, uint64_t condition, uint64_t vector_size);  // see CMakeLists.txt
Tuple* q1_vectorized_simd_sel(const Database& db, uint64_t condition, uint64_t vector_size);
Tuple* q1_vectorized_simd_sel_nogather(const Database& db, uint64_t condition, uint64_t vector_size);  // see CMakeLists.txt
Tuple* q1_vectorized_simd_compact(const Database& db, uint64_t condition, uint64_t vector_size);
Tuple* q1_rof(const Database& db, uint64_t condition, uint64_t vector_size);

// prints a size in the largest unit that fits
void print_size(const char* name, double bytes) {
    const char* units[] = {"B", "KiB", "MiB", "GiB"};
    int unit = 0;
    for (; bytes >= 1024 && unit < 3; unit++) bytes /= 1024;
    std::cout << name << ": " << bytes << " " << units[unit] << "\n";
}

// q1_compute <output.csv> <rows in S> <vector size> <selectivity in percent>...
int main(int argc, char** argv) {
    cpu_set_t core;  // always run on core 4
    CPU_ZERO(&core);
    CPU_SET(4, &core);
    sched_setaffinity(0, sizeof(core), &core);

    std::ofstream csv(argv[1]);
    const uint64_t s_size = std::stod(argv[2]);  // stod also accepts 4e6
    const uint64_t vector_size = std::stod(argv[3]);

    const Database db(s_size, 1);  // this query does not use R
    print_size("S", db.s_bytes());
    print_size("vector", vector_size * 8);

    PerfEvent perf;
    // L2 misses are not in PerfEvent's default counters (this code is for Skylake-SP and Cascade Lake)
    perf.registerCounter("L2-miss", PERF_TYPE_RAW, 0x1ff1);
    perf.events.back().fd = syscall(__NR_perf_event_open, &perf.events.back().pe, 0, -1, -1, 0);

    csv << "s_bytes,vector_size,selectivity,variant,rep,ms";
    for (auto& event : perf.events) csv << ',' << event.name;
    csv << '\n';

    uint64_t condition;
    const std::pair<const char*, std::function<Tuple*()>> variants[] = {
        {"fused", [&] { return q1_fused(db, condition); }},
        {"fused_simd", [&] { return q1_fused_simd(db, condition); }},
        {"vectorized", [&] { return q1_vectorized(db, condition, vector_size); }},
        {"vectorized_autovec", [&] { return q1_vectorized_autovec(db, condition, vector_size); }},
        {"vectorized_simd_sel", [&] { return q1_vectorized_simd_sel(db, condition, vector_size); }},
        {"vectorized_simd_sel_nogather", [&] { return q1_vectorized_simd_sel_nogather(db, condition, vector_size); }},
        {"vectorized_simd_compact", [&] { return q1_vectorized_simd_compact(db, condition, vector_size); }},
        {"rof", [&] { return q1_rof(db, condition, vector_size); }},
    };

    for (int i = 4; i < argc; i++) {
        const double selectivity = std::stod(argv[i]);
        condition = 3 * s_size * (selectivity / 100);  // s_vals is uniform in [1, 3 * s_size]

        for (int rep = 0; rep < 5; rep++) {
            for (auto& [name, run] : variants) {
                perf.startCounters();
                Tuple* result = run();
                perf.stopCounters();
                delete result;

                csv << db.s_bytes() << ',' << vector_size << ',' << selectivity << ',' << name << ',' << rep << ','
                    << perf.getDuration() * 1e3;
                for (auto& event : perf.events) csv << ',' << event.readCounter() / s_size;  // per row of S
                csv << '\n';
            }
        }
    }
}
