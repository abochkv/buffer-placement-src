#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>
#include <sched.h>

#include <fstream>
#include <functional>
#include <iostream>

Tuple* q2_fused(const Database& db, const HashTable& ht);
Tuple* q2_vectorized(const Database& db, const HashTable& ht, uint64_t vector_size);
Tuple* q2_rof(const Database& db, const HashTable& ht, uint64_t vector_size);

// prints a size in the largest unit that fits
void print_size(const char* name, double bytes) {
    const char* units[] = {"B", "KiB", "MiB", "GiB"};
    int unit = 0;
    for (; bytes >= 1024 && unit < 3; unit++) bytes /= 1024;
    std::cout << name << ": " << bytes << " " << units[unit] << "\n";
}

// q2_join <output.csv> <rows in S> <rows in R> <vector size> <join selectivity in percent>...
int main(int argc, char** argv) {
    cpu_set_t core;  // always run on core 4
    CPU_ZERO(&core);
    CPU_SET(4, &core);
    sched_setaffinity(0, sizeof(core), &core);

    std::ofstream csv(argv[1]);
    const uint64_t s_size = std::stod(argv[2]);  // stod also accepts 4e6
    const uint64_t r_size = std::stod(argv[3]);
    const uint64_t vector_size = std::stod(argv[4]);

    Database db(s_size, r_size);
    db.setJoinSelectivity(100);

    // R.key -> R.val, not measured: it is the same for fused and vectorized, only ROF would prefetch if it is large
    HashTable ht(2 * r_size);
    for (uint64_t i = 0; i < r_size; i++) ht.insert(db.r_keys[i], db.r_vals[i]);
    const uint64_t ht_bytes = ht.capacity() * 16;  // 8 bytes key + 8 bytes value

    print_size("S", db.s_bytes());
    print_size("R", db.r_bytes());
    print_size("hash table", ht_bytes);
    print_size("vector", vector_size * 8);

    PerfEvent perf;
    // not in PerfEvent's default counters (these codes are for Skylake-SP and Cascade Lake)
    const std::pair<const char*, uint64_t> raw_counters[] = {
        {"L2-miss", 0x1ff1},
        // OFFCORE_REQUESTS_OUTSTANDING.DEMAND_DATA_RD, MLP = ORO / ORO-cycles
        {"ORO", 0x0160},             // reads that are waiting for the L3 cache or memory, summed over all cycles
        {"ORO-cycles", 0x1000160},   // cycles in which at least one read is waiting
        // DTLB_LOAD_MISSES: reads that missed both TLB levels and need a page walk
        {"TLB-miss-started", 0x0108},   // page walks started, also those that are aborted later
        {"TLB-miss-finished", 0x0e08},  // page walks that found the page
        {"walk-cycles", 0x1001008},     // cycles in which at least one page walk is running
        // CYCLE_ACTIVITY: cycles in which nothing is executed while a read waits
        {"stall-L1-miss", 0x0c000ca3},  // for L2, L3 or memory
        {"stall-L3-miss", 0x060006a3},  // for memory only
    };
    for (auto& [name, code] : raw_counters) {
        perf.registerCounter(name, PERF_TYPE_RAW, code);
        perf.events.back().fd = syscall(__NR_perf_event_open, &perf.events.back().pe, 0, -1, -1, 0);
    }

    csv << "s_bytes,r_bytes,ht_bytes,vector_size,join_selectivity,variant,rep,ms";
    for (auto& event : perf.events) csv << ',' << event.name;
    csv << '\n';

    const std::pair<const char*, std::function<Tuple*()>> variants[] = {
        {"fused", [&] { return q2_fused(db, ht); }},
        {"vectorized", [&] { return q2_vectorized(db, ht, vector_size); }},
        {"rof", [&] { return q2_rof(db, ht, vector_size); }},
    };

    for (int i = 5; i < argc; i++) {
        const double selectivity = std::stod(argv[i]);
        db.setJoinSelectivity(selectivity);

        for (int rep = 0; rep < 5; rep++) {
            for (auto& [name, run] : variants) {
                perf.startCounters();
                Tuple* result = run();
                perf.stopCounters();
                delete result;

                csv << db.s_bytes() << ',' << db.r_bytes() << ',' << ht_bytes << ',' << vector_size << ','
                    << selectivity << ',' << name << ',' << rep << ',' << perf.getDuration() * 1e3;
                for (auto& event : perf.events) csv << ',' << event.readCounter() / s_size;  // per row of S
                csv << '\n';
            }
        }
    }
}
