#include "../database.hpp"
#include "../hashtable.hpp"

#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>

void build_no_prefetch(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals);
void build_prefetch(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals);

// Fills hash tables of 128 KiB to 512 MiB (4K to 16M rows) with and without prefetching, and saves the time per row to
// plots/hashtable_build.csv.
//
// Allocating the empty table is not measured. It takes the same time in both versions, but 8x longer from 32 MiB on,
// because malloc then gets new memory from the system for every table. That would look like an effect of the L3 cache.
int main() {
    cpu_set_t core;  // always run on core 4
    CPU_ZERO(&core);
    CPU_SET(4, &core);
    sched_setaffinity(0, sizeof(core), &core);

    std::ofstream csv(std::filesystem::path(__FILE__).parent_path() / "plots/hashtable_build.csv");
    csv << "ht_bytes,l2_bytes,l3_bytes,variant,rep,ns_per_row\n";

    const std::pair<const char*, decltype(&build_prefetch)> variants[] = {
        {"no_prefetch", build_no_prefetch},
        {"prefetch", build_prefetch},
    };
    for (uint64_t rows = 4 << 10; rows <= 16 << 20; rows *= 2) {
        const Database db(1, rows);  // only R is used
        for (int rep = 0; rep < 5; rep++) {
            for (auto& [name, build] : variants) {
                HashTable ht(2 * rows);
                const auto start = std::chrono::steady_clock::now();
                build(ht, db.r_keys, db.r_vals);
                const std::chrono::duration<double, std::nano> time = std::chrono::steady_clock::now() - start;

                csv << ht.capacity() * 16 << ',' << sysconf(_SC_LEVEL2_CACHE_SIZE) << ','
                    << sysconf(_SC_LEVEL3_CACHE_SIZE) << ',' << name << ',' << rep << ',' << time.count() / rows
                    << '\n';
            }
        }
    }
}
