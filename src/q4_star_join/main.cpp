#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>
#include <sched.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>

Tuple* q4_fused(const Database& db, PerfEvent* perf);
Tuple* q4_fused_parallel_lookups(const Database& db, PerfEvent* perf);
Tuple* q4_vectorized(const Database& db, uint64_t vector_size, PerfEvent* perf);
Tuple* q4_vectorized_prefetch(const Database& db, uint64_t vector_size, PerfEvent* perf);
Tuple* q4_rof_no_prefetch(const Database& db, uint64_t vector_size, PerfEvent* perf);
Tuple* q4_rof(const Database& db, uint64_t vector_size, PerfEvent* perf);

// prints a size in the largest unit that fits
void print_size(const std::string& name, double bytes) {
    const char* units[] = {"B", "KiB", "MiB", "GiB"};
    int unit = 0;
    for (; bytes >= 1024 && unit < 3; unit++) bytes /= 1024;
    std::cout << name << ": " << bytes << " " << units[unit] << "\n";
}

// A new file in plots/ with the parameters in its name, for example q4_star_join_s4M_r128K_v1024_sel1-50-100.csv.
// Different sizes or selectivities are listed for all four joins. Repeated runs get _run2, _run3 and so on at the end.
std::string csv_path(uint64_t s_size, const uint64_t* dim_sizes, uint64_t vector_size,
                     const std::vector<std::string>* selectivities) {
    auto rows = [](uint64_t n) {  // 131072 as 128K, 4194304 as 4M
        if (n % (1 << 20) == 0) return std::to_string(n >> 20) + "M";
        if (n % (1 << 10) == 0) return std::to_string(n >> 10) + "K";
        return std::to_string(n);
    };
    auto joins = [](const std::string* v) {
        return v[0] == v[1] && v[1] == v[2] && v[2] == v[3] ? v[0] : v[0] + "_" + v[1] + "_" + v[2] + "_" + v[3];
    };
    std::string sizes[4], percents[4];
    for (int d = 0; d < 4; d++) {
        sizes[d] = rows(dim_sizes[d]);
        for (auto& value : selectivities[d]) percents[d] += (percents[d].empty() ? "" : "-") + value;
    }
    std::string name = "q4_star_join_s" + rows(s_size) + "_r" + joins(sizes) + "_v" + std::to_string(vector_size) +
                       "_sel" + joins(percents);
    name = std::filesystem::path(__FILE__).parent_path() / "plots" / name.substr(0, 200);  // at most 255 are allowed
    std::string path = name + ".csv";
    for (int run = 2; std::filesystem::exists(path); run++) path = name + "_run" + std::to_string(run) + ".csv";
    return path;
}

// q4_star_join --s-rows <n> --r1-rows <n> --r2-rows <n> --r3-rows <n> --r4-rows <n> --vector-size <rows>
//              --selectivities <rows passing each join in percent>...
// --r1-selectivities to --r4-selectivities set the numbers of a single join instead. The first numbers of all joins are
// measured together, then the second ones and so on. A join with only one number always has the same selectivity.
int main(int argc, char** argv) {
    cpu_set_t core;  // always run on core 4
    CPU_ZERO(&core);
    CPU_SET(4, &core);
    sched_setaffinity(0, sizeof(core), &core);

    std::map<std::string, std::vector<std::string>> args;  // the values after each --name
    std::string option;
    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-') option = argv[i];
        else args[option].push_back(argv[i]);
    }
    const uint64_t s_size = std::stod(args.at("--s-rows")[0]);  // stod also accepts 4e6
    uint64_t dim_sizes[4];
    for (int d = 0; d < 4; d++) dim_sizes[d] = std::stod(args.at("--r" + std::to_string(d + 1) + "-rows")[0]);
    const uint64_t vector_size = std::stod(args.at("--vector-size")[0]);
    std::vector<std::string> selectivities[4];
    size_t measurements = 0;
    for (int d = 0; d < 4; d++) {
        const std::string own = "--r" + std::to_string(d + 1) + "-selectivities";
        selectivities[d] = args.at(args.count(own) ? own : "--selectivities");
        measurements = std::max(measurements, selectivities[d].size());
    }

    Database db(s_size, 1);  // this query does not use R
    db.addStarDimensions(dim_sizes);

    // the same capacities as in the queries, 8 bytes key + 8 bytes value
    uint64_t ht_bytes[4];
    for (int d = 0; d < 4; d++) ht_bytes[d] = HashTable(2 * dim_sizes[d]).capacity() * 16;

    print_size("S", db.s_bytes());
    for (int d = 0; d < 4; d++) print_size("R" + std::to_string(d + 1), db.dim_bytes(d));
    for (int d = 0; d < 4; d++) print_size("hash table R" + std::to_string(d + 1), ht_bytes[d]);
    print_size("vector", vector_size * 8);

    const char* pipelines[] = {"build_1", "build_2", "build_3", "build_4", "probe"};  // P1 to P5
    // One per pipeline, started and stopped inside of the queries. The CPU can only count a few events at a time, the
    // rest is extrapolated. So for pipelines that take only a few ms, the counters are rough or nan.
    PerfEvent perf[5];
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
    for (auto& pipeline : perf) {
        for (auto& [name, code] : raw_counters) {
            pipeline.registerCounter(name, PERF_TYPE_RAW, code);
            pipeline.events.back().fd = syscall(__NR_perf_event_open, &pipeline.events.back().pe, 0, -1, -1, 0);
        }
    }

    std::ostringstream csv;
    csv << "s_bytes,r1_bytes,r2_bytes,r3_bytes,r4_bytes,ht_1_bytes,ht_2_bytes,ht_3_bytes,ht_4_bytes,vector_size,"
           "r1_selectivity,r2_selectivity,r3_selectivity,r4_selectivity,variant,pipeline,rep,ms";
    for (auto& event : perf[0].events) csv << ',' << event.name;
    csv << '\n';

    const std::pair<const char*, std::function<Tuple*()>> variants[] = {
        {"fused", [&] { return q4_fused(db, perf); }},
        {"fused_parallel_lookups", [&] { return q4_fused_parallel_lookups(db, perf); }},
        {"vectorized", [&] { return q4_vectorized(db, vector_size, perf); }},
        {"vectorized_prefetch", [&] { return q4_vectorized_prefetch(db, vector_size, perf); }},
        {"rof_no_prefetch", [&] { return q4_rof_no_prefetch(db, vector_size, perf); }},
        {"rof", [&] { return q4_rof(db, vector_size, perf); }},
    };

    for (size_t i = 0; i < measurements; i++) {
        double percent[4];
        for (int d = 0; d < 4; d++) percent[d] = std::stod(selectivities[d][i % selectivities[d].size()]);
        db.setStarSelectivity(percent);

        for (int rep = 0; rep < 5; rep++) {
            for (auto& [name, run] : variants) {
                Tuple* result = run();
                delete result;

                for (int p = 0; p < 5; p++) {
                    csv << db.s_bytes();
                    for (int d = 0; d < 4; d++) csv << ',' << db.dim_bytes(d);
                    for (int d = 0; d < 4; d++) csv << ',' << ht_bytes[d];
                    csv << ',' << vector_size;
                    for (int d = 0; d < 4; d++) csv << ',' << percent[d];
                    csv << ',' << name << ',' << pipelines[p] << ',' << rep << ',' << perf[p].getDuration() * 1e3;
                    // per row of the table that the pipeline scans
                    for (auto& event : perf[p].events)
                        csv << ',' << event.readCounter() / (p < 4 ? dim_sizes[p] : s_size);
                    csv << '\n';
                }
            }
        }
    }

    const std::string path = csv_path(s_size, dim_sizes, vector_size, selectivities);
    std::ofstream(path) << csv.str();
    std::cout << "saved to " << path << "\n";
}
