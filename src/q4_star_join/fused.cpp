#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>

// Star join with 4 joins, no filters and no groups, without buffers:
//
//   SELECT count(*), sum(S.val + R1.val + R2.val + R3.val + R4.val)
//   FROM S JOIN R1 ON S.r1_fkey = R1.key
//          JOIN R2 ON S.r2_fkey = R2.key
//          JOIN R3 ON S.r3_fkey = R3.key
//          JOIN R4 ON S.r4_fkey = R4.key
//
// Every join has its own foreign key column in S, and only a part of these keys has a partner. The columns are
// independent of each other, so if 50% have a partner, 50% of the rows are left after the first join, then 25%,
// 12.5% and 6.25%.
//
// Placement (- fused, B buffer): -|-|-|-|-----
//   P1: R1 -> build HT_1
//   P2: R2 -> build HT_2
//   P3: R3 -> build HT_3
//   P4: R4 -> build HT_4
//   P5: S - probe HT_1 - probe HT_2 - probe HT_3 - probe HT_4 - sum
//
// perf: one PerfEvent per pipeline, perf[0] measures P1
//
// Result layout: [count, sum]
// The caller owns the returned Tuple.
Tuple* q4_fused(const Database& db, PerfEvent* perf) {
    // P1: R1 -> build HT_1
    perf[0].startCounters();
    HashTable ht_1(2 * db.dim_keys[0].size());
    for (uint64_t i = 0; i < db.dim_keys[0].size(); i++) ht_1.insert(db.dim_keys[0][i], db.dim_vals[0][i]);
    perf[0].stopCounters();

    // P2: R2 -> build HT_2
    perf[1].startCounters();
    HashTable ht_2(2 * db.dim_keys[1].size());
    for (uint64_t i = 0; i < db.dim_keys[1].size(); i++) ht_2.insert(db.dim_keys[1][i], db.dim_vals[1][i]);
    perf[1].stopCounters();

    // P3: R3 -> build HT_3
    perf[2].startCounters();
    HashTable ht_3(2 * db.dim_keys[2].size());
    for (uint64_t i = 0; i < db.dim_keys[2].size(); i++) ht_3.insert(db.dim_keys[2][i], db.dim_vals[2][i]);
    perf[2].stopCounters();

    // P4: R4 -> build HT_4
    perf[3].startCounters();
    HashTable ht_4(2 * db.dim_keys[3].size());
    for (uint64_t i = 0; i < db.dim_keys[3].size(); i++) ht_4.insert(db.dim_keys[3][i], db.dim_vals[3][i]);
    perf[3].stopCounters();

    // P5: S - probe HT_1 - probe HT_2 - probe HT_3 - probe HT_4 - sum
    perf[4].startCounters();
    uint64_t count = 0, sum = 0;
    const uint64_t n = db.s_vals.size();
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t* r1_val = ht_1.find(db.s_dim_fkeys[0][i]);
        if (!r1_val) continue;
        const uint64_t* r2_val = ht_2.find(db.s_dim_fkeys[1][i]);
        if (!r2_val) continue;
        const uint64_t* r3_val = ht_3.find(db.s_dim_fkeys[2][i]);
        if (!r3_val) continue;
        const uint64_t* r4_val = ht_4.find(db.s_dim_fkeys[3][i]);
        if (!r4_val) continue;
        count++;
        sum += db.s_vals[i] + *r1_val + *r2_val + *r3_val + *r4_val;
    }
    perf[4].stopCounters();

    return new Tuple({count, sum});
}
