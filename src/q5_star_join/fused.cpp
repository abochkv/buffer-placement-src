#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>

// Star join with 8 joins, no filters and no groups, without buffers. This is q4_star_join with four more joins:
//
//   SELECT count(*), sum(S.val + R1.val + R2.val + R3.val + R4.val + R5.val + R6.val + R7.val + R8.val)
//   FROM S JOIN R1 ON S.r1_fkey = R1.key
//          JOIN R2 ON S.r2_fkey = R2.key
//          JOIN R3 ON S.r3_fkey = R3.key
//          JOIN R4 ON S.r4_fkey = R4.key
//          JOIN R5 ON S.r5_fkey = R5.key
//          JOIN R6 ON S.r6_fkey = R6.key
//          JOIN R7 ON S.r7_fkey = R7.key
//          JOIN R8 ON S.r8_fkey = R8.key
//
// Every join has its own foreign key column in S, and only a part of these keys has a partner. The columns are
// independent of each other, so if 50% have a partner, 50% of the rows are left after the first join, then 25%, 12.5%
// and so on, and 0.4% after the last one.
//
// Placement (- fused, B buffer): -|-|-|-|-|-|-|-|---------
//   P1: R1 -> build HT_1, P2 to P8 are the same for R2 to R8
//   P9: S - probe HT_1 - probe HT_2 - ... - probe HT_8 - sum
//
// perf: one PerfEvent per pipeline, perf[0] measures P1
//
// Result layout: [count, sum]
// The caller owns the returned Tuple.
Tuple* q5_fused(const Database& db, PerfEvent* perf) {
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

    // P5: R5 -> build HT_5
    perf[4].startCounters();
    HashTable ht_5(2 * db.dim_keys[4].size());
    for (uint64_t i = 0; i < db.dim_keys[4].size(); i++) ht_5.insert(db.dim_keys[4][i], db.dim_vals[4][i]);
    perf[4].stopCounters();

    // P6: R6 -> build HT_6
    perf[5].startCounters();
    HashTable ht_6(2 * db.dim_keys[5].size());
    for (uint64_t i = 0; i < db.dim_keys[5].size(); i++) ht_6.insert(db.dim_keys[5][i], db.dim_vals[5][i]);
    perf[5].stopCounters();

    // P7: R7 -> build HT_7
    perf[6].startCounters();
    HashTable ht_7(2 * db.dim_keys[6].size());
    for (uint64_t i = 0; i < db.dim_keys[6].size(); i++) ht_7.insert(db.dim_keys[6][i], db.dim_vals[6][i]);
    perf[6].stopCounters();

    // P8: R8 -> build HT_8
    perf[7].startCounters();
    HashTable ht_8(2 * db.dim_keys[7].size());
    for (uint64_t i = 0; i < db.dim_keys[7].size(); i++) ht_8.insert(db.dim_keys[7][i], db.dim_vals[7][i]);
    perf[7].stopCounters();

    // P9: S - probe HT_1 - probe HT_2 - ... - probe HT_8 - sum
    perf[8].startCounters();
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
        const uint64_t* r5_val = ht_5.find(db.s_dim_fkeys[4][i]);
        if (!r5_val) continue;
        const uint64_t* r6_val = ht_6.find(db.s_dim_fkeys[5][i]);
        if (!r6_val) continue;
        const uint64_t* r7_val = ht_7.find(db.s_dim_fkeys[6][i]);
        if (!r7_val) continue;
        const uint64_t* r8_val = ht_8.find(db.s_dim_fkeys[7][i]);
        if (!r8_val) continue;
        count++;
        sum += db.s_vals[i] + *r1_val + *r2_val + *r3_val + *r4_val + *r5_val + *r6_val + *r7_val + *r8_val;
    }
    perf[8].stopCounters();

    return new Tuple({count, sum});
}
