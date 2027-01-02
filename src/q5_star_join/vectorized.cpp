#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>

#include <algorithm>
#include <memory>

// Same query, pipelines and result layout as fused.cpp, but executed vector-at-a-time, with a buffer between all
// operators. The joins are the ones from q4_star_join.
//
// Placement (- fused, B buffer): -|-|-|-|-|-|-|-|-BBBBBBBB
//   P1 to P8: as in fused.cpp
//   P9: S - probe HT_1 B probe HT_2 B ... B probe HT_8 B sum
//
// There is no buffer directly after the scans: without a filter, a batch is just a piece of the columns.
//
// The joins don't move any rows. They only remove the positions of the rows without a partner from the selection
// vector `sel`, and r1_val[i] to r8_val[i] belong to row i of the batch.

// Looks up fkey[i] for the m rows i in sel. Keeps the rows with a partner in sel, writes the values of their partners
// to val[i] and returns the number of rows left.
//
// The lookup is the one from q2_join: the whole batch step by step and without an `if`. pos, key and todo are its
// buffers, pos[j] and key[j] belong to row sel[j].
static uint64_t join(uint32_t* sel, uint64_t m, uint64_t* val, uint64_t* pos, uint64_t* key, uint32_t* todo,
                     const HashTable& ht, const uint64_t* fkey) {
    for (uint64_t j = 0; j < m; j++) pos[j] = ht.slotOf(fkey[sel[j]]);

    // the random reads, alone in this loop so that the CPU can overlap many of them
    for (uint64_t j = 0; j < m; j++) key[j] = ht.keyAt(pos[j]);

    // todo: rows whose slot holds another key, they have to look at the next slot
    uint64_t k = 0;
    for (uint64_t j = 0; j < m; j++) {
        todo[k] = j;
        k += (key[j] != fkey[sel[j]]) & (key[j] != 0);
    }
    while (k > 0) {
        for (uint64_t t = 0; t < k; t++) {
            const uint32_t j = todo[t];
            pos[j] = ht.nextSlot(pos[j]);
            key[j] = ht.keyAt(pos[j]);
        }
        uint64_t rest = 0;
        for (uint64_t t = 0; t < k; t++) {
            const uint32_t j = todo[t];
            todo[rest] = j;
            rest += (key[j] != fkey[sel[j]]) & (key[j] != 0);
        }
        k = rest;
    }

    // Now key[j] is either the key of row sel[j] (partner found) or 0 (no partner).
    uint64_t left = 0;
    for (uint64_t j = 0; j < m; j++) {
        const uint32_t i = sel[j];
        sel[left] = i;
        val[i] = ht.valueAt(pos[j]);
        left += key[j] == fkey[i];
    }
    return left;
}

// vector_size: number of rows per batch
Tuple* q5_vectorized(const Database& db, uint64_t vector_size, PerfEvent* perf) {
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

    // P9: S - probe HT_1 B probe HT_2 B ... B probe HT_8 B sum
    perf[8].startCounters();
    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto r1_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r2_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r3_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r4_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r5_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r6_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r7_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r8_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    uint64_t count = 0, sum = 0;
    const uint64_t n = db.s_vals.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        uint64_t m = std::min(vector_size, n - start);
        for (uint64_t i = 0; i < m; i++) sel[i] = i;  // the first join looks up all rows

        m = join(sel.get(), m, r1_val.get(), pos.get(), key.get(), todo.get(), ht_1, &db.s_dim_fkeys[0][start]);
        m = join(sel.get(), m, r2_val.get(), pos.get(), key.get(), todo.get(), ht_2, &db.s_dim_fkeys[1][start]);
        m = join(sel.get(), m, r3_val.get(), pos.get(), key.get(), todo.get(), ht_3, &db.s_dim_fkeys[2][start]);
        m = join(sel.get(), m, r4_val.get(), pos.get(), key.get(), todo.get(), ht_4, &db.s_dim_fkeys[3][start]);
        m = join(sel.get(), m, r5_val.get(), pos.get(), key.get(), todo.get(), ht_5, &db.s_dim_fkeys[4][start]);
        m = join(sel.get(), m, r6_val.get(), pos.get(), key.get(), todo.get(), ht_6, &db.s_dim_fkeys[5][start]);
        m = join(sel.get(), m, r7_val.get(), pos.get(), key.get(), todo.get(), ht_7, &db.s_dim_fkeys[6][start]);
        m = join(sel.get(), m, r8_val.get(), pos.get(), key.get(), todo.get(), ht_8, &db.s_dim_fkeys[7][start]);

        count += m;
        for (uint64_t j = 0; j < m; j++) {
            const uint32_t i = sel[j];
            sum += db.s_vals[start + i] + r1_val[i] + r2_val[i] + r3_val[i] + r4_val[i] + r5_val[i] + r6_val[i] +
                   r7_val[i] + r8_val[i];
        }
    }
    perf[8].stopCounters();

    return new Tuple({count, sum});
}
