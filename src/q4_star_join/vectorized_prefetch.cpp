#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>

#include <algorithm>
#include <memory>

// Same query, pipelines and result layout as fused.cpp, with the buffers of vectorized.cpp, but with prefetching.
//
// Placement (- fused, B buffer, P buffer with group prefetching): P|P|P|P|PPPPB
//   P1: R1 P build HT_1, P2 to P4 are the same for R2 to R4
//   P5: S P probe HT_1 P probe HT_2 P probe HT_3 P probe HT_4 B sum
//
// As in vectorized.cpp, every join takes the rows that are left of the batch, and the joins don't move any rows. They
// only remove the positions of the rows without a partner from the selection vector `sel`, and r1_val[i] to r4_val[i]
// belong to row i of the batch.

static constexpr uint64_t GROUP_SIZE = 16;  // rows per prefetching group, as in the ROF paper

// R P build HT: prefetches the slots of 16 rows, then inserts them.
static void build(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals) {
    for (uint64_t group = 0; group < keys.size(); group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, keys.size());
        for (uint64_t i = group; i < group_end; i++) __builtin_prefetch(ht.home(keys[i]));
        for (uint64_t i = group; i < group_end; i++) ht.insert(keys[i], vals[i]);
    }
}

// Looks up fkey[i] for the m rows i in sel. Keeps the rows with a partner in sel, writes the values of their partners
// to val[i] and returns the number of rows left.
//
// This is the join from vectorized.cpp, but it does the random reads in groups: prefetch the slots of 16 rows, then
// read them. pos, key and todo are its buffers, pos[j] and key[j] belong to row sel[j].
static uint64_t join(uint32_t* sel, uint64_t m, uint64_t* val, uint64_t* pos, uint64_t* key, uint32_t* todo,
                     const HashTable& ht, const uint64_t* fkey) {
    for (uint64_t group = 0; group < m; group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, m);
        for (uint64_t j = group; j < group_end; j++) {
            // in this order, so that the compiler computes the hash only once
            __builtin_prefetch(ht.home(fkey[sel[j]]));
            pos[j] = ht.slotOf(fkey[sel[j]]);
        }
        for (uint64_t j = group; j < group_end; j++) key[j] = ht.keyAt(pos[j]);
    }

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
Tuple* q4_vectorized_prefetch(const Database& db, uint64_t vector_size, PerfEvent* perf) {
    // P1: R1 P build HT_1
    perf[0].startCounters();
    HashTable ht_1(2 * db.dim_keys[0].size());
    build(ht_1, db.dim_keys[0], db.dim_vals[0]);
    perf[0].stopCounters();

    // P2: R2 P build HT_2
    perf[1].startCounters();
    HashTable ht_2(2 * db.dim_keys[1].size());
    build(ht_2, db.dim_keys[1], db.dim_vals[1]);
    perf[1].stopCounters();

    // P3: R3 P build HT_3
    perf[2].startCounters();
    HashTable ht_3(2 * db.dim_keys[2].size());
    build(ht_3, db.dim_keys[2], db.dim_vals[2]);
    perf[2].stopCounters();

    // P4: R4 P build HT_4
    perf[3].startCounters();
    HashTable ht_4(2 * db.dim_keys[3].size());
    build(ht_4, db.dim_keys[3], db.dim_vals[3]);
    perf[3].stopCounters();

    // P5: S P probe HT_1 P probe HT_2 P probe HT_3 P probe HT_4 B sum
    perf[4].startCounters();
    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto r1_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r2_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r3_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto r4_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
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

        count += m;
        for (uint64_t j = 0; j < m; j++) {
            const uint32_t i = sel[j];
            sum += db.s_vals[start + i] + r1_val[i] + r2_val[i] + r3_val[i] + r4_val[i];
        }
    }
    perf[4].stopCounters();

    return new Tuple({count, sum});
}
