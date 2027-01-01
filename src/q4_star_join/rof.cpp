#include "../database.hpp"
#include "../hashtable.hpp"

#include <PerfEvent.hpp>

#include <algorithm>
#include <memory>

// Same query, pipelines and result layout as fused.cpp, with the buffers that ROF (Relaxed Operator Fusion) places if
// all four hash tables are larger than the L3 cache: one with prefetching in front of every join. With smaller hash
// tables, ROF places no buffers at all, so it is the same as fused.cpp.
//
// Placement (- fused, P buffer with group prefetching): P|P|P|P|PPPP-
//   P1: R1 P build HT_1, P2 to P4 are the same for R2 to R4
//   P5: S P probe HT_1 P probe HT_2 P probe HT_3 P probe HT_4 - sum
//
// The differences to vectorized.cpp:
//   - The builds and the lookups prefetch.
//   - A join only starts when the buffer in front of it is full. So a buffer holds rows from several batches of S, and
//     every row takes its position in S and the values of its partners along.
//   - There is no buffer in front of the sum.
// vectorized_prefetch.cpp has only the first one, rof_no_prefetch.cpp only the other two.

static constexpr uint64_t GROUP_SIZE = 16;  // rows per prefetching group, as in the ROF paper

// A row in a buffer: its position in S and the values of its partners so far.
struct Row {
    uint32_t s_row;
    uint64_t r1_val, r2_val, r3_val;
};

// R P build HT: prefetches the slots of 16 rows, then inserts them.
static void build(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals) {
    for (uint64_t group = 0; group < keys.size(); group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, keys.size());
        for (uint64_t i = group; i < group_end; i++) __builtin_prefetch(ht.home(keys[i]));
        for (uint64_t i = group; i < group_end; i++) ht.insert(keys[i], vals[i]);
    }
}

// Looks up m keys. Afterwards, key[j] is either fkey[j] (partner found, in slot pos[j]) or 0 (no partner).
//
// This is the lookup from vectorized.cpp, but it does the random reads in groups: prefetch the slots of 16 rows, then
// read them. todo is its buffer.
static void lookup(uint64_t* pos, uint64_t* key, uint32_t* todo, const HashTable& ht, const uint64_t* fkey,
                   uint64_t m) {
    for (uint64_t group = 0; group < m; group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, m);
        for (uint64_t j = group; j < group_end; j++) {
            // in this order, so that the compiler computes the hash only once
            __builtin_prefetch(ht.home(fkey[j]));
            pos[j] = ht.slotOf(fkey[j]);
        }
        for (uint64_t j = group; j < group_end; j++) key[j] = ht.keyAt(pos[j]);
    }

    // todo: rows whose slot holds another key, they have to look at the next slot
    uint64_t k = 0;
    for (uint64_t j = 0; j < m; j++) {
        todo[k] = j;
        k += (key[j] != fkey[j]) & (key[j] != 0);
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
            rest += (key[j] != fkey[j]) & (key[j] != 0);
        }
        k = rest;
    }
}

// vector_size: number of rows per batch of S, and number of rows that fill a buffer
Tuple* q4_rof(const Database& db, uint64_t vector_size, PerfEvent* perf) {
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

    // P5: S P probe HT_1 P probe HT_2 P probe HT_3 P probe HT_4 - sum
    perf[4].startCounters();
    // The buffers in front of HT_2, HT_3 and HT_4, and the number of rows in them. A join takes the last vector_size
    // rows out of its buffer, the others stay. There is room for twice as many, because a join adds up to vector_size
    // rows to a buffer that isn't full yet.
    const auto buffer_2 = std::make_unique_for_overwrite<Row[]>(2 * vector_size);
    const auto buffer_3 = std::make_unique_for_overwrite<Row[]>(2 * vector_size);
    const auto buffer_4 = std::make_unique_for_overwrite<Row[]>(2 * vector_size);
    uint64_t size_2 = 0, size_3 = 0, size_4 = 0;
    // for the lookups, reused for every batch
    const auto fkey = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    uint64_t count = 0, sum = 0;
    const uint64_t n = db.s_vals.size();
    uint64_t start = 0;  // next row of S
    while (start < n || size_2 + size_3 + size_4 > 0) {
        // S P probe HT_1
        uint64_t m = std::min(vector_size, n - start);  // 0 after the end of S
        lookup(pos.get(), key.get(), todo.get(), ht_1, db.s_dim_fkeys[0].data() + start, m);
        for (uint64_t j = 0; j < m; j++) {
            buffer_2[size_2].s_row = start + j;
            buffer_2[size_2].r1_val = ht_1.valueAt(pos[j]);
            size_2 += key[j] != 0;  // without a partner, the next row overwrites this one
        }
        start += m;
        if (size_2 < vector_size && start < n) continue;  // first fill the buffer, except at the end of S

        // P probe HT_2
        m = std::min(vector_size, size_2);
        size_2 -= m;
        const Row* rows = &buffer_2[size_2];
        for (uint64_t j = 0; j < m; j++) fkey[j] = db.s_dim_fkeys[1][rows[j].s_row];
        lookup(pos.get(), key.get(), todo.get(), ht_2, fkey.get(), m);
        for (uint64_t j = 0; j < m; j++) {
            buffer_3[size_3] = rows[j];
            buffer_3[size_3].r2_val = ht_2.valueAt(pos[j]);
            size_3 += key[j] != 0;
        }
        if (size_3 < vector_size && start < n) continue;

        // P probe HT_3
        m = std::min(vector_size, size_3);
        size_3 -= m;
        rows = &buffer_3[size_3];
        for (uint64_t j = 0; j < m; j++) fkey[j] = db.s_dim_fkeys[2][rows[j].s_row];
        lookup(pos.get(), key.get(), todo.get(), ht_3, fkey.get(), m);
        for (uint64_t j = 0; j < m; j++) {
            buffer_4[size_4] = rows[j];
            buffer_4[size_4].r3_val = ht_3.valueAt(pos[j]);
            size_4 += key[j] != 0;
        }
        if (size_4 < vector_size && start < n) continue;

        // P probe HT_4 - sum
        m = std::min(vector_size, size_4);
        size_4 -= m;
        rows = &buffer_4[size_4];
        for (uint64_t j = 0; j < m; j++) fkey[j] = db.s_dim_fkeys[3][rows[j].s_row];
        lookup(pos.get(), key.get(), todo.get(), ht_4, fkey.get(), m);
        for (uint64_t j = 0; j < m; j++) {
            if (key[j] == 0) continue;  // no partner in R4
            const Row& row = rows[j];
            count++;
            sum += db.s_vals[row.s_row] + row.r1_val + row.r2_val + row.r3_val + ht_4.valueAt(pos[j]);
        }
    }
    perf[4].stopCounters();

    return new Tuple({count, sum});
}
