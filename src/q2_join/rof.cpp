#include "../database.hpp"
#include "../hashtable.hpp"

#include <unistd.h>

#include <algorithm>
#include <memory>

Tuple* q2_fused(const Database& db, const HashTable& ht);

// Same query and result layout as fused.cpp, with the buffers that the rules of ROF (Relaxed Operator Fusion) place.
//
// Placement (- fused, P group prefetching): P- if the hash table is larger than the L3 cache, else --
//   S P probe HT - group by
//
// ROF places a buffer after a scan whose filter can use SIMD, and prefetching in front of a hash table that is larger
// than the L3 cache. This query has no filter, so with a smaller hash table there are no buffers, as in fused.cpp.

static constexpr uint64_t GROUP_SIZE = 16;  // rows per prefetching group, as in the ROF paper

// Looks up all rows of the batch. Afterwards, key[i] is either the key of row i (partner found, in slot pos[i]) or 0
// (no partner).
//
// This is the lookup from vectorized.cpp (the whole batch step by step and without an `if`), but the first read of each
// row is done in groups: prefetch the slots of 16 rows, then read them. todo is its buffer.
static void lookup(uint64_t* pos, uint64_t* key, uint32_t* todo, const HashTable& ht, const uint64_t* fkey,
                   uint64_t len) {
    for (uint64_t group = 0; group < len; group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, len);
        for (uint64_t i = group; i < group_end; i++) {
            // in this order, so that the compiler computes the hash only once
            __builtin_prefetch(ht.home(fkey[i]));
            pos[i] = ht.slotOf(fkey[i]);
        }
        for (uint64_t i = group; i < group_end; i++) key[i] = ht.keyAt(pos[i]);
    }

    // todo: rows whose slot holds another key, they have to look at the next slot
    uint64_t k = 0;
    for (uint64_t i = 0; i < len; i++) {
        todo[k] = i;
        k += (key[i] != fkey[i]) & (key[i] != 0);
    }
    while (k > 0) {
        for (uint64_t j = 0; j < k; j++) {
            const uint32_t i = todo[j];
            pos[i] = ht.nextSlot(pos[i]);
            key[i] = ht.keyAt(pos[i]);
        }
        uint64_t rest = 0;
        for (uint64_t j = 0; j < k; j++) {
            const uint32_t i = todo[j];
            todo[rest] = i;
            rest += (key[i] != fkey[i]) & (key[i] != 0);
        }
        k = rest;
    }
}

// vector_size: number of rows per batch
Tuple* q2_rof(const Database& db, const HashTable& ht, uint64_t vector_size) {
    const uint64_t l3_size = sysconf(_SC_LEVEL3_CACHE_SIZE);
    if (ht.capacity() * 16 <= l3_size) return q2_fused(db, ht);  // 8 bytes key + 8 bytes value

    constexpr uint64_t NUM_GROUPS = 4;

    struct Agg {
        uint64_t count = 0;
        uint64_t sum_val = 0;
    };
    Agg aggs[NUM_GROUPS];

    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    const uint64_t n = db.s_fkeys.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t len = std::min(vector_size, n - start);
        lookup(pos.get(), key.get(), todo.get(), ht, &db.s_fkeys[start], len);

        for (uint64_t i = 0; i < len; i++) {
            if (key[i] == 0) continue;  // no partner in R

            Agg& a = aggs[ht.valueAt(pos[i]) % NUM_GROUPS];  // group by
            a.count++;
            a.sum_val += db.s_vals[start + i];
        }
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        if (aggs[g].count == 0) continue;
        out.push_back(g);
        out.push_back(aggs[g].count);
        out.push_back(aggs[g].sum_val);
    }
    return new Tuple(std::move(out));
}
