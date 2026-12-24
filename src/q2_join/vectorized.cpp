#include "../database.hpp"
#include "../hashtable.hpp"

#include <algorithm>
#include <memory>

// Same query and same result layout as fused.cpp, but executed vector-at-a-time: every
// primitive is one simple loop over a batch of rows and writes its result into a buffer
// for the next primitive.
//
// The join writes the positions of the rows with a partner into the selection vector
// `sel`, and the values it found in R into `r_val`, packed: r_val[j] belongs to row sel[j].

static constexpr uint64_t NUM_GROUPS = 4;

// Looks up all rows of the batch in small steps instead of row by row. pos, key and todo are its buffers.
// Returns the number of rows with a partner.
//
// There is no `if`, because it would be mispredicted about once per row: `k += condition` always
// writes the row, but only moves on to the next position if the condition is true.
//
// The idea (look up the whole batch step by step, with a list of the rows that aren't done yet) comes from
// "Vectorization vs. Compilation in Query Execution" (Sompolski, Zukowski, Boncz, 2011). Changed here: open
// addressing instead of chaining, no `if`, and the first random read has its own loop.
static uint64_t join(uint32_t* sel, uint64_t* r_val, uint64_t* pos, uint64_t* key, uint32_t* todo,
                     const HashTable& ht, const uint64_t* fkey, uint64_t len) {
    for (uint64_t i = 0; i < len; i++) pos[i] = ht.slotOf(fkey[i]);

    // The random reads. They are alone in this loop, so that the CPU can overlap many of them. Don't merge it with
    // the next loop: k would depend on a value that is still on its way from memory (4x slower with 4 KiB pages).
    for (uint64_t i = 0; i < len; i++) key[i] = ht.keyAt(pos[i]);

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

    // Now key[i] is either the key of row i (partner found) or 0 (no partner).
    uint64_t m = 0;
    for (uint64_t i = 0; i < len; i++) {
        sel[m] = i;
        r_val[m] = ht.valueAt(pos[i]);
        m += key[i] == fkey[i];
    }
    return m;
}

static void map_grp(uint64_t* grp, const uint64_t* r_val, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) grp[j] = r_val[j] % NUM_GROUPS;
}

static void aggr_count(uint64_t* count, const uint64_t* grp, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) count[grp[j]]++;
}

static void aggr_sum(uint64_t* sum, const uint64_t* val, const uint32_t* sel, const uint64_t* grp, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) sum[grp[j]] += val[sel[j]];
}

// vector_size: number of rows per batch, at least 1
Tuple* q2_vectorized(const Database& db, const HashTable& ht, uint64_t vector_size) {
    const uint64_t n = db.s_fkeys.size();
    vector_size = std::min(vector_size, n);

    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto r_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto grp = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    uint64_t count[NUM_GROUPS] = {};
    uint64_t sum_val[NUM_GROUPS] = {};

    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t len = std::min(vector_size, n - start);

        const uint64_t m = join(sel.get(), r_val.get(), pos.get(), key.get(), todo.get(), ht, &db.s_fkeys[start], len);
        map_grp(grp.get(), r_val.get(), m);
        aggr_count(count, grp.get(), m);
        aggr_sum(sum_val, &db.s_vals[start], sel.get(), grp.get(), m);
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        if (count[g] == 0) continue;
        out.push_back(g);
        out.push_back(count[g]);
        out.push_back(sum_val[g]);
    }
    return new Tuple(std::move(out));
}
