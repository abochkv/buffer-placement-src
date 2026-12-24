#include "../database.hpp"

#include <algorithm>
#include <memory>

// Same query and same result layout as fused.cpp, but executed vector-at-a-time
// as in MonetDB/X100: every primitive is one simple loop over a batch of rows and
// writes its result into a small, cache-resident vector for the next primitive.
//
// The selection does not copy rows. It writes the positions of the qualifying
// rows into a selection vector `sel`. All later primitives visit only those m
// positions and write their result at the same position as their input.

static constexpr uint64_t NUM_GROUPS = 4;

// ---- selection ----

// Branch-free: always write the position, advance only if the row qualifies.
static uint64_t sel_le(uint32_t* sel, const uint64_t* val, uint64_t condition, uint64_t len) {
    uint64_t m = 0;
    for (uint64_t i = 0; i < len; i++) {
        sel[m] = i;
        m += val[i] <= condition;
    }
    return m;
}

// ---- projection ----

static void map_grp(uint64_t* grp, const uint64_t* key, const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) {
        uint32_t i = sel[j];
        grp[i] = key[i] % NUM_GROUPS;
    }
}

static void map_disc_price(uint64_t* disc_price, const uint64_t* val, const uint64_t* key,
                           const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) {
        uint32_t i = sel[j];
        disc_price[i] = val[i] * (100 - key[i] % 10);
    }
}

static void map_charge(uint64_t* charge, const uint64_t* disc_price, const uint64_t* key,
                       const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) {
        uint32_t i = sel[j];
        charge[i] = disc_price[i] * (100 + (key[i] / 10) % 8);
    }
}

// ---- aggregation ----

static void aggr_count(uint64_t* count, const uint64_t* grp, const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) count[grp[sel[j]]]++;
}

static void aggr_sum(uint64_t* sum, const uint64_t* in, const uint64_t* grp,
                     const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j++) {
        uint32_t i = sel[j];
        sum[grp[i]] += in[i];
    }
}

// vector_size: number of rows per batch, at least 1
Tuple* q1_vectorized(const Database& db, uint64_t condition, uint64_t vector_size) {
    const uint64_t n = db.s_keys.size();
    vector_size = std::min(vector_size, n);

    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto grp = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto disc_price = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto charge = std::make_unique_for_overwrite<uint64_t[]>(vector_size);

    uint64_t count[NUM_GROUPS] = {};
    uint64_t sum_val[NUM_GROUPS] = {};
    uint64_t sum_disc_price[NUM_GROUPS] = {};
    uint64_t sum_charge[NUM_GROUPS] = {};

    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t len = std::min(vector_size, n - start);

        // scan: point into the columns, no copy
        const uint64_t* key = db.s_keys.data() + start;
        const uint64_t* val = db.s_vals.data() + start;

        // selection
        const uint64_t m = sel_le(sel.get(), val, condition, len);

        // projection
        map_grp(grp.get(), key, sel.get(), m);
        map_disc_price(disc_price.get(), val, key, sel.get(), m);
        map_charge(charge.get(), disc_price.get(), key, sel.get(), m);

        // aggregation
        aggr_count(count, grp.get(), sel.get(), m);
        aggr_sum(sum_val, val, grp.get(), sel.get(), m);
        aggr_sum(sum_disc_price, disc_price.get(), grp.get(), sel.get(), m);
        aggr_sum(sum_charge, charge.get(), grp.get(), sel.get(), m);
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        if (count[g] == 0) continue;            // Q1 only outputs existing groups
        out.push_back(g);
        out.push_back(count[g]);
        out.push_back(sum_val[g]);
        out.push_back(sum_disc_price[g]);
        out.push_back(sum_charge[g]);
        out.push_back(sum_val[g] / count[g]);   // avg (integer division)
    }
    return new Tuple(std::move(out));
}
