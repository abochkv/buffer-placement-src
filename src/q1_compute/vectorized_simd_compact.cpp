#include "../database.hpp"
#include "simd.hpp"

#include <algorithm>
#include <memory>

// Same query, result layout and batches as vectorized.cpp, but every primitive
// processes 8 rows per instruction with AVX-512.
//
// There is no selection vector: instead of the positions of the qualifying rows,
// the selection writes their keys and values, packed together without gaps. All
// later primitives then read and write consecutive memory. vectorized_simd_sel.cpp
// is the same with a selection vector.

using q1_simd::next_rows;

// ---- selection ----

static uint64_t sel_le(uint64_t* key_out, uint64_t* val_out, const uint64_t* key, const uint64_t* val,
                       uint64_t condition, uint64_t len) {
    uint64_t m = 0;
    for (uint64_t i = 0; i < len; i += 8) {
        const __mmask8 rows = next_rows(len - i);
        const __m512i v = _mm512_maskz_loadu_epi64(rows, val + i);
        const __m512i k = _mm512_maskz_loadu_epi64(rows, key + i);
        const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, v, _mm512_set1_epi64(condition));
        _mm512_mask_compressstoreu_epi64(val_out + m, pass, v);
        _mm512_mask_compressstoreu_epi64(key_out + m, pass, k);
        m += _mm_popcnt_u32(pass);
    }
    return m;
}

// ---- projection ----

static void map_grp(uint64_t* grp, const uint64_t* key, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = _mm512_maskz_loadu_epi64(rows, key + j);
        _mm512_mask_storeu_epi64(grp + j, rows, q1_simd::grp(k));
    }
}

static void map_disc_price(uint64_t* disc_price, const uint64_t* val, const uint64_t* key, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = _mm512_maskz_loadu_epi64(rows, key + j);
        const __m512i v = _mm512_maskz_loadu_epi64(rows, val + j);
        _mm512_mask_storeu_epi64(disc_price + j, rows, q1_simd::disc_price(v, k));
    }
}

static void map_charge(uint64_t* charge, const uint64_t* disc_price, const uint64_t* key, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = _mm512_maskz_loadu_epi64(rows, key + j);
        const __m512i p = _mm512_maskz_loadu_epi64(rows, disc_price + j);
        _mm512_mask_storeu_epi64(charge + j, rows, q1_simd::charge(p, k));
    }
}


// vector_size: number of rows per batch, at least 1
Tuple* q1_vectorized_simd_compact(const Database& db, uint64_t condition, uint64_t vector_size) {
    const uint64_t n = db.s_keys.size();
    vector_size = std::min(vector_size, n);

    // The buffers between the operators, reused for every batch.
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto grp = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto disc_price = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto charge = std::make_unique_for_overwrite<uint64_t[]>(vector_size);

    uint64_t count[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_val[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_disc_price[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_charge[q1_simd::NUM_GROUPS] = {};

    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t len = std::min(vector_size, n - start);

        // scan + selection
        const uint64_t m = sel_le(key.get(), val.get(), &db.s_keys[start], &db.s_vals[start], condition, len);

        // projection
        map_grp(grp.get(), key.get(), m);
        map_disc_price(disc_price.get(), val.get(), key.get(), m);
        map_charge(charge.get(), disc_price.get(), key.get(), m);

        // aggregation
        const auto packed = [](const uint64_t* column) {
            return [column](__mmask8 rows, uint64_t j) { return _mm512_maskz_loadu_epi64(rows, column + j); };
        };
        q1_simd::aggr_count(count, grp.get(), m);
        q1_simd::aggr_sum(sum_val, packed(val.get()), grp.get(), m);
        q1_simd::aggr_sum(sum_disc_price, packed(disc_price.get()), grp.get(), m);
        q1_simd::aggr_sum(sum_charge, packed(charge.get()), grp.get(), m);
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < q1_simd::NUM_GROUPS; g++) {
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
