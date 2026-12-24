#include "../database.hpp"
#include "simd.hpp"

#include <algorithm>
#include <memory>

// Same query, result layout and batches as vectorized.cpp, but every primitive
// processes 8 rows per instruction with AVX-512.
//
// The selection writes the positions of the qualifying rows into a selection
// vector `sel`, as in vectorized.cpp. Reading a table column through `sel` loads 8
// separate memory locations. The computed columns are written packed (the j-th
// qualifying row at position j), not at the position of the row in the batch: that
// would need scatter instructions, which are slower.
//
// CMakeLists.txt compiles this file twice: as q1_vectorized_simd_sel, which reads
// the columns with gather instructions, and with NO_GATHER as
// q1_vectorized_simd_sel_nogather, which uses ordinary loads. On CPUs with the
// microcode fix for Downfall (Gather Data Sampling), gather is the slower of the two.

using q1_simd::next_rows;

// The values of a table column for the qualifying rows j .. j + 7.
// (always_inline: gcc otherwise calls the NO_GATHER version as a function, which costs about 25%.)
#ifdef NO_GATHER
[[gnu::always_inline]] static inline __m512i load_selected(__mmask8 rows, const uint64_t* column, const uint32_t* sel, uint64_t j) {
    const uint32_t* p = sel + j;
    if (rows == 0xff) [[likely]]
        return _mm512_set_epi64(column[p[7]], column[p[6]], column[p[5]], column[p[4]],
                                column[p[3]], column[p[2]], column[p[1]], column[p[0]]);
    // the last rows of a batch
    alignas(64) uint64_t values[8] = {};
    for (int i = 0; i < _mm_popcnt_u32(rows); i++) values[i] = column[p[i]];
    return _mm512_load_si512(values);
}
#else
[[gnu::always_inline]] static inline __m512i load_selected(__mmask8 rows, const uint64_t* column, const uint32_t* sel, uint64_t j) {
    const __m256i positions = _mm256_maskz_loadu_epi32(rows, sel + j);
    return _mm512_mask_i32gather_epi64(_mm512_setzero_si512(), rows, positions, column, 8);
}
#endif

// ---- selection ----

static uint64_t sel_le(uint32_t* sel, const uint64_t* val, uint64_t condition, uint64_t len) {
    __m256i positions = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    uint64_t m = 0;
    for (uint64_t i = 0; i < len; i += 8) {
        const __mmask8 rows = next_rows(len - i);
        const __m512i v = _mm512_maskz_loadu_epi64(rows, val + i);
        const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, v, _mm512_set1_epi64(condition));
        _mm256_mask_compressstoreu_epi32(sel + m, pass, positions);
        positions = _mm256_add_epi32(positions, _mm256_set1_epi32(8));
        m += _mm_popcnt_u32(pass);
    }
    return m;
}

// ---- projection ----

static void map_grp(uint64_t* grp, const uint64_t* key, const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = load_selected(rows, key, sel, j);
        _mm512_mask_storeu_epi64(grp + j, rows, q1_simd::grp(k));
    }
}

static void map_disc_price(uint64_t* disc_price, const uint64_t* val, const uint64_t* key, const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = load_selected(rows, key, sel, j);
        const __m512i v = load_selected(rows, val, sel, j);
        _mm512_mask_storeu_epi64(disc_price + j, rows, q1_simd::disc_price(v, k));
    }
}

static void map_charge(uint64_t* charge, const uint64_t* disc_price, const uint64_t* key, const uint32_t* sel, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i k = load_selected(rows, key, sel, j);
        const __m512i p = _mm512_maskz_loadu_epi64(rows, disc_price + j);
        _mm512_mask_storeu_epi64(charge + j, rows, q1_simd::charge(p, k));
    }
}


// vector_size: number of rows per batch, at least 1
Tuple* q1_vectorized_simd_sel(const Database& db, uint64_t condition, uint64_t vector_size) {
    const uint64_t n = db.s_keys.size();
    vector_size = std::min(vector_size, n);

    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto grp = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto disc_price = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto charge = std::make_unique_for_overwrite<uint64_t[]>(vector_size);

    uint64_t count[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_val[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_disc_price[q1_simd::NUM_GROUPS] = {};
    uint64_t sum_charge[q1_simd::NUM_GROUPS] = {};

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
        const auto packed = [](const uint64_t* column) {
            return [column](__mmask8 rows, uint64_t j) { return _mm512_maskz_loadu_epi64(rows, column + j); };
        };
        q1_simd::aggr_count(count, grp.get(), m);
        q1_simd::aggr_sum(sum_val, [&](__mmask8 rows, uint64_t j) { return load_selected(rows, val, sel.get(), j); }, grp.get(), m);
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
