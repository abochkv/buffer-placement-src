#include "../database.hpp"
#include "simd.hpp"

#include <memory>

// Same query and result layout as fused.cpp, with the buffers that the rules of ROF (Relaxed Operator Fusion) place.
//
// Placement (- fused, B buffer): B-
//   S -> filter B projection - group by
//
// ROF places a buffer after a scan whose filter can use SIMD, and prefetching in front of a hash table that is larger
// than the L3 cache. There is nothing to prefetch here, because the sums of the 4 groups fit in L1.

// vector_size: number of rows that fill the buffer
Tuple* q1_rof(const Database& db, uint64_t condition, uint64_t vector_size) {
    constexpr uint64_t NUM_GROUPS = 4;

    struct Agg {
        uint64_t count = 0;
        uint64_t sum_val = 0;
        uint64_t sum_disc_price = 0;
        uint64_t sum_charge = 0;
    };
    Agg aggs[NUM_GROUPS];

    // Positions of the rows that passed the filter. The last step of the filter can add up to 7 rows too many.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size + 7);

    const uint64_t n = db.s_keys.size();
    uint64_t i = 0;
    while (i < n) {
        // S -> filter: 8 rows per step, until the buffer is full
        uint64_t m = 0;
        for (; i < n && m < vector_size; i += 8) {
            const __mmask8 rows = q1_simd::next_rows(n - i);
            const __m512i val = _mm512_maskz_loadu_epi64(rows, db.s_vals.data() + i);
            const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, val, _mm512_set1_epi64(condition));
            const __m256i pos = _mm256_add_epi32(_mm256_set1_epi32(i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            _mm256_mask_compressstoreu_epi32(sel.get() + m, pass, pos);
            m += _mm_popcnt_u32(pass);
        }

        // projection - group by
        for (uint64_t j = 0; j < m; j++) {
            uint64_t val = db.s_vals[sel[j]];
            uint64_t key = db.s_keys[sel[j]];
            uint64_t disc = key % 10;
            uint64_t tax = (key / 10) % 8;
            uint64_t disc_price = val * (100 - disc);
            uint64_t charge = disc_price * (100 + tax);

            Agg& a = aggs[key % NUM_GROUPS];
            a.count++;
            a.sum_val += val;
            a.sum_disc_price += disc_price;
            a.sum_charge += charge;
        }
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        const Agg& a = aggs[g];
        if (a.count == 0) continue;             // Q1 only outputs existing groups
        out.push_back(g);
        out.push_back(a.count);
        out.push_back(a.sum_val);
        out.push_back(a.sum_disc_price);
        out.push_back(a.sum_charge);
        out.push_back(a.sum_val / a.count);     // avg (integer division)
    }
    return new Tuple(std::move(out));
}
