#include "../database.hpp"
#include "simd.hpp"

// Same query and result layout as fused.cpp, but every step of the loop processes
// 8 rows with AVX-512. There are no buffers and no branch for the selection: all 8
// rows are computed, and the rows that fail the filter are left out of the sums with
// a mask. The work is therefore the same for every selectivity.
Tuple* q1_fused_simd(const Database& db, uint64_t condition) {
    using q1_simd::NUM_GROUPS;

    struct Agg {  // 8 partial results each, added up at the end
        __m512i count = _mm512_setzero_si512();
        __m512i sum_val = _mm512_setzero_si512();
        __m512i sum_disc_price = _mm512_setzero_si512();
        __m512i sum_charge = _mm512_setzero_si512();
    };
    Agg aggs[NUM_GROUPS];

    const uint64_t n = db.s_keys.size();
    for (uint64_t i = 0; i < n; i += 8) {
        const __mmask8 rows = q1_simd::next_rows(n - i);
        const __m512i val = _mm512_maskz_loadu_epi64(rows, db.s_vals.data() + i);
        const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, val, _mm512_set1_epi64(condition));  // selection

        const __m512i key = _mm512_maskz_loadu_epi64(rows, db.s_keys.data() + i);
        const __m512i disc_price = q1_simd::disc_price(val, key);
        const __m512i charge = q1_simd::charge(disc_price, key);
        const __m512i grp = q1_simd::grp(key);

        for (uint64_t g = 0; g < NUM_GROUPS; g++) {  // group by
            Agg& a = aggs[g];
            const __mmask8 in_group = _mm512_mask_cmpeq_epu64_mask(pass, grp, _mm512_set1_epi64(g));
            a.count = _mm512_mask_add_epi64(a.count, in_group, a.count, _mm512_set1_epi64(1));
            a.sum_val = _mm512_mask_add_epi64(a.sum_val, in_group, a.sum_val, val);
            a.sum_disc_price = _mm512_mask_add_epi64(a.sum_disc_price, in_group, a.sum_disc_price, disc_price);
            a.sum_charge = _mm512_mask_add_epi64(a.sum_charge, in_group, a.sum_charge, charge);
        }
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        const uint64_t count = _mm512_reduce_add_epi64(aggs[g].count);
        const uint64_t sum_val = _mm512_reduce_add_epi64(aggs[g].sum_val);
        if (count == 0) continue;               // Q1 only outputs existing groups
        out.push_back(g);
        out.push_back(count);
        out.push_back(sum_val);
        out.push_back(_mm512_reduce_add_epi64(aggs[g].sum_disc_price));
        out.push_back(_mm512_reduce_add_epi64(aggs[g].sum_charge));
        out.push_back(sum_val / count);         // avg (integer division)
    }
    return new Tuple(std::move(out));
}
