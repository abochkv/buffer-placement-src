#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

// The AVX-512 building blocks shared by fused_simd.cpp, vectorized_simd_sel.cpp, vectorized_simd_compact.cpp and
// rof.cpp. The two vectorized versions only differ in how the qualifying rows get from one primitive to the next.
//
// Keys and values must be below 2^32 (true for all table sizes that main.cpp
// accepts), because _mm512_mul_epu32 only multiplies the lower 32 bits.

namespace q1_simd {

constexpr uint64_t NUM_GROUPS = 4;

// Mask for the next 8 rows: all of them, or only the last n < 8 rows of a batch.
// (std::min is needed because bzhi only looks at the lowest 8 bits of n.)
inline __mmask8 next_rows(uint64_t n) { return _bzhi_u32(0xff, std::min<uint64_t>(n, 8)); }

// ---- the computed columns, for 8 rows ----

// There is no integer division in AVX-512, so this computes x * (2^35 / 10) / 2^35.
// 0xCCCCCCCD is 2^35 / 10, rounded up. The result is exact for x < 2^32.
inline __m512i div10(__m512i x) {
    return _mm512_srli_epi64(_mm512_mul_epu32(x, _mm512_set1_epi64(0xCCCCCCCD)), 35);
}

inline __m512i grp(__m512i key) { return _mm512_and_si512(key, _mm512_set1_epi64(NUM_GROUPS - 1)); }

inline __m512i disc_price(__m512i val, __m512i key) {  // val * (100 - key % 10)
    const __m512i disc = _mm512_sub_epi64(key, _mm512_mul_epu32(div10(key), _mm512_set1_epi64(10)));
    return _mm512_mul_epu32(val, _mm512_sub_epi64(_mm512_set1_epi64(100), disc));
}

inline __m512i charge(__m512i disc_price, __m512i key) {  // disc_price * (100 + (key / 10) % 8)
    const __m512i tax = _mm512_and_si512(div10(key), _mm512_set1_epi64(7));
    return _mm512_mullo_epi64(disc_price, _mm512_add_epi64(_mm512_set1_epi64(100), tax));
}

// ---- aggregation ----

// Two of the 8 rows can belong to the same group, so they cannot update the sums
// through their group number. Instead, each group adds up its own rows with a mask.
// This is only efficient because there are so few groups.

inline void aggr_count(uint64_t* count, const uint64_t* grp, uint64_t m) {
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i g = _mm512_maskz_loadu_epi64(rows, grp + j);
        for (uint64_t i = 0; i < NUM_GROUPS; i++)
            count[i] += _mm_popcnt_u32(_mm512_mask_cmpeq_epu64_mask(rows, g, _mm512_set1_epi64(i)));
    }
}

// load(rows, j) returns the values of the qualifying rows j .. j + 7.
template <class Load>
inline void aggr_sum(uint64_t* sum, Load load, const uint64_t* grp, uint64_t m) {
    __m512i sums[NUM_GROUPS];
    for (auto& s : sums) s = _mm512_setzero_si512();
    for (uint64_t j = 0; j < m; j += 8) {
        const __mmask8 rows = next_rows(m - j);
        const __m512i g = _mm512_maskz_loadu_epi64(rows, grp + j);
        const __m512i x = load(rows, j);
        for (uint64_t i = 0; i < NUM_GROUPS; i++)
            sums[i] = _mm512_mask_add_epi64(sums[i], _mm512_mask_cmpeq_epu64_mask(rows, g, _mm512_set1_epi64(i)),
                                            sums[i], x);
    }
    for (uint64_t i = 0; i < NUM_GROUPS; i++) sum[i] += _mm512_reduce_add_epi64(sums[i]);
}

}  // namespace q1_simd
