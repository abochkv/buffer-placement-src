#include "../database.hpp"
#include "../hashtable.hpp"

#include <immintrin.h>

#include <algorithm>
#include <memory>

// Same query and result layout as fused.cpp, with the buffers that the rules of ROF (Relaxed Operator Fusion) place.
//
// Placement (- fused, B buffer, P group prefetching): -|B|P|P---
//   P1: D -> build HT_D
//   P2: T -> filter B build HT_T
//   P3: R -> filter P build HT_R
//   P4: S P probe HT_R - probe HT_T - probe HT_D - group by
//
// ROF places a buffer after a scan whose filter can use SIMD (P2 and P3), and prefetching in front of a hash table that
// is larger than the L3 cache. This file assumes that this is the case for HT_R, and that HT_T and HT_D fit in L3.
//
// Prefetching works in groups of 16 rows: the first loop prefetches the slots in HT_R, the second one uses them. In P4
// it needs no list of row numbers: without a filter, a group is just a piece of the column.
//
// vector_size: number of rows per batch
Tuple* q3_rof(const Database& db, uint64_t r_condition, uint64_t t_condition, uint64_t vector_size) {
    constexpr uint64_t NUM_YEARS = 7, NUM_BRANDS = 40, GROUP_SIZE = 16;

    // positions of the rows that passed the filter, reused for every batch
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    // P1: D -> build HT_D
    HashTable ht_d(2 * db.d_keys.size());
    for (uint64_t i = 0; i < db.d_keys.size(); i++) ht_d.insert(db.d_keys[i], db.d_vals[i]);

    // P2: T -> filter B build HT_T
    HashTable ht_t(2 * t_condition / 3);  // T.val is uniform in [1, 3 * rows in T], so t_condition / 3 rows pass
    for (uint64_t start = 0; start < db.t_keys.size(); start += vector_size) {
        const uint64_t end = std::min(start + vector_size, db.t_keys.size());
        uint64_t m = 0;
        for (uint64_t i = start; i < end; i += 8) {  // 8 rows per step, fewer in the last one
            const __mmask8 rows = _bzhi_u32(0xff, std::min<uint64_t>(end - i, 8));
            const __m512i val = _mm512_maskz_loadu_epi64(rows, db.t_vals.data() + i);
            const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, val, _mm512_set1_epi64(t_condition));
            const __m256i pos = _mm256_add_epi32(_mm256_set1_epi32(i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            _mm256_mask_compressstoreu_epi32(sel.get() + m, pass, pos);
            m += _mm_popcnt_u32(pass);
        }
        for (uint64_t j = 0; j < m; j++) ht_t.insert(db.t_keys[sel[j]], db.t_vals[sel[j]]);
    }

    // P3: R -> filter P build HT_R
    HashTable ht_r(2 * r_condition / 3);
    for (uint64_t start = 0; start < db.r_keys.size(); start += vector_size) {
        const uint64_t end = std::min(start + vector_size, db.r_keys.size());
        uint64_t m = 0;
        for (uint64_t i = start; i < end; i += 8) {  // 8 rows per step, fewer in the last one
            const __mmask8 rows = _bzhi_u32(0xff, std::min<uint64_t>(end - i, 8));
            const __m512i val = _mm512_maskz_loadu_epi64(rows, db.r_vals.data() + i);
            const __mmask8 pass = _mm512_mask_cmple_epu64_mask(rows, val, _mm512_set1_epi64(r_condition));
            const __m256i pos = _mm256_add_epi32(_mm256_set1_epi32(i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            _mm256_mask_compressstoreu_epi32(sel.get() + m, pass, pos);
            m += _mm_popcnt_u32(pass);
        }
        for (uint64_t group = 0; group < m; group += GROUP_SIZE) {
            const uint64_t group_end = std::min(group + GROUP_SIZE, m);
            for (uint64_t j = group; j < group_end; j++) __builtin_prefetch(ht_r.home(db.r_keys[sel[j]]));
            for (uint64_t j = group; j < group_end; j++) ht_r.insert(db.r_keys[sel[j]], db.r_vals[sel[j]]);
        }
    }

    // P4: S P probe HT_R - probe HT_T - probe HT_D - group by
    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t group = 0; group < n; group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, n);
        uint64_t slot[GROUP_SIZE];
        for (uint64_t i = group; i < group_end; i++) {
            slot[i - group] = ht_r.slotOf(db.s_fkeys[i]);
            __builtin_prefetch(ht_r.home(db.s_fkeys[i]));
        }
        for (uint64_t i = group; i < group_end; i++) {
            uint64_t s = slot[i - group];  // the same as ht_r.find, but starts at the known slot
            while (ht_r.keyAt(s) != 0 && ht_r.keyAt(s) != db.s_fkeys[i]) s = ht_r.nextSlot(s);
            if (ht_r.keyAt(s) == 0) continue;
            if (!ht_t.find(db.s_t_fkeys[i])) continue;
            const uint64_t* d_val = ht_d.find(db.s_d_fkeys[i]);
            if (!d_val) continue;
            sum[*d_val % NUM_YEARS * NUM_BRANDS + ht_r.valueAt(s) % NUM_BRANDS] += db.s_vals[i];
        }
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_YEARS * NUM_BRANDS; g++) {
        if (sum[g] == 0) continue;
        out.push_back(g / NUM_BRANDS);
        out.push_back(g % NUM_BRANDS);
        out.push_back(sum[g]);
    }
    return new Tuple(std::move(out));
}
