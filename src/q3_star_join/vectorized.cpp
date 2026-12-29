#include "../database.hpp"
#include "../hashtable.hpp"

#include <immintrin.h>

#include <algorithm>
#include <memory>

// Same query and result layout as fused.cpp, but with a buffer between all operators. The lookups are the same as in
// the other versions, so that only the buffers differ.
//
// Placement (- fused, B buffer): -|B|B|-BBB
//   P1: D -> build HT_D
//   P2: T -> filter B build HT_T
//   P3: R -> filter B build HT_R
//   P4: S - probe HT_R B probe HT_T B probe HT_D B group by
//
// There is no buffer directly after the scans of D and S: without a filter, a batch is just a piece of the columns.
//
// vector_size: number of rows per batch
Tuple* q3_vectorized(const Database& db, uint64_t r_condition, uint64_t t_condition, uint64_t vector_size) {
    constexpr uint64_t NUM_YEARS = 7, NUM_BRANDS = 40;

    // The buffers between the operators, reused for every batch. r_val[j] and d_val[j] belong to row sel[j].
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto r_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto d_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);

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

    // P3: R -> filter B build HT_R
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
        for (uint64_t j = 0; j < m; j++) ht_r.insert(db.r_keys[sel[j]], db.r_vals[sel[j]]);
    }

    // P4: S - probe HT_R B probe HT_T B probe HT_D B group by
    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t end = std::min(start + vector_size, n);

        uint64_t m = 0;
        for (uint64_t i = start; i < end; i++) {
            const uint64_t* val = ht_r.find(db.s_fkeys[i]);
            if (!val) continue;
            sel[m] = i;
            r_val[m] = *val;
            m++;
        }

        // The next two joins remove the rows without a partner from the buffers (k <= j, so nothing is lost).
        uint64_t k = 0;
        for (uint64_t j = 0; j < m; j++) {
            if (!ht_t.find(db.s_t_fkeys[sel[j]])) continue;
            sel[k] = sel[j];
            r_val[k] = r_val[j];
            k++;
        }
        m = k;

        k = 0;
        for (uint64_t j = 0; j < m; j++) {
            const uint64_t* val = ht_d.find(db.s_d_fkeys[sel[j]]);
            if (!val) continue;
            sel[k] = sel[j];
            r_val[k] = r_val[j];
            d_val[k] = *val;
            k++;
        }
        m = k;

        for (uint64_t j = 0; j < m; j++)
            sum[d_val[j] % NUM_YEARS * NUM_BRANDS + r_val[j] % NUM_BRANDS] += db.s_vals[sel[j]];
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
