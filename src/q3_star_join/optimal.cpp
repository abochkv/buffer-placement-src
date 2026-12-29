#include "../database.hpp"
#include "../hashtable.hpp"

#include <immintrin.h>

#include <algorithm>
#include <memory>

// Same as rof.cpp, plus the one buffer that saves the most time: in P4, after the join with R.
//
// Placement (- fused, B buffer, P group prefetching): -|B|P|PB--
//   P1: D -> build HT_D
//   P2: T -> filter B build HT_T
//   P3: R -> filter P build HT_R
//   P4: S P probe HT_R B probe HT_T - probe HT_D - group by
//
// vector_size: number of rows per batch
Tuple* q3_optimal(const Database& db, uint64_t r_condition, uint64_t t_condition, uint64_t vector_size) {
    constexpr uint64_t NUM_YEARS = 7, NUM_BRANDS = 40, GROUP_SIZE = 16;

    // The buffers between the operators, reused for every batch.
    const auto sel = std::make_unique_for_overwrite<uint32_t[]>(vector_size);
    const auto r_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);  // r_val[j] belongs to row sel[j]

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

    // P4: S P probe HT_R B probe HT_T - probe HT_D - group by
    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        const uint64_t end = std::min(start + vector_size, n);

        uint64_t m = 0;
        for (uint64_t group = start; group < end; group += GROUP_SIZE) {
            const uint64_t group_end = std::min(group + GROUP_SIZE, end);
            uint64_t slot[GROUP_SIZE];
            for (uint64_t i = group; i < group_end; i++) {
                slot[i - group] = ht_r.slotOf(db.s_fkeys[i]);
                __builtin_prefetch(ht_r.home(db.s_fkeys[i]));
            }
            for (uint64_t i = group; i < group_end; i++) {
                uint64_t s = slot[i - group];  // the same as ht_r.find, but starts at the known slot
                while (ht_r.keyAt(s) != 0 && ht_r.keyAt(s) != db.s_fkeys[i]) s = ht_r.nextSlot(s);
                if (ht_r.keyAt(s) == 0) continue;
                sel[m] = i;
                r_val[m] = ht_r.valueAt(s);
                m++;
            }
        }

        for (uint64_t j = 0; j < m; j++) {
            const uint64_t i = sel[j];
            if (!ht_t.find(db.s_t_fkeys[i])) continue;
            const uint64_t* d_val = ht_d.find(db.s_d_fkeys[i]);
            if (!d_val) continue;
            sum[*d_val % NUM_YEARS * NUM_BRANDS + r_val[j] % NUM_BRANDS] += db.s_vals[i];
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
