#include "../database.hpp"
#include "../hashtable.hpp"

#include <immintrin.h>
#include <unistd.h>

#include <algorithm>
#include <memory>

// Same as rof.cpp, plus the one buffer that saves the most time: in P4, after the join with R.
//
// Placement (- fused, B buffer, P group prefetching): -|B|P|PB-- if HT_R is larger than the L3 cache, else -|B|B|-B--
//   P1: D -> build HT_D
//   P2: T -> filter B build HT_T
//   P3: R -> filter P build HT_R                                (B instead of P if HT_R fits in L3)
//   P4: S P probe HT_R B probe HT_T - probe HT_D - group by     (- instead of P if HT_R fits in L3)
//
// In P4, the joins with R and T get a whole batch, so they look it up step by step. The join with D is fused to the one
// with T, so it looks up one row after the other.

static constexpr uint64_t GROUP_SIZE = 16;  // rows per prefetching group, as in the ROF paper

// Looks up fkey[i] for the m rows i in sel. Afterwards, key[j] is either the key of row sel[j] (partner found, in slot
// pos[j]) or 0 (no partner).
//
// This is the lookup from vectorized.cpp: the whole batch step by step and without an `if`. todo is its buffer. With
// prefetch, the first read of each row is done in groups: prefetch the slots of 16 rows, then read them.
static void lookup(const uint32_t* sel, uint64_t m, uint64_t* pos, uint64_t* key, uint32_t* todo, const HashTable& ht,
                   const uint64_t* fkey, bool prefetch) {
    if (prefetch) {
        for (uint64_t group = 0; group < m; group += GROUP_SIZE) {
            const uint64_t group_end = std::min(group + GROUP_SIZE, m);
            for (uint64_t j = group; j < group_end; j++) {
                // in this order, so that the compiler computes the hash only once
                __builtin_prefetch(ht.home(fkey[sel[j]]));
                pos[j] = ht.slotOf(fkey[sel[j]]);
            }
            for (uint64_t j = group; j < group_end; j++) key[j] = ht.keyAt(pos[j]);
        }
    } else {
        for (uint64_t j = 0; j < m; j++) pos[j] = ht.slotOf(fkey[sel[j]]);
        for (uint64_t j = 0; j < m; j++) key[j] = ht.keyAt(pos[j]);
    }

    // todo: rows whose slot holds another key, they have to look at the next slot
    uint64_t k = 0;
    for (uint64_t j = 0; j < m; j++) {
        todo[k] = j;
        k += (key[j] != fkey[sel[j]]) & (key[j] != 0);
    }
    while (k > 0) {
        for (uint64_t t = 0; t < k; t++) {
            const uint32_t j = todo[t];
            pos[j] = ht.nextSlot(pos[j]);
            key[j] = ht.keyAt(pos[j]);
        }
        uint64_t rest = 0;
        for (uint64_t t = 0; t < k; t++) {
            const uint32_t j = todo[t];
            todo[rest] = j;
            rest += (key[j] != fkey[sel[j]]) & (key[j] != 0);
        }
        k = rest;
    }
}

// vector_size: number of rows per batch
Tuple* q3_optimal(const Database& db, uint64_t r_condition, uint64_t t_condition, uint64_t vector_size) {
    constexpr uint64_t NUM_YEARS = 7, NUM_BRANDS = 40;

    // The rows that are left, reused for every batch: row numbers in P2 and P3, positions in the batch in P4.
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
    const uint64_t l3_size = sysconf(_SC_LEVEL3_CACHE_SIZE);
    const bool large = ht_r.capacity() * 16 > l3_size;  // 8 bytes key + 8 bytes value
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
            if (large) {
                for (uint64_t j = group; j < group_end; j++) __builtin_prefetch(ht_r.home(db.r_keys[sel[j]]));
            }
            for (uint64_t j = group; j < group_end; j++) ht_r.insert(db.r_keys[sel[j]], db.r_vals[sel[j]]);
        }
    }

    // P4: S P probe HT_R B probe HT_T - probe HT_D - group by
    const auto r_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);  // r_val[i]: row i of the batch
    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        uint64_t m = std::min(vector_size, n - start);
        for (uint64_t i = 0; i < m; i++) sel[i] = i;  // the first join looks up all rows

        lookup(sel.get(), m, pos.get(), key.get(), todo.get(), ht_r, &db.s_fkeys[start], large);
        uint64_t left = 0;
        for (uint64_t i = 0; i < m; i++) {  // keeps the rows with a partner in R
            sel[left] = i;
            r_val[i] = ht_r.valueAt(pos[i]);
            left += key[i] != 0;
        }
        m = left;

        lookup(sel.get(), m, pos.get(), key.get(), todo.get(), ht_t, &db.s_t_fkeys[start], false);
        for (uint64_t j = 0; j < m; j++) {
            if (key[j] == 0) continue;  // no partner in T
            const uint32_t i = sel[j];
            const uint64_t* d_val = ht_d.find(db.s_d_fkeys[start + i]);
            if (!d_val) continue;
            sum[*d_val % NUM_YEARS * NUM_BRANDS + r_val[i] % NUM_BRANDS] += db.s_vals[start + i];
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
