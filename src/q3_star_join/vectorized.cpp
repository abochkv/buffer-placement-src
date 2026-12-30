#include "../database.hpp"
#include "../hashtable.hpp"

#include <immintrin.h>

#include <algorithm>
#include <memory>

// Same query and result layout as fused.cpp, but executed vector-at-a-time, with a buffer between all operators.
//
// Placement (- fused, B buffer): -|B|B|-BBB
//   P1: D -> build HT_D
//   P2: T -> filter B build HT_T
//   P3: R -> filter B build HT_R
//   P4: S - probe HT_R B probe HT_T B probe HT_D B group by
//
// There is no buffer directly after the scans of D and S: without a filter, a batch is just a piece of the columns.
//
// The joins don't move any rows. They only remove the positions of the rows without a partner from the selection
// vector `sel`, and r_val[i] and d_val[i] belong to row i of the batch.

// Looks up fkey[i] for the m rows i in sel. Keeps the rows with a partner in sel, writes the values of their partners
// to val[i] and returns the number of rows left.
//
// The lookup is the one from q2_join: the whole batch step by step and without an `if`. pos, key and todo are its
// buffers, pos[j] and key[j] belong to row sel[j].
static uint64_t join(uint32_t* sel, uint64_t m, uint64_t* val, uint64_t* pos, uint64_t* key, uint32_t* todo,
                     const HashTable& ht, const uint64_t* fkey) {
    for (uint64_t j = 0; j < m; j++) pos[j] = ht.slotOf(fkey[sel[j]]);

    // the random reads, alone in this loop so that the CPU can overlap many of them
    for (uint64_t j = 0; j < m; j++) key[j] = ht.keyAt(pos[j]);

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

    // Now key[j] is either the key of row sel[j] (partner found) or 0 (no partner).
    uint64_t left = 0;
    for (uint64_t j = 0; j < m; j++) {
        const uint32_t i = sel[j];
        sel[left] = i;
        val[i] = ht.valueAt(pos[j]);
        left += key[j] == fkey[i];
    }
    return left;
}

// vector_size: number of rows per batch
Tuple* q3_vectorized(const Database& db, uint64_t r_condition, uint64_t t_condition, uint64_t vector_size) {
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
    // The buffers between the operators, reused for every batch. The query doesn't use t_val.
    const auto r_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto t_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto d_val = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto pos = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto key = std::make_unique_for_overwrite<uint64_t[]>(vector_size);
    const auto todo = std::make_unique_for_overwrite<uint32_t[]>(vector_size);

    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t start = 0; start < n; start += vector_size) {
        uint64_t m = std::min(vector_size, n - start);
        for (uint64_t i = 0; i < m; i++) sel[i] = i;  // the first join looks up all rows

        m = join(sel.get(), m, r_val.get(), pos.get(), key.get(), todo.get(), ht_r, &db.s_fkeys[start]);
        m = join(sel.get(), m, t_val.get(), pos.get(), key.get(), todo.get(), ht_t, &db.s_t_fkeys[start]);
        m = join(sel.get(), m, d_val.get(), pos.get(), key.get(), todo.get(), ht_d, &db.s_d_fkeys[start]);

        for (uint64_t j = 0; j < m; j++) {
            const uint32_t i = sel[j];
            sum[d_val[i] % NUM_YEARS * NUM_BRANDS + r_val[i] % NUM_BRANDS] += db.s_vals[start + i];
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
