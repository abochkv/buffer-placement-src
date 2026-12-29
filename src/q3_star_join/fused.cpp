#include "../database.hpp"
#include "../hashtable.hpp"

// Star join in the style of SSB Q2.1 (S = lineorder, R = part, T = supplier, D = date), without buffers:
//
//   SELECT year, brand, sum(S.val)
//   FROM S JOIN R ON S.fkey = R.key
//          JOIN T ON S.t_fkey = T.key
//          JOIN D ON S.d_fkey = D.key
//   WHERE R.val <= :r_condition             -- like p_category = 'MFGR#12'
//     AND T.val <= :t_condition             -- like s_region = 'AMERICA'
//   GROUP BY year, brand                    -- like d_year, p_brand1
//   ORDER BY year, brand
//
// where year = D.val % 7 and brand = R.val % 40.
//
// Placement (- fused, B buffer): -|-|-|----
//   P1: D -> build HT_D
//   P2: T -> filter - build HT_T
//   P3: R -> filter - build HT_R
//   P4: S - probe HT_R - probe HT_T - probe HT_D - group by
//
// Result layout: for every non-empty group, in group order, 3 values:
//   [year, brand, sum_val]
// The caller owns the returned Tuple.
Tuple* q3_fused(const Database& db, uint64_t r_condition, uint64_t t_condition) {
    constexpr uint64_t NUM_YEARS = 7, NUM_BRANDS = 40;

    // P1: D -> build HT_D
    HashTable ht_d(2 * db.d_keys.size());
    for (uint64_t i = 0; i < db.d_keys.size(); i++) ht_d.insert(db.d_keys[i], db.d_vals[i]);

    // P2: T -> filter - build HT_T
    HashTable ht_t(2 * t_condition / 3);  // T.val is uniform in [1, 3 * rows in T], so t_condition / 3 rows pass
    for (uint64_t i = 0; i < db.t_keys.size(); i++) {
        if (db.t_vals[i] <= t_condition) ht_t.insert(db.t_keys[i], db.t_vals[i]);
    }

    // P3: R -> filter - build HT_R
    HashTable ht_r(2 * r_condition / 3);
    for (uint64_t i = 0; i < db.r_keys.size(); i++) {
        if (db.r_vals[i] <= r_condition) ht_r.insert(db.r_keys[i], db.r_vals[i]);
    }

    // P4: S - probe HT_R - probe HT_T - probe HT_D - group by
    uint64_t sum[NUM_YEARS * NUM_BRANDS] = {};
    const uint64_t n = db.s_fkeys.size();
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t* r_val = ht_r.find(db.s_fkeys[i]);
        if (!r_val) continue;
        if (!ht_t.find(db.s_t_fkeys[i])) continue;
        const uint64_t* d_val = ht_d.find(db.s_d_fkeys[i]);
        if (!d_val) continue;
        sum[*d_val % NUM_YEARS * NUM_BRANDS + *r_val % NUM_BRANDS] += db.s_vals[i];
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
