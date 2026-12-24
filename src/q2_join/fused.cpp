#include "../database.hpp"
#include "../hashtable.hpp"

// Join query in the style of TPC-H Q4 (S = lineitem, R = orders), but without a filter,
// fused into a single pass over S:
//
//   SELECT grp, count(*), sum(S.val)
//   FROM S JOIN R ON S.fkey = R.key
//   GROUP BY grp                            -- like o_orderpriority
//   ORDER BY grp
//
// where grp = R.val % 4.
//
// ht contains R.key -> R.val. R.key is unique, so a row of S has at most one partner.
// Database::setJoinSelectivity() decides how many rows of S have one.
//
// Result layout: for every non-empty group, in group order, 3 values:
//   [grp, count, sum_val]
// The caller owns the returned Tuple.
Tuple* q2_fused(const Database& db, const HashTable& ht) {
    constexpr uint64_t NUM_GROUPS = 4;

    struct Agg {
        uint64_t count = 0;
        uint64_t sum_val = 0;
    };
    Agg aggs[NUM_GROUPS];

    const uint64_t n = db.s_fkeys.size();
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t* r_val = ht.find(db.s_fkeys[i]);  // join
        if (!r_val) continue;

        Agg& a = aggs[*r_val % NUM_GROUPS];              // group by
        a.count++;
        a.sum_val += db.s_vals[i];
    }

    std::vector<uint64_t> out;
    for (uint64_t g = 0; g < NUM_GROUPS; g++) {
        if (aggs[g].count == 0) continue;
        out.push_back(g);
        out.push_back(aggs[g].count);
        out.push_back(aggs[g].sum_val);
    }
    return new Tuple(std::move(out));
}
