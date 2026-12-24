#include "../database.hpp"

// TPC-H Q1 style query over table S (key, val), fused into a single pass:
//
//   SELECT grp,
//          count(*),
//          sum(val),
//          sum(disc_price),
//          sum(charge),
//          avg(val)
//   FROM S
//   WHERE val <= :condition                 -- like l_shipdate <= date
//   GROUP BY grp                            -- like (l_returnflag, l_linestatus)
//   ORDER BY grp
//
// where, derived from the key:
//   grp        = key % 4                    (4 groups, as in Q1)
//   disc       = key % 10                   (percent, 0..9)
//   tax        = (key / 10) % 8             (percent, 0..7)
//   disc_price = val * (100 - disc)         -- like price * (1 - discount)
//   charge     = disc_price * (100 + tax)   -- like disc_price * (1 + tax)
//
// Result layout: for every non-empty group, in group order, 6 values:
//   [grp, count, sum_val, sum_disc_price, sum_charge, avg_val]
// The caller owns the returned Tuple.
Tuple* q1_fused(const Database& db, uint64_t condition) {
    constexpr uint64_t NUM_GROUPS = 4;

    struct Agg {
        uint64_t count = 0;
        uint64_t sum_val = 0;
        uint64_t sum_disc_price = 0;
        uint64_t sum_charge = 0;
    };
    Agg aggs[NUM_GROUPS];

    const uint64_t n = db.s_keys.size();
    for (uint64_t i = 0; i < n; i++) {
        uint64_t val = db.s_vals[i];
        if (val > condition) continue;          // selection

        uint64_t key = db.s_keys[i];
        uint64_t disc = key % 10;
        uint64_t tax = (key / 10) % 8;
        uint64_t disc_price = val * (100 - disc);
        uint64_t charge = disc_price * (100 + tax);

        Agg& a = aggs[key % NUM_GROUPS];        // group by
        a.count++;
        a.sum_val += val;
        a.sum_disc_price += disc_price;
        a.sum_charge += charge;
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
