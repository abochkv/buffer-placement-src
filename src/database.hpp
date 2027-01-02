#pragma once

#include <cstdint>
#include <cstdlib>
#include <random>
#include <unordered_set>
#include <vector>

class Database {
    public:
        explicit Database(uint64_t s_size, uint64_t r_size) {
            std::mt19937_64 s_gen(43);  // fixed seeds for reproducibility
            std::mt19937_64 r_gen(42);
            s_keys = uniqueKeys(s_size, 1, s_size * 3, s_gen);
            s_vals = randomValues(s_size, 1, s_size * 3, s_gen);
            r_keys = uniqueKeys(r_size, 1, r_size * 3, r_gen);
            r_vals = randomValues(r_size, 1, r_size * 3, r_gen);
        }
        std::vector<uint64_t> s_keys;
        std::vector<uint64_t> s_vals;  // s_vals[i] belongs to s_keys[i]
        std::vector<uint64_t> s_fkeys; // reference to r_keys, empty until setJoinSelectivity() is called
        std::vector<uint64_t> r_keys;
        std::vector<uint64_t> r_vals;  // r_vals[i] belongs to r_keys[i]

        // two more tables for the star join, empty until addDimensions() is called
        std::vector<uint64_t> t_keys, t_vals;
        std::vector<uint64_t> d_keys, d_vals;
        std::vector<uint64_t> s_t_fkeys;  // reference to t_keys
        std::vector<uint64_t> s_d_fkeys;  // reference to d_keys

        // R1 to R4 (q4) or R1 to R8 (q5) for the star joins, at index 0 to 7, empty until addStarDimensions() is called
        std::vector<uint64_t> dim_keys[8], dim_vals[8];
        std::vector<uint64_t> s_dim_fkeys[8];  // references to dim_keys, filled by setStarSelectivity()

        // Fills T and D in the same way as R, and gives every row in S a random partner in both.
        void addDimensions(uint64_t t_size, uint64_t d_size) {
            std::mt19937_64 gen(45);
            t_keys = uniqueKeys(t_size, 1, t_size * 3, gen);
            t_vals = randomValues(t_size, 1, t_size * 3, gen);
            d_keys = uniqueKeys(d_size, 1, d_size * 3, gen);
            d_vals = randomValues(d_size, 1, d_size * 3, gen);
            std::uniform_int_distribution<uint64_t> t_row(0, t_size - 1);
            std::uniform_int_distribution<uint64_t> d_row(0, d_size - 1);
            s_t_fkeys.resize(s_keys.size());
            s_d_fkeys.resize(s_keys.size());
            for (auto& k : s_t_fkeys) k = t_keys[t_row(gen)];
            for (auto& k : s_d_fkeys) k = d_keys[d_row(gen)];
        }

        // Fills s_fkeys so that `percent` of the rows in S have a partner in R. These rows get the
        // key of a random row in R, all others a key above 3 * r_size, which R never contains.
        // With an r_condition, only the rows of R with a value up to r_condition are used as partners.
        void setJoinSelectivity(double percent, uint64_t r_condition = UINT64_MAX) {
            const uint64_t r_size = r_keys.size();
            std::vector<uint64_t> partners;
            for (uint64_t i = 0; i < r_size; i++) if (r_vals[i] <= r_condition) partners.push_back(r_keys[i]);
            std::mt19937_64 gen(44);
            std::bernoulli_distribution has_partner(percent / 100);
            std::uniform_int_distribution<uint64_t> row(0, partners.size() - 1);
            std::uniform_int_distribution<uint64_t> missing(r_size * 3 + 1, r_size * 6);
            s_fkeys.resize(s_keys.size());
            for (auto& k : s_fkeys) k = has_partner(gen) ? partners[row(gen)] : missing(gen);
        }

        // Fills R1 to R4, or as many as there are joins, in the same way as R.
        void addStarDimensions(const uint64_t* sizes, int joins = 4) {
            std::mt19937_64 gen(46);
            for (int d = 0; d < joins; d++) {
                dim_keys[d] = uniqueKeys(sizes[d], 1, sizes[d] * 3, gen);
                dim_vals[d] = randomValues(sizes[d], 1, sizes[d] * 3, gen);
                s_dim_fkeys[d].resize(s_keys.size());
            }
        }

        // Like setJoinSelectivity(), but for the star joins: percent[0] is for R1, percent[1] for R2 and so on,
        // independently of each other. With 50 for all of them, half of the rows are left after the first join, then
        // 25%, 12.5% and so on.
        void setStarSelectivity(const double* percent, int joins = 4) {
            std::mt19937_64 gen(47);
            for (int d = 0; d < joins; d++) {
                std::bernoulli_distribution has_partner(percent[d] / 100);
                const uint64_t size = dim_keys[d].size();
                std::uniform_int_distribution<uint64_t> row(0, size - 1);
                std::uniform_int_distribution<uint64_t> missing(size * 3 + 1, size * 6);
                for (auto& k : s_dim_fkeys[d]) k = has_partner(gen) ? dim_keys[d][row(gen)] : missing(gen);
            }
        }

        // size of all columns of a table
        uint64_t s_bytes() const {
            uint64_t values = s_keys.size() + s_vals.size() + s_fkeys.size() + s_t_fkeys.size() + s_d_fkeys.size();
            for (auto& fkeys : s_dim_fkeys) values += fkeys.size();
            return values * sizeof(uint64_t);
        }
        uint64_t r_bytes() const { return (r_keys.size() + r_vals.size()) * sizeof(uint64_t); }
        uint64_t t_bytes() const { return (t_keys.size() + t_vals.size()) * sizeof(uint64_t); }
        uint64_t d_bytes() const { return (d_keys.size() + d_vals.size()) * sizeof(uint64_t); }
        uint64_t dim_bytes(int d) const { return (dim_keys[d].size() + dim_vals[d].size()) * sizeof(uint64_t); }

    private:
        static std::vector<uint64_t> uniqueKeys(uint64_t n, uint64_t lo, uint64_t hi,
                                            std::mt19937_64& gen) {
        std::uniform_int_distribution<uint64_t> dist(lo, hi);
        std::unordered_set<uint64_t> seen;
        seen.reserve(n);

        std::vector<uint64_t> keys;
        keys.reserve(n);
        while (keys.size() < n) {
            uint64_t k = dist(gen);
            if (seen.insert(k).second) keys.push_back(k);
        }
        return keys;
    }

        // Same generator and range style as the keys, but duplicates are allowed.
        static std::vector<uint64_t> randomValues(uint64_t n, uint64_t lo, uint64_t hi,
                                            std::mt19937_64& gen) {
        std::uniform_int_distribution<uint64_t> dist(lo, hi);
        std::vector<uint64_t> vals(n);
        for (auto& v : vals) v = dist(gen);
        return vals;
    }
};

class Tuple {
    public: 
        explicit Tuple(std::vector<uint64_t> values)
            : values(std::move(values)) {}
        std::vector<uint64_t> values;
};