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

        // Fills s_fkeys so that `percent` of the rows in S have a partner in R. These rows get the
        // key of a random row in R, all others a key above 3 * r_size, which R never contains.
        void setJoinSelectivity(double percent) {
            const uint64_t r_size = r_keys.size();
            std::mt19937_64 gen(44);
            std::bernoulli_distribution has_partner(percent / 100);
            std::uniform_int_distribution<uint64_t> row(0, r_size - 1);
            std::uniform_int_distribution<uint64_t> missing(r_size * 3 + 1, r_size * 6);
            s_fkeys.resize(s_keys.size());
            for (auto& k : s_fkeys) k = has_partner(gen) ? r_keys[row(gen)] : missing(gen);
        }

        // size of all columns of a table
        uint64_t s_bytes() const { return (s_keys.size() + s_vals.size() + s_fkeys.size()) * sizeof(uint64_t); }
        uint64_t r_bytes() const { return (r_keys.size() + r_vals.size()) * sizeof(uint64_t); }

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