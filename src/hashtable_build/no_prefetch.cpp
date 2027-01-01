#include "../hashtable.hpp"

// R - build HT: the build from the fused and vectorized versions of the queries.
void build_no_prefetch(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals) {
    for (uint64_t i = 0; i < keys.size(); i++) ht.insert(keys[i], vals[i]);
}
