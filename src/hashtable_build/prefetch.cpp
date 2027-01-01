#include "../hashtable.hpp"

#include <algorithm>

static constexpr uint64_t GROUP_SIZE = 16;  // rows per prefetching group, as in the ROF paper

// R P build HT: the build from q4's rof.cpp, prefetches the slots of 16 rows, then inserts them.
void build_prefetch(HashTable& ht, const std::vector<uint64_t>& keys, const std::vector<uint64_t>& vals) {
    for (uint64_t group = 0; group < keys.size(); group += GROUP_SIZE) {
        const uint64_t group_end = std::min(group + GROUP_SIZE, keys.size());
        for (uint64_t i = group; i < group_end; i++) __builtin_prefetch(ht.home(keys[i]));
        for (uint64_t i = group; i < group_end; i++) ht.insert(keys[i], vals[i]);
    }
}
