#pragma once
#include <cstdint>
#include <vector>

// Open addressing with linear probing, fixed capacity, no deletion.
// Key 0 is reserved to mean "empty slot", so 0 can't be stored as a key.
class HashTable {
public:
    // Capacity is rounded up to a power of two. Use about 2x the number of
    // elements you plan to insert, so probe sequences stay short.
    explicit HashTable(uint64_t min_capacity) {
        uint64_t capacity = 2;
        while (capacity < min_capacity) capacity *= 2;
        slots.assign(capacity, Slot{EMPTY, 0});
    }

    // Returns false if the table is full. Overwrites the value if the key exists.
    bool insert(uint64_t key, uint64_t value) {
        uint64_t mask = slots.size() - 1;
        uint64_t i = hash(key);
        for (uint64_t probes = 0; probes < slots.size(); probes++) {
            Slot& s = slots[i];
            if (s.key == EMPTY) {          // free slot: claim it
                s.key = key;
                s.value = value;
                count++;
                return true;
            }
            if (s.key == key) {            // already present: overwrite
                s.value = value;
                return true;
            }
            i = (i + 1) & mask;            // linear probe, wrap around
        }
        return false;                      // table is full
    }

    // Returns a pointer to the value, or nullptr if the key is missing.
    const uint64_t* find(uint64_t key) const {
        uint64_t mask = slots.size() - 1;
        uint64_t i = hash(key);
        while (slots[i].key != EMPTY) {    // an empty slot ends the search
            if (slots[i].key == key) return &slots[i].value;
            i = (i + 1) & mask;
        }
        return nullptr;
    }

    const uint64_t* home(uint64_t key) const {
        uint64_t i = hash(key);
        return &slots[i].value;
    }

    // A lookup in single steps, for the vectorized join. A key of 0 means "empty slot".
    uint64_t slotOf(uint64_t key) const { return hash(key); }
    uint64_t nextSlot(uint64_t i) const { return (i + 1) & (slots.size() - 1); }
    uint64_t keyAt(uint64_t i) const { return slots[i].key; }
    uint64_t valueAt(uint64_t i) const { return slots[i].value; }

    uint64_t size() const { return count; }
    uint64_t capacity() const { return slots.size(); }

private:
    static constexpr uint64_t EMPTY = 0;

    struct Slot {
        uint64_t key;
        uint64_t value;
    };

    // The 64-bit finalizer of MurmurHash3. The ROF paper uses the 32-bit one, because its keys
    // have 4 bytes.
    uint64_t hash(uint64_t key) const {
        key ^= key >> 33;
        key *= 0xff51afd7ed558ccdULL;
        key ^= key >> 33;
        key *= 0xc4ceb9fe1a85ec53ULL;
        key ^= key >> 33;
        return key & (slots.size() - 1);
    }

    std::vector<Slot> slots;
    uint64_t count = 0;
};