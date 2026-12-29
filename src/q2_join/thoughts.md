
# Join query

![alt text](../../docs/q2_join_tree.png)
Here keys in both R and S are always unique.

Main time consumer in the join query is the wait for memory. Fused execution fills up the ROB very quickly and stalls on memory, while vectorized execution can separate the lookup loop and overlap significantly more hash table lookups, therefore achieving significantly higher MLP.

![alt text](plots/q2_join_r4M.png)

# Branch misspredictions
### Hash table find function
```cpp
    const uint64_t* find(uint64_t key) const {
        uint64_t mask = slots.size() - 1;
        uint64_t i = hash(key);
        while (slots[i].key != EMPTY) {    // an empty slot ends the search
            if (slots[i].key == key) return &slots[i].value;
            i = (i + 1) & mask;
        }
        return nullptr;
    }
```
The hash table is half full, so at 0% selectivity it is a coin flip whether the first slot is empty. Whatever the CPU guesses, a row without a partner costs about one misprediction, because its search ends at an empty slot. A row with a partner never reaches an empty slot. As long as the CPU guesses "no match", it costs one misprediction at the if instead. With a constant guess, the total would therefore stay at 1 per row.

It rises to 1.13 at 30% selectivity because the outcomes become mixed and the predictor starts to guess "match" for some rows. If such a row has no partner, both the if and later the while can be mispredicted. From about 40% on, an occupied first slot more often holds the searched key than another one, so "match" becomes the better guess. Rows whose key is in the first slot then cost nothing, and the mispredictions drop. At 100%, 0.22 per row remain, because 14% of the keys are not in their first slot.


# MLP
The weird part is the MLP dropping to almost 1 for fused execution starting at about 50% selectivity. Lower MLP is surely expected, but 1 sounds like way too low. What's even weirder, is that branch misses go down at about the same time and steadily falling, so you would expect more parallel cache misses to be in flight? MLP = 1 basically means that the entire query is processed without any speculative execution whatsoever. The main theory is that at 50% selectivity the CPU starts predicting that a probe will find a match, therefore will write to one of the groups. However, the group bucket depends on the value, more exactly `group = R.val % 4`, so it doesn't know the address to write before the hash table lookup succeeded, so it blocks until then. Even then, I would expect that next iterations still execute independently and HT lookups to be parallelized.

I think the explanation here is that CPU aborts page walks for some reason. We can see this from the mismatch between TLB misses with page walks started and page walks finished per tuple. It seems that CPU aborts the page walk until it knows the exact write address. Why would this happen? No idea.










