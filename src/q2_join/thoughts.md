
# Join query

![alt text](../../docs/q2_join_tree.png)

Main time consumer in the join query is the wait for memory. Fused execution fills up the ROB very quickly and stalls on memory, while vectorized execution can separate the lookup loop and overlap significantly more hash table lookups, therefore achieving significantly higher MLP.

![alt text](plots/q2_join_r4M.png)

The weird part is the MLP dropping to almost 1 for fused execution starting at about 50% selectivity. Lower MLP is surely expected, but 1 sounds like way too low. What's even weirder, is that branch misses go down at about the same time and steadily falling, so you would expect more parallel cache misses to be in flight? MLP = 1 basically means that the entire query is processed without any speculative execution whatsoever. The main theory is that at 50% selectivity the CPU starts predicting that a probe will find a match, therefore will write to one of the groups. However, the group bucket depends on the value, more exactly `group = R.val % 4`, so it doesn't know the address to write before the hash table lookup succeeded, so it blocks until then. Even then, I would expect that next iterations still execute independently and HT lookups to be parallelized.

I think the explanation here is that CPU aborts page walks for some reason. We can see this from the mismatch between TLB misses with page walks started and page walks finished per tuple. It seems that CPU aborts the page walk until it knows the exact write address. Why would this happen? No idea.










