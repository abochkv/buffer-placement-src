# Q4 star join with four joins
![alt text](../../docs/q4_star_join_tree.png)

In this query each lookup is independent, so the CPU doesn't have to wait for the result of the previous join to launch the next memory lookup, given the correct branch prediction. We run the query with a fixed join selectivity for each join (x axis) and fixed hash table sizes for each join. For selectivity of 50% this means that each join removes half of the rows, so after 4 joins around 6.25% of rows are left.

Fused version checks if the current probe found a partner in the hash table in an `if` statement, and only then starts the next lookup. Vectorized version uses branch-free join similar to the one in Q2.

# Results

![alt text](plots/q4_star_join_s4M_r4M_v1024_sel1-10-25-50-75-90-100.png)

Here we can see that the main factor increasing runtime per tuple is the number of executed instructions for vectorized version, where 2 plots follow each other closely. Number of executed instructions follows a polynomial trend, which is due to more rows passing each join, therefore selection vector containing more rows for each successive join. MLP stays stable for vectorized version due to no-branch join implementation, which overlaps a significant amount of random memory accesses.  

Runtime in the fused version is dominated by branch misprediction penalties, which comes from both the join selectivity branches and the hash table implementation (same reason as Q2). From these results we can conclude that branch mispredictions have significantly more influence over the total runtime of the probe pipeline (discussed in other studies), even though the number of L1 misses is lower than vectorized execution model.

We can try to reduce the branch mispredictions in the fused version by executing all random memory reads in every iteration and only checking the result at the end:

```cpp
    for (uint64_t i = 0; i < n; i++) {
        const uint64_t* r1_val = ht_1.find(db.s_dim_fkeys[0][i]);
        const uint64_t* r2_val = ht_2.find(db.s_dim_fkeys[1][i]);
        const uint64_t* r3_val = ht_3.find(db.s_dim_fkeys[2][i]);
        const uint64_t* r4_val = ht_4.find(db.s_dim_fkeys[3][i]);
        if (!r1_val || !r2_val || !r3_val || !r4_val) continue;
        count++;
        sum += db.s_vals[i] + *r1_val + *r2_val + *r3_val + *r4_val;
    }
```

This version, however performs worse and doesn't eliminate the hash table lookup branch misses:

![alt text](plots/q4_star_join_s4M_r4M_v1024_sel1-10-25-50-75-90-100_fused_fused_parallel_lookups_vectorized.png)

Even though it slightly improves the MLP at lower selectivities, it always does four lookups per tuple, while fused stops at the first join without a partner. At 1% selectivity this causes around 5 times as many L3 misses, on top of more executed instructions.

# Cache-Resident Join Hash Tables

Next we will fix the hash tables to fit into L2 (1 MiB) to see whether results depend on the hash table size.

![alt text](plots/q4_star_join_s4M_r4K_v1024_sel1-10-25-50-75-90-100_fused_fused_parallel_lookups_vectorized.png)

As we can see the results are very similar to the non-cache resident benchmark, so we conclude that the main difference is in the hash table lookups branch mispredictions.

# ROF suggested buffer placement
ROF paper suggests a heuristic to place buffers before any data structure that is larger than the cache to enable prefetches. Buffers are needed to overlap memory accesses. With this heuristic, any combination of hash tables smaller than the cache will result in the fused code. If every table is larger than the cache, then the code will be vectorized, without the buffer before the aggregation.

When mixing vectorized and fused execution, ROF suggests a new way of transitioning from vectorized operators back to fused execution. They suggest instead of using selection vectors, use full buffers, so that prefetch would be more efficient.

![alt text](plots/q4_star_join_s4M_r4M_v1024_sel1-10-25-50-75-90-100_relative_to_vectorized.png)

Here we can see that prefetching alone doesn't bring any benefit and rather slows down the code. Plain packed buffers are also not straight forward and are slower than plain vectorized version. The most efficient way is to use full buffers with prefetching, although the benefit from prefetching is minimal, due to branch free implementation which already overlaps many random accesses.

# Conclusion

This test shows, that buffers before star joins are always beneficial to avoid branch mispredictions, which turned out to be very costly. More executed instructions are worth it, if the branch mispredictions can be avoided, so buffers should be placed regardless of data structure size. The gains from branchless join outweigh in-register tuple-at-a-time processing. This assumes that the hash tables are at least half full. Emptier tables would waste memory, and they have fewer collisions and therefore fewer branch mispredictions.

# Build phase

For large hash tables large portion of the execution time is spent inside build phase. Building hash tables is the same for vectorized and fused, but it is possible to prefetch for both methods. Prefetching saves around 14% of runtime per hash table with group prefetching :

![alt text](plots/q4_star_join_s4M_r4M_v1024_sel1-10-25-50-75-90-100_builds_vectorized_rof.png)












