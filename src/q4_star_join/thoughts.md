# Q4 four nested star joins
![alt text](../../docs/q4_star_join_tree.png)

In this query each lookup is independent, so the CPU doesn't have to wait for the result of the previous join result to launch the next memory lookup, given the correct branch prediction. We run the query with a fixed join selectivity for each join (x axis) and fixed hash table sizes for each join. For selectivity of 50% this means that each join removes half of the rows, so after 4 joins around 6.75% of rows are left.

Fused version checks if the current probe found a partner in the hash table in an `if` statement, and only then starts the next lookup. Vectorized version uses branch-free join similar to the one in Q2.

# Results

![alt text](plots/q4_star_join_s4M_r4M_v1024_sel1-10-25-50-75-90-100.png)

Here we can see that the main factor increasing runtime per tuple is the number of executed instructions for vectorized version, where 2 plots follow each other closely. Number of executed instructions follows a polynomial trend, which is due to more rows passing each join, therefore selection vector containing more rows for each successive join. MLP stays stable for vectorized version due to no-branch join implementation, which overlaps a significant amount of random memory accesses.  

Runtime in the fused version is dominated by branch missprediction penalties, which comes from both the join selectivity branches and the hash table implementation (same reason as Q2). From these results we can conclude that branch misspredictions have significantly more influence over the query total runtime (discussed in other studies), eventhough the number of L1 misses is lower than vectorized execution model.

We can try to reduce the branch misspredictions in the fused version by executing all random memory reads in every iterations and only checking the result at the end:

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

Eventhough it slightly improves the MLP at lower selectivities, for that it executes more instructions per tuple.

# Cache-Resident Join Hash Tables

Next we will fix the hash tables to fit into L1 (768 KiB) to see whether results depend on the hash table size.

![alt text](plots/q4_star_join_s4M_r4K_v1024_sel1-10-25-50-75-90-100_fused_fused_parallel_lookups_vectorized.png)

As we can see the results are very similar to the non-cache resident benchmark, so we conclude that the main difference is in the hash table lookups branch misspredictions.
