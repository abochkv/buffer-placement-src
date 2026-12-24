# Query tree: q2_join

The query in `src/q2_join/fused.cpp`. It is shaped like TPC-H Q4 (S = lineitem, R = orders), but without a filter:
one join and a grouped aggregation.

## SQL

```sql
SELECT   R.val % 4   AS grp,
         count(*),
         sum(S.val)
FROM     S JOIN R ON S.fkey = R.key
GROUP BY grp
ORDER BY grp;
```

## Tree

Data flows from the bottom to the top. At the join, the left input (R) builds the hash table and the right input (S)
probes it. Every colour is one pipeline. The picture is drawn by [plot_trees.py](plot_trees.py) (also available as
[PDF](q2_join_tree.pdf)).

![Relational tree of q2_join](q2_join_tree.png)

## Pipelines

| pipeline | operators | no buffers (fused) | buffers everywhere (vectorized) |
|---|---|---|---|
| P1 | R → build HT_R | not measured | not measured |
| P2 | S → probe HT_R → π → Γ | `--` | `BB` |

- **P1** is the same for both versions. `main.cpp` builds the hash table once, before the measurement.
- There is no gap between S and the probe: without a filter, a batch is just a piece of the column.
- **Gap 1** sits between the probe and the projection. The buffers here are `sel` (the rows with a partner) and `r_val`.
- **Gap 2** sits between the projection and the aggregation. The buffer here is `grp`.
- The sort at the root is not a pipeline of its own.

`fused.cpp` is the `--` placement, `vectorized.cpp` is `BB`.

## Parameters

| name | meaning | range |
|---|---|---|
| join selectivity | share of the rows of S with a partner in R | 0 to 100 % |
| rows in R | size of the hash table: 32 bytes per row of R if that number is a power of two | 64K rows: 2 MiB, 4M rows: 128 MiB |
| groups | `R.val % 4` | 4 |
