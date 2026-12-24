# Query tree: q1_compute

The query in `src/q1_compute/fused.cpp`. It is shaped like TPC-H Q1: one scan, a selection, some computed
columns, and a grouped aggregation. There are no joins, so there is a single pipeline.

## SQL

```sql
SELECT   grp,
         count(*),
         sum(val),
         sum(disc_price),
         sum(charge),
         avg(val)
FROM     (SELECT key % 4                           AS grp,
                 val,
                 val * (100 - key % 10)            AS disc_price,
                 val * (100 - key % 10)
                     * (100 + (key / 10) % 8)      AS charge
          FROM   S
          WHERE  val <= :condition)
GROUP BY grp
ORDER BY grp;
```

## Tree

Data flows from the bottom to the top. The blue line is pipeline P1. The picture is drawn by
[plot_trees.py](plot_trees.py) (also available as [PDF](q1_compute_tree.pdf)).

![Relational tree of q1_compute](q1_compute_tree.png)

## Pipeline

| pipeline | operators | no buffers (fused) | buffers everywhere (vectorized) |
|---|---|---|---|
| P1 | S → σ → π → Γ | `--` | `BB` |

- **Gap 1** sits between the scan with its filter and the projection. A buffer here holds the rows that passed the
  filter.
- **Gap 2** sits between the projection and the aggregation. A buffer here holds the computed columns.
- The sort at the root is not a pipeline of its own.

`fused.cpp` is the `--` placement. `vectorized.cpp` is meant to be `BB`.

## Parameters

| name | meaning | range |
|---|---|---|
| `:condition` | selection threshold on `val` | `val` is in `[1, 3 * s_size]`, so `condition ≈ 3 * s_size * selectivity` |
| groups | `key % 4` | 4 |
