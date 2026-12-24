# Fused vs. vectorized query execution

Two small queries, each written once as a single fused loop and once (or more) vector-at-a-time, with buffers between
the operators. The programs measure the runtime and hardware counters of every version.

| query | what it does | plan | notes |
|---|---|---|---|
| `q1_compute` | filter, computed columns, aggregation (like TPC-H Q1) | [tree](docs/q1_compute_tree.md) | [thoughts](src/q1_compute/thoughts.md) |
| `q2_join` | hash join, aggregation (like TPC-H Q4) | [tree](docs/q2_join_tree.md) | [thoughts](src/q2_join/thoughts.md) |

The data is generated in memory, so there is nothing to download.

## Requirements

- Linux on an Intel CPU with AVX-512. Some counters use event codes for Skylake-SP and Cascade Lake, so on other CPUs
  their values can be wrong (`L2-miss`, `ORO*`, `TLB-miss*`, `walk-cycles`).
- GCC with C++20 (tested with 13.3) and CMake 3.20 or newer
- Python 3 with matplotlib, for the plots
- Access to the hardware counters: `cat /proc/sys/kernel/perf_event_paranoid` has to show 1 or less. If it doesn't:
  `sudo sysctl kernel.perf_event_paranoid=1`

## Build

```sh
cmake -S src -B src/build
cmake --build src/build -j
```

The first call downloads [PerfEvent](https://github.com/viktorleis/perfevent). The build is always optimized (`-O3`),
no build type is needed.

## Run

```
q1_compute <output.csv> <rows in S> <vector size> <selectivity in percent>...
q2_join    <output.csv> <rows in S> <rows in R> <vector size> <join selectivity in percent>...
```

Every version runs 5 times per selectivity. The counters in the CSV file are per row of S.

These commands repeat the measurements in this repo and overwrite their CSV files. The programs always run on core 4.

```sh
src/build/q1_compute src/q1_compute/plots/q1_compute_1024_vector_all.csv 4194304 1024 1 5 10 20 30 40 50 60 70 80 90 95 98 100
src/build/q1_compute src/q1_compute/plots/q1_compute_128_vector_all.csv 4194304 128 1 5 10 20 30 40 50 60 70 80 90 95 98 100
src/build/q2_join src/q2_join/plots/q2_join_r4M.csv 4194304 4194304 1024 0 1 5 10 20 30 40 50 60 70 80 90 95 100
src/build/q2_join src/q2_join/plots/q2_join_r64K.csv 4194304 65536 1024 0 1 5 10 20 30 40 50 60 70 80 90 95 100
```

## Plot

All versions, the PNG is written next to the CSV file:

```sh
python3 src/plot.py src/q2_join/plots/q2_join_r4M.csv
```

Only some versions, with the name of the PNG:

```sh
python3 src/plot.py src/q1_compute/plots/q1_compute_1024_vector_all.csv src/q1_compute/plots/q1_compute_1024_vector_nosimd_vs_fused.png fused vectorized
```

The names of the versions are in the column `variant` of the CSV file.

The plan trees in `docs/` are drawn by `python3 docs/plot_trees.py`.
