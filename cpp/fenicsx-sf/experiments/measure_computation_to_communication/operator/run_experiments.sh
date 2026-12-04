#!/usr/bin/env bash
set -euo pipefail

# Environment and compiled program
machine="macbook-m5pro-docker"
dolfinx_version="0.9.0"
degree=8
cells_per_direction=32
ranks=8

timestamp=$(date +%Y%m%d-%H%M%S)
result_dir="results/${machine}/dolfinx-${dolfinx_version}"
result_dir+="/${timestamp}_p${degree}_n${cells_per_direction}_r${ranks}"

mkdir -p "$(dirname "$result_dir")"
mkdir "$result_dir"

for run in 1 2 3; do
    echo "Running ${run}/3 → ${result_dir}"

    mpirun -n "$ranks" -bind-to core -map-by core \
        ./build/MEASURE_COMPUTATION_TO_COMMUNICATION \
        "${result_dir}/run_${run}.csv" \
        > "${result_dir}/run_${run}.log" 2>&1
done

echo "Results saved in: ${result_dir}"