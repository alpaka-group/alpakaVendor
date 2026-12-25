#!/usr/bin/env bash
# SPDX-FileCopyrightText: René Widera
# SPDX-License-Identifier: MPL-2.0
#
# Repository-owned runner for the sorting build presets. It configures and builds a named CMake preset, runs the
# selected CTest label with JUnit output, and stores logs and tool versions in build/logs/<preset>.
#
# Usage:
#   script/sort/runSortJob.sh <preset> [ctest-label] [extra cmake args...]
#
# Examples:
#   script/sort/runSortJob.sh rel-sort-serial sort
#   script/sort/runSortJob.sh rel-sort-omp sort
#   script/sort/runSortJob.sh rel-sort-cuda-omp sort
#   script/sort/runSortJob.sh rel-sort-hip sort
#
# Environment:
#   AVSORT_LABEL  CTest label when the second argument is omitted (default: sort)
#   AVSORT_JOBS   parallel build jobs (default: nproc)
#
# The sorting presets keep alpakaV_DOCS=OFF because sorting-only configurations disable the FFT/BLAS vendor
# dependencies; the tutorial example is compiled in the full documentation presets. The install-and-consume test is
# part of the `sort` and `sort-consumer` labels.

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <preset> [ctest-label] [extra cmake args...]" >&2
    exit 2
fi

preset="$1"
label="${2:-${AVSORT_LABEL:-sort}}"
if [ "$#" -ge 2 ]; then
    shift 2
else
    shift 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

build_dir="build/${preset}"
log_dir="${repo_root}/build/logs/${preset}"
jobs="${AVSORT_JOBS:-$(nproc 2>/dev/null || echo 2)}"
mkdir -p "${log_dir}"

{
    uname -a
    cmake --version | head -n 1
    for compiler in g++ clang++ nvcc hipcc icpx; do
        if command -v "${compiler}" > /dev/null 2>&1; then
            echo "== ${compiler} =="
            "${compiler}" --version | head -n 1
        fi
    done
} > "${log_dir}/versions.txt"

echo "== configure ${preset} =="
cmake --preset "${preset}" "$@" 2>&1 | tee "${log_dir}/configure.log"

echo "== build ${preset} =="
cmake --build "${build_dir}" -j "${jobs}" 2>&1 | tee "${log_dir}/build.log"

echo "== test label '${label}' =="
ctest \
    --test-dir "${build_dir}" \
    -L "${label}" \
    --output-on-failure \
    --no-tests=error \
    --output-junit "${log_dir}/${label}.xml" 2>&1 | tee "${log_dir}/ctest-${label}.log"
