#!/usr/bin/env bash
# Benchmark a Quad-250 checkpoint on training layouts (1-16) and held-out layouts (201-216).
# Usage: scripts/benchmark_quad250.sh <checkpoint.pt|dir> [extra benchmark.py args]
set -euo pipefail
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkpoint="${1:?checkpoint path required}"
shift
isaaclab_sh="${ISAACLAB_SH:-/home/user/IsaacLab/isaaclab.sh}"
log_dir="${workspace_root}/logs/benchmarks"
mkdir -p "${log_dir}"
stamp="$(date +%Y-%m-%d_%H-%M-%S)"

run() {
    local name="$1"
    shift
    echo "[benchmark_quad250] ${name}: layouts $*"
    "${isaaclab_sh}" -p "${workspace_root}/scripts/benchmark.py" --headless \
        --task AeroStrike-Quad250-Navigation-Direct-v0 \
        --checkpoint "${checkpoint}" --num_envs 32 --episodes 96 --max_steps 20000 \
        env.routes_per_layout=1 "${extra[@]}" --layout_seeds "$@" 2>&1 | tee "${log_dir}/quad250_${name}_${stamp}.log" \
        | grep -E "^\[INFO\]: (Success|Collision|Timeout) rate|Mean (forward )?speed|Mean min ray|Layout seed [0-9]+:|Benchmark gate|ERROR" || true
}

extra=("$@")
run train 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16
run heldout 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216
