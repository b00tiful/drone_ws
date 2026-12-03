#!/usr/bin/env bash
# Benchmark a CWU checkpoint: procedural rack layouts (train 1-16, held-out 201-216) and the real
# NVIDIA warehouse routes (configs/real_warehouse_routes.yaml). Success = hold at the goal.
# Usage: scripts/benchmark_cwu.sh <checkpoint.pt|dir> [sets: train heldout real] [-- extra hydra args]
set -euo pipefail
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkpoint="${1:?checkpoint path required}"
shift
sets=()
while [[ $# -gt 0 && "$1" != "--" ]]; do sets+=("$1"); shift; done
[[ $# -gt 0 ]] && shift
extra=("$@")
[[ ${#sets[@]} -eq 0 ]] && sets=(train heldout real)
isaaclab_sh="${ISAACLAB_SH:-/home/user/IsaacLab/isaaclab.sh}"
log_dir="${workspace_root}/logs/benchmarks"
mkdir -p "${log_dir}"
stamp="$(date +%Y-%m-%d_%H-%M-%S)"
task=AeroStrike-Quad250-CWU-Navigation-Direct-v0

run() {
    local name="$1"
    shift
    echo "[benchmark_cwu] ${name}"
    for attempt in 1 2; do  # back-to-back Isaac launches occasionally crash
        if "${isaaclab_sh}" -p "${workspace_root}/scripts/benchmark.py" --headless --task "${task}" \
            --checkpoint "${checkpoint}" "$@" 2>&1 | tee "${log_dir}/cwu_${name}_${stamp}.log" \
            | grep -E "^\[INFO\]: (Success|Collision|Timeout) rate|Mean (forward )?speed m|Mean final goal|Mean time to goal|Mean min ray|Episodes completed|ERROR|Traceback"; then
            grep -q "Success rate" "${log_dir}/cwu_${name}_${stamp}.log" && return 0
        fi
        echo "[benchmark_cwu] retry ${name} (attempt ${attempt} failed)"
        sleep 5
    done
}

for set in "${sets[@]}"; do
    case "${set}" in
        train) run train --num_envs 32 --episodes 96 --max_steps 30000 env.routes_per_layout=1 "${extra[@]}" \
            --layout_seeds 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 ;;
        heldout) run heldout --num_envs 32 --episodes 96 --max_steps 30000 env.routes_per_layout=1 "${extra[@]}" \
            --layout_seeds 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 ;;
        real) run real --num_envs 10 --episodes 30 --max_steps 20000 env.routes_per_layout=1 \
            env.warehouse_scene_variant=nvidia \
            "env.warehouse_scene_config_path=${workspace_root}/configs/scene_nvidia_warehouse.yaml" \
            env.scene.env_spacing=90.0 "${extra[@]}" ;;
        *) echo "unknown set ${set}"; exit 2 ;;
    esac
done
