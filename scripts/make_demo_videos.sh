#!/usr/bin/env bash
# Render the submission videos (dark cinematic + bright presentation) and join the clips.
#
#   scripts/make_demo_videos.sh [--checkpoint PATH] [--path-tracing] [--seeds "205 202 215"]
#
# Output: outputs/videos/aerostrike_quad250_{dark,bright}.mp4 (+ per-layout clips in outputs/videos/clips/)
set -euo pipefail
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
isaaclab_sh="${ISAACLAB_SH:-/home/user/IsaacLab/isaaclab.sh}"
checkpoint_args=()
render_args=()
seeds="205 202 215"   # held-out layouts the policy flies cleanly (see the run note for all rates)
looks="dark bright"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint) checkpoint_args=(--checkpoint "$2"); shift 2 ;;
        --path-tracing) render_args+=(--path_tracing); shift ;;
        --seeds) seeds="$2"; shift 2 ;;
        --looks) looks="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

out_dir="${workspace_root}/outputs/videos"
clip_dir="${out_dir}/clips"
mkdir -p "${clip_dir}"
ffmpeg_bin="$("${isaaclab_sh}" -p -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null | tail -n 1)"

for look in ${looks}; do
    list_file="${clip_dir}/${look}_list.txt"
    : > "${list_file}"
    for seed in ${seeds}; do
        clip="${clip_dir}/${look}_${seed}.mp4"
        for attempt in 1 2; do  # Isaac Sim occasionally crashes when launched right after another instance
            rm -f "${clip}"  # never keep a partial clip from a failed attempt
            if "${isaaclab_sh}" -p "${workspace_root}/scripts/render_demo.py" --look "${look}" \
                --layout_seed "${seed}" --output "${clip}" "${checkpoint_args[@]}" "${render_args[@]}" \
                2>&1 | grep -E "^\[render\]|Traceback|Error:" ; then
                [[ -s "${clip}" ]] && break
            fi
            rm -f "${clip}"
            echo "[make_demo_videos] retry ${look} ${seed} (attempt ${attempt} failed)"
            sleep 5
        done
        [[ -s "${clip}" ]] && echo "file '${clip}'" >> "${list_file}"
    done
    "${ffmpeg_bin}" -y -loglevel error -f concat -safe 0 -i "${list_file}" -c copy \
        "${out_dir}/aerostrike_quad250_${look}.mp4"
    echo "[make_demo_videos] wrote ${out_dir}/aerostrike_quad250_${look}.mp4"
done
