#!/usr/bin/env bash
# Render the night-warehouse deliverable: one clip per route (title card on the first only), then
# join them into outputs/videos/aerostrike_quad250_night.mp4.
# Usage: scripts/make_cwu_video.sh --checkpoint PATH --routes "real_02 real_00 real_07" [--path-tracing]
#        [--width 1920 --height 1080] [--goal-capture 2.0] [--output FILE]
set -euo pipefail
workspace_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
isaaclab_sh="${ISAACLAB_SH:-/home/user/IsaacLab/isaaclab.sh}"
checkpoint=""
routes="real_02 real_00 real_07"
output="${workspace_root}/outputs/videos/aerostrike_quad250_night.mp4"
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint) checkpoint="$2"; shift 2 ;;
        --routes) routes="$2"; shift 2 ;;
        --output) output="$2"; shift 2 ;;
        --path-tracing) extra+=(--path_tracing); shift ;;
        --width|--height|--subframes) extra+=("--${1#--}" "$2"); shift 2 ;;
        --goal-capture) extra+=(--goal_capture_m "$2"); shift 2 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
[[ -n "${checkpoint}" ]] || { echo "--checkpoint required" >&2; exit 2; }
clip_dir="${workspace_root}/outputs/videos/clips_night"
mkdir -p "${clip_dir}"
ffmpeg_bin="$("${isaaclab_sh}" -p -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null | tail -n 1)"
list_file="${clip_dir}/list.txt"
: > "${list_file}"
first=true
for route in ${routes}; do
    clip="${clip_dir}/${route}.mp4"
    title=()
    if [[ "${first}" == "true" ]]; then title=(--title); fi
    for attempt in 1 2; do  # Isaac Sim occasionally crashes when launched right after another instance
        rm -f "${clip}"
        "${isaaclab_sh}" -p "${workspace_root}/scripts/render_cwu.py" --route "${route}" --checkpoint "${checkpoint}" \
            --output "${clip}" "${title[@]}" "${extra[@]}" 2>&1 | grep -E "^\[render\]|Traceback|Error:" || true
        [[ -s "${clip}" ]] && break
        echo "[make_cwu_video] retry ${route} (attempt ${attempt} failed)"
        sleep 5
    done
    if [[ -s "${clip}" ]]; then
        echo "file '${clip}'" >> "${list_file}"
        first=false
    fi
done
"${ffmpeg_bin}" -y -loglevel error -f concat -safe 0 -i "${list_file}" -c copy "${output}"
echo "[make_cwu_video] wrote ${output}"
