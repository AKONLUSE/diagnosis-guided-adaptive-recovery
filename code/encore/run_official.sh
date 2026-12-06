set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
runtime_python="$repo_dir/.venv/bin/python"
runtime_check_args=()
if [[ "${1:-}" == '--graspvla' ]]; then
    shift
    runtime_python="$repo_dir/.venv-graspvla/bin/python"
    runtime_check_args=(--graspvla)
fi
if [[ ! -x "$runtime_python" ]]; then
    printf '%s\n' 'Missing runtime environment; see the Encore code guide (README.md)' >&2
    exit 2
fi
runtime_bin_dir="$(cd -- "$(dirname -- "$runtime_python")" && pwd -P)"
runtime_python="$runtime_bin_dir/$(basename -- "$runtime_python")"
export DIMURE_ENCORE_ROOT="${DIMURE_ENCORE_ROOT:-$repo_dir/dependencies/encore}"
export DIMURE_POSE_ROOT="${DIMURE_POSE_ROOT:-$repo_dir/dependencies/pose}"
export DIMURE_LIBERO_SOURCE="${DIMURE_LIBERO_SOURCE:-$repo_dir/dependencies/libero_python}"
export PYTHONPATH="$DIMURE_ENCORE_ROOT:$DIMURE_POSE_ROOT:$DIMURE_LIBERO_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
for physical_index in ${CUDA_VISIBLE_DEVICES//,/ } "$MUJOCO_EGL_DEVICE_ID"; do
    if [[ ! "$physical_index" =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf '%s\n' 'Use explicit nonnegative physical GPU indices.' >&2
        exit 2
    fi
done
cd -- "$repo_dir"
"$runtime_python" -B main/runtime/official_runtime.py --quiet "${runtime_check_args[@]}"
if (( ${#runtime_check_args[@]} )); then
    cd -- "$repo_dir/dependencies/graspvla_server"
fi
exec "$runtime_python" -B "$@"
