#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

read_path() {
    local label="$1" default="${2:-}" path
    if [[ -n "$default" ]]; then
        printf '%s [%s]: ' "$label" "$default" >&2
    else
        printf '%s: ' "$label" >&2
    fi
    IFS= read -er path || die "Input ended before installation could start."
    path="${path:-$default}"
    [[ -n "$path" ]] || die "$label is required."
    case "$path" in
        \~) path="$HOME" ;;
        \~/*) path="$HOME/${path:2}" ;;
    esac
    realpath -m -- "$path"
}

has_gfx906_tensile() {
    local file
    for file in "$1"/TensileLibrary*gfx906*.dat "$1"/gfx906/TensileLibrary*gfx906*.dat; do
        if [[ -f "$file" && -r "$file" ]]; then
            return 0
        fi
    done
    return 1
}

if [[ "${1:-}" == --help ]]; then
    printf 'Usage: %s\nInstall the prebuilt vLLM wheel with the local ROCm 10.2 gfx906 release packages.\n' "$0"
    exit 0
fi
[[ $# -eq 0 ]] || die "Use --help for usage."
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
    || die "The gfx906 wheels require Linux x86_64."
command -v uv >/dev/null || die "Install uv from https://docs.astral.sh/uv/getting-started/installation/ and try again."
command -v cc >/dev/null || die "A C compiler is required by Triton at runtime. On Ubuntu, install gcc."

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
rocm_dir="$(read_path 'ROCm 10.2 installation directory' /opt/rocm/core-10.2)"
[[ -x "$rocm_dir/bin/hipcc" && -r "$rocm_dir/lib/libamdhip64.so" ]] \
    || die "Expected bin/hipcc and lib/libamdhip64.so under $rocm_dir. Install the ROCm runtime and development components."
if [[ -r "$rocm_dir/.info/version" ]]; then
    rocm_version="$(<"$rocm_dir/.info/version")"
    [[ "$rocm_version" == 10.2 || "$rocm_version" == 10.2.* ]] \
        || die "ROCm 10.2 is required. Found $rocm_version under $rocm_dir."
fi

tensile_dir="$rocm_dir/lib/rocblas/library"
if ! has_gfx906_tensile "$tensile_dir"; then
    printf 'gfx906 Tensile files were not found in %s.\n' "$tensile_dir" >&2
    tensile_dir="$(read_path 'Directory containing the gfx906 Tensile files')"
    has_gfx906_tensile "$tensile_dir" || die "No readable gfx906 Tensile library files in $tensile_dir."
fi

wheel_dir="$(read_path 'Directory containing the vLLM and gfx906 dependency wheels')"
[[ -d "$wheel_dir" ]] || die "Wheel directory does not exist: $wheel_dir"
wheel_names=(
    torch-2.15.0+rocm10.2.0.gfx906-cp311-cp311-linux_x86_64.whl
    torchvision-0.29.2+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl
    torchaudio-2.11.1+rocm10.2.0.gfx906-py3-none-linux_x86_64.whl
    triton-3.9.0+git0a6e13e6.rocm10.2.0-cp311-cp311-linux_x86_64.whl
)
wheels=()
for name in "${wheel_names[@]}"; do
    wheel="$wheel_dir/$name"
    [[ -f "$wheel" && -r "$wheel" ]] || die "Missing wheel: $wheel"
    wheels+=("$wheel")
done

shopt -s nullglob
vllm_wheels=("$wheel_dir"/vllm-*+*rocm102.gfx906-*-linux_x86_64.whl)
shopt -u nullglob
case "${#vllm_wheels[@]}" in
    0) die "No ROCm 10.2 gfx906 vLLM wheel found in $wheel_dir. Get the wheel from https://github.com/ttdxq/gfx906-vllm/releases." ;;
    1) vllm_wheel="${vllm_wheels[0]}" ;;
    *) die "More than one gfx906 vLLM wheel found in $wheel_dir. Keep only the version you want to install in that directory." ;;
esac
[[ -f "$vllm_wheel" && -r "$vllm_wheel" ]] || die "Cannot read vLLM wheel: $vllm_wheel"

rccl_archive="$wheel_dir/rccl-gfx906-2.32.3-rocm10.2.tar.gz"
if [[ ! -f "$rccl_archive" || ! -r "$rccl_archive" ]]; then
    rccl_archive="$(read_path 'Path to the RCCL 2.32.3 gfx906 .tar.gz archive')"
fi
[[ -f "$rccl_archive" && -r "$rccl_archive" ]] || die "Cannot read RCCL archive: $rccl_archive"

venv_dir="$repo_dir/.venv"
marker="$venv_dir/.vllm-gfx906"
if [[ -e "$venv_dir" || -L "$venv_dir" ]]; then
    [[ ! -L "$venv_dir" && -f "$marker" ]] \
        || die "$venv_dir already exists and belongs to another installation. Use a fresh checkout or move it aside."
else
    mkdir -- "$venv_dir"
    touch -- "$marker"
fi

cd -- "$repo_dir"
if [[ ! -x "$venv_dir/bin/python" ]]; then
    uv venv --no-project --allow-existing --python 3.11 "$venv_dir"
fi

rccl_dir="$venv_dir/rccl-2.32.3"
mkdir -p -- "$rccl_dir"
tar -xzf "$rccl_archive" --no-same-owner --no-same-permissions --strip-components=1 -C "$rccl_dir"
[[ -r "$rccl_dir/lib/librccl.so" && -r "$rccl_dir/lib/librccl.so.1" ]] \
    || die "The archive did not supply librccl.so and librccl.so.1."

runtime_env="$(mktemp "$venv_dir/bin/.gfx906-env.XXXXXX")"
trap 'rm -f -- "$runtime_env"' EXIT
# Expand the inherited paths when the launcher is run.
# shellcheck disable=SC2016
{
    printf 'export ROCM_HOME=%q\n' "$rocm_dir"
    printf 'export ROCBLAS_TENSILE_LIBPATH=%q\n' "$tensile_dir"
    printf 'export VLLM_NCCL_SO_PATH=%q\n' "$rccl_dir/lib/librccl.so"
    printf 'export PATH=%q:"$ROCM_HOME/bin:$PATH"\n' "$venv_dir/bin"
    printf 'export LD_LIBRARY_PATH=%q:"$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' "$rccl_dir/lib"
    printf '%s\n' 'export ROCM_PATH="$ROCM_HOME"' \
        'export TRITON_LIBHIP_PATH="$ROCM_HOME/lib/libamdhip64.so"'
} > "$runtime_env"
# shellcheck source=/dev/null
source "$runtime_env"

uv pip install --python "$venv_dir/bin/python" "$vllm_wheel" "${wheels[@]}" \
    'amdsmi==27.2.0'

mv -- "$runtime_env" "$venv_dir/bin/.gfx906-env"
launcher="$venv_dir/bin/vllm-gfx906"
cat > "$launcher" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
bin_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=/dev/null
source "$bin_dir/.gfx906-env"
exec "$bin_dir/vllm" "$@"
LAUNCHER
chmod +x -- "$launcher"
printf '\nInstallation complete. Start a server with:\n  %q serve Qwen/Qwen3.5-0.8B\n' "$launcher"
