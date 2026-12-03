#!/usr/bin/env bash
# From the v909 source root after sourcing build/envsetup.sh and running lunch:
#   bash vendor/rife_memc/tools/build_and_pack.sh [path_to_rknn_model]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_PATH="${1:-${REPO_DIR}/models/rife_v46_block0_256x160_rk3568.rknn}"
OUT_BUNDLE="${REPO_DIR}/out/rife_memc_bundle"

if [[ -z "${ANDROID_PRODUCT_OUT:-}" ]]; then
    echo "[ERR] Run source build/envsetup.sh and lunch in the v909 source tree first." >&2
    exit 1
fi

# m is a Bash function and is not inherited by a fresh Bash process.
# Android's envsetup.sh/m references unset variables like $TOP, so disable nounset around it.
set +u
if ! declare -F m >/dev/null; then
    source "${ANDROID_BUILD_TOP:-$PWD}/build/envsetup.sh"
fi

echo "[1/3] Building the 32-bit Codec2 plugin and 64-bit engine..."
m libc2filterplugin rife_memc
set -u

BIN_64="${ANDROID_PRODUCT_OUT}/system/bin/rife_memc"
PLUGIN_32="${ANDROID_PRODUCT_OUT}/vendor/lib/libc2filterplugin.so"

echo "[2/3] Verifying ELF architectures..."
BIN_TYPE="$(file -b "${BIN_64}")"
PLUGIN_TYPE="$(file -b "${PLUGIN_32}")"
printf '%s: %s\n' "${BIN_64}" "${BIN_TYPE}" "${PLUGIN_32}" "${PLUGIN_TYPE}"
if [[ "$BIN_TYPE" != *"ELF 64-bit"* || "$BIN_TYPE" != *"ARM aarch64"* ||
      "$PLUGIN_TYPE" != *"ELF 32-bit"* || "$PLUGIN_TYPE" != *"shared object, ARM,"* ]]; then
    echo "[ERR] Expected an AArch64 engine and an ARM32 shared object." >&2
    exit 1
fi

if [[ ! -s "${MODEL_PATH}" ]]; then
    printf '[ERR] RKNN model missing or empty at %s\n' "${MODEL_PATH}" >&2
    printf 'Export it with Python 3.8 and RKNN Toolkit2 1.4.0, then re-run this script.\n' >&2
    printf '  python3 %q --arch block0 --width 256 --height 160 --quant hybrid --output %q\n' \
        "${REPO_DIR}/tools/export_rife_rknn.py" "${MODEL_PATH}" >&2
    exit 1
fi

echo "[3/3] Packing ${OUT_BUNDLE}..."
python3 "${REPO_DIR}/tools/pack_bundle.py" \
    --bin "${BIN_64}" \
    --plugin "${PLUGIN_32}" \
    --model "${MODEL_PATH}" \
    --out "${OUT_BUNDLE}"

printf '\n[READY] RK3568B2 board commands\n'
printf '  adb push %q /data/local/tmp/rife_memc\n' "${OUT_BUNDLE}"
echo '  adb shell chmod +x /data/local/tmp/rife_memc'
echo '  adb shell /data/local/tmp/rife_memc --bench --demo-split'
echo '  adb root && adb wait-for-device'
echo '  adb shell -t /data/local/tmp/rife_memc --hud-pos top-right --demo-split'
