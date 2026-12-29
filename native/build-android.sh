#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
    TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER:-$TC/aarch64-linux-android24-clang}"
    export SMOOTH_QNN_CC="${SMOOTH_QNN_CC:-$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER}"
    export SMOOTH_QNN_AR="${SMOOTH_QNN_AR:-$TC/llvm-ar}"
fi
OUT="$ROOT/app/src/main/jniLibsOwn/arm64-v8a"
if [[ ${1:-} == --npu ]]; then
    python3 "$ROOT/scripts/ci/qnn.py" --prepare
    export QNN_SDK_INCLUDE="$ROOT/vendor/npu/include/QNN"
    OUT="$ROOT/vendor/npu/jni/arm64-v8a"
fi
mkdir -p "$OUT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384"
if [[ -n ${HOME:-} && "$HOME" != *" "* ]]; then
    export RUSTFLAGS="$RUSTFLAGS --remap-path-prefix=$HOME=/build"
fi
cd "$ROOT"
FEATURES=()
if [[ -n "${QNN_SDK_INCLUDE:-}" ]]; then FEATURES=(--features qnn); fi
cargo build --locked --release --target aarch64-linux-android -p smooth-frame-bridge --lib --jobs "${CARGO_BUILD_JOBS:-4}" "${FEATURES[@]}"
cp "$CARGO_TARGET_DIR/aarch64-linux-android/release/libsmoothframes.so" "$OUT/"
printf 'Native interpolation library ready: %s\n' "$OUT"
