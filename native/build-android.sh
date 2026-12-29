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
mkdir -p "$OUT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384"
cd "$ROOT"
FEATURES=()
if [[ -n "${QNN_SDK_INCLUDE:-}" ]]; then FEATURES=(--features qnn); fi
cargo build --locked --release --target aarch64-linux-android -p smooth-frame-bridge --lib --jobs "${CARGO_BUILD_JOBS:-4}" "${FEATURES[@]}"
cp "$CARGO_TARGET_DIR/aarch64-linux-android/release/libsmoothframes.so" "$OUT/"
printf 'Own GPU interpolation library ready: %s\n' "$OUT"
