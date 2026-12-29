#!/usr/bin/env bash
# Build the arm64 debug APK. Extra arguments go to Gradle.
set -euo pipefail
cd "$(dirname "$0")/../.."
flags=(-PabiFilter=arm64-v8a)
native=()
unset QNN_SDK_INCLUDE
if [[ ${1:-} == --npu ]]; then
    shift
    native=(--npu)
    flags+=(-PpreparedNpu=true)
fi
python3 scripts/ci/fetch-media3.py
bash native/build-android.sh "${native[@]}"
bash "${GRADLE_CMD:-./gradlew}" "${flags[@]}" "$@" :app:assembleLatestUniversalDebug
if (( ${#native[@]} )); then
    python3 scripts/ci/qnn.py app/build/outputs/apk/latestUniversal/debug/*.apk
fi
