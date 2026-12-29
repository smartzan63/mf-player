#!/usr/bin/env bash
# Build the arm64 Media3 AV1 decoder with dav1d for API 23.
set -euo pipefail
export LC_ALL=C
cd "${1:?pass the AV1 work directory}"
for lib in dav1d cpu_features; do
    if [[ ! -d "$lib" ]]; then
        mkdir "$lib"
        tar -xzf "src/$lib.tar.gz" --strip-components=1 -C "$lib"
    fi
done
if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
    export PATH="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"
    cc=aarch64-linux-android23-clang
    cxx=aarch64-linux-android23-clang++
    flags=()
else
    : "${ANDROID_SYSROOT:?set ANDROID_NDK_HOME or use native Clang with ANDROID_SYSROOT}"
    cc=clang
    cxx=clang++
    flags=(--target=aarch64-linux-android23 --sysroot="$ANDROID_SYSROOT" -fno-termux-rpath)
fi
{
    echo '[binaries]'
    printf "c = ['%s'" "$cc"
    for flag in "${flags[@]}"; do printf ", '%s'" "$flag"; done
    echo ']'
    echo "ar = 'llvm-ar'"
    echo "strip = 'llvm-strip'"
    sed -n '/^\[properties\]/,$p' dav1d/package/crossfiles/aarch64-android.meson
} > android.meson
python3 -m mesonbuild.mesonmain setup obj dav1d --cross-file=android.meson \
    --default-library=static --buildtype=release -Db_staticpic=true \
    -Denable_asm=true -Denable_tools=false -Denable_tests=false
ninja -C obj -j "${JOBS:-2}" src/libdav1d.a
mkdir -p jni/arm64-v8a
so=jni/arm64-v8a/libdav1dJNI.so
"$cxx" "${flags[@]}" -std=c++14 -O2 -fPIC -fvisibility=hidden -fvisibility-inlines-hidden \
    -Icpu_features/include -Idav1d/include -Iobj/include -shared -nostdlib++ \
    -Wl,-z,defs,-z,max-page-size=16384,--exclude-libs,ALL,-soname,libdav1dJNI.so \
    src/jni/dav1d_jni.cc src/jni/cpu_info.cc obj/src/libdav1d.a -lc++_static -lc++abi -landroid -llog -o "$so"
llvm-strip --strip-unneeded "$so"
llvm-nm -D --defined-only "$so" | grep ' T JNI_OnLoad$'
sha256sum "$so"
# The r29 toolchain notice contains consecutive libc++ and libc++abi sections.
# Pin the document before extracting them, so an NDK update fails visibly.
notice="${NDK_NOTICE:-${ANDROID_NDK_HOME:-}/NOTICE.toolchain}"
echo "789714a9076571c580cf531bdcebec776a4d889c12c3c1108adafc6e4338710a  $notice" | sha256sum -c -
{
    echo "dav1d"
    # Preserve the individual author lines from the ARM and common sources.
    grep -h 'Copyright' dav1d/src/*.{h,c} dav1d/src/arm/*.h dav1d/src/arm/64/*.S \
        dav1d/include/{common,dav1d}/*.h | sed 's/^[ *]*//' | sort -u
    cat dav1d/COPYING
    echo
    echo "Google cpu_features"
    grep '^// Copyright' cpu_features/include/cpu_features_macros.h | sed 's,^// ,,'
    cat cpu_features/LICENSE
    echo
    echo "Android NDK r29 libc++ and libc++abi"
    sed -n '2425,3048p' "$notice"
} > AV1_NOTICES.txt
