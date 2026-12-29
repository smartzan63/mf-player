#!/usr/bin/env bash
# Build the arm64 Media3 audio extension for API 23. See app/libs/README.md.
set -euo pipefail
export LC_ALL=C
root="$(cd "${1:?pass an existing work directory}" && pwd)"
cd "$root"
src="$root/ffmpeg"
if [[ ! -d "$src" ]]; then
    mkdir "$src"
    tar -xzf src/ffmpeg.tar.gz --strip-components=1 -C "$src"
fi
mkdir -p obj jni/arm64-v8a
if [[ -n "${ANDROID_NDK_HOME:-}" ]]; then
    tools="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
    [[ -x "$tools/aarch64-linux-android23-clang" ]] || { echo "Missing API 23 compiler in $tools" >&2; exit 1; }
    export PATH="$tools:$PATH"
    cc=aarch64-linux-android23-clang
    cxx=aarch64-linux-android23-clang++
    flags=()
else
    : "${ANDROID_SYSROOT:?set ANDROID_NDK_HOME or use native Clang with ANDROID_SYSROOT}"
    cc=clang
    cxx=clang++
    flags=(--target=aarch64-linux-android23 --sysroot="$ANDROID_SYSROOT" -fno-termux-rpath)
fi
decoders=vorbis,opus,flac,alac,pcm_mulaw,pcm_alaw,mp3,amrnb,amrwb,aac,ac3,eac3,dca,mlp,truehd
cd obj
if [[ "${2:-}" != --relink || ! -s ffbuild/config.mak ]]; then
    bash ../ffmpeg/configure --arch=aarch64 --cpu=armv8-a --target-os=android --enable-cross-compile \
        --cc="$cc" --cxx="$cxx" --ar=llvm-ar --nm=llvm-nm --ranlib=llvm-ranlib --strip=llvm-strip \
        --extra-cflags="${flags[*]}" --extra-ldflags="${flags[*]}" --extra-ldexeflags=-pie \
        --enable-pic --enable-static --disable-shared --disable-doc --disable-programs \
        --disable-everything --disable-avdevice --disable-avformat --disable-swscale \
        --disable-postproc --disable-avfilter --disable-symver --enable-swresample \
        --disable-v4l2-m2m --disable-vulkan --disable-autodetect --disable-debug \
        --disable-gpl --disable-nonfree --enable-decoder="$decoders"
fi
for feature in GPL NONFREE VERSION3; do
    grep -Fxq "#define CONFIG_$feature 0" config.h || { echo "Check CONFIG_$feature in config.h" >&2; exit 1; }
done
diff -u <(tr , '\n' <<< "$decoders" | sort) \
    <(sed -n 's/.*\&ff_\(.*\)_decoder,.*/\1/p' libavcodec/codec_list.c | sort)
make -j"${JOBS:-2}"
if [[ "${2:-}" != --relink ]]; then
    "$cxx" "${flags[@]}" -std=c++11 -O2 -fPIC -fvisibility=hidden -fno-exceptions -fno-rtti \
        -I. -I../ffmpeg -c ../src/jni/ffmpeg_jni.cc -o wrapper.o
fi
so=../jni/arm64-v8a/libffmpegJNI.so
"$cc" "${flags[@]}" -shared -Wl,-z,defs,-z,max-page-size=16384,--exclude-libs,ALL,-Bsymbolic,-soname,libffmpegJNI.so \
    -o "$so" wrapper.o libswresample/libswresample.a libavcodec/libavcodec.a libavutil/libavutil.a -llog -lm
llvm-strip --strip-unneeded "$so"
llvm-nm -D --defined-only "$so" | grep ' T JNI_OnLoad$'
sha256sum "$so"
