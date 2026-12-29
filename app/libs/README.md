# Build or relink the FFmpeg audio decoder

The arm64 release uses FFmpeg 6.1.7 (LGPL 2.1 or later) and the Media3 1.11.1
extension (Apache 2.0). The extension links libavcodec, libavutil and
libswresample into `libffmpegJNI.so`. The build targets Android API 23.

Use a Linux x86-64 host with Bash, GNU Make, tar, Python 3 and Android NDK
29.0.14206865. Set `ANDROID_NDK_HOME` to the NDK directory.

## Build from the player checkout

From the repository root, choose an empty work directory outside the checkout.
The Python script checks each downloaded file against its pinned SHA-256.

```sh
work="$(mktemp -d)"
python3 scripts/ci/ffmpeg.py "$work"
bash scripts/ci/build-ffmpeg.sh "$work"
```

The build enables vorbis, opus, flac, alac, pcm_mulaw, pcm_alaw, mp3, amrnb,
amrwb, aac, ac3, eac3, dca, mlp and truehd. It checks the decoder list and
rejects GPL, nonfree and version 3 configurations.

## Relink from the release source archive

Extract the archive into an empty directory. From that directory, run:

```sh
work="$PWD"
mkdir ffmpeg
tar -xzf src/ffmpeg.tar.gz --strip-components=1 -C ffmpeg
```

Edit the sources in `ffmpeg/`. Run `bash build-ffmpeg.sh "$work" --relink` to
compile the library and link it with the supplied `obj/wrapper.o`. Omit
`--relink` to compile the JNI wrapper from source too. The output is
`jni/arm64-v8a/libffmpegJNI.so`.

## Package the decoder

From the player checkout, follow the native build steps in the main README.
Keep `work` set to the absolute path used above.

```sh
./gradlew -PabiFilter=arm64-v8a -PffmpegDir="$work" :app:assembleLatestUniversalDebug
```

Gradle compiles the Java wrapper from `src/java` in the work directory,
excludes the inherited FFmpeg AAR and packages the new library and licences.
Use the same properties for Play bundles. Sign modified builds with your own
key. Android requires matching signatures to update an installed app.
