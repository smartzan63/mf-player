# ![MF Player](docs/images/mf-player.svg)

MF Player (Motionfill) is a free Android video player that makes motion smoother. It generates frames on your device as you watch. You can play a 24 fps video with a 60 fps target, aim for your screen’s maximum refresh rate, or keep the original frame rate.

MF Player has no ads, tracking or in-app purchases. You can use it without an account.

[Build from source](#build-from-source) · [How it works](#how-frame-interpolation-works) · [Privacy](docs/privacy.md) · [Contribute](CONTRIBUTING.md)

## Try it

This is a source preview for local builds. The public build uses the GPU. There is no official APK yet. See the [outstanding decoder checks](THIRD_PARTY_NOTICES.md) before distributing a build.

1. Open a file, folder or stream. A slow camera pan makes the difference easy to see.
2. Tap the three ascending bars in the playback controls to open Motion interpolation.
3. Switch between Off and 60 fps. Try Screen maximum on a high refresh rate display. The FPS overlay shows the rate your device delivers.

[![MF Player showing 60 fps, CPU and GPU load on the left and a 23.976 fps source with a 60 fps target on the right](docs/images/motion.png)](docs/images/motion.png)

The panel on the right sets the target. The counter on the left measures the output over the last second. This example shows the [test clip](app/src/main/res/raw/perf_test.mp4) playing on a loop. Results vary with the video, device and temperature.

To see the same graph, open Settings → General, turn on FPS counter and choose FPS and system under FPS counter mode. This screenshot uses the top left position at 85% size. CPU load refers to the app, with 100% equal to one core. GPU readings depend on the device.

<details>
<summary>Show playback controls without the overlay</summary>

![MF Player paused on a landscape with wind turbines at sunset](docs/images/player.png)

</details>

## Features

- Choose from five quality levels, from Saver to Maximum. The performance test in Settings checks which levels your device can sustain.
- Play local files, folders in natural order, and network streams over HTTP, HTTPS or RTSP. Streaming formats include DASH, HLS and SmoothStreaming.
- Select audio and subtitle tracks, load external subtitles, adjust speed, boost volume or skip silence. The Universal edition can also search OpenSubtitles.
- Swipe or double tap to seek, swipe vertically for brightness or volume, and pinch to zoom. Picture-in-picture keeps playback visible in other apps.
- Use the FPS overlay for a ten-second graph. An optional view adds temperatures, clock speeds and load.

<details>
<summary>Supported formats and playback options</summary>

Supported formats (from Media3 and the bundled extensions):

- Audio: Vorbis, Opus, FLAC, ALAC, PCM/WAVE (mu-law, A-law), MP1, MP2, MP3, AMR (NB, WB), AAC (LC, ELD, HE; xHE on Android 9+), AC-3, E-AC-3, DTS, DTS-HD, TrueHD, IAMF, MPEG-H.
- Video: H.263, H.264 AVC, H.265 HEVC, MPEG-4 SP, VP8, VP9, AV1.
- Containers: MP4, MOV, WebM, MKV, Ogg, MPEG-TS, MPEG-PS, FLV, AVI.
- Subtitles: SRT, SSA/ASS (limited styling), TTML, VTT, DVB.

To change the subtitle font, size or colour, open the system caption settings (long tap the subtitle button).

The player also supports repeat, fit and crop modes, screen locking, automatic frame rate matching with interpolation off, and pausing when headphones disconnect. Codec support depends on the device and the decoder extensions in the build.

</details>

## How frame interpolation works

A 60 Hz screen refreshes every 16.7 ms. A 24 fps video supplies a frame every 41.7 ms. During a camera pan, repeating each frame for two or three refreshes can make movement look uneven.

MF Player builds on [Just Player 0.218](https://github.com/moneytoo/Player/tree/c593ac3f5ca0784d06f424984abf8650f5bd1f8b). Media3 decodes the video. The [Vulkan renderer](native/framebridge/src/vulkan.rs) estimates motion between adjacent frames and uses it to draw intermediate views. The [Rust scheduler](native/timeline/src/program.rs) decides when to show each frame. It skips interpolation at detected scene cuts and lowers the target when the device falls behind.

The default video path uses Vulkan, with OpenGL ES as a fallback. Interpolation works on SDR frames. See the [playback rules](docs/spec.md) for HDR handling, the [architecture](docs/architecture.md) for the pipeline and the [design decisions](docs/adr/README.md) for the trade-offs.

## Device requirements

- Android 6.0 or newer on an arm64-v8a device. The native build targets API 24. Android 6.0 compatibility still needs device testing.
- A GPU with Vulkan or OpenGL ES support. Higher resolutions and frame rates need more GPU time.

## Build from source

You need:

- JDK 21
- Python 3 and Bash
- Android SDK platform 37 and build-tools 36.0.0
- Android NDK 29.0.14206865
- Rust stable with the `aarch64-linux-android` target (`rustup target add aarch64-linux-android`)
- `glslangValidator` (the Rust build compiles the shaders to SPIR-V with it)

The Qualcomm QNN runtime libraries and SDK headers are not in this repository. A build without them has the GPU backend only.

1. Restore the six Media3 libraries from the pinned Just Player revision. The script checks each SHA-256 against [the manifest](app/libs/inherited.json). It leaves existing files intact and stops on a mismatch. The player and UI use custom APIs for Dolby Vision and seek controls.

   ```sh
   python3 scripts/ci/fetch-media3.py
   ```

2. On Linux x86-64, set `ANDROID_NDK_HOME` to the NDK directory. Build the native library and copy it to `app/src/main/jniLibsOwn/arm64-v8a/`.

   ```sh
   TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
   export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$TC/aarch64-linux-android24-clang"
   export SMOOTH_QNN_CC="$CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"
   export SMOOTH_QNN_AR="$TC/llvm-ar"
   export RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
   cargo build --locked --release --target aarch64-linux-android -p smooth-frame-bridge --lib
   mkdir -p app/src/main/jniLibsOwn/arm64-v8a
   cp target/aarch64-linux-android/release/libsmoothframes.so app/src/main/jniLibsOwn/arm64-v8a/
   ```

   `native/build-android.sh` runs the same build and copy steps. It uses the same linker, C compiler and archiver settings as the command above.

3. Build the APK:

   ```sh
   ./gradlew -PabiFilter=arm64-v8a :app:assembleLatestUniversalDebug
   ```

   The APK is written to `app/build/outputs/apk/latestUniversal/debug/`.

The optional NPU code needs a separately licensed Qualcomm SDK, runtime and a matching compiled RIFE context. The source preview omits the compiled context. Fetching the runtime alone cannot enable NPU playback.

For an arm64 release, [build the FFmpeg extension](app/libs/README.md) and keep its work directory in `work`. Build the AV1 extension with Ninja and Meson on Linux x86-64. The scripts fetch and verify dav1d, the Google cpu_features header package and the Media3 wrapper.

```sh
av1="$(mktemp -d)"
python3 -m pip install --target "$av1/tools" meson==1.13.1
python3 scripts/ci/av1.py "$av1"
PYTHONPATH="$av1/tools" bash scripts/ci/build-av1.sh "$av1"
./gradlew -PabiFilter=arm64-v8a -PffmpegDir="$work" -Pav1Dir="$av1" :app:bundleLatestPlayRelease
```

Without these properties Gradle uses the corresponding inherited AARs. Use those builds only for local development.

For Google Play, build `:app:bundleLatestPlayRelease` with the same ABI and signing options. This variant uses the Android file picker, leaves system rotation unchanged and omits the OpenSubtitles search. The universal build keeps these optional features. Both builds include the policy and licence information under Settings > About MF Player.

## Project layout

- `app/`: the Android app (Java). Packages keep the upstream `com.brouken.player` namespace; the interpolation code is in `com.brouken.player.interpolation`.
- `native/timeline/`: scheduling logic (which frame to show at each refresh, rate limits). Plain Rust, tested on the host.
- `native/framebridge/`: GPU (Vulkan, OpenGL ES) and NPU code and the JNI bridge. Builds `libsmoothframes.so`.
- `app/src/main/assets/npu/`: the expected model hash and the upstream RIFE licence.
- `app/libs/`: dependency manifest and build instructions for the decoder libraries.
- `android-file-chooser/`, `doubletapplayerview/`: library modules taken over from Just Player.
- `docs/`: design and behaviour spec.
- `scripts/ci/`: CI helpers, including the 16 KB page alignment check.
- `scripts/performance-clip.py`: generates the silent 1080p calibration scene. To render a copy, install Pillow and FFmpeg with libx264, then run `python3 scripts/performance-clip.py preview.mp4`.

## Testing

```sh
cargo test --locked -p smooth-timeline
cargo test --locked -p smooth-frame-bridge --lib
./gradlew -PabiFilter=arm64-v8a :app:testLatestUniversalDebugUnitTest
./gradlew -PabiFilter=arm64-v8a :app:lintLatestUniversalDebug
```

The `smooth-frame-bridge` host tests link against EGL and GLES. On Debian or Ubuntu, install `libegl-dev` and `libgles-dev`. The CI also sets `SMOOTH_QNN_CC=gcc` and `SMOOTH_QNN_AR=ar` for this step.

## Privacy

The app has no analytics, ads or crash reporting. For ordinary network video links the player also checks for matching subtitles on the same server. These requests can include language codes from Android settings. It skips these checks for links with credentials, a query or a fragment. Online subtitle search is optional. See [docs/privacy.md](docs/privacy.md).

## Credits

- [Just Player](https://github.com/moneytoo/Player) by Marcel Dopita, released into the public domain. MF Player keeps its player, controls, gestures and settings, and adds frame interpolation and the features listed above.
- [AndroidX Media3](https://github.com/androidx/media) for playback.
- Practical-RIFE (MIT) for the model behind the NPU backend.

See [third-party notices](THIRD_PARTY_NOTICES.md) for licence details and outstanding checks.

## Licence

The new code is under the MIT licence. The code from Just Player is public domain under the Unlicense. See [LICENSE](LICENSE).

## Get involved

Use [Issues](https://github.com/smartzan63/mf-player/issues) to report bugs or suggest features. For security problems, follow the [security policy](SECURITY.md). Keep passwords, private links and personal media out of reports.

See the [contribution guide](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md) and [changelog](CHANGELOG.md).
