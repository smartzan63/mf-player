# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.329

- Disable ExoPlayer platform diagnostics in both editions. The local FPS counter still works independently.
- Clarify how the player handles network streams, subtitles and saved playback data in the offline privacy policy.

## 0.328

- Reduce unnecessary frame rate changes by accounting for time spent waiting for a free Vulkan display buffer. Late frames still count against the playback budget.
- Recheck close NEON motion estimates on the GPU to reduce mismatches between the two paths.
- Exclude the inherited IAMF and MPEG-H decoders when building with both FFmpeg and AV1 source kits. Playback of those audio formats depends on the device.

## 0.326

- Keep credentials, queries and fragments out of saved stream addresses and playback positions. Check the stream origin before adding Basic authentication to each initial request.
- Reject redirects during automatic subtitle discovery and ignore late results after switching videos.
- Use the MF Player banner on Android TV. The signed APK includes optional NPU acceleration for compatible Qualcomm devices.

## 0.325

- Replace the calibration video with a generated landscape and repeat the performance test on upgrade to 0.325.
- Restore the six inherited Media3 libraries from a pinned Just Player revision and verify their hashes before building.

## 0.324

- Build the arm64 AV1 decoder from dav1d 1.5.5 and Media3 1.11.1 sources. Show its licence notices offline.

## 0.323

- Build the arm64 audio decoder from FFmpeg 6.1.7 and Media3 1.11.1 sources for release builds. Include both licences in Settings.

## 0.322

- Include the Qualcomm runtime notice in the offline licences on NPU builds.

## 0.321

### Changed

- Choose a frame rate in a compact panel with a visible check mark, a quality slider and GPU or NPU controls.
- The player uses mint for playback progress and the FPS graph. Settings follow the system light or dark theme.

## 0.320

### Added

- Read the privacy policy and licences offline in Settings.
- The Google Play build uses the system file picker and omits online subtitle search.

## 0.319

### Changed

- When the NPU falls behind, Vulkan finishes the current frame pair so playback can continue.

## 0.318

### Changed

- For Full HD video, Vulkan can start motion analysis during decoder input conversion when the next frame needs it.

## Changes since Just Player 0.218

### Added

- Real-time frame interpolation for SDR video, with a target of 60 fps or the maximum refresh rate of the screen. The app switches the display to the matching refresh rate.
- GPU backend with Vulkan compute and an OpenGL ES fallback.
- Optional NPU backend on supported Qualcomm Snapdragon chips, using a RIFE-based model. The app checks NPU support in the background and uses the GPU when the NPU is not available.
- Quality levels Maximum, High, Medium, Low and Saver.
- Performance test that measures which quality the device can keep up with and locks the higher ones.
- Frame rate popup in the control bar with the source rate, the target rate, the current rate, the backend and the quality.
- Vulkan is the default frame path for interpolation. Unsupported streams switch to Legacy OpenGL automatically. You can also select Legacy OpenGL in Settings.
- FPS counter overlay with a 10 second graph, an optional system mode (temperatures, clocks, load), and settings for position, size and opacity.
- Open menu with three choices: video file, folder (plays all videos in the folder and its subfolders in natural name order) and network address (http, https, rtsp).
- Online subtitle search through OpenSubtitles, with a free text search when nothing is found.
- The new menus and input forms use the player's own popup style, not system dialogs.

### Changed

- A thin scrollbar and fading edges show when more playback controls are available off screen.
- Vulkan skips the rest of the motion search when zero motion already gives a perfect score. This saves GPU work in still areas.
- On compatible arm64 devices, reduced motion search compares NEON workers with Vulkan and keeps the faster option when timing is stable.
- Vulkan reuses converted source frames for presentation to avoid a full-frame copy.
- Vulkan uses a faster fine motion search on Mali-G76 and Adreno 840 GPUs.
- New name MF Player and application ID `dev.mfplayer`.
- External subtitle detection over HTTP uses GET requests, because some LAN file servers do not support HEAD.
- Local files keep more video buffered, so the interpolation pipeline does not run out of frames.
- The native interpolation library is built for arm64-v8a.
