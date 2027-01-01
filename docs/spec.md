# MF Player behaviour spec

This file is the source of truth for what the app does. When code and this file disagree, one of them has a bug: decide which, and fix the other in the same change.

MF Player is a fork of Just Player by Marcel Dopita. It plays video through AndroidX Media3 and raises the video frame rate with real-time frame interpolation. Media3 keeps media loading, demuxing, decoder choice, audio, A/V sync, subtitles and streaming. Interpolation changes only the decoded video frames.

The application ID is `dev.mfplayer`. The CI debug preview uses `dev.mfplayer.ci` so it can coexist with the main app. It uses platform codecs and hides the decoder priority setting when no decoder extensions are bundled. The Java packages and resources keep the upstream `com.brouken.player` namespace.

When both FFmpeg and AV1 source kits are supplied, the app bundles those two decoder extensions and keeps the decoder priority setting. It excludes all inherited decoder AARs, including IAMF and MPEG-H.

## Settings

All interpolation settings live in Settings > General. Missing or unknown stored values are repaired to the default when the preferences load.

| Key | Values | Default | Effect |
|---|---|---|---|
| `interpolation` | `off`, `60`, `max` | `60` | Target output rate. |
| `interpolation_quality` | `max`, `high`, `medium`, `low`, `saver` | `max` | Share of in-between frames that are really generated. |
| `interpolation_backend` | `gpu`, `npu` | `gpu` | Engine that computes motion. |
| `frame_path` | `vulkan`, `legacy_gl` | `vulkan` | Video frame path. Applies when the player is rebuilt. |
| `interpolation_allow_above_limit` | boolean | off | Allows qualities above the measured performance limit. |
| `fpsOverlay` | boolean | off | Shows the FPS counter. |
| `fpsOverlayMode` | `fps`, `system` | `fps` | Counter only, or counter plus temperatures and loads. |
| `fpsOverlayPosition` | `top_left`, `top_right` | `top_left` | Corner of the counter. |
| `fpsOverlaySize` | 50-200 % | 100 | Size of the counter. |
| `fpsOverlayOpacity` | 20-100 % | 80 | Opacity of the counter. |

Rules:

- Legacy quality values `standard` and `wide` become `max`.
- An invalid backend becomes `gpu`.
- With interpolation `off`, a quality or backend change is only stored. It applies when interpolation is next turned on.
- A change of rate, quality or backend while media plays rebuilds the player and restores its state (see "Rebuild keeps the playback state").
- FPS overlay settings apply when the user returns to the player.

## Target rate

When interpolation is on, the player picks a target from the display modes at the current resolution:

- `60`: a mode near 60 Hz. Else the lowest multiple of 60 Hz. Else the highest rate.
- `max`: the highest refresh rate.
- A 59.94 Hz panel is followed exactly.

Then the player:

- requests the target display mode and skips the source-based frame-rate matching;
- does not hint the source rate to the display;
- turns off tunneled playback, because tunneling cannot carry video effects;
- turns off Media3's dropping of decoder input before the effects, so motion analysis sees consecutive source frames. Late output frames are still dropped at release.

Local files keep 15-30 s loaded ahead, like a stream, with playback starting after 1 s of buffer and after 2 s following a rebuffer. The interpolation pipeline reads about 1 s of video ahead, so the smaller local default can starve it.

## When interpolation runs and when it bypasses

Interpolation runs on SDR video whose source rate is below 99 % of the target.

The player passes frames through unchanged, with their original timestamps, when:

- the source rate is at least 99 % of the target;
- the native library or engine is not available;
- the stream timing stays irregular (more than 4 irregular windows in one stream);
- the stream reaches the effect as HDR (see "HDR").

A bypass or an error shows a toast and is logged under the tag `SmoothInterpolation`.

### Source rate detection

- At stream start the player holds 6 frames (5 intervals). Each interval must be within 15 % of the median.
- The source rate is the window mean, snapped to a common rate within 0.3 %. When both an integer rate and its 1000/1001 rate fit, use the integer rate if every interval matches its period within 1 microsecond. Otherwise use the 1000/1001 rate.
- A window with an irregular interval passes the frames before the break through and tries again.
- Clips shorter than 6 frames still interpolate at the end of the stream when they have at least 2 regular frames of one size.

### Segments

A segment is a run of frames with one size and one steady rate. A new segment starts on:

- a change of frame size, for example an adaptive stream switching quality;
- an interval more than 15 % off;
- drift of more than half an interval from the constant-rate clock.

At a break the engine drains to the last real frame, is destroyed, and detection starts again. A long drift break refines the source interval for the next segment instead of counting as an irregularity.

### Output timing

- Scheduled output `k` has the time `firstPts + round(originUs + (k - originIndex) * 1e6 / outputFps)`.
- If the stream ends between scheduled outputs, show the final source frame unchanged at its own timestamp after the last scheduled output. Never duplicate an exact match. A segment restart keeps the original output schedule until the segment ends.
- Output times increase strictly and are never later than the last real input frame.
- Duplicate or backward input timestamps are dropped until timestamps advance again. A seek flushes this guard.
- A flush (seek) destroys the engine and resets detection. The ladder rung, the up wait, the interval refinement and the last status survive it.

## Quality levels

The quality sets how many in-between frames of a source pair are generated. The other in-between frames show the nearest source frame unchanged.

| Quality | Level | Generated outputs of `m` per pair | Motion search |
|---|---|---|---|
| Maximum (`max`) | 0 | all | normal |
| High (`high`) | 1 | `ceil(3m/4)` | normal |
| Medium (`medium`) | 2 | `ceil(m/2)` | normal |
| Low (`low`) | 3 | 1 | normal |
| Saver (`saver`) | 3 | 1 | reduced (analysis at 1/8) |

Rules:

- The outputs with the phase nearest 0.5 are generated first. On a tie, the earlier output wins.
- A shown source is the lower one below phase 0.5, else the upper one.
- The quality is chosen by the user. The app never changes it on its own.
- At 23.976 to 60 fps a pair has 2 or 3 outputs, so High equals Maximum there and Medium equals Low. At 120 Hz all levels differ.
- Lower quality means fewer distinct frames, so more judder, for less GPU and NPU work.
- The GLES fallback engine always runs level 0.

## Frame rate popup

A bottom-bar button, "Motion interpolation", sits after the aspect-ratio button. It opens a rounded ink panel above the controls. The rate choices share a row when their labels fit. Otherwise they stack vertically. Selected choices have a mint fill and a check mark. GPU and NPU availability, quality limits and status notes remain accessible by scrolling. Keyboard focus starts on the selected rate.

Playback controls and the quality help icon are white. Disabled controls dim. The motion icon stays white for every rate. The playback timeline and FPS trace use mint. The reference line uses a contrasting light colour. The picture, letterbox area and subtitle colours are independent of the controls. Settings titles wrap to fit the available width. Settings follow the system theme with dark teal accents on ice in light mode and mint accents on ink in dark mode.

The popup shows:

- `Source:`: the measured source rate, else the format frame rate, else `Unknown`.
- `Target:`: `Off`, or the selected target fps and display refresh rate. This is the selection, not a measurement.
- `Now: N fps` when the ladder runs below the target.
- Status notes below the controls explain plain playback, reduced motion search, a Vulkan fallback or a performance test result.
- The choices `Off`, `60 fps` and `Screen maximum`, with the current one checked.
- A mint quality value, a slider with 5 visible steps, left to right Saver, Low, Medium, High, Maximum, and an info button that explains each level.

Behaviour:

- A new rate choice writes `interpolation` and, with media loaded, rebuilds the player. Without media it applies at the next start.
- A slider drag applies on release. A DPAD or keyboard step applies at once.
- Steps above the measured performance limit snap back. A line under the slider says why.
- The same choice, or a tap outside, only closes the popup.
- The popup works with DPAD and keyboard, keeps the controller visible, and closes on stop and on entering picture-in-picture.

### Rebuild keeps the playback state

A rebuild restores the position (seekable media only), audio and subtitle tracks, external subtitle, speed, zoom and play or pause state.

- For media opened by another app, the track choice is restored once, when the new player is ready.
- A subtitle choice of None stays None.
- Repeated rebuilds before the player is ready keep the first saved state and the first known seekability.

## Frame rate ladder

When the device cannot keep up, the output rate steps down instead of dropping frames.

Rungs, from top to bottom:

1. The target rate.
2. Every lower display rate above 1.01 x the source rate. A rung within 0.5 % of a multiple of the source rate snaps to that multiple.
3. On a fixed-refresh display, target / n down to 20 fps.
4. The source rate. At this rung interpolation stops.

### Stepping down

- The ladder reads the renderer's dropped-frame count every 0.5 s of output.
- A bad window has at least 2 drops and 5 % of its frames dropped. A heavy window drops at least 25 %.
- A step goes to the highest rung not above the rate shown in that window, at least one rung.
- One stall must not step down. A step needs 2 heavy or 3 bad windows in a row at the current rate, unless a known cost says the current rung is over budget.
- The step that reaches the source rate needs the same streak. If the streak is not there, the step stops one rung above the source rate.
- For 2 s after a segment start and after every step, drops are ignored. During that settle a heavy window after a step still steps down at once.
- A cost over budget steps down without waiting for drops.

### Cost budget

- The budget per source pair is 0.85 x the source frame interval (35.5 ms at 23.976 fps).
- The cost per pair at a rung comes from, in order: the engine's measured cost model, the ladder memory, the performance test, and the engine governor's average.
- On the Vulkan frame path the cost also includes the fixed work per pair: decoder input conversion, copies of shown sources, and presents.
- A rung fits when its predicted cost is at most the budget.
- A segment starts at the highest rung that fits by the best cost known.

### Stepping up

- After 10 s without drops at the current rate, the ladder tries one rung up. Every rate change restarts this time.
- A step down within 10 s of a step up doubles the wait, up to 160 s.
- After 60 s of output with no drop and no rate change, the wait halves again, down to 10 s.
- A step up to a rung whose predicted cost does not fit is held.

### Ending interpolation by cost

- When no interpolating rung fits, the ladder first steps to the lowest interpolating rung and judges there.
- It ignores 2 ramp windows, then plays the source rate only when the median of the last 4 windows is over budget.
- At the source rate, the ladder retries the lowest interpolating rung after 30 s. A failed retry doubles the wait, up to 240 s. After 3 failed retries there are no more retries in that player.
- A retry whose predicted busy share is over the cutoff is skipped and counts as failed. The cutoff is 1.00 on the Vulkan frame path and 1.10 on the GL path.
- When only the performance test predicts a rung, the first retry is made once per app process and stream size, so a real measurement exists.

### Ladder memory

The ladder keeps, per app process, stream size, source rate, quality level and search mode:

- the last stable rung, held for 10 s without a rate change;
- a learned cost rise for a rung where a step up failed while over budget;
- measured costs at each rung.

A new segment, seek, or video with the same key starts from that memory.

### Reduced motion search

When no interpolating rung fits with the normal search, the ladder asks for the reduced search's predicted cost. If that fits, the engine switches to the reduced search and stays on it for that stream size. The warp stays at full resolution. The status reads `Reduced motion search: interpolating A → B fps, device too slow for the full search`, shown once as a toast and in the popup. Saver starts every engine in the reduced search, with the normal status.

### Status shown to the user

- By cost: `Plain playback: device too slow (<reason>)`, as a toast once and in the popup.
- By drops: `Plain playback for now: frames dropped (<reason>)`, in the popup only.
- Leaving the source rate restores the interpolating status.

### Display mode follows the rate

After a step, the player requests a display mode at an even multiple of the new rate (the lowest within 0.5 %). Without one, it sets the preferred refresh rate on the target mode. The FPS overlay reference follows the current rate.

### Limits

- An engine that cannot change rate (the GLES engine) turns the ladder off for the current segment.
- The governor uses the 1x source interval, so faster playback speeds are not governed.
- Bad windows that alternate with clean windows never form a streak. Without a cost over budget the rate then stays while it keeps dropping.

## Performance test

The test uses a silent 1080p animation of wind turbines and moving landscape layers. Version 0.325 uses a new clip and discards measurements from earlier versions. The player runs the test again when the normal first-run conditions hold.

- The first time a video opens with interpolation on, a "Performance test" dialog measures the device before the player starts. It takes under 20 s and has a Cancel button.
- The test runs only when the thermal status is 0. Otherwise it is postponed: `Performance test postponed: the phone is warm. It runs next time.`
- A toast names the result, for example `Performance test: best GPU setting Medium at 60 fps`.
- The best setting is the highest quality whose cost at 1920x1080, scaled by pixels, fits an interpolating rung.
- Quality steps above the best are locked unless `interpolation_allow_above_limit` is on. A stored quality above the limit is lowered once after the test.
- Cancel stores a decline for the current engine version. The dialog is not offered again until the engine changes.
- A failed test is stored for the engine version and app build. Nothing is locked, and the toast says playback measures as it goes.
- A result stored with power saving on or off, or at another refresh rate, does not lock anything. The popup shows `Measured with power saving off, rerun test?` or `Measured at N Hz, rerun test?`.
- A result from an older engine version shows `Measured with an older engine, rerun test?` and the test runs again at the next start.
- Settings > General has `Run performance test`. Its summary shows the last result and its conditions.

## Backends and fallback

The engine is chosen in this order:

1. With `npu` selected and supported: the NPU hybrid engine (see below).
2. Vulkan compute engine.
3. GLES engine, when Vulkan cannot start.

Rules:

- Settings and the motion panel summarize processor startup and model open errors. The full probe result stays in the log.
- A GPU-only build skips NPU model preparation. NPU can be selected only after a background probe opens the model, runs it and checks its outputs. Copy, SHA-256 check and probe never block the UI thread.
- GPU playback never loads the NPU runtime.
- In hybrid mode, if a needed NPU result is late, Vulkan finishes the current source pair. It also handles pairs that start while the late job is still running. The NPU can resume on a later pair.
- A model, initialization, execution or validation failure disables the NPU for that engine. The diagnostic path without the hybrid deadline treats a 2 s wait timeout as a failure. The GPU renders the pending output at its original index.
- A GPU device loss is an error for the player. The engine stops accepting calls.
- A stored NPU choice falls back to GPU while the model is still being prepared after install or upgrade.

### NPU hybrid mode

- For each non-cut, non-static pair the model runs once at t = 0.5. Its motion seeds the GPU motion search.
- The GPU then renders every output, so timing is the GPU path's.
- When the forward and backward motion disagree over a large area, the pair is flagged. Flagged pairs blend in the model's own warp where the GPU is unsure. A pair with many unsure blocks uses the model's warp for every output.
- When the engine falls behind, flagged pairs render as unflagged pairs instead.

### Motion rules common to all engines

- An output at an exact source time shows the source pixels unchanged.
- A static pair stays unchanged.
- At a scene cut the output shows the nearest source frame (earlier on a tie). It never crossfades.
- Output size always equals source size.

## Vulkan frame path

With interpolation on, the default is Vulkan (automatic fallback). Decoder output goes straight to Vulkan, which converts, interpolates and presents. Legacy OpenGL selects Media3's GL pipeline for compatibility. Both paths use the selected interpolation backend. With interpolation off, playback uses Media3 directly.

Upgrades ignore the old experimental switch (`vulkanFramePath`). Its saved off value could be the old default. Only an explicit Legacy OpenGL choice under Video frame path forces GL.

A stream uses the Vulkan path when all of these hold:

- Android 10 or later;
- no rotation;
- the only effect is the interpolation effect;
- SDR with 8-bit luma, or 10-bit narrow range with BT.709 or BT.601 coefficients (untagged 10-bit: Android's codec default must not be BT.2020);
- or HDR (PQ or HLG) with BT.2020 primaries and 8 or 10-bit luma;
- Dolby Vision only when Media3 maps it to a base-layer codec;
- the device has a Vulkan device with `samplerYcbcrConversion` and `VK_KHR_swapchain`.

If the first stream is unsupported or Vulkan setup fails, Media3 uses Legacy OpenGL immediately. The reason appears in the frame rate popup. On Android 10 and later a toast also appears when the reason changes.

If a later stream is unsupported or the Vulkan processor reports a failure, the player reopens the current video once on Legacy OpenGL. This includes a two-second wait without progress for missing decoder images at the end of playback. Seeking cancels that wait.

The rebuild keeps playback state as above and uses the default position for non-seekable streams. The fallback stays active for the same video URI across quality changes, subtitle loads and player restarts within the activity. A different video uses the selected path again. Unrelated errors and failures on GL follow normal error handling.

On this path:

- At native size, pixels match the GL path within 1 LSB for 8-bit and 10-bit BT.709 SDR.
- With NPU selected at Low or Saver, a 3840x2160 8-bit SDR stream with square pixels uses 1920x1080 processing on an unrotated 1920x1080 surface. The decoder still supplies the full crop. Larger surfaces keep the full resolution.
- Non-square pixels are stretched to square pixels before the fit, as Media3 does.
- HDR is tone-mapped to SDR in the decoder input pass with Media3's own math.
- The ladder, quality, FPS counter, seek, pause, PiP, resize and screen-off behave as on the GL path.

## HDR

- With interpolation on, Vulkan tone-maps HDR to SDR at input. Legacy OpenGL uses Media3's HDR-to-SDR tone mapping (BT.709). HDR video is interpolated as SDR. HDR brightness is not kept.
- HDR that reaches the effect as HDR is bypassed.
- Debug switch `debug.smooth.hdr_output=1` (system property, Vulkan frame path only): on a display that reports the stream's HDR type, a PQ or HLG stream is shown as HDR without interpolation. On an SDR surface it is tone-mapped in the present pass.

## Video size and resize mode

- With interpolation on, the activity sets the video aspect itself from the input format (width x pixel ratio / height, swapped for 90 and 270 degree rotation).
- Fit, crop, the saved resize mode and pinch zoom work with interpolation on.
- After a PiP request, the video surface follows the layout again on leaving PiP, on start and resume outside PiP, and when the request is refused.

## FPS overlay

- The counter counts each frame Media3 releases to the surface, interpolated frames included. Dropped and late-skipped frames are not counted. Tunneled playback shows 0.
- Every 250 ms it shows the frames of the last 1 s and adds the value to a 10 s graph.
- The reference line is the current output rate when interpolation is set up, else the format frame rate capped at the display rate, else the display rate.
- The overlay sits above video and subtitles and below the controls. It moves down while the title bar is visible. It takes no touch or focus.
- `system` mode adds up to six lines, sampled once per second on a background thread:
  - CPU temperature and the app's own CPU load (100 % = one core);
  - the clock of each CPU frequency policy, up to three;
  - GPU temperature, clock and busy share where the kernel exposes them. Otherwise the player's own Vulkan engine time per wall time, labelled `(player)`, or `n/a`;
  - NPU and battery temperature.
- Sensors that do not exist or read -40 °C or less show `--`.

## Bottom controls

When the buttons do not fit, swipe the row horizontally to reach the rest.
The row fades at each edge that has more buttons beyond it. A thin scrollbar
below the buttons stays visible while the controls are shown. When all buttons
fit, the row shows neither the fade nor the scrollbar.

## Distribution and privacy

Both editions disable ExoPlayer platform diagnostics before building the player. The app does not upload usage events, playback measurements or crash reports to the developer. The optional FPS overlay stays local. Android system diagnostics remain under the user's control.

Settings > About MF Player opens the privacy policy and licences offline. Both documents are bundled with the app. Builds with the Qualcomm runtime include its complete notice in the offline licences dialog. GPU-only builds open the dialog without that file. Builds using the source FFmpeg decoder show the LGPL 2.1 and Media3 Apache 2.0 licences offline. Builds with the source AV1 decoder also show the dav1d, cpu_features and C++ runtime notices.

The Google Play build uses the Android system picker for videos, folders and subtitle files, including after an update from a build with a different picker selected. It hides the file access setting, leaves system rotation unchanged and requests no broad storage or media permission. It omits the OpenSubtitles menu item and search described below. Embedded tracks, local subtitle files and same-server subtitle discovery remain available.

## Opening media

Show the Open button hint once, when the controls are visible and no media or folder is opening. Starting with a video skips the hint and keeps it available for the first empty launch.

The Open button shows a popup menu with Video file, Folder and Network address. Folder is hidden where the app does not use the system file picker. Long press keeps its old meaning.

### Folder

- The system folder picker grants the folder persistently. Picking a single file, or another folder, releases the old grant.
- The list holds every `video/*` document or file with a video extension, in the folder and its subfolders. Names starting with a dot are skipped.
- The list is read off the main thread. Playback starts at the first video.
- An empty or unreadable folder shows `No videos found in this folder` and changes nothing.
- Order: folder by folder, names compared without case, digit runs compared by value (`Ep2` before `Ep10`).
- The end of a folder video starts the next one. The last one stops at the end controls. Next uses the same order.
- A finished folder video is saved at position 0.

### Network address

- The form takes an `http`, `https` or `rtsp` address and suggests the last four saved addresses.
- An address without a scheme gets `http://`. Anything else that is not valid shows `Enter an http, https or rtsp address`.
- An address that contains `m3u8` opens as HLS.
- Before redirects, the player adds Basic credentials only to HTTP media requests with the original scheme, host and effective port. Android handles playback redirects. Local subtitles still use the standard file and content handlers.
- For a stream with user information, a query or a fragment, the player retains the position in memory only. It skips recent and last-played entries, saved subtitle links and automatic sibling probes. It filters earlier saved links and position keys when it loads them.
- A source error shows `Could not play this address: <Media3 error code name>`.
- A live stream that fell behind its window rejoins at the live edge.
- Interpolation applies by the same rules as for files.

## Subtitles

Automatic subtitle probes include language codes from system settings and reject redirects. The fetcher rejects responses over 2,000,000 bytes even without a declared length. It discards results after a media change or activity destruction.

The subtitle button opens a popup menu: None, the subtitle tracks with the current one checked, and `Search subtitles online`. It works for videos without subtitle tracks.

Online search:

- The service is the OpenSubtitles public endpoint that needs no key. Results must have HTTPS download URLs without credentials. Downloads cannot redirect to HTTP.
- Language: the selected audio track's language. A track without a usable tag falls back to the device language.
- Query: title, season and episode from the file name or the title given by the calling app. Year and release tags end the title.
- A playlist-style name such as `index` or `master` opens the text search at once.
- Results: `srt`, `ass`, `ssa` and `vtt`, only the same season and episode for an episode. Best word match first, then most downloaded. 30 are shown.
- No results shows `No subtitles found. Try other words.` and opens the text search.
- A network failure shows `Could not reach the subtitle service` and changes nothing.
- A downloaded subtitle replaces the previous online one. The player is rebuilt at the same position with it selected. A download that finishes after another video was loaded is dropped.

## Screen off

On the phone's own display, screen off stops the activity and releases the player, so no engine runs. On an external display (for example DeX) the activity keeps running, and so does the ladder.

## Logging

- Tag `SmoothInterpolation`: status, bypasses, decoder initialisation, performance test, renderer windows.
- Tag `smoothframes`: native engine, ladder steps and windows, governor, Vulkan frame path windows.
- Debug-only system properties: `debug.smooth.pass_timing`, `debug.smooth.perf_hint`, `debug.smooth.hold_rung`, `debug.smooth.hdr_output`. Unset, they change nothing.
