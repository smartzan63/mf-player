# MF Player frame interpolation

MF Player (application ID `dev.mfplayer`) is based on Just Player
(https://github.com/moneytoo/Player, v0.218, released under the Unlicense, see `LICENSE`) and uses
AndroidX Media3 1.11.1 (Apache License 2.0). Upstream notices are retained; Java packages and
resources keep the `com.brouken.player` namespace.

## Integration

- Media3 retains media loading, demuxing, codec selection, hardware decoding, audio,
  synchronization, subtitles and streaming. Interpolation changes decoded SDR video only.
  Existing codec extensions and player controls remain. Bypass plays original frames.
- Buffering (since 0.242): local files keep 15-30 s loaded ahead (start after 1 s, after a rebuffer
  2 s), like a stream. The Media3 local default (resume loading below 1 s) let the interpolation
  pipeline's ~1 s video read-ahead empty the sample queue while 1 s still counted as buffered; the
  player then rebuffered and, holding every output frame while stopped, never resumed.
- Preference `interpolation` (`off` | `60` | `max`), default `60`, Settings > General > Motion interpolation.
- Preference `interpolation_backend` (`gpu` | `npu`), default `gpu`. The popup and General settings
  share this choice. Missing/invalid values repair to GPU. GPU keeps the existing Vulkan/GLES path.
  NPU is selectable after an asynchronous complete-model probe passes for its single model;
  copying, SHA-256 verification and probing never block the UI thread. Unsupported/checking choices
  cannot be selected. Rate, quality and backend changes use the same playback-state restore path.
  With interpolation Off, backend changes are stored without rebuilding playback.
- Preference `frame_path` (default `vulkan`), Settings > General > Video frame path.
  The player reads it at creation. Only `legacy_gl` forces Legacy OpenGL.
  The previous opt-in switch is ignored on upgrade.
- Preference `interpolation_quality` (`max` | `high` | `medium` | `low` | `saver`), default `max`,
  Settings > General > Motion interpolation quality (since 0.251; before, `standard` | `wide`
  selected the GPU motion-search radius). It sets the share of in-between frames that are really
  generated, for both backends; the others show their nearest source frame (see "Generated
  frames and frame rate ladder"). It is independent of the rate: the target-rate policy is
  unchanged and `off` keeps the stored quality. Missing, unknown and legacy values (`standard`,
  `wide`) become `max` when `Prefs` loads; the Settings list also repairs an unknown selection
  when it opens. `PlayerActivity` passes the validated value to `FrameInterpolationEffect`, then
  `FrameInterpolationShaderProgram`, which maps it strictly (unknown values are an error) to the
  native generated level 0-3 (`setGeneratedLevel`). The app always creates the engine with the
  Standard motion search; Wide remains only as the probe variable `SMOOTH_QUALITY=wide`.
  `saver` (since 0.285) is level 3 with the reduced motion search from every engine's creation
  (`InterpolationQuality.reducedSearch`, FISP and the Vulkan frame path's `Config.reduced_search`);
  see "Performance test".
- `PlayerActivity.setVideoEffects()` runs after the ExoPlayer is built. When enabled it:
  - picks the target with `InterpolationTarget.select()` from the display's supported modes at the
    current resolution (`60`: a ~60 Hz mode, else the lowest multiple of 60 Hz, else the highest;
    `max`: the highest refresh rate). A 59.94 Hz panel is followed exactly;
  - installs `FrameInterpolationEffect` via `ExoPlayer.setVideoEffects`;
  - sets `VIDEO_CHANGE_FRAME_RATE_STRATEGY_OFF` so the source rate is not hinted to the display;
  - requests the target display mode through `preferredDisplayModeId` and skips the source-based
    auto frame-rate matching (`Utils.switchFrameRate`); the active rate is logged on READY;
  - disables tunneling, which cannot carry video effects;
  - disables Media3 pre-effect decoder-input dropping while interpolation is enabled, so temporal
    analysis receives consecutive source frames. Final output lateness handling remains active.
- Bottom-controls button (`ic_framerate_24dp`, content description "Motion interpolation",
  standard `ExoStyledControls.Button.Bottom` style, placed after the aspect-ratio button, always
  enabled) opens `FrameRatePopup`. The popup reuses the settings/speed popup look
  (`exo_styled_settings_list` + `exo_styled_sub_settings_list_item`, same width limit and
  placement above the bar; its height is limited to the space between the container top and the
  button, so every row stays reachable by scrolling when the landscape height is short), is focusable for DPAD and
  keyboard (focus starts on the checked choice), and keeps the controller visible while open.
  - Info rows: `Source:` the measured timestamp rate from the effect when available, otherwise
    the player's positive format `frameRate`, otherwise `Unknown`. Measured state is read through
    a volatile value and reset during stream reset/flush. `Target:` `Off`, or the selected
    `InterpolationTarget` fps and requested display refresh rate; `Unknown` if no target is set.
    This is the selected target, not a measurement of presented frames. Bypassed streams such as
    HDR may still show the selected target.
  - Choices `Off` / `60 fps` / `Screen maximum` (pref `off` / `60` / `max`), current one checked.
    Selecting a different choice writes the same `interpolation` preference used by Settings, then
    (with media loaded) saves the player state and calls `initializePlayer()`: position, audio and
    subtitle tracks, external subtitle, speed, zoom and play/pause state are restored. Position
    is restored for seekable media; unseekable media uses its default position. Without
    media the value applies on the next start. Same choice or outside tap only dismisses.
  - One quality row follows for both backends (`interpolation_quality_item`): the label
    `Quality: <level>`, an info button and a 5-step slider (4 steps before 0.285), left to right
    `Saver` / `Low` / `Medium` / `High` / `Maximum`, set to the stored level (invalid values show as
    Maximum). Steps above the performance limit snap back to it and a lock line under the slider
    says why (see "Performance test"). The label follows
    the slider while it moves. A drag applies on release; a DPAD/keyboard step applies at once.
    The info button opens a help popup above it (white text on an opaque dark rounded background,
    `rounded_help_background`, so the list it overlaps does not show through) that explains each level, or below it when
    there is more room there, scrollable when it does not fit; a tap on it or outside dismisses it,
    and it closes with the popup. Applying a different quality writes `interpolation_quality` and, while
    interpolation is enabled and media is loaded, rebuilds the player through the same
    save/`initializePlayer()` restore path as a rate change. With `Off` the quality is only stored
    and applies when interpolation is next enabled. Applying the same quality only dismisses.
    General settings keep the quality as a list preference.
    Backend support checks always use the single (Standard) NPU model.
    Both interpolation changes also restore the current audio/subtitle selections for media
    launched by another app. That restoration applies once on READY; initial external-intent
    track defaults are unchanged, and a normal player initialization clears the pending restore.
    Audio and subtitle overrides are applied together, and a subtitle selection of None stays
    disabled. Until that READY, repeated interpolation changes or lifecycle saves keep the last
    saved media state instead of replacing it with the new player's unfinished track state.
    Repeated rebuilds also keep the first source's seekability. Before the initial READY, missing
    seekability is unknown; it must not reset a saved seek position to the default position.
  - Dismissed on stop and when entering PiP.
- Status/bypass messages go to logcat (tag `SmoothInterpolation`); bypasses and errors are also
  shown as a toast.
- Decoder log (since 0.290; logging only): each time a video renderer initialises a MediaCodec
  decoder (interpolation on or off), one line `Video decoder initialised: name=N
  hardware_accelerated=B software_only=B vendor=B secure=B mime=M codec_mime=M codecs=C input=WxH
  frame_rate=F color_transfer=T bit_depth=D color=<ColorInfo.toLogString()> init_ms=X` (tag
  `SmoothInterpolation`). N is the codec name Media3 uses; the flags are Media3's `MediaCodecInfo`
  (API 29+ from the platform's `isHardwareAccelerated`/`isSoftwareOnly`/`isVendor`); the input is
  the format the decoder is configured with (`unknown` where the container does not say: Media3
  `Format.NO_VALUE`); X is the time to create, configure and start the codec (the renderers
  factory's codec adapter factory is wrapped; the adapter itself is unchanged). Audio codecs are not
  logged.
- Dependencies: `androidx.media3:media3-effect:1.11.1` is added; the local `lib-exoplayer` and
  `lib-ui` AARs remain the only exoplayer/UI copies. The app's native source directory is
  `jniLibsOwn`, containing our Rust/Vulkan `libsmoothframes.so` and, for NPU builds, the matching
  Qualcomm QAIRT runtime. Our interpolation code executes the MIT-licensed RIFE 4.25 lite model;
  no external frame-interpolation plugin is part of the active build.

## Opening media (since 0.300)

The Open button shows the player's popup menu (the look of the control bar's settings list; every new menu or form uses it, not a system dialog): Video file (the previous picker), Folder, Network address. Folder is
left out where the app does not use the system file picker (MediaStore or legacy file access, Android
TV on automatic access). Long press keeps its previous meaning.

Folder:

- The system folder picker grants the folder persistently, with the modes the provider gave. A folder
  with videos is kept in `folderUri` and the previous folder's grant is released unless it is also the
  granted scope. When no scope is granted yet, the folder also becomes the scope, so subtitles next to the
  videos load as they do after a scope grant. Picking a single file releases the folder's grant the same way.
- The list holds every document of a `video/*` type or with a supported video extension, in the folder
  and its subfolders. Names starting with a dot are skipped and a subfolder that cannot be read is left
  out. It is read off the main thread. The previous video does not start while it is read; playback starts
  at the first video. An empty or unreadable folder shows `No videos found in this folder`, its grant is
  released and the previous video and folder stay as they were. A file or address chosen while the list is
  read wins: the list is then ignored.
- Order: folder by folder, each name compared without case and with digit runs compared by value
  (`Ep2` before `Ep10`, `Season 2/...` before `Season 10/...`).
- A video belongs to the folder when its URI was built through that folder's tree. Only then does the end
  of a video start the next one, and the last video stops at the end controls. The Next button uses the
  same order. A file opened any other way uses the previous next-file search; picking a single file
  also clears `folderUri`.
- Each video is a new player, the same path as the Next button, not a Media3 playlist. A folder video that
  ended, the last one too, is saved with position 0, so a later visit plays it from the start instead of
  skipping it at once.

Network address:

- A form in the same popup look takes an `http`, `https` or `rtsp` address and suggests the last four saved links, with the most recent
  filled in. Spaces around it are ignored. Without a scheme `http://` is added to a `host[:port][/path]`
  address. The scheme is stored in lower case. Anything else, an inner space or a missing host included,
  shows `Enter an http, https or rtsp address` and opens nothing.
- An address containing `m3u8` anywhere is opened as HLS, also when the path has another ending.
- The player checks the original HTTP scheme, host and effective port before adding Basic authorization to each initial request. Android handles redirects.
- Network links with credentials, queries or fragments have session-only resume. The player skips automatic subtitle probes and removes such links from saved history and positions.
- A source error on a network address shows `Could not play this address: <Media3 error code name>` and
  releases the player. A live stream that fell behind its window rejoins at the live edge.
- No next video is searched for a network address.
- Interpolation applies as for files, by the same rules. A change of stream size, for example an adaptive
  quality switch, is a segment break and the frame rate ladder memory is kept per size.

Online subtitles (since 0.301): the subtitle button opens the popup menu (since 0.302 replacing the control bar's own list): None, the subtitle tracks with the selected one checked, and `Search subtitles online`. The button stays usable for a video without subtitle tracks. Results and the text search use the same popup look.

- Source: OpenSubtitles' older public address, which needs no key. It gives no promise of staying available,
  so a store release needs the keyed API instead.
- Language: the selected audio track's language tag. A track with no language, or `und`, `mul`, `mis`, `zxx`,
  falls back to the device language. Speech is not analysed: an untagged or wrongly tagged track gives the
  fallback or the wrong language, and the text search can change it.
- Query: title, season and episode read from the file name (or the title given by the calling app). Year and
  release tags end the title; the last year counts, so `River.Station.2049.2017` is `River Station 2049`.
- A playlist-style name (`index`, `master` and the like) gives no title and opens the text search at once.
- Results require an HTTPS download link without credentials. HTTP downgrade redirects are disabled. Supported files include `srt`, `ass`, `ssa` and `vtt` files, for an episode only the same season and episode. Those sharing
  the most words with the video's name come first, then the most downloaded; 30 are shown. `Search by text`
  is always offered.
- No results shows `No subtitles found. Try other words.` and opens the text search with the title and language
  filled in. An empty language box searches every language; a season and episode in the text
  (`S01E02`, `1x02`) are used as such.
- A service or network failure shows `Could not reach the subtitle service` and changes nothing.
- A fully downloaded subtitle replaces the previous online one in the app's files, goes through the same
  encoding conversion as a picked file and stays in the app's files. It also replaces a subtitle list given by
  a calling app. The player is rebuilt at the saved position with it selected; with the activity stopped the
  rebuild waits for its return. A failed download keeps the previous subtitle. A download that finishes after
  another video was loaded is dropped.

## Video size and resize mode (since 0.281)

With video effects set, Media3 keeps `Player.getVideoSize()` unknown: `MediaCodecVideoRenderer` reports
the size only without a video sink, and its sink listener's `onVideoSizeChanged` is empty. `PlayerView`
then leaves the content frame's aspect at 0, and `AspectRatioFrameLayout` ignores the resize mode at
that aspect. So while interpolation is on, on either frame path, the activity sets the aspect itself
from `onVideoInputFormatChanged`: width x pixel ratio / height, with the sides swapped and the ratio
inverted for a 90 or 270 degree rotation (`VideoAspect`), as Media3 computes it without effects. With
interpolation off, Media3's own report applies. What the user sees: the fit/crop button, the saved
resize mode and pinch zoom work with interpolation on. The surface then has the video's aspect in fit
mode, so the fit inside the surface (Vulkan present, Media3 final draw) adds no bars and the swapchain
is the size of the frame; in crop mode the surface is larger than the window and clipped. The log line
is `Video aspect A from format WxH rotation R pixel ratio P, resize mode M, frame WxH`.

A PiP request fixes the `SurfaceView` buffer at the video size. Since 0.281 it follows the layout again
on leaving PiP, on `onStart` and `onResume` outside PiP (auto PiP also fires when Settings opens,
which never reaches PiP) and when the request is refused. Before that the fixed buffer stayed and the
picture was stretched to the view. Log lines: `Video surface fixed at WxH for a PiP request` and
`Video surface follows the layout again: REASON`.

## FPS overlay (since 0.237)

- Preferences in Settings > General: `fpsOverlay` switch "FPS counter", default off;
  `fpsOverlayPosition` (`top_left` | `top_right`), default `top_left`; `fpsOverlaySize` 50-200 %,
  default 100; `fpsOverlayOpacity` 20-100 %, default 80. The three sub-settings are disabled
  while the switch is off. Changes apply when returning to the player (`onResume`).
- Counting point: `ExoPlayer.setVideoFrameMetadataListener`. Media3 calls it once for each frame
  it releases to the output surface: on the plain path in `MediaCodecVideoRenderer` just before
  `renderOutputBufferV21` (scheduled and immediate releases), on the effects path in `DefaultVideoSink` `renderFrame` for each
  output frame of the video graph (interpolated frames included), just before
  `VideoGraph.renderOutputFrame`. Frames Media3 drops or skips as late are not counted. Not
  covered: tunneled playback (Media3 does not call the listener; the counter shows 0) and redraws
  of a paused frame after an effect change (counted once each).
- `FpsOverlayView.FrameCounter` stores `System.nanoTime()` in a preallocated 1024-entry ring; the
  callback allocates nothing and takes no lock. The listener is registered only while the setting
  is on, the activity is resumed and a player exists, and is cleared on pause, on player rebuild
  and before release.
- `FpsOverlayView` is a Canvas-drawn view in the player's overlay frame (above video and
  subtitles, below the controller). It is not clickable or focusable and returns false from
  `onTouchEvent`, so gestures and controls work unchanged. Every 250 ms (only while resumed) it
  shows the number of frames counted in the last 1 s and adds that value to a 10 s graph
  (40 samples). The reference line is the interpolation output rate when interpolation is set
  up, otherwise the video format frame rate capped at the display refresh rate, otherwise the
  display refresh rate. A bypassed interpolation stream (for example HDR) still shows the
  interpolation target as reference.
- Mode (since 0.261): `fpsOverlayMode` "FPS counter mode", `fps` (default, the view above) or
  `system`. System mode makes the view 150 x 132 dp at 100 % and adds up to six small text lines
  under the graph, sampled once per second on a background `HandlerThread` that runs only while
  the overlay runs (started by `start`, quit by `stop` and on detach):
  - `CPU <t>  app <n>%`: hottest `thermal_zone*` whose type starts with `cpu-` and has no `trip`;
    `app` is this process's CPU time per wall second (`Process.getElapsedCpuTime`, 100 % = one
    core). Apps cannot read `/proc/stat`, and the per-core `cpuidle` times overlap (more idle
    core-seconds than wall time), so there is no system-wide CPU load.
  - One line per cpufreq policy, at most three: its `related_cpus` range and `scaling_cur_freq`
    in GHz.
  - `GPU <t> <MHz> <busy>%`: hottest `gpuss*` zone; busy time and busy-weighted clock from the
    per-level busy microseconds in kgsl `gpu_clock_stats` against `freq_table_mhz` (its sum over
    1 s matched `gpu_busy_percentage`); `idle` when the GPU was not busy in the window.
  - `NPU <t>  BAT <t>`: hottest `nsp*` zone and the `battery` zone. The NPU has no readable load.
  - Temperatures are whole degrees C; a group with no readable sensor shows `--`, and sensors
    reporting -40 C or less are ignored. The zone names are Qualcomm's; other devices show `--`.
    The first sample has no app CPU load and no GPU clock or busy value (no previous reading to
    subtract). Since 0.283, without the kgsl nodes (a non-Adreno GPU such as the Galaxy S10e's
    Mali-G76) the GPU line shows `n/a` after the temperature: an app has no readable GPU load
    source there (the S10e's `/sys/kernel/gpu/*` and `18500000.mali/utilization` are denied
    even to `adb shell` and `run-as`).
  - Since 0.287, without the kgsl nodes the GPU line shows the player's own GPU load instead:
    `GPU <t> (player) <n>%`, the engine time of the last window per wall time, capped at 100 %.
    The engine time is summed over every Vulkan engine of the process (native
    `vulkan::player_gpu_totals`, JNI `NativeInterpolator.playerGpuTotals`, public
    `EngineGpuTime.totals`): the wall time of each output (the governor's per-output cost, from
    just before synthesis with its fence wait to the end of the copy out) and of each Vulkan
    decoder input conversion (to the end of its submit wait). It is sampled engine wall time, not
    a GPU counter: it includes the CPU time to record and submit and any synchronization waits
    (earlier GL work, NPU worker waits), while the GL copy into Media3's texture is only queued,
    not waited for. Other GPU users (decoder, composition, other apps) are not in it, hence the
    `(player)` label. `n/a` stays while there is
    no previous sample, no engine output in the window (paused, plain playback, interpolation off)
    or no Vulkan engine (the GLES fallback has no timing). No GPU clock: no readable source. With
    the kgsl nodes the line, its source and its rate are unchanged and the player totals are not
    read. The text is built by `GpuReadout.gpuLine` (no Android dependency, host test
    `app/src/test/.../GpuReadoutTest.java`, plain `javac` + `java -ea`). Debug builds without kgsl
    log once (tag `FpsOverlay`, `GPU source probe (no kgsl)`) whether the app can open
    `/sys/kernel/gpu/gpu_busy`, `gpu_clock`, `/sys/class/misc/mali0/device/utilization`,
    `/sys/devices/platform/*.mali/utilization` and `/sys/class/devfreq/*mali*/cur_freq` and `load`
    (both parent directories listed one level deep).

## Native contract (`com.brouken.player.interpolation.NativeInterpolator`)

```java
static { System.loadLibrary("smoothframes"); }
static native long create(String nativeLibraryDir, int width, int height, double sourceFps, double targetFps);
static native long createWithQuality(String nativeLibraryDir, int width, int height, double sourceFps,
                                     double targetFps, int quality); // 0 Standard, 1 Wide
static native String backendDescription(long handle);
static native void queue(long handle, java.nio.ByteBuffer rgba, long ptsUs);
static native boolean render(long handle, int outputIndex, java.nio.ByteBuffer rgbaOut);
static native boolean enableTexturePath(long handle);
static native void queueTexture(long handle, int textureId, long ptsUs);
static native boolean renderTexture(long handle, int outputIndex, int textureId);
static native void end(long handle);
static native void destroy(long handle);
```

Direct RGBA8 buffers of `width*height*4` bytes in the default processor's gamma-encoded SDR space.
Native engine calls, including construction and destruction, require the owning GL context current.
The standalone NPU availability probe needs no GL context and runs on the support worker.
The directory argument is retained for JNI compatibility; no plugins are loaded.

The default selects `VulkanEngine` first. Vulkan compute performs luma pyramids, bidirectional
coarse/fine motion estimation, cut detection, the intermediate motion field and full-resolution
warping. `MotionEngine` is the GLES compatibility implementation, selected if Vulkan initialization
is unavailable. `backendDescription` logs the selected backend and any initialization failure
reason. Diagnostics can force `SMOOTH_ENGINE=vulkan` (failure is an error), `gles`, or `auto`
(default). GPU failures propagate to the player; NPU model failures use the fallback below.

### Motion-search quality

Native `SearchQuality` (`Standard` id 0, `Wide` id 1) selects only the coarsest (1/16) flow
search radius: Standard ±4, Wide ±12. Finer levels search ±2 around the doubled coarse vector in
both modes; all other shader math and the output resolution are unchanged. `build.rs` emits both
coarse SPIR-V variants (`coarse.spv`, `coarse_wide.spv`); Vulkan core init creates only the
selected coarse pipeline, and GLES compiles only the coarse program with the selected `RADIUS`
define, so Standard never runs the larger loop. `createWithQuality` rejects unknown ids with an
exception and ignores the environment; the legacy `create` is always Standard. Rust
`Interpolator::new` (probes/tests) reads `SMOOTH_QUALITY=standard|wide` (unset: standard; other
values are an error); `Interpolator::new_with_quality` takes it explicitly. `backendDescription`
names the selected mode and coarse/fine radii.

The Vulkan GPU fine pass specializes its 5x5 candidate search on two GPUs.
Mali-G76 uses constant indices into the sample lattice. Adreno (TM) 840 loads
the lattice one row at a time, skips duplicate neighbour vectors, and reuses
overlapping samples during subpixel refinement. Both preserve the search radius,
score order, and tie rules. Other GPU names and failed specialized pipeline
creation use the generic fine pass. The NPU-specific and GLES shaders stay unchanged.

Cost: the Wide coarse pass evaluates 625 instead of 81 candidates per 1/16-resolution texel, each
with a 16-tap SAD, and holds a 28x28 instead of 12x12 sample lattice; fine passes, mid field and
warp cost the same. Wide is a quality/cost choice, not a guarantee of artifact-free playback. On
real 1920x1080 projectile frames, changing only the coarse radius 4→12 reduced bright-streak gaps
in two measured outputs (141→42 and 125→6 columns) but did not remove the artifacts; very fast
thin objects, occlusions and boundary stretching remain known limits.

The scene-cut histogram threshold is 0.20 (RGB total-variation distance; previously 0.25, which
missed a real cut). In the reference test, all three cross-cut outputs matched the selected
original shot byte for byte, and the 18 motion contracts passed.
Since 0.231 the cut test also flags a pair when the mean symmetric KL divergence of 32-bin luma
histograms over 3x3 regions of a 64x64 sample grid exceeds 0.25 unwarped and 0.15 with the second
frame sampled at the forward flow (the FSR 3 optical-flow cut idea; the warped condition keeps
large real motion, such as the large_translation contract, from reading as a cut). It catches cuts
between dark shots of similar colour, where motion matching finds similar pixels in the other
shot: on a captured 1080p cut the existing tests read histogram 0.105, bad cells 10% and mean
change 4.6, while the divergence was 0.75 unwarped and 0.36 warped, against at most 0.051
unwarped on 236 non-cut pairs of the same episode and at most 0.027 warped on five of them.
Since 0.256 the Vulkan build runs the cut test on one whole 8x8 workgroup instead of a single
invocation: the 64 invocations fetch the samples and count the regional histograms (integer
counts, so their order does not matter), and invocation 0 then runs the original float sums in
the original order on the stored texels. The flag is the same bit for bit, and the test's GPU time
per pair fell from about 4.6 ms to about 0.3-0.45 ms at 3840x1920 and from 3.6 ms to about
0.3 ms at 1920x960. The blend pair flag sum is shared the same way (its tile counts are integers).
Outputs are byte-identical to 0.255 on the identity suite and on two 4K captures, one across a
hard cut. The GLES backend keeps the single-invocation cut test.

Since 0.260 three Vulkan passes share loads across their 8x8 workgroup, with the same arithmetic
on the same values: the blend confidence field computes the forward/backward inconsistency and the
3x3 erosion once per 14x14 halo instead of per texel (GPU time per pair at 3840x1920 about 1.5 ->
0.5-0.6 ms), WARP reads its 4x4 quarter-resolution mid tile once per group, and the coarse seeded
search reads its seed window's 8x8 target lattice once per invocation. Byte-identical to 0.258 on
the identity suite and on 158 4K max-level outputs. The GLES backend is unchanged.
Since 0.261, with the same values: the NPU resize reads one texel for a tap on a texel centre
(`f == 0`, for example every tap at 3840 -> 768; not every integer scale, since the taps are capped
at eight), and MID reuses the zero vector's
flow samples at q as its first two candidates (also on GLES, whose math is the same).

Both implementations share Rust/GLSL shader sources and published motion-estimation methods.
Reduced analysis images do not reduce output dimensions. Exact source-time outputs preserve
original pixels; static inputs remain unchanged. Cuts combine full-colour residuals with a
16-bin-per-channel RGB histogram and a regional luma divergence, and choose the nearest source (earlier on a tie), rather than
crossfading. Full-resolution endpoint agreement chooses between neighbouring motion vectors and
the smooth candidate to reduce boundary stretching. Full-resolution sources use nearest texel
sampling with explicit bilinear weights in pixel coordinates, preserving exact centres at odd
dimensions. Quality parity with other engines is unproven.

Vulkan transport uses owned RGBA8 Android hardware buffers imported into both APIs. GLES copies
borrowed Media3 input into a shared source and the shared result into the reserved output texture;
it runs no motion analysis. Since 0.263 the Vulkan engine writes a generated output straight into
the reserved output texture instead (`adoptOutputTextures`): on first use the texture's storage
becomes an own RGBA8 hardware buffer bound as an EGLImage, keeping its name and sampling
parameters, so the copy goes away and the pixels are unchanged. A `glFinish` still precedes every
submit that writes one, so Media3's earlier read of that texture completes first. Outputs shown as
a source are still copied in GL. Java reports a pool texture with `forgetOutputTexture` before
deleting it, so a reused name is never mistaken for an adopted one; the storage outlives the
engine as the texture's EGLImage sibling, and a new engine adopts the texture again on first use. After an
interpolation failure the pool textures are retired (deleted once free, never reused), because a
timed-out submit may still write them; an adoption whose image setup fails is not kept, except on a
lost engine, where it stays quarantined with the engine.
Since 0.264 the Vulkan engine also accepts a decoder output buffer as a source
(`queue_hardware_buffer`, first step of the Rust + Vulkan frame path; the app calls it only with the
Vulkan frame path setting, since 0.267, and the probe's `decode` case does). The buffer is imported in its external Y'CbCr format and converted
by a compute pass through a sampler Y'CbCr conversion that uses the driver's suggested model, range
and chroma offsets, one sample per texel of the crop rectangle, rows stored bottom first like
Media3's textures. No GL step runs and no copy is made. The conversion is rebuilt when the format or
the sampling changes, which drops every cached import; otherwise imports are cached per buffer
(holding a reference) until `forget_hardware_buffer` or destruction, and a lost engine keeps them.
The crop must lie inside the buffer. The device enables `samplerYcbcrConversion` when supported;
without it the call fails.

Since 0.314, Low and Saver with NPU selected use a 2x2 box filter for a 3840x2160
8-bit SDR crop with square pixels on an attached, unrotated 1920x1080 surface.
The decoder pass clamps each converted RGB sample before averaging. It writes
1920x1080 directly, including for source copies. The engine and output pool use
that size. Media3 still receives the original size. Other surface sizes, HDR,
10-bit, GPU mode and higher quality levels keep the original crop resolution.
A change of processing size follows the existing resolution-change path.

The caller passes the stream's colour (`DecoderColor`: luma bit depth 8 or 10). The pass reproduces
Media3 1.11.1's GL input stage (path A), which on the default `DefaultVideoFrameProcessor.Factory`
works as follows (read from the 1.11.1 bytecode): `experimentalAdjustSurfaceTextureTransformationMatrix`
is on, so `ExternalTextureManager` removes the SurfaceTexture crop inset from the transform matrix and
`GlProgram` binds the external texture with `GL_NEAREST` (min and mag); an SDR input (not
`isTransferHdr`, whatever its bit depth) is drawn by `fragment_shader_transformation_sdr_external_es2`
(mediump, `texture2D` of the external sampler, so the driver does the Y'CbCr conversion; working
colour space default and SDR output, so no transfer function; identity RGB matrix) into an RGBA8
texture. Since 0.270 the pass therefore samples nearest (sampler and chroma reconstruction; linear in
0.264-0.269), and after sampling it applies three affine rows from `native/timeline/src/decoder_color.rs`:

- 8-bit: the identity; the stored value is the driver's conversion as before.
- 10-bit (narrow range only): the Adreno GL driver normalises a 10-bit code by 1023 and applies the
  8-bit narrow-range constants (16, 219, 128, 224 over 255), while Vulkan applies the exact 10-bit
  formula. The rows scale the Vulkan result by 1020/1023 and add the model matrix applied to
  (16 (k - 1) / 219, 128 (k - 1) / 224, 128 (k - 1) / 224) with k = 1020/1023, which gives path A's
  values (exact to f32). Evidence: an F2 GL readback of one HEVC Main10 frame matches that model
  within the mediump 1 LSB (87.4% identical bytes, as 8-bit), the exact formula only 19.7% (up to 3
  LSB); the Vulkan readback matches the exact formula (95.2%, at most 1 LSB).

If the driver clamps its conversion output, 10-bit pixels whose exact RGB lies above 1 would end up
to 2 LSB lower than path A (about 0.4% of a frame on the test clip, host model); the probe's
`OWNPROBE_YCBCR=raw` alternative samples raw codes (`RGB_IDENTITY`) and does the whole conversion in
the pass to avoid that. Measured on an Adreno 840 with an 8-bit H.264 clip, against the GL
conversion of the same buffers with linear filtering on both sides: sources differ by at most 1 LSB.
Vulkan does not promise this agreement across devices.
Since 0.266 the Vulkan engine can also present its output to a window itself (`attach_window`,
`present`, `detach_window`; second step of the Rust + Vulkan frame path; the app presents through the
same presenter only with the Vulkan frame path setting, since 0.267, and the probe's `present` case does). `attach_window(window, width, height, rotation)` takes an
`ANativeWindow` (the engine holds its own reference), the output surface size and Media3's surface
orientation (0, 90, 180 or 270 degrees); the same window again reconfigures, another window replaces it.
`present(index, desiredPresentNs)` accepts only the last rendered output (outputs are not retained, so
it must come before the next render or input), reads that output's own Vulkan image (the source, the
shared output or the adopted texture it went to, never the GL copy) and draws it into the next swapchain
image the way Media3's final GL draw does: rotated counter-clockwise by the orientation, fit into the
surface keeping its aspect, the rest cleared to transparent black, sampled bilinearly without mipmaps.
The swapchain is RGBA8 UNORM in the sRGB-nonlinear colour space (no conversion on write), FIFO, with
the surface's current rotation as pre-rotation (since 0.297 read again after each creation; when it
changed meanwhile the swapchain is made once more, `present: surface transform changed during the
swapchain creation (A -> B), created again`, and the content is rotated by the transform used). The
desired present time is passed with
`VK_GOOGLE_display_timing` when the device has it (0: as soon as possible); without it frames are
presented as soon as possible and this is logged once. An out-of-date swapchain is recreated (once
on acquire, before the next present otherwise); a suboptimal one before the next present; a lost
surface ends presenting until the next attach. Without a window `present` draws nothing and reports
it. `detach_window` returns only after the swapchain and surface are destroyed and the reference is
released, so the window is free for another producer, as Media3 requires on a surface change. Measured
on an Adreno 840 against Media3's own shaders and matrices drawn with GL into the same kind of window:
every case (same size, up- and downscale, letterbox, pillarbox, each rotation, forced pre-rotation,
detach and re-attach, rotation change, resize) is within 1 LSB with identical picture coverage, and at
equal size the presented image is the output exactly; the buffer timestamp equals the desired present
time.
The GLES engine does not adopt and keeps the copy. In GPU-only mode, steady-state images stay on the GPU. Hardware-buffer usage is queried
before allocation and every required bit is retained. Imports use dedicated memory and explicit
FOREIGN queue-family ownership transfers. Imports remain alive until their consumers finish.

The initial version uses blocking `glFinish` before shared-buffer access, then one submitted
command buffer/fence wait per interpolated output, batching its analysis/synthesis passes. Vulkan
fence waits are bounded at2 seconds. A fence failure/device loss rejects further calls and
quarantines in-flight resources/imports/loader references until process exit. Normal destruction
releases owned resources. Async native-fence exchange and a full decoder-to-Vulkan renderer are
future work. Vulkan needs EGL/GLES3 transport and sampled/storage RGBA8 hardware-buffer support;
the GLES implementation supports suitable GLES2/3 contexts.

`queue` uploads a copied RGBA input; `queueTexture` copies the borrowed texture before returning.
GPU-only steady-state texture input/output does not read image pixels back to the CPU. `render` provides
RGBA readback for diagnostics. `renderTexture` returns false until the adjacent source needed for
that output is available. Output index0 is the first source PTS; requests are strictly sequential.
After `end`, the final available source bounds output; no time beyond it is extrapolated. Native
input timestamps must increase and input after `end` is rejected. The native source ring is
bounded to16 frames; it must not evict a source still needed by output. Java admits at most8
frames ahead. GL state is restored on success/error and caller-owned output textures are detached
from internal FBOs. There are no native async workers or callbacks to outlive destruction.
HDR bypasses interpolation in Java when the effect graph delivers it as HDR (`useHdr`). While
interpolation is on, `HdrToneMappingVideoRenderer` (replacing the stock `MediaCodecVideoRenderer`,
same settings) requests Media3's OpenGL HDR-to-SDR tone mapping (BT.709) for each HDR stream, so
HDR video is interpolated as SDR; HDR brightness is not kept. SDR streams are unchanged. Media3
keeps such a stream in half-float textures: input that does not read as RGBA bytes is blitted
into an RGBA8 texture on the GPU first, both for the CPU readback and for the native GPU copy
(`glCopyTexSubImage2D` into the native RGBA8 source needs a matching source format).

Shaders compile to SPIR-V during the Rust build using `glslangValidator`; no shader compiler is
packaged. Ash is pinned to0.38.0. The optional NPU backend is described below.

### Optional NPU backend

`createWithBackend(nativeDirectory, modelDirectory, width, height, sourceFps, targetFps, quality,
backend)` takes backend0 GPU /1 NPU and quality0 Standard /1 Wide; invalid IDs throw.
`npuAvailability(nativeDirectory, modelDirectory, quality)` returns an empty string only after
the single Standard model opens, executes and produces validated outputs; otherwise a reason.
Both methods reject unknown quality IDs. A valid legacy Wide ID with backend NPU maps to Standard,
including the GPU engine used for fallback. Explicit GPU creation retains Standard/Wide behavior;
the app always passes Standard (since 0.251). `setGeneratedLevel(handle, level)` and
`retarget(handle, fps, outputIndex)` return false on the GLES engine.
Legacy create methods retain their GPU behavior. Production backend creation ignores diagnostic
engine/quality environment variables.

The NPU path uses MIT-licensed Practical-RIFE4.25lite learned flow and visibility masks through
Qualcomm QAIRT2.49 HTP, with no CPU neural execution fallback. Since0.228 the model is exported
with flow-block scales [16,8,4,2,0.5] (RIFE `scale`=2) instead of [16,8,4,2,1]: at this small input
the coarser list returned about a quarter of the true motion and snapped objects toward the nearer
source frame (visible wobble). The single model uses a192x128 context;
the old256x192 Wide asset is excluded from APK packaging. Output dimensions stay unchanged.
GPU quality continues to select coarse search radius4/12. The model accepts arbitrary output
phase, including non-midpoint24→60 phases. Qualcomm runtime binaries are proprietary dependencies;
the Rust integration, Vulkan synthesis and own ABI shim are first-party code. Model MIT notice is
included in assets. SDK headers are external and are not copied into the repository.

Assets listed in `npu/model-manifest.json` are SHA-256 checked before becoming ready in the
app-private version-scoped directory. The manifest requires only the Standard model.
One background worker coalesces probes under the Standard key and
delivers cancellable callbacks on the main looper. GPU playback does not load the NPU runtime.
A stored NPU choice can fall back while first-run/upgrade preparation is pending; choose GPU,
then NPU after support becomes ready to retry. Unsupported devices preserve normal GPU playback.

Vulkan retains the existing source ring, clocks and scene-cut decision. It downsamples owned
sources into small host-visible staging buffers and caches each source; full-resolution images
remain on GPU. HTP predicts time-conditioned flow and a visibility mask. Packed FP16 fields return
through staging buffers, and Vulkan performs full-resolution bilinear synthesis with border
clamping. Since 0.265 (GPU pack, on for an all-FP16 NCHW graph; `SMOOTH_NPU_GPU_PACK=0` keeps
the 0.264 CPU path) the staging buffers are persistently mapped Vulkan buffers, HOST_CACHED where
available, that QNN binds directly as RAW client buffers: the resize submission copies each new
reduced source into position `frame % 10` of a source buffer and a compute pass (`npu_pack`) writes
its three FP16 `frames` planes there, padding included, through the CPU pack's byte table (a copy
of position 0 follows position 9, so every consecutive pair's tensor is contiguous). A model
output slot (16, mapped) is shuffled into the upload texel layout by a compute pass (`npu_unpack`)
in the submission that consumes it. Both passes use integer data paths only, so the fields are
byte-identical to the CPU pack and unpack. The static-pair test compares the same reduced bytes
on the CPU, read from the mapped source buffer. Since 0.269 (zero copy, on by default with the GPU
pack; `SMOOTH_NPU_ZERO_COPY=0` keeps the 0.265 buffers) the `frames` buffer and the output slots
are FastRPC shared memory (`rpcmem` from the vendor library `libcdsprpc.so`, a dma_buf from the `system` heap by id; the default heap sends about 1 MB blocks to `qcom,adsp`, which refuses them) imported
into Vulkan (`VK_EXT_external_memory_dma_buf`), and QNN binds registered handles instead of RAW
client buffers, so the HTP reads the GPU-packed planes and writes the outputs in place with no
host copy. Every tensor is registered (HTP shared buffer, one handle per pair offset of `frames`,
per output slot flow and mask, and a timestep block the worker writes per execution): a job
runs on handles only when its `frames` and its output slot are both registered, and binds RAW
pointers for all its tensors otherwise, never a mix. Vulkan acquires these buffers from the
foreign queue family before a submission touches them and releases them after. If the device
lacks the import extensions, `libcdsprpc.so` or an import fails, or QNN refuses a registration,
the reason is logged once and the 0.265 mapped buffers are used. The data paths and passes are
unchanged, so the fields stay byte-identical. Learned outputs use only the phase-specific fields. The0.225/0.226 midpoint mix
(an extra t=0.5 execution per pair with per-pixel inversion) was rejected in playback for worse
wobble; its code stays behind the `MIDPOINT_MIX` constant, off, and the warp shader does not read a
midpoint field.

Since 0.232 the NPU backend runs in hybrid mode by default (`SMOOTH_NPU_HYBRID=0` restores the
phase-specific learned warp above, for diagnostics). Each non-cut, non-static pair gets one model
execution at t=0.5; its forward motion (flow to B minus flow to A, scaled to analysis texels) seeds
the GPU block matcher: a +-2 window around the seed at the coarsest level and the seed as one extra
candidate at finer levels, the negated seed for the backward flow. Every output is then synthesized
by the GPU MID/WARP passes, so output timing is the GPU path's. Cut pairs and static pairs use the
unseeded GPU path. A model error disables the NPU. Since 0.233 the
pair's job is queued right after the source resize readback, before the cut flag is known, so the
model runs while the GPU builds the pyramids, forward flow and cut flag; a cut pair's job therefore
also executes once and its result is discarded unused. Outputs are byte-identical to 0.232. Measured on device:
flag-off outputs are byte-identical to 0.231, all 9 probe contracts pass in hybrid mode (the learned
warp fails right, left, vertical and large_translation), and on real projectile frames the bright
streak stays continuous at outputs 13 and 17 where the unseeded GPU path breaks it.

Since 0.234 hybrid mode adds a confidence blend by default (`SMOOTH_NPU_BLEND=0` restores the
0.233 hybrid byte for byte). After the seeded flows of a non-cut pair, a confidence pass measures
the forward/backward inconsistency e(k) = |F(k) + G(round(k + F(k)))| per level-0 block (4x4 output
pixels) from the seeded forward flow F and backward flow G. The mask m is a 3x3 erosion of
(e > 12); the blend weight field is a 5x5 dilation of m. The pair is flagged when at least 200
blocks are set in m (tile and sum passes, read back with the seeded submission). Only flagged
pairs queue per-phase learned jobs (t=0.5 reuses the seed job's result); unflagged and cut pairs
render exactly as in 0.233. On a flagged pair each output runs the Vulkan MID/WARP passes, the
learned warp of the same phase, and a blend: r is the maximum of the bilinear weight field at
x, at the learned A source x + flow_a, at the learned B source x + flow_b and at the Vulkan A
source x - t*v_gpu (v_gpu from the nearest mid-field block); w = smoothstep(0.25, 0.5, r) and the
output is mix(gpu, learned, w). Since 0.258 the blend pass computes w first and the learned pixel
only where w > 0; elsewhere it writes the Vulkan pixel, which is what the mix returns at w = 0
(byte-identical to 0.257 on the identity suite and on 158 4K max-level outputs with 6 blended
pairs; the confidence blend pass about 35% cheaper at the same GPU cap). `SMOOTH_NPU_BLEND_B=0` drops the learned B sample;
`SMOOTH_NPU_BLEND_DEBUG=1` writes w to the output alpha. The app sets none of these variables, so
the APK uses the defaults. Measured on device: with the blend off, hybrid, learned
(`SMOOTH_NPU_HYBRID=0`) and GPU outputs are byte-identical to 0.233; all 9 probe contracts pass with
the blend on; no UI-scroll pair is flagged (outputs identical to 0.233); on projectile frames the
streak gap columns fall from 505 to 33 (same as learned mode). Flagged scenes cost more: projectile
playback takes about 1.7x the 0.233 hybrid time, about equal to learned mode.

Since 0.235 the Vulkan path (GPU-only and every hybrid output) has two guards, and the blend
fills dense unsure regions. (1) The finer FLOW levels read the coarser level through a 3x3
component-wise vector median, for the predictor and the four neighbour candidates, so isolated
wrong coarse vectors no longer seed blocks. (2) WARP keeps the best colour mismatch of the
selected vector; above 0.12 (mean RGB, 0..1) it fades the output toward the nearer source at
zero motion, fully at 0.24; not on cut pairs. (3) After the flag tiles, a region pass computes
the density of unsure blocks over the 5x5 flag tiles around each block (40x40 blocks) and sets
the blend weight field to max(weight, smoothstep(0.1, 0.25, density)); the blend reads this
field, so no Vulkan holes stay inside a dense unsure region. The pair flag is unchanged. The
GLES backend keeps the 0.234 FLOW and WARP. Behaviour change: GPU-only and hybrid outputs with
the blend off are no longer byte-identical to 0.234 (292 of 300 dump files differ on the UI
capture); learned mode is identical. Measured on device: the opening sequence block-seam score
(mean of the 5 worst 64 px tiles) falls from 0.43 to 0.16 in default mode (GPU-only 0.21 to
0.19); motion-check scores stay within 0.005 bad fraction and 0.03 px p90 of 0.234 on both
camera pan scenes and the UI capture; all 9 probe contracts pass; projectile gap columns stay 33.
Open: letterbox-edge tears (motion into the bar breaks the forward match next to it) and
period-shift tears on repetitive stripes (forward and backward agree on the wrong vector) are
not fixed (reduced since 0.272, see the seed gate below).

Since 0.236 blend mode adds a learned selector by default (`SMOOTH_NPU_SELECT=0` restores the
0.235 blend byte for byte). The unsure-block count of a flagged pair (the count behind the pair
flag) is compared with a threshold scaled by the level-0 field size (480 x 270 blocks at 1080p):
2000 blocks per 1080p field, or 1000 when the pair right before it (its B frame is this pair's A
frame) was selected; any other pair, including one after a gap, a cut or a static pair, starts
over at 2000. A selected pair renders every output with the plain learned warp of that phase (the
learned-mode shader and inputs) instead of the Vulkan output and the blend; its first output still
runs the seeded submission that computes the count. Unflagged pairs, flagged pairs below the
threshold and cut pairs render as in 0.235. `SMOOTH_NPU_BLEND_DEBUG=1` turns the selector off.
Each `blend_flag` log line adds `learned=0|1`; the teardown counts add selector outputs and
selected pairs. Measured offline on the opening sequence (device dumps of 0.235 default and learned
mode, combined by this rule): block-seam mean 0.16 -> 0.04, worst output 0.14; on the camera pan
scenes and the UI capture no pair reaches 1000 (highest 981 and 125).

Since 0.272 the coarsest hybrid level keeps the seed's period where the block match cannot tell
periods apart (ambiguity-gated seed hysteresis; GPU-only, learned mode and finer levels are
unchanged). Per level-2 texel the search tracks, in one pass over its candidates in search
order, a lowest and a second raw SAD: a candidate below the lowest becomes the lowest, and the
old lowest becomes the second only when it is more than one texel from the new one (otherwise
the second is kept); any other candidate more than one texel from the current lowest and below
the second becomes the second. Being one pass, the second can end up next to the final lowest,
or miss a candidate that ends up far from it. The texel is ambiguous when the second is at most
1.5 x the lowest (relative only: on dark, low-contrast content every SAD is small, so a fixed
margin would pass everywhere). On an ambiguous texel the best candidate within one texel of the
rounded seed (the inner 3x3 of the seed window) replaces the search's choice when that choice
is more than one texel from it and the seed candidate's cost is at most the choice's cost plus
256 plus 2 x the choice's raw SAD. Finer levels then refine around the kept period as before;
the seed stays one plain candidate there. Measured on device (half-rate ground truth, every
second source frame interpolated against the real one): on the railing sample the
share of railing pixels off by more than 48 falls from 0.0554 to 0.0370 and the worst output
from 0.1267 to 0.1021; whole-picture PSNR on the six regression captures is equal or higher
(UI +0.03, wobble +0.11, cut +0.07, projectile 0.00, opening sequence +0.10, pan +0.05 dB). Rejected
on the same data: the hysteresis without the gate or at finer levels (wobble -1.85 dB, the dark
projectile explosion -0.85 dB, a new worst railing output where the seed itself is a period off),
fixed absolute gate margins, and the previous pair's coarsest flow as an extra seed (carries
wrong vectors forward). Railing outputs where neither the seed nor the search finds the true
period remain.

This mode has reduced-image CPU readback and DSP transfer costs; the GPU-only path
retains its no-readback contract. Identical reduced inputs use the existing Vulkan output to avoid
learned static-flow bias. Scene cuts still choose an original shot, including the earlier-frame tie.
The NPU analysis submission calculates the existing forward GPU flow for the unchanged cut test,
but leaves backward GPU flow uncomputed. Since 0.261, in hybrid mode (learned mode keeps the dense
pass), its level 0 is computed only at the texels
the cut test reads (its 64x64 sample grid and its 16x16 grid, `fine_cut_points`, dispatched as
64 x 68 invocations, each the dense pass's value; where grid points share a texel on a small
level, only the first writes it), levels 1-2 stay dense, and the forward flow
is then not marked current: a cut output or a fallback recomputes the pair's flows
in full (a cut pair now also recomputes the forward flow and the cut test, same flag). Separate pair readiness records forward/cut and backward
completion only after successful waited submissions. Static output or an NPU failure computes any
missing backward flow before the existing GPU MID/WARP passes. GPU-only dispatch order and all
shader math remain unchanged; cut detection is not replaced by a weaker histogram-only test.

On Adreno (TM) 840, hybrid interpolation can resize and pack each decoder input
in the conversion submission. A busy position or a source still in the ring
keeps its data. Normal on-demand preparation handles misses. Set
`debug.smooth.prepack=0` before engine creation to compare with that path.

For 1920x1080 and 1080x1920 decoder crops, reduced GPU search builds the
second input's luma pyramid during conversion if the next output needs both
inputs for synthesis. A 4K source scaled to 1080p does not qualify. This
optimization skips degraded playback, active NEON preparation and NPU work.
It never waits for a batch to fill.

Set `debug.smooth.ahead` before engine creation for timing comparisons.
Value 0 disables the optimization. Value 2 applies the same checks at any
resolution. Value 1 replaces it with preparation of future inputs once both
inputs for the next pair are queued. In hybrid mode, value 1 also lets a
completed GPU conversion schedule current and next NPU jobs immediately.

On arm64 Android, reduced search with a standard 60x34 coarse level can
use NEON. Motion workers share the highest-capacity CPUs allowed to the
engine. If capacity or placement cannot be verified, Vulkan handles the
search. The hybrid NPU path does not start these workers.
When creating the Vulkan frame path, the player skips automatic CPU trials
if Android battery saver is on or thermal status is moderate or higher.
The debug worker count still overrides automatic selection.

For each 4x4 patch, the workers keep the two lowest integer search scores
across all work ranges. They send Vulkan the winning displacement and the
gap between the scores in hundredths. At a gap of 400 or less, Vulkan runs
the full integer search again. Otherwise it scores the winner using its
own texture sampler. This threshold is empirical. Both paths use the same
subpixel fit and the startup comparison below.

Before using NEON results, the engine compares both coarse flow fields
after subpixel fitting with Vulkan on the same inputs. During these checks,
Vulkan supplies the output. Four moving pairs must match byte for byte
within twelve checks. A mismatch or insufficient motion disables NEON for
that engine, including when a worker count was requested manually.

Auto compares one worker, two when available, and one with optional plane
preparation on lower-capacity CPUs. A fast worker can prepare its own plane
if the helper has not finished. GPU-only windows bracket the trials.
Each window skips four pairs and measures 40. The cost is decoder input
conversion plus the first interpolated output for that pair, including
transfers. Auto requires at least a 2% median saving over both GPU windows,
no higher p95 and at most two misses. If one worker qualifies, a second
worker or preparation helper must also save at least 2% over that worker
without raising p95. Auto returns to Vulkan if misses exceed
that limit or p95 rises more than 25% above the selected trial.
Set `debug.smooth.neon` before engine creation to `0` for GPU only,
`1` for one worker or `2` for up to two, bypassing calibration.

Only consecutive decoder inputs share work. The renderer takes a ready
result once for the matching frame and slot. It cancels late work and
uses Vulkan immediately. A pause or target change discards pending work
and incomplete timing windows. When the ladder retries the same target
after plain playback, calibration resumes with its completed windows.
A different interpolation target starts a fresh comparison during trials.
Vulkan handles subpixel fitting and finer levels in all modes.

NPU scheduling: one dedicated worker thread per engine opens, executes and closes the HTP
session; GPU-only engines start no HTP thread. The GL thread queues jobs keyed by (source A, source
B, exact phase bits) with copies of the reduced sources; the worker packs, executes and unpacks
in queue order and returns upload-ready fields. Since 0.265, with the GPU pack, a job whose two
sources are both GPU-packed names their `frames` tensor in the mapped source buffer instead
(the worker binds it, no pack), and every job that finds a free mapped output slot executes into
it and runs only the unpack's read-only checks there (same checks, messages and failure timing);
the GL thread recycles the slot after the submission reading it was waited for. A source
position is rewritten only while no queued or running job holds it (a reference count, as for
the cached copies); otherwise that source takes the CPU path, and a pair with one CPU-path source
is packed on the CPU from copies of both. A job finding no free output slot unpacks on the CPU.
The worker thread is joined before the mapped buffers are destroyed; with zero copy the worker
registers the buffers once, before any job, and deregisters them before it exits, so they are
freed only after that. Since 0.257 the FP16 NCHW unpack checks the outputs
(finite flow, mask inside [-1/1024, 1 + 1/1024]) with whole-buffer integer reductions over the half
bits and then copies the planes into the texel rows; only a failing set is rescanned texel by texel,
for the same error message as before. The fields are byte-identical to 0.256; the worker's unpack
time fell from about 60 to 3-6 ms per second in a 1080p paced run. Since 0.238 the queue is ordered by need: a new
job goes before every queued job of a later pair, so a flagged pair's phase jobs run before the
next pair's t=0.5 seed. A result is used only for its exact key. When an
NPU analysis runs for source pair (A, B), it also reduces source A+2 if it is already queued, or a
small reduce-only submission does this on a later output of the pair; no extra `glFinish` is
needed. As soon as both reduced sources of a pair are cached, one job per non-exact output phase
of that pair (from the next output index, within queued sources and the actual last PTS) is
queued, for the current and the next pair only; older pairs' jobs and results are dropped.
In hybrid mode each synthesized output gets one deadline for the seed and phase
results. It starts at synthesis entry and allows 60% of a source interval, capped
at 24 ms. A ready result is always usable. If a result is missing at the deadline,
Vulkan finishes the pair, reusing completed seeded flows when available. Queued
work for that pair is discarded. The worker keeps its buffers until execution
finishes. Pairs that start while an obsolete job still runs stay on Vulkan.
The next eligible pair can use the NPU again. The deadline bounds result waits,
not the duration of GPU work or teardown. Set `debug.smooth.npu_deadline=0`
before engine creation for the original 2 s wait per result. That path and the
non-hybrid diagnostic path count a timeout as a model failure. Static pairs queue nothing. The cut flag is read back with each NPU analysis; for a
cut pair, queued jobs are cancelled and its outputs use the learned warp's original-frame branch
without fields. Jobs of a next pair are queued before its cut is known, so they still run.
A failure of any job stops the worker (it drops queued jobs and closes the session) and
disables NPU on the next learned output that needs the model; `SMOOTH_NPU_FAIL_AFTER` keeps its
learned-output count. Disable and teardown cancel queued jobs and join the worker (a running
execute completes first) before any object is destroyed; their logs keep the output counts and add
cut outputs and worker executions.

Initialization/model/execute/invalid-output failure disables NPU for that engine and renders the
same pending output through Vulkan, preserving queued inputs and output index. GPU device loss
retains the existing fatal/quarantine handling. Actual backend descriptions identify NPU or GPU
fallback with reason. Java polls only for requested NPU, and reports changes once, without counter
churn. Scoped HTP performance votes use enumerated device/core IDs and are released on teardown.

The Cargo `qnn` feature requires `QNN_SDK_INCLUDE`, pointing at separately installed QAIRT
include/QNN headers. Without it, the default GPU-only build compiles an explicit unavailable
adapter and still plays video. `native/build-android.sh` enables the feature when that variable is
set. Matching HTP/System/V81 stub/skeleton libraries and prepared contexts are packaged for the
experimental arm64 build; no Prepare library is included. Availability on other hardware depends
on successful runtime/model validation; architecture or brand naming alone is not support.

Diagnostics may force `SMOOTH_ENGINE=npu` with `SMOOTH_NPU_MODEL_DIR`; initialization then must
actually activate NPU. `SMOOTH_NPU_FAIL_AFTER` injects a logged model failure only through the Rust
diagnostic constructor, never production JNI. `SMOOTH_NPU_POWER=max|balanced|low_balanced|off`
selects a scoped requested HTP power profile; unknown values reject NPU initialization with a GPU
fallback reason. Maximum requests DCVS off/MAX core and bus corners with40us sleep latency;
Balanced requests DCVS on/NOM_PLUS and LowBalanced DCVS on/NOM, both with1000us sleep latency.
Off makes no power vote. These are requests, not measured clocks, watts or energy savings.
`SMOOTH_PLAYER_QNN_PROFILE=basic|detailed` (unset by default) also logs one line per worker
execute: queue wait and job time measured in Rust, QNN wall time around `graphExecute`, and the
HTP execute, accelerator and RPC times when reported. Without it nothing is logged per frame.
Without an override, model probes and target rates up to60.5fps request Balanced; higher targets
request Maximum. The0.5fps tolerance matches display-rate selection. This is a fixed policy per
engine, not a measured thermal controller or a promise that120fps meets the playback budget.
Sleep is not disabled and RPC busy polling is not configured. The chosen profile and requested
values are logged; the power config ID is destroyed during session teardown.
Quality remains experimental: synthetic motion-quality failures and actual-video artifacts must
be recorded as failures, not hidden by successful model execution or timing checks. Native checks
do not prove presented FPS, A/V sync, thermal behavior or UI operation.

### Cost governor (since 0.238)

The governor keeps a lateness debt per source pair. A pair's wall time runs from the start of its
first output to the start of the next pair's first output, so Media3's own GL work between
outputs counts too. Each finished pair adds its wall time minus the source frame interval (41.7 ms
at 23.976 fps), and the debt never goes below zero. While the engine is ahead, Media3's output
pool paces it, wall time matches the interval and the debt stays near zero. A wall gap above 4
intervals (pause, stall, start) resets the debt. A source-paced engine cannot pay a debt back, so
(since 0.243, in both states) a calm debt, one that grew by at most a quarter interval over 24
pairs, restarts from zero: jitter no longer ratchets it up, and the debt measures lag gained within
about the last second. When the debt exceeds 1.5 x interval (0.5 before 0.243, which let a single
slow pair degrade) the governor degrades; it returns to normal when the debt is back at zero, or
when it is calm and the cost EWMA is at most 0.95 intervals (0.75 in 0.241, which kept 34-38 ms
content degraded for minutes). Leaving restarts the debt from zero. The state is
re-evaluated when a pair finishes, before the next pair's flag decision. The constants live in
one place (`GOVERNOR_ENTER`, `GOVERNOR_GAP` in `vulkan.rs`). The output pool of 4 frames (about
67 ms) plus Media3's 30 ms late threshold is the slack the enter mark stays inside. Known limit:
the interval is the 1x source interval, so faster playback speeds are not governed.

While degraded, a blend-mode pair whose flag comes out true is rendered as an unflagged pair:
plain hybrid outputs on the seeded flows, no phase jobs, no blend and no selector. The seed job,
the seeded flows and the flag passes still run. Cut, static and unflagged pairs are unchanged, and
nothing changes while the engine keeps up. What the user sees: on a hot or weak device, flagged
pairs fall back to the GPU-only hybrid output (the fast-streak fix is missing on those pairs)
instead of Media3 dropping frames. `SMOOTH_NPU_GOVERNOR=0` (probe only; the app sets no
variables) keeps measuring and logging but never degrades, so outputs are byte-identical to
0.237; `SMOOTH_NPU_GOVERNOR=force` degrades every pair (test of the degraded path).
`SMOOTH_NPU_BLEND_DEBUG=1` is never governed.

Without the NPU (GPU-only engine, since 0.283) a degraded governor generates one output per pair,
as level 3 (the output with the phase nearest 0.5), and shows the others as their nearest source,
until it returns to normal. The governor line adds `governed_repeats` (outputs shown as a source
for that reason) after `repeated`. With the NPU nothing changes.

### Generated frames and frame rate ladder

Since 0.251 (replacing the 0.250 automatic repeat shedding, which flipped the cadence every
second or two and could not see a steady lag).

Generated level (the quality preference, chosen by the user, never changed automatically): of
the `m` interpolated outputs of a source pair, level 0 (`max`) generates all, 1 (`high`)
`ceil(3m/4)`, 2 (`medium`) `ceil(m/2)` and 3 (`low`) one; the outputs with the phase nearest 0.5
are generated first (ties: the earlier output). Every other output shows its nearest source frame
unchanged (phase below 0.5: the lower source, else the upper), and its learned phase job is never
queued. At 23.976 -> 60 a pair has 2 or 3 such outputs, so `high` equals `max` and `medium`
equals `low` there; at 120 Hz the four levels differ. Since 0.259 the level also sets how small an
unsure region may be and still flag a blend pair: `max` keeps 200 level-0 blocks (output unchanged);
`high`, `medium` and `low` need 1x, 2x and 4x the blocks that make up the same share of the field as
200 blocks of a 1080p field (480x270 blocks), never fewer than 200: at 3840x1920 about 711, 1422 and
2844, at 1920x1080 200, 400 and 800. A pair below the level's threshold renders as an unflagged pair.
At 23.976 -> 60, `max` and `high` thus differ only in the blend threshold. What the user sees: lower quality shows
fewer distinct frames (more repeats, some judder) for less GPU/NPU work and power. Level 0 is
byte-identical to 0.250 with `SMOOTH_NPU_GOVERNOR=0`. GLES fallback engine: always level 0.

Frame rate ladder: when the chosen level cannot keep up, the output rate steps down. The video
renderer (`HdrToneMappingVideoRenderer`, used whenever interpolation is on) counts every frame it
drops, late output frames included. Every 0.5 s of output time the shader program reads the
count; at least 2 drops and 5% of the window's frames steps down to the highest rung not above
the rate shown in that window (output rate minus drops per second), at least one rung. So when
the cost per source pair is over budget and nearly every output is late, it goes down to the
rung above the source rate at once, and to the source rate as soon as the limit below allows,
instead of spending 2 s on each rung between. The source rate ends interpolation, so since 0.281 one
stall must not reach it: that needs 2 heavy windows in a row (each dropping at least 25% of its
frames) or 3 bad windows in a row (at least 2 drops and 5%), counted at the current rate. A window
that does not count, a settling window that is ignored and every rate change restart both counts: drops
at a higher rate say little about the lower one, so `[60, 50, 25]` under real overload reaches 25 after 3
heavy windows, not 2. A step that would reach the source rate early
stops one rung above it; with no rung between (`[60, 23.976]`, as over DeX) the rate stays and the
wait keeps restarting. Since 0.299 one stall must not take any step down: outside the settle after a
step, a step down to any rung needs the same streak (2 heavy or 3 bad windows in a row at the current
rate) unless a cost says the current rung is over the budget (0.85 of the source interval): the
rung's cost (engine model, else the ladder memory, else the performance test, raised to a kept ramp
bound) or the engine governor's average cost per source pair (native `governor_cost`,
`governorCostRatio`). A held window logs `Ladder window at T us held: one stall, cost fits (...)`
(`cost unknown` when none is known) and is no step down: the up wait, its probation and a ramp bound
stay as they were; its drops restart the clean time like any drops. A step taken by the cost adds
`, one stall but the cost is over the budget (...)` to its reason. The settle rule after a step is
kept (a window dropping 25% there steps down at once): a rate just reached is unproven. So a real
overload with no known cost (every window heavy) steps down on its second window, from 60 fps over
`[60, 30, 23.976]` to the rung the shown rate allows. A stall below 0.25 s touches at most two windows and cannot make both
heavy. Measured: on 0.272 and 0.279 over wireless DeX, 15 of the 16 steps to the source rate came 0.29
to 0.62 s after the phone panel went off or on, right after one output stall of 0.17 to 0.24 s. The
other one had the same stall and no panel event. Rungs: the
target, then every lower rate the display reports (`Display.getSupportedRefreshRates()` plus
modes at the current resolution, normalized) above 1.01 x the source rate, then the source rate itself
(no interpolation). A rung within 0.5% of an exact multiple of the source rate is snapped to that
multiple, so a 29.97 source with a 60 target has 59.94 as rung 0. A segment starts at the target
rate (unsnapped) or, with a kept rung above 0, retargets to that rung before its first output; the
snapped rung 0 applies only after a step back up. Drops are ignored for 2 s after a segment start and after every step, except
that after a step a window dropping at least 25% of its frames steps down again at once (subject to
the source-rate limit above). After
10 s without drops at the current rate it tries one rung up (since 0.294 every rate change, cost
steps included, restarts that time); drops ignored while settling do not restart that wait. A
step down within 10 s of a step up doubles that wait
(up to 160 s); a held window does not, only a real step. Since 0.281 the wait halves (down to 10 s) after 60 s
of output without a drop or a rate change, at rung 0 or after a step up that held, never while waiting
below the rate that failed. The rung (clamped to the new ladder) and the wait are kept when a segment restarts,
across seeks and into the next stream; the clean time restarts at each segment start plus the 2 s
settle, so the first step up comes at least 12 s into a segment. A step calls native `retarget(fps,
index)` at the next output: that output moves forward to the next whole source frame (unchanged
when it already falls on one) and its time moves forward by the same fraction of a source interval;
later outputs follow at the new rate from there, no engine restart; the shader program's output
timestamps use the returned origin time.
Measured cost (since 0.283, both the GLES path and the Vulkan frame path): the Vulkan engine
without the NPU measures the cost (GPU-only outputs only) of the first generated output of a pair (the pair's analysis
plus one warp) and of each further generated output (a warp), as EWMAs (weight 1/8) after 4
warm-up outputs, and keeps them in a process-wide memory keyed by size and search, so a seek, a
segment restart or the next stream starts from what was learned. From 8 measured outputs it
predicts the time per source pair at each rung (the generated outputs per pair at that rate and
level times those costs; native `pairCostRatio`, `predicted_pair_cost`). A rung is sustainable when
the prediction is at most 0.85 of the source interval (`LADDER_COST_MARGIN`). At each segment start
and each ladder window the ladder moves down to the highest sustainable rung without waiting for
drops (reason `measured X ms per source pair, budget Y ms`), and an up step to a rung that does not
fit is held (`Ladder up held at ...`).

Ladder memory (since 0.291; both ladders, `program.rs` `Learned` and FISP `Learned`, one copy of the
rule each):
- Rule A, learned cost rise: the cost model predicts every rate from what it measures at the current
  one; at Low and Saver (one generated output per pair) it predicts the same pair cost at 60 as at
  30 fps, but the cost rose when the output really ran at 60 (S10e, Saver, 1920x960 23.976: 32-35 ms
  at 30 fps, 37.6-44.1 ms after each step up to 60, budget 35.5 ms). When a clean-time step up ("no
  drops for N ms") fails its probation (any step down from the reached rung within
  `LADDER_PROBATION_US`, 10 s) while the cost measured there is over the margin, the ladder learns
  that rung's rise: the cost measured there over the cost measured at the rung below just before
  the step up (`Ladder learned cost rise x1.31 at 60.000 fps: 43.1 ms per source pair measured there
  at ... us, 33.0 ms at 30.000 fps before the step up, budget 35.5 ms`). The cost cap multiplies the
  prediction of every rung above the current one (or above the start rung at a segment start) by
  its learned rise, so a clean-time step up to it is held while `predicted x rise` does not fit
  (`Ladder up held at ... us: 60.000 fps needs 43.1 ms per pair (33.0 ms predicted x1.31, the rise
  measured at that rate earlier in this playback), budget 35.5 ms (rung 1 is the highest that
  fits)`). The rung the output runs at is judged by its own measurement, without a rise. A step up
  that passes its probation replaces the rise at its rate with the one measured then (none when the
  cost did not rise: `Ladder cost rise at ... now x...`). So 60 fps comes back only when the cost
  at the rung below has fallen enough (for example 25 ms x 1.31 = 32.7 ms).
- Rule B, segment start: a segment starts at the lower of the kept rung and the last stable rung,
  then the cost cap with the rises above that rung may lower it further. The stable rung is the
  last interpolating rung the output held for `LADDER_PROBATION_US` (10 s) without a rate change
  (`Ladder learned stable rung 30.000 fps at ... us: held 10000 ms without a rate change`); the
  source rate is never stable. Reason at the start: `learned earlier in this playback: 30.000 fps
  held 10000 ms`. A new instance (new surface, activity back from the background, as in the
  observed S10e restart) starts at rung 0 and therefore at the learned rung instead of 60 fps.
- Scope: kept for the app process per stream size, source rate (mHz), generated level and reduced
  search (`LearnedKey`), like the engine's cost memory; a later video with the same key starts
  from it too. Logged at each segment start when not empty: `Ladder memory of this playback:
  stable 30.000 fps, cost rise [60.000 fps x1.31]`. Not used during the debug rung hold.

When no interpolating rung fits it plays the source rate and
the status reads `Plain playback: device too slow (...)`; the player shows it once as a toast and
in the frame rate popup, which also shows the current rate (`Now: N fps`) when the ladder runs
below the target. Drop-based steps stay as the backstop; engines with the NPU and the GLES engine
report no cost, so their ladder is the drop-based one alone. Measured on a Galaxy S10e (Mali-G76,
1080p H.264): the pair analysis took about 65 ms of GPU time against a 41.7 ms interval (fine flow
at 1/4 resolution 41 ms for both directions, 1/8 11 ms, coarse 11 ms, cut test 1 ms; each output
adds the mid field 1 ms and the warp 5.5 ms), so no rung fits and it plays plain. The generated
level changes only the number of warps, which is why `medium` costs about as much as `max` there.
Cost verdict (since 0.286, both ladders): the step that ends interpolation is not taken on one
reading. On the S10e (0.285) the ladder stepped up from the source rate to 30 fps after 10 s without
drops, and the first window after it (about 12 pairs, a pair of 82-90 ms in that second) predicted
41.8-45.4 ms against the 35.5 ms budget, so it played plain for the rest of the session although 30 fps
had measured 26.4 ms (mean) before. The cost model is the per-output EWMA above, read once per 0.5 s
window, and it does not change while plain (no generated outputs). Now, when no interpolating rung
fits, the ladder above the lowest interpolating rung steps to that rung at once (reason `measured X ms
per source pair at the lowest interpolating rung, budget Y ms: judged there`); at that rung the first 2
windows after a rate change or a segment start are ignored (`LADDER_COST_RAMP_WINDOWS`; GPU clocks
ramp up after plain playback, hypothesis, and one slow pair moves the EWMA for about 0.5 s), then the
prediction of each window is kept, and the source rate is chosen by cost only when the median of the
last 4 (`LADDER_COST_VERDICT_WINDOWS`, 2 s) is over the margin (reason `measured X ms per source pair at
the lowest interpolating rung (median of [a, b, c, d] ms), budget Y ms`). Each window in between logs
`Cost check at P us: X ms per source pair at F fps, budget Y ms, ramp window n of 2 ignored|n of 4
windows measured|median M ms of [...] fits`. Drop-based steps still apply meanwhile. A segment start
still chooses the source rate at once from the cost memory (a seek on a device known to be too slow).
Cost retry (since 0.286, both ladders): while the cost holds the source rate, the lowest interpolating
rung is tried again after 30 s of output at the source rate (`LADDER_COST_RETRY_US`; reason `cost retry
k of 3 after W s at the source rate: X ms per source pair measured before, budget Y ms`) and judged by
the verdict above, so a retry that fails stutters for at most about 3 s. A failed retry (the rung left
for the source rate by cost or drops) doubles the wait up to 240 s (`Cost retry failed (k of 3): next
retry after W s at the source rate`); after 3 failed retries there are no more in that player instance
(`... no more retries in this session`). A retry that holds logs `Cost retry k held at P us: median M ms
per source pair over 4 windows, budget Y ms`.
Retry skip (since 0.296, both ladders): a retry whose predicted busy share at the lowest interpolating
rung is over the skip cutoff (that rung's own cost as in the cost cap without the learned rise: engine
model plus fixed work, else the performance test, raised to a kept ramp bound) is not made and counts
as failed, so the wait doubles: `Cost retry k of 3 skipped at P us: F fps predicted X ms per source
pair (<source>), busy share S over the skip cutoff C`. The cutoff (since 0.297, `Host::retry_skip_share`)
is 1.00 on the Vulkan frame path (`LADDER_COST_RETRY_SKIP_SHARE_WORKER`: its prediction is the whole
worker's busy share) and 1.10 on the GL path (`LADDER_COST_RETRY_SKIP_SHARE`: engine cost alone).
One measured try (since 0.298, both ladders): while that rung's cost is only the performance test's
prediction (no engine measurement, no ramp bound, nothing in the ladder memory), the first retry over
the cutoff is made once per app process and ladder memory key (stream size, source rate, level,
search) and rung rate: `Cost retry k of 3 made at P us although F fps is predicted X ms per source
pair (<source>), busy share S over the skip cutoff C: no engine measurement yet for this stream size,
one measured try per app process`; its reason says `X ms per source pair predicted, no engine
measurement yet (one measured try)`. What it measures decides the later retries.
Measured cost in the ladder memory (since 0.298, both ladders): the busy share kept as a ramp bound,
and the verdict median when a retry holds or the verdict ends interpolation, is kept per rung rate in
the ladder memory (`Ladder memory keeps the measured busy share S at F fps (X ms per source pair) for
this stream size`). While a segment's engine has no measurement, the cost cap reads it before the
performance test at that rate, and as a floor over the performance test at higher rates (source
`cost measured earlier in this app process, ladder memory`); only where a performance test
prediction exists, so a backend without one (NPU, same memory key) does not read GPU costs.
Ramp bound (since 0.296, both ladders): when the drop rule leaves the lowest interpolating rung before
any window after the ramp measured it, the worst ramp-window cost there is kept as that rate's cost
(`Ladder keeps the worst ramp window as the cost at F fps at P us: X ms per source pair (busy share S),
...`). The cost cap reads each rung's cost as the engine's (else the performance test's) raised to such
a bound at that rate and (since 0.298) at every higher rate, so a clean-time step up back to that rate
is held even when the engine model at the source rate fits a higher rung (`Ladder up held ... (worst ramp window kept
when the drop rule left that rate)`) and the cost retry is what returns there; reaching that rate drops
the bound (`Ladder ramp bound at F fps dropped at P us: the rate is measured again`).
Start rung (since 0.296, both ladders): while the engine has no measurement, the cost cap uses the
performance test's prediction (`Host::prior_cost`, FISP `startCost`: the stored GPU result for the
quality's search, scaled to the stream's pixels and since 0.297 by 1.6 playback over test
(`PRIOR_PLAYBACK_FACTOR`); on the Vulkan frame path plus the fixed work below),
so the first rung of a segment fits by the best cost known then: the ladder memory first, else the
engine model, else (since 0.298) a cost measured at that rate earlier in this app process, else the
performance test. Each segment start logs `Segment start rung R (F fps) of
[...]: <source>` (top rung, kept, ladder memory, engine cost model, performance test prediction, rung
hold; `fits by ...` or `no cost known yet`).
Plain status (since 0.286): at the source rate the status always says plain and why: by cost `Plain
playback: device too slow (<reason>)` (toast once and popup), by drops `Plain playback for now: frames
dropped (<reason>)` (popup only, no toast: the ladder tries up again). Leaving the source rate restores
the interpolating status; a kept rung restored at a segment start keeps the status. Before, a source
rate reached by drops kept the interpolating status, so the popup said `interpolating 23.976 → 60.000`
next to `Now: 23.976 fps` (S10e 0.285).
Since 0.283 the bad and heavy windows in a row are kept across a segment restart, and a window in
the settle after a segment start is ignored without resetting them: on the S10e the stream
restarted every 3-5 s under overload, each segment had one counted window, and 0.281 never reached
the source rate. After a segment break (not after a seek or at a new stream) a heavy window in the
start settle counts toward that rule and may take the step it allows, because those segments were
shorter than the 2 s settle; restoring a kept rung at a segment start keeps the counts. Checked
with the real S10e window sequence (`tests/data/steady-60hz.txt`). A fixed-refresh display (no reported rate below the target, as the S10e's 60 Hz
panel) also gets the rungs target / n down to 20 fps (`[60, 30, 20]`, so `[60, 30, 23.976]` for
23.976 fps).
Reduced motion search (since 0.284, both ladders): when no interpolating rung fits with the normal
search, the ladder asks the engine for the reduced search's predicted cost at the lowest interpolating
rung (native `lowSearchCostRatio`, `low_search_pair_us`). Only when that fits the margin does it switch
the engine (`enableLowSearch`, `enable_low_search`) and choose the rung again with the reduced search's
prediction; otherwise it plays plain as above. While a rung fits the normal search the reduced search
is never asked for, so the high-refresh test device (normal search well within budget at 1080p) keeps its pixels.
Offered only by the Vulkan engine without the NPU (`enable_npu` refuses on an engine running it). The
analysis then runs one octave lower: luma level 0 at 1/8 (the normal 1/4 luma pass into a scratch, then
the exact 2x2 box, so it equals the normal 1/8 level), flow levels 1/8, 1/16 and 1/32 (coarse radius 4,
fine radius 2, medians as before, both directions), the cut test on the 1/8 forward flow (its grid is in
level-0 texels, its source reads are full resolution), the mid field at 1/8; the warp stays at full
resolution (`warp_eighth`, made in `build.rs` from the warp shader with the quarter-resolution factors
replaced; every other SPIR-V file is unchanged). Sources are the same RGBA8 slots after the YCbCr
conversion, so 8 and 10-bit input are handled as before. Mid vectors keep 1/32 texel steps, which are
1/4 pixel at 1/8. Before the reduced search has run, its prediction is the normal model with the analysis
part (first output minus a further output) scaled by 0.35 (`LOW_SEARCH_ANALYSIS_SHARE`; the S10e pass
timing gives about 0.27), and a further output estimated as 0.1 of the first when it was never measured;
after 4 warm-up and 8 measured outputs its own measurement (cost memory key scale 1) replaces it. The
switch recreates the analysis images and luma pyramids once (new images first; when that fails the engine
keeps the normal search and the ladder logs `Reduced motion search failed: ...`). Leaving: the program keeps the stream size
the reduced search was chosen for and switches every new engine of that size to it at creation (segment
restarts, seeks); another size starts with the normal search and is decided again. Within a size it never
returns to the normal search (the normal measurement over budget is kept for the process). When the
reduced search's own measurement fits no interpolating rung either, it plays plain as above. Status while
it runs: `Reduced motion search: interpolating A → B fps, device too slow for the full search`; the player
shows it once as a toast and as the note in the frame rate popup (the slot of the plain-playback note).
Log: `Reduced motion search on: X ms per source pair predicted at F fps, budget B ms (full search Y ms)`;
the backend description ends with `, reduced motion search (analysis at 1/8)`. Since 0.288 every
successful switch of an engine (the cost rule, Saver at creation, the performance test's reduced pass)
logs `Reduced motion search active: WxH, analysis levels [(w, h), ...], mid field (w, h), 1/4 luma (w, h)`
(tag `smoothframes`); before, only a failure was logged. Probe/diagnostic
`SMOOTH_FORCE_LOWSEARCH=1` (the app sets no variables) starts every GPU-only engine in it.
Since 0.285 the quality `saver` starts every engine in it from creation (Program and FISP:
`reducedSearch`), with the normal status `Interpolating A → B fps` (it is chosen, not a fallback). The
way back is a new engine: a quality change rebuilds the player, and the Program/FISP that remembered a
reduced-search size are per player, so `low` and above start with the normal search again (the cost
rule may still switch them as above).
An engine that cannot change rate (`retarget` returns NaN, the GLES engine) turns the ladder off for
the current segment only. A failed step leaves the rung as it was, so the next segment tries it again;
a failed restore of a kept rung at segment start resets the rung to 0.
The activity then requests a display mode at an even multiple of the rate (lowest within 0.5%)
or, without one, `preferredRefreshRate` = the rate on the target mode (adaptive refresh), and
logs the active mode 1 s later. The FPS overlay target follows the current rate. Logs:
`Frame rate ladder [rungs] (display rates [...], drops counted), rung N` at each segment start,
`Output rate A -> B fps at T us (rung N of [...]): reason` per step, and
`Ladder window at T us: renderer drops=D (total N), rung R of [...], F fps[, settling]` once per
ladder window (0.5 s of output time) while the ladder is active (drops counted, 2+ rungs),
`Ladder hold at T us: D drops, B bad and H heavy windows in a row, source rate needs 3 or 2` when a
window would reach the source rate too early, `Ladder window at T us held: one stall, cost fits|unknown
(costs): D drops, S fps shown at F fps, B bad and H heavy windows in a row, a step down needs 3 or 2`
when one stall would step down (since 0.299), `Ladder up wait now W ms: no drops for 60000 ms`, and
`Output rate B fps: display mode M, preferred refresh R Hz`. Since 0.281 the Vulkan frame path writes
the same ladder lines (tag `smoothframes`); before that only the GLES path did. What the user sees: on content too
heavy for the target (4K), a lower but even and steady frame rate instead of drops and lag; the
higher rate returns when the load allows. A power-button press does not end interpolation unless the
drops continue.

Screen off: the activity on the phone's own display stops and releases the player (`onStop`), so no
engine runs. Over DeX the activity lives on the external display, which stays on when the phone panel
goes off: it is not paused or stopped, the video keeps playing and the ladder keeps counting and
climbing, which is right because the picture is still shown there. The ladder has no screen-off
rule. `Screen state at EVENT: interactive defaultDisplayState activityDisplay=ID/STATE playing
outputFps renderedDrops surfaceView` is logged at `onStart`, `onResume`, `onPause`, `onStop` and at
the screen on/off broadcasts (states as `Display.STATE_*`: 1 off, 2 on, 3 doze, 4 doze suspend).

Logging: each `blend_flag` line adds `governed=0|1` (`flagged` and `learned` keep the content
decision). Once per second of media (source frame clock) the engine logs `governor second=...
pairs flagged selected governed ewma_ms max_pair_ms npu_executions state debt_ms budget_ms
enter_ms level target_fps repeated` (generated level, current output rate, outputs shown as a source by the level), with counts over that second; `flagged` and `selected` count pairs that actually
blended or took the selector, `governed` the demoted ones (raw flagged = flagged + governed).
`ewma_ms` and `max_pair_ms` are the engine's own time per pair (synthesis to the copy into
Media3's texture, or to the end of synthesis for an adopted output, weight 1/8), for diagnosis only. Since 0.255 the line ends with `pairs_ms`
(summed pair cost of that second), `outside_synthesize_ms` (`pairs_ms` minus the `synthesize`
stage: the copy into Media3's texture and outputs shown as a source) and `stage_ms:` followed by
`name=ms` for each render stage with time in that second (stage names as in the teardown
`stage_profile` line; `synthesize` contains the others) and, with the NPU, the worker's
`npu_pack`, `npu_infer` and `npu_unpack` times (on its own thread, so not part of `pairs_ms`).
Stage times are always measured; `SMOOTH_PLAYER_STAGE_PROFILE=1` only adds the teardown line.
The teardown counts add governed pairs.

Also in 0.238, without behaviour change (outputs byte-identical): the first output of a flagged
pair no longer records the Vulkan output that the blend or selector overwrites. The output is
recorded in the seeded submission when the pair is expected to stay hybrid (the previous pair
did, or the governor is degraded); otherwise it is recorded in a second, output-only submission
after the flag readback, only if the flag comes out false. The NPU queue ordering above lets
phase jobs skip the next pair's seed.

Since 0.239, without behaviour change (outputs byte-identical to 0.238): the 3x3 median of the
coarser FLOW level is a prepass, once per coarse texel into a field padded by one texel per side
(so neighbour candidates just outside the level read the same value), instead of five medians per
finer-level pixel. The region pass runs in the first blend submission of a flagged, non-selected
pair instead of every seeded submission. WARP skips the still-source fetch where the fallback
weight is 0.

Diagnostic pass timing (since 0.288; no behaviour change while off, the default): the GPU
timestamps after every dispatch (`SMOOTH_VK_PASS_TIMING=1` for the probe) can also be turned on for
the app with `adb shell setprop debug.smooth.pass_timing 1`, read once when a Vulkan core is created
(the player's display core, each performance test pass's engine). The app then logs
`pass_timing on (debug.smooth.pass_timing=1): ...` once per core and, right after every governor line,
`pass_timing window second=N gpu_ms=G | <submission> | <pass WxH> mean_us=M n=C | ...` (tag
`smoothframes`): mean GPU time and count of each timed pass since the previous window, and `gpu_ms`, the
sum of the submission totals; a longer window continues on lines `pass_timing window second=N
(continued) | ...` of at most about 3000 bytes each. The window covers every submission on that core: decoder input, the
interpolation, the copy into the display target and, since 0.288, the present rotation
(`present | present rotate WxH`). The teardown totals stay on stderr as before. The timestamps add a
little GPU time to both the test and playback, so with the switch on both run with it.

Performance hint (since 0.289, Android Dynamic Performance Framework, NDK `APerformanceHint`, API 33;
loaded at run time, so older systems only lose the hint). Nothing changes in the pixels, the shaders,
the search or the ladder's decisions; only the system's CPU/GPU scheduling may change.

- Engage rule (`limit::perf_hint_rule`): the stream is cost-limited when the reduced motion search is
  active (Saver, or the 0.284 switch), or when the measured cost per source pair at the top rung (the
  ladder's first rung, the rate the device plays without the 0.283 cost model) is over
  `LADDER_COST_MARGIN` x the source interval. No measurement (the NPU engine, the GLES engine, the first
  outputs) is not limited. The ladder evaluates the rule at each segment start and in every ladder window,
  after its cost cap (Vulkan frame path: `program.rs`; GL path: FISP, the same rule).
- The first time the rule is met for an engine, the engine logs `Performance hint rule met: <reason>` and
  opens one hint session for the thread that renders (the Vulkan frame path's worker thread, the GL thread
  on the GL path: the thread that records, submits and waits for the GPU work). It stays open until that
  engine ends (latched: the hint lowers the very cost the rule reads). A new engine (seek, segment break)
  starts unlatched; the reduced search, kept for the size, re-engages it at once.
- Target: the budget, `LADDER_COST_MARGIN` x the source interval (35.5 ms at 23.976). Actual, reported
  per source pair: the sum of that pair's output costs, the cost model's own measure (from before the
  synthesis to the end of the output copy), reported when the next pair's first output starts.
- Closed on engine end (stop, seek, segment end, teardown) and on a lost surface on the Vulkan frame
  path (`setSurface` null or no window); reopened at the next surface while still latched. If a report
  comes from another thread the session is reopened on that thread.
- `adb shell setprop debug.smooth.perf_hint 0` never opens a session; `1` opens it at the first ladder
  evaluation without the rule; anything else (the default, unset) follows the rule. Read once per engine.
  Engines without a ladder (performance test, probes) never open one, so the measured cost model is
  unchanged.
- If the API is missing or `APerformanceHint_createSession` returns null, one line
  `Performance hint unavailable: ...; carrying on without it` per process, and that engine stays without it.
- Log (tag `smoothframes`): at each engine creation `Performance hint (ADPF): <mode>; target T ms per
  source pair`; `Performance hint session open: tid N, target T ms` and `... session closed (<why>)`;
  while a session is open, right after every governor line `perf_hint window second=N session=open
  target_ms=T pairs=K actual_ms mean=M max=X over=O errors=E` (O: pairs over the target, E: non-zero
  returns of the report call); at engine end `Performance hint at engine end: rule met|never met, property
  1|0|unset, sessions opened S, source pairs reported P`.
- On the high-refresh test device with its default settings the rule is not met (inferred: NPU engine has no cost model;
  the GPU model fits Max at 120 fps at 1080p, `tests/limit.rs`), so no session is opened there.

Debug rung hold (since 0.290; Vulkan frame path only; no behaviour change while unset, the default):
`adb shell setprop debug.smooth.hold_rung <fps>,<seconds>` (for example `30,20`), read once when the
Vulkan frame path is created, makes the ladder keep the rung with that rate (within 0.01 fps) for that
many seconds of output time once the output rate first reaches it, once per path. During the hold no
rate step of any kind is taken (drops, cost cap, cost verdict, cost retry, step up); the drop counter
and the cost model keep running, and the performance hint rule is still evaluated. When the hold
ends, the next ladder window decides as usual (the windows in a row and the cost verdict's windows are
as they were when the hold started; a window with drops during the hold still restarts the clean and
quiet times that a step up and the up-wait decay need). A segment start during the hold (seek, segment
break) keeps the time the hold had left at its last window, counted from the new segment's first
output (`Rung hold continues from P us: L ms left`). `<fps>,<seconds>,start` also starts every segment at that rung
(skipping the start cost cap) until the hold has run. An empty, unset or malformed value is today's
ladder; a malformed one logs `debug.smooth.hold_rung='...' not understood ...`. A rate with no rung
never starts a hold. Log (tag `smoothframes`): `Rung hold set (debug.smooth.hold_rung): ...` at
creation, `Rung hold start at P us: F fps until E us (D ms), drop and cost steps ignored`, at every
ladder window during the hold `Rung hold window at P us (S s into the hold): renderer drops=N, C ms per
source pair at F fps, budget B ms` (the cost model's prediction at the held rate) and, with
`debug.smooth.pass_timing=1`, right after it `pass_timing hold hold_t=S gpu_ms=G | ...` in the format of
the pass timing window lines, covering every submission since the previous hold window (the per-second
`pass_timing window` lines are unchanged); at the end `Rung hold end at P us after D ms at F fps: ...`.

### Performance test (since 0.285)

What the user sees: the first time a video opens with interpolation on, a dialog "Performance test"
measures the device before the player is built (under 20 s; a progress line `Measuring GPU, normal
search (1 of 2)…`, Cancel). Then a toast names the result (`Performance test: best GPU setting Medium at
60 fps`), and slider steps above the measured best are locked: moving there snaps back, and the line
`<Quality> and above are locked: they need N ms per frame pair, this device has B ms. Rerun the test in
Settings.` shows under the slider. After the test, a stored quality above the limit (at 1920x1080,
bypass off) is lowered to it; at playback the stored quality is used as it is (the popup's limit
follows the video's size, so a smaller video may allow more). Settings > General has `Run performance test` (summary: the last result and
its conditions) and the switch `Allow settings above the measured limit` (key
`interpolation_allow_above_limit`, default off), whose summary says what happens: every quality can be
selected, and above the limit expect dropped frames and stutter, more heat and battery use, and the
player may still step the frame rate down. The Settings quality list refuses a value above the limit
(toast with the lock line) unless the switch is on. Cancel stores the engine version as declined
(`perf_test_declined`), so the first-run dialog is not offered again until an engine change; an
activity stop during the test is not a decline. A failed test (since 0.286) is stored too (preference
`perf_test_failed`, `v=1;engine=E;build=B;time=T;reason=R`): the toast reads `Performance test failed:
<reason>. Playback measures as it goes; rerun the test in Settings.`, nothing is locked (the live cost
model decides alone), the Settings summary shows `Last run failed: <reason>. Nothing is locked;
playback measures as it goes. Rerun the test.`, and the test does not run on its own again with the
same engine version and app build (`limit::first_run_needed`, JNI `firstRunNeeded`); another build
runs it once more. A stored failure also suspends the lock of an older result until a test
completes. A completed test removes the failure. Before, nothing was stored and the failure
toast showed at every video open (S10e 0.285).

Measurement (`PerformanceTest`): its own EGL context (GLES 3, 1x1 pbuffer) on a worker thread, the
engine through the player's JNI path (`createWithBackend`, `enableTexturePath`,
`adoptOutputTextures`, `queueTexture`, `renderTexture`), at the highest ladder rate of the stored
rate setting (`max` when off), so every pair has 2+ outputs. Clip `res/raw/perf_test.mp4`: 1920x1080
H.264 8-bit 4:2:0, 24000/1001 fps, 72 frames, GOP 8. The silent scene comes from
`scripts/performance-clip.py`. The app decodes it with `MediaMetadataRetriever` in
batches of 8 into one RGBA8 texture (API 28+ `getFramesAtIndex`, else `getFrameAtTime` closest).
The four output textures are mutable (`glTexImage2D`, like the player's `GlUtil.createTexture`, since
0.286): the engine binds an AHB EGLImage to an adopted output, and on a Mali (S10e, 0.285) an immutable
`glTexStorage2D` texture failed that with `GL error 0x0502` (GL_INVALID_OPERATION) after about 1 s.
Passes of up to 48 source frames, stopping after 5 s once 16 outputs are measured:
GPU normal search level 0 and GPU reduced search level 0 (the engine's own cost model, native
`costModel`: `first` and `extra` as in "Measured cost"); with the NPU available
(`NpuSupport.cached`), NPU level 3 and level 0, whose mean wall time of the engine calls per source
pair gives `first` and `extra` (native `fitCost`, `limit::fit_from_levels`), because the engine has no
cost model with the NPU; Saver has no NPU value (the reduced search is not offered with the NPU). A
further output a pass did not measure (a GPU-only governor that degrades on a slow device generates
one output per pair) takes the other search's value, else 0.1 x `first` (`Measured::from_costs`). The
passes also leave their costs in the process-wide cost memory, so playback right after the test starts
from them.

Choice (native `limit.rs` in the timeline crate, JNI `limitPlan`; `generated_per_pair` moved there
from `vulkan.rs` unchanged, one copy): per position (Saver, Low, Medium, High, Max = levels 3, 3, 2,
1, 0; Saver with the reduced cost) the highest interpolating rung of the player's ladder whose
predicted cost (`first` per pair with an output plus `extra` per further output, times the pixel
scale) is at most 0.85 x the 23.976 fps interval (35.4 ms); best = the highest position that sustains
any interpolating rung. Highest selectable step: the best, Saver when none fits, every step with the
bypass on or when the result does not apply. At the lowest rung every level generates about one output
per pair, so the normal-search positions are mostly allowed or locked together: the lock removes the
settings that would end in plain playback. The live cost model and the governor stay on during
playback (heat, content).

Conditions: content: the lock scales the cost by pixels over 1920x1080 (assumption, not measured: 4K
and 10-bit can cost more than that; the live model steps down). Power saving (`isPowerSaveMode`) and
display refresh rate (since 0.286 the refresh rate of the target the test selects,
`InterpolationTarget.displayRefreshRate`, else `Display.getRefreshRate()`; compared with the player's
target mode rate within 0.5 Hz): stored with the result; when either differs, no lock is applied and the popup shows
`Measured with power saving off, rerun test?` or `Measured at N Hz, rerun test?`. Known limit: an
adaptive panel may idle at a lower rate during the test. The vendor performance profile has no public
API and is not read. Thermal: the test runs only at `getCurrentThermalStatus()` 0 (API 29+; below,
unreadable, taken as 0), otherwise `Performance test postponed: the phone is warm. It runs next time.`
(first run) or a refusal toast (Settings). Charging: stored and logged, no rule. Engine: the result
stores `PerformanceTest.ENGINE_VERSION` (325, bumped when the workload or engine cost changes). Another
version runs the test again at the next start and shows `Measured with an older engine, rerun test?`
meanwhile. Storage: preference `perf_test_result`, one line `v=1;engine=;gpu=f,e,rf,re;npu=;
powersave=;hz=;charging=;thermal=;ladder=;time=` (us at 1920x1080, NaN unmeasured). Without a result
(or for an unmeasured backend) nothing is locked and the live cost model decides alone, as in 0.283.

Logs (tag `SmoothInterpolation`): `Performance test start: clip ... ladder [...], npu ..., power_save=
charging= thermal= display_hz=`, per pass `Performance test pass: backend= <search> level= rate= frames=
outputs= pairs= first_ms= extra_ms= samples= npu_active= wall_ms_per_pair= engine=`, per position
`Performance test step: backend= position= pair_ms= budget_ms= sustained=rung N (F fps)|none
<conditions>`, `Performance test choice: backend= best=<position> at F fps|none`, the end line with the
stored result, `Performance test postponed: thermal status N`, and `Performance test: quality Q above
the measured limit, now L`.

## Vulkan frame path

With Vulkan selected and interpolation on, `HdrToneMappingVideoRenderer` builds the playback video
graph itself (the stock 1.11.1 body: playlist mode, lateness threshold `C.TIME_UNSET`, the renderer's
clock) with `SingleInputVideoGraph.Factory(VulkanVideoFrameProcessor.Factory)`. The factory decides
per created processor:

- Vulkan path when the stream is SDR, its luma bit depth is unknown, 8, or 10 with BT.709
  coefficients, not full range, transfer SDR or unknown, and chroma depth equal or unknown
  (`bitDepthReason`; since 0.270, 8-bit only before). Since 0.292 a 10-bit stream with BT.601
  coefficients passes as well. Since 0.271 a 10-bit stream without tagged coefficients also passes
  when Android's codec default for its size is BT.709, and since 0.292 also when it is BT.601
  (`untaggedIsBt2020`, after AOSP `ColorUtils::setDefaultCodecColorAspectsIfNeeded`: BT.2020 from
  3840 on a side or 3840x1634 pixels, BT.601 up to 720x576 in either orientation, BT.709 between,
  limited range); a BT.2020 default falls back with `untagged 10-bit video, WxH`. It is not
  rotated, the player's effects are exactly the one `FrameInterpolationEffect`, the device runs
  Android 10 or later, frames are not rendered automatically, and the native setup succeeds
  (a Vulkan device with `samplerYcbcrConversion` and `VK_KHR_swapchain`). Non-square pixels pass
  since 0.292 (see below; before, they fell back with `non-square pixels`). Since 0.293 an HDR
  stream passes too (`hdrReason`; `HDR video` before): transfer PQ or HLG, BT.2020 primaries (Media3
  requires them for HDR input), luma 8 or 10 bits (unknown counts as 8) with equal or unknown chroma
  depth, either range. Other HDR streams fall back with `HDR video, colour space N`, `N-bit HDR
  video` or `L-bit luma with C-bit chroma`. A Dolby Vision stream (`video/dolby-vision`) passes only
  when Media3 maps it to a base-layer codec (`MediaCodecUtil.getAlternativeCodecMimeType` with the
  renderer's DV7-to-HEVC setting: profiles 4, 8, 9 and 10, profile 7 only with the setting); profile
  5 and streams without a parsable profile fall back with `Dolby Vision profile without a base layer
  Media3 maps`.
- Otherwise Media3's own `DefaultVideoFrameProcessor` (replay cache off, as the stock graph), so the
  stream plays as with Legacy OpenGL selected. The reason is logged once
  (`Using Legacy OpenGL for this video (...)`). Since 0.292 the user sees the
  same text as a toast when it differs from the last one of this player, and as a line in the
  frame rate popup while that video plays; a processor created on the Vulkan path clears the line.
  Below Android 10 the renderer reports `Android 10 or later required` in the popup only.
- An incompatible later stream or a Vulkan processor failure signals `VulkanPathFailure`.
  The activity reopens the item once on Legacy OpenGL with its playback state restored.
  The fallback survives player rebuilds for the same URI, including subtitle changes.
  A different URI uses the selected path again.

Data flow: the decoder renders into an `ImageReader` (PRIVATE, `USAGE_GPU_SAMPLED_IMAGE`,
`maxImages` 10, from native code); each image's `HardwareBuffer` goes to native code with its crop
and `timestamp / 1000` as PTS; `registerStream` passes the stream's luma bit depth (8 when
unknown) and, since 0.293, its HDR transfer (`C.COLOR_TRANSFER_ST2084` or `C.COLOR_TRANSFER_HLG`, 0
for SDR) and Y'CbCr range, which each later input keeps for its conversion. The native timeline session (`native/timeline`, `session.rs`) runs the
same `Program` that ports `FrameInterpolationShaderProgram` (detection, bypass, ladder, output PTS,
flush and end of stream). The engine converts each queued decoder buffer straight into a source and
renders generated frames into output images. Vulkan presents the selected image on the surface at
Media3's release time. No GL runs in this path. The effect's status listener receives the same
status, source rate, output rate and NPU backend reports as from the shader program, so the toasts,
the display mode request and the FPS overlay (which counts frames through
`VideoFrameMetadataListener` on the renderer) work unchanged.

Media3 contract as implemented (`VulkanVideoFrameProcessor`; one worker thread owns the native
session and the reader):

- `getInputSurface`: the reader's surface, created with the processor.
- `registerInputStream`: reports `onOutputSizeChanged` (stream size, on change) and
  `onOutputFrameRateChanged` (the stream's frame rate, as Media3's processor). The first one
  grants the program's input credits.
- `registerInputFrame`: true only while the program grants credits beyond the frames already
  registered, and held images plus registered frames stay below `maxImages - 1`.
  `getPendingInputFrameCount` is the number of frames registered but not yet arrived.
- Inputs: a decoder image is held while the program still needs it (pending detection or
  passthrough) and closed after its last use (queued into the engine, or converted into an output
  image). The newest image is also kept until the next one arrives, for the end of stream.
- Outputs: generated frames use an output image per pool slot. Source frames and repeats
  can instead hold a reference to the converted image until the slot is reused or destroyed.
  The decoder cannot overwrite a held image. A reference can outlive its segment and
  is released by its last owner, including after a drop or flush. The 16-source ring
  covers eight inputs ahead, two endpoints and up to four output references.
  Set `debug.smooth.direct=0` before path creation to copy these frames instead.
  Each output is announced with
  `onOutputFrameAvailableForRendering(pts, false)`. `renderOutputFrame` takes the oldest announced
  output: `DROP_OUTPUT_FRAME` releases it without presenting; any other value presents it with that
  desired time (negative values: as soon as possible). Then its program slot is released.
- `setOutputSurfaceInfo` attaches the surface (size, orientation) or, with null, detaches; it returns
  only after the presenter stopped using the old surface. Without a surface, outputs are released
  without drawing. Since 0.283 a surface whose `ANativeWindow` is null (already released, as at
  screen off on the S10e) is a normal state: the presenter detaches and logs it, and no exception is
  thrown; before, the thrown exception was still pending when the description string was created,
  which aborted the process (SIGABRT, JNI pending exception).
- `flush`: drops every announced output with no callback, closes every held and every stale reader
  image, destroys the engine and restarts detection; it returns when all of that is done.
- `signalEndOfInput`: the program drains; when its last output is earlier than the last input PTS,
  the last input itself is shown at its PTS (Media3 ends playback only after an output at or after
  that PTS). Then `onEnded`.
- Errors (program failure, a conversion or queue failure, a missing hardware buffer) are reported
  once through `onError`; the session then accepts no input and shows no further frame.
- `redraw` does nothing (as Media3's processor without its replay cache); bitmap and texture input
  are unsupported.
- Window line (since 0.291; logging only, always on while the program interpolates, one per 0.5 s
  of wall time, tag `smoothframes`): `Vulkan frame path window (since_start 1.0 s): 503 ms, output
  30.000 fps rung 1, cost 33.0 ms per pair, render calls timed=15 immediate=0 drop=3 other=0
  no_output=0, presented=15 (interval min/median/max 16.4/33.3/50.1 ms), release lateness
  min/median/max -12.0/4.1/20.3 ms (negative: late), renderer drop counter +3, engine fence waits
  42 in 160.2 ms (max 30.1), acquire 15 in 2.3 ms (max 0.9, failures 0), present fence 9.8 ms`.
  `since_start` only in the first 5 s after a segment start. Render calls are Media3's
  `renderOutputFrame` by argument: `drop` is `DROP_OUTPUT_FRAME` (the renderer dropped a frame late
  at release), `immediate` is -1 and `timed` carries a release time. Only successful
  queue operations contribute to `presented` and the interval between queue returns.
  For timed presents, release lateness is the requested time minus the queue return
  time. Negative values mean the queue call returned late. `post_queue` measures
  worker time after that return, including any synthesis triggered by slot reuse.
  `no_output` counts calls without an available output.
  With `debug.smooth.display_trace=1` at startup and VK_GOOGLE_display_timing,
  the worker queries up to 16 past presentation records every eight present IDs.
  Each record gives the ID, requested and actual display time and margin in ns.
  Records arrive asynchronously and can be missing at the end of playback.
  Waits are process-wide counters: engine fences (`Core::submit_wait`: conversion,
  synthesis, copies), swapchain acquire plus its fence, the present's own submit fence.
- Renderer window line (since 0.291; logging only, both frame paths, tag `SmoothInterpolation`, one per
  0.5 s of wall time while counters move): `Renderer window: 501 ms, rendered=12 skipped=0
  dropped=3 (input buffers 0, decoder/output frames 3), max dropped in a row 4, Vulkan frame path`,
  from Media3's `DecoderCounters`; `dropped` is what the ladder's drop counter adds up, `skipped`
  (late while joining or seeking) is not in it.

Since 0.292 (parity with the GL path, before the Vulkan path can become the default):

- Non-square pixels: Media3's GL processor stretches a frame to square pixels before the final draw
  (`DefaultVideoFrameProcessor.adjustForPixelWidthHeightRatio` in 1.11.1: a ratio above 1 sets the
  width to `(int) (width * ratio)`, below 1 the height to `(int) (height / ratio)`, Java `float`).
  `registerStream` passes the ratio (1 when unknown or not positive), and the presenter fits that
  square-pixel shape into the window instead of the stored size (`smooth_timeline::geometry`). The
  engine still works on the stored frame; the presenter samples normalised coordinates, so only the
  shape changes. Log line per stream with a ratio other than 1 (tag `smoothframes`): `Vulkan frame
  path: stream 720x576 pixel ratio 1.4222223, shown as 1024x576`. The ratio applies to every present
  after the stream registers.
- 10-bit BT.601 SDR (tagged, or untagged up to 720x576) and the fallback note: see above.

Since 0.293 (HDR on the Vulkan path, option b of the 0.292 decision; HDR output to an HDR swapchain is
a later step): a PQ or HLG stream is tone-mapped to SDR inside the decoder-input pass, in the same
compute dispatch as the Y'CbCr conversion, with Media3 1.11.1's own math, so the engine and the
presenter see the frame the GL path's interpolation sees. Source of the math: the GL path's HDR input
shader `fragment_shader_transformation_external_yuv_es3.glsl` (media3-effect AAR) with the uniforms
`DefaultShaderProgram.createWithExternalSampler` sets when OpenGL tone mapping is requested (output
`SDR_BT709_LIMITED`): Media3's BT.2020 limited or full-range Y'CbCr matrix (by the stream's range)
on the raw codes with offsets 0.0625 / 0.5, clamp, the PQ or HLG EOTF, the BT.2020-to-BT.709 OOTF
(PQ: a curve on the G channel in nits, clamp to 1000, linear to 375, two Hermite segments to 500,
all channels scaled by nits / G, divided by 500; HLG: XYZ times Y^(1.0735674 - 1), clamped), clamp to
[0, 1], gamma 2.2 OETF (Media3 maps output transfer SDR to gamma 2.2 for HDR input). One deviation:
where the PQ curve divides 0 by 0 (G = 0, for example limited-range black, whose G is slightly below
0 before the clamp), the pass writes black (hypothesis: the GL clamp of that NaN gives 0 as well).
The buffer is sampled with `RGB_IDENTITY` (nearest, as Media3), so the 10-bit codes reach the tone
map as fp32; the first quantisation is the RGBA8 store, as the GL path's 8-bit framebuffer. SDR
streams keep the 0.292 shader, rows and push constants byte for byte. Host reference:
`smooth_timeline::hdr_tone` (f64, hand-checked points PQ 0/100/203/1000/10000 nits, HLG 0/0.5/1.0);
probe check `OWNPROBE_CASE=hdr` (synthetic P010 buffer, PQ and HLG, both ranges, against that
reference: at most 0.6 LSB, mean at most 0.17 LSB on the high-refresh test device). Log line per stream (tag
`smoothframes`): `Vulkan frame path HDR input: transfer PQ, primaries BT.2020, tone map Media3
1.11.1 PQ Hermite curve (G channel, 1000 to 500 nits) to SDR BT.709 (gamma 2.2), range limited,
10-bit codes sampled raw as fp32`.

Since 0.294 (ladder fit check on what the worker spends, Vulkan frame path only): the cost the
ladder checks a rung against is the engine's predicted pair cost (generated outputs only, as before)
plus the measured fixed work per source pair, `limit::fixed_pair_us`: one decoder-input conversion
per source, a copy for each output the generated level does not generate (a source shown at its own
time or a shed repeat), and one present per output, at `fps / source_fps` outputs per pair. Each
term is the worker's wall time for that call (CPU record and submit plus its fence wait), an
exponentially weighted mean (weight 0.1, used after 4 samples, 0 before), kept per path and restarted
when the stream size changes.

Since 0.328, a timed output queued early can spend part of the present call waiting for
a free swapchain image. Before updating the present mean, subtract the smaller of the
acquisition time (including its fence) and the time still left until the requested
presentation at queue completion. Measure both for that output. Immediate and late
outputs and acquisitions that had to recreate the swapchain keep their full cost.
Recording, submission and the present submission fence always count. A failed or
unqueued present supplies no sample. The window log reports the mean amount subtracted
as `acquire discount` in ms per output. Worker busy time and raw wait counters still
include the wait. The renderer drop rule is unchanged.

The check is unchanged in form, `pair <= 0.85 x interval`, and now reads
as the worker's predicted busy share under the margin 0.85 (15% left for the Java work on the same
thread, jitter and the decoder). An engine without a cost model (NPU) still has no check. Example (a
manual S10e run at Saver, 23.976 fps, 30 fps held): engine 33 ms per pair (0.79, fitted before),
plus 1.8 + 0.25 x 1.2 + 1.25 x 3.3 ms = 39.2 ms, busy share 0.94: 30 fps does not fit, the cost
verdict at the lowest interpolating rung ends at plain playback, and the clean-time step up from
plain is held. The high-refresh test device (1080p, Max at 120 and 60 fps) fits even with the S10e fixed work.
Media3's drop rule this guards against (lib-exoplayer 1.11.1, `MediaCodecVideoRenderer.
shouldDropOutputBuffer`): a frame released more than 30 ms late (`earlyUs < -30000`, not the last
one) is dropped. The window line adds `worker busy <share> of wall (engine fence <share>), fixed
<ms> ms per pair, predicted busy at margin 0.85 [<fps> <share> fits|over, ...]` (every rung); the
`Ladder up held` line names the busy share, and `Cost check` lines print it.
Clean time (both ladders, the Rust program and the GL path's `FrameInterpolationShaderProgram`): every
rate change restarts the clean time a step up needs (`max` with the segment start settle), so a cost
step (cap, verdict at the lowest rung, cost retry) no longer inherits the time at the rung before:
before, a cost retry from plain to 30 fps stepped on to 60 fps 2 s later, the plain time counted.

Since 0.295 (HDR output on HDR displays, option c, debug switch, default off): with
`adb shell setprop debug.smooth.hdr_output 1` set before the video starts, a PQ or HLG stream on a
display that reports that HDR type is shown as HDR without interpolation; unset (or any other value),
everything is as in 0.294 (same SPIR-V, rows, images and commands for every stream). Decisions
(`smooth_timeline::hdr_output`, host-tested), each logged once with tag `smoothframes`:
- Per path, at creation, from its first stream: switch 1, transfer PQ or HLG, and the display's HDR
  types (Java `displayHdrTypes`: the processor context's display, else the default display;
  `Display.getMode().getSupportedHdrTypes()` on API 34+, `Display.getHdrCapabilities()` before;
  HDR10 or HDR10+ admit PQ, HLG admits HLG) -> HDR output. Line `Vulkan frame path HDR output: stream
  PQ, display HDR types mask 0x.., debug.smooth.hdr_output 1, static info ...; decision ...`; for an
  HDR stream that keeps the 0.293 tone map it names the reason (`SDR stream` is not logged).
- HDR output runs the program's HDR bypass (as FISP for HDR it does not tone-map; status `HDR video:
  interpolation bypassed, playing unchanged`). The decoder pass (`ycbcr_hdr_out`) applies Media3's
  BT.2020 matrix and clamp only and stores the PQ or HLG R'G'B' signal in RGBA16F display images
  (10-bit codes kept: probe `hdr_out`).
- Per swapchain creation (attach, resize, out of date, another display): the surface must list
  `A2B10G10R10_UNORM_PACK32` with `HDR10_ST2084_EXT` (PQ) or `HDR10_HLG_EXT` (HLG), allow storage
  use on that format, and the device `shaderStorageImageExtendedFormats`; then the present pass
  (`present_hdr`) copies the signal into that swapchain and, with `VK_EXT_hdr_metadata` and the
  stream's `ColorInfo.hdrStaticInfo`, sets the mastering primaries, luminance, MaxCLL and MaxFALL.
  Otherwise (for example an SDR external display or DeX) the swapchain is the SDR one and the present
  pass (`present_hdr_sdr`) tone-maps the signal with the 0.293 Media3 math (after the bilinear sample,
  not before). Line `Vulkan frame path HDR output swapchain: surface formats x colour spaces [...]
  ...; decision ...`. `VK_EXT_swapchain_colorspace` is enabled when offered (the HDR colour spaces
  are only listed with it).
- If a later stream changes the transfer function on the HDR output path (for example, PQ to
  HLG or SDR), `hdrOutputReason` reports the mismatch. The player reopens the current video
  once on Legacy OpenGL.
Not in 0.295: interpolation of HDR output (engine sources, outputs and warp passes would need
RGBA16F, about twice the memory and bandwidth: 16.6 instead of 8.3 MB per 1080p image), HDR10+ and
Dolby Vision dynamic metadata, a display-luminance-aware fallback tone map, mode switches
mid-stream. Probe checks on the high-refresh test device: `hdr_out` (the HDR output pass on a synthetic P010
buffer against `hdr_tone::electrical`, max 0.499 and mean at most 0.14 of a 10-bit code: one fp16
step), `hdr_surface` (its AImageReader window lists A2B10G10R10 with both HDR colour spaces; both
transfers get the HDR swapchain and present). App check on HDR panels pending.

Since 0.296 (start at the right rung, no clean-time step without a cost, fewer retry drops; the ladder
rules are in "Generated frames and frame rate ladder": ramp bound, retry skip, start rung). Fixed work
on the Vulkan frame path is now read in two sets, while the output runs at an interpolating rung and
while it runs at the source rate (plain), each kept per stream size for the app process. A prediction
for an interpolating rate uses the interpolating reading (each unmeasured term from the plain one);
only when none exists it uses the plain reading and logs `Fixed work at F fps predicted from a plain
reading: ...` once per size, because plain readings run high (a manual S10e run: 13.7-17.5 ms per pair
at plain, 5.6-6.4 ms at a held 30 fps; hypothesis: lower clocks at the light plain load). The window
line names the reading: `fixed X ms per pair (interpolating reading|plain reading|no reading)`. The
start prediction (`Vulkan frame path start prediction: ...` once per path) is the performance test's
engine cost plus that fixed work. The test itself is unchanged (it hosts the GL texture path, which
has neither the Vulkan decoder-input conversion nor a swapchain present, so it cannot measure the fixed
work the Vulkan fit check adds); the fixed term comes from the device's own readings instead, so the
first stream after the app starts, before any reading, predicts from the engine cost alone (as 0.295).
Host tests with S10e numbers (test result 28.63 + 7.81 ms at 1080p, plain-window fixed work): Saver
starts at plain 23.976 fps (44.8 ms per pair, 1.07; the same result without the fixed work fits 60
fps); the V1 sequence keeps 47.0 ms (1.13) as the 30 fps bound and skips the 30 s retry; the G1 sequence
holds the step up at 11.5 s on 36.3 ms (0.87) and returns by the cost retry. The high-refresh test device's start
rungs do not change: its default backend is the NPU (no prediction), and with the GPU at Max its
pass-timing costs plus the S10e fixed work as an upper bound fit 120 fps.

Since 0.297 (first video start, hopeless Vulkan retries, swapchain transform after rotation). The
performance test's engine cost is raised by 1.6 in the start prediction (`limit::PRIOR_PLAYBACK_FACTOR`,
both paths; the segment start line and the start prediction line say `x1.60 playback over test`): the
same passes run 1.6-1.8x slower in playback than in the test (manual S10e runs), so a test reading of
28.5 ms (budget 35.5) started the first video after an app start at 60 fps with 34 drops by 2.1 s; it
now predicts 45.5 ms (1.09) and starts at plain 23.976 fps from output 0. The fixed work is not scaled
(it is read in playback). The cost retry skip cutoff is the host's: 1.00 on the Vulkan frame path,
whose retries never beat their prediction in manual S10e runs (predicted 0.94, 1.03 twice and 1.18,
all failed by drops in the ramp, 21-24 drops each), and 1.10 on the GL path as in 0.296 (two of its
retries held at predicted 1.02 and 1.18). With the V1 numbers (42.9 ms, 1.03) the Vulkan retry is
skipped at about 31.5 s and the back-off continues. Swapchain: after a rotation the surface's
current transform could change while the swapchain was created (a manual S10e run logged
`pre_transform=90` with `current_transform=IDENTITY` in portrait and `pre_transform=0` with
`ROTATE_90` back in landscape, SDR and HDR swapchains share the code); the transform is now read
again after each (re)create and the swapchain made once more when it changed, and the surface line
shows `pre_transform=D (surface transform at create T)` next to `current_transform`. A recreate that
changes the pre-rotation (also after a suboptimal present) logs `present: swapchain WxH
pre_transform=D (was E), surface transform at create T`. The high-refresh test device's start rungs: no
performance test result or fixed-work reading of it is recorded; with its pass-timing costs x1.6 and
the S10e fixed work as an upper bound Max still fits 119.88 fps (busy share 0.74).

Since 0.298 (one measured try, ramp bound at higher rates). On the Vulkan frame path a manual S10e
run of 0.297 never measured the engine for V1: it started plain by the start prediction (45.5 ms,
1.09), and every later prediction was the performance test with the plain fixed reading (61-63 ms,
1.48-1.50), so every step up was held and every retry skipped; 30 fps was never tried. Now the first
retry over the cutoff while only the performance test predicts that rung is made once per app process
and stream (`Cost retry k of 3 made ... no engine measurement yet`), and what it measures (the worst
ramp window, or the verdict median) is kept in the ladder memory, so later retries, segments and
videos of that stream size decide by the measurement (with the 0.296 V1 retry costs: one try at 30 s,
55.2 ms, failed; retry 2 skipped at busy share 1.32; a second video skips at 30 s by the measured
cost). On the GL path (G1 of the same run) a retry failed in its ramp and the bound at 30 fps was
kept, but 10 s later the ladder stepped up to 30 fps by clean time and to 60 at 51 s (50 drops in
all): the engine model at the source rate fit 60 fps, so the cost cap's highest fitting rung was the
top one, and the step up to the next rung did not look at the bound there (inferred from the code: the
only path to that step; the model's 60 fps reading is not logged). Both ladders had the hole. The
bound now holds its rate and every higher one, so the step up is held and retry 2 is what returns.

Since 0.299 (one stall holds every rung). A manual main-phone run of 0.296 over DeX (NPU path,
ladder `[60, 30, 23.976]`, display mode 49) showed the output rate fall from 60 to 30 fps twice: one
window of 7 drops (a Vulkan window with 22 presents, output interval max 147.1 ms) stepped 60 -> 30
for 10 s, and one of 6 drops 17.5 s later (interval max 214.5 ms) stepped again, this time for 20 s
(the up wait doubled in the probation). The windows before and after had no drops, and the
governor's average was 12-15 ms per source pair against a 41.7 ms source interval; the Vulkan window
had no engine cost (the NPU path has no cost model). The 0.281 rule kept one stall from the source
rate only; since 0.283 the fixed-refresh display adds the 30 fps rung over DeX, so one stall now had a
rung to step to. Now any step down outside the settle after a step needs the source rate's streak or
a cost over the budget (Frame rate ladder above), in both ladders (`program.rs` and FISP). Costs per
path: the Vulkan frame path and the GL path with the Vulkan engine without the NPU have the engine
model, the ladder memory, the performance test, a kept ramp bound and the governor; with the NPU only
the governor (no model, no performance test prediction, so no ramp bound either); the GLES engine
none, so there only the streak steps down. Host tests replay the DeX sequence (held twice, no rate
change; without the hold it steps 60 -> 30 -> 60 -> 30 as on the phone), an overload with no cost
(steps on the second heavy window) and one stall in the probation after a step up (held, the up wait
stays 10 s). The synthetic tests of the step mechanics (retarget origins, NaN and throwing retargets,
up wait doubling and halving) now set a governor cost over the budget, so their one-window steps
still happen. Known limit (open): bad windows that alternate with windows under the drop limit (for
example 7 and 1 drops at 60 fps) never form a streak, so without a cost over the budget the rate
stays while it keeps dropping; the source-rate rule and a two-rung ladder had this since 0.281.

Parity summary (0.295, read from code; device checks pending for the 0.292, 0.293 and 0.295 changes):

| Behaviour | Vulkan path |
|---|---|
| 8-bit SDR, 10-bit BT.709/BT.601 narrow SDR | same pixels as GL (8-bit and 10-bit BT.709 measured) |
| 10-bit BT.2020 SDR, full-range 10-bit, other depths | Legacy OpenGL (fallback, shown) |
| HDR10, HLG, Dolby Vision mapped by Media3 | tone-mapped to SDR in the Vulkan input pass with Media3's math (since 0.293; probe-checked against the host reference, GL screenshot check pending) |
| HDR10, HLG with `debug.smooth.hdr_output` 1 on a display reporting that type | shown as HDR (A2B10G10R10 PQ or HLG swapchain, static metadata), not interpolated (since 0.295; GL path: tone-mapped and interpolated); tone-mapped in the present pass when the surface lists no HDR colour space |
| Other HDR (primaries other than BT.2020, 12-bit), Dolby Vision without a mapped base layer | Legacy OpenGL (fallback, shown) |
| Rotated video | Legacy OpenGL (open: whether decoder images arrive unrotated) |
| Non-square pixels, aspect, fit/crop/zoom, subtitles and overlays | same |
| Speed, seek, pause, screen off, surface loss, resize, PiP, display mode, quality, ladder, ADPF hint, FPS counter | same |
| Performance test | measured on the GL-hosted engine for both paths |
| Vulkan cannot start for a video | Legacy OpenGL, reason shown (toast, popup line) |
| A later playlist stream the path cannot show | one rebuild on Legacy OpenGL, reason shown |

## Shader program (`FrameInterpolationShaderProgram`)

Implements `GlShaderProgram` directly (not `BaseGlShaderProgram`); native transport/submission
runs on the Media3 GL thread with no Handler/Looper. Its texture/timestamp interface does not
require motion processing to execute in OpenGL.

- Input: initial detection frames are copied as RGBA. During interpolation the engine copies
  each source texture to an owned full-resolution texture before returning `onInputFrameProcessed`.
  Borrowed textures are never retained. The engine restores all changed GL state, including
  texture sampling, framebuffer, buffer, vertex array, sampler and pixel-store state. An engine
  without the texture path (`enableTexturePath` false) gets each frame read back into a CPU buffer
  instead; `onInputFrameProcessed` then comes before the frame is queued.
- Input credits: detecting/draining allows at most 6 copied frames (pending + copied passthrough; credits
  granted while interpolating are not revoked, so draining can briefly hold more);
  interpolating allows at most 8 frames ahead of the output clock; bypass allows at most 2 forwarded
  textures. Credits are never issued after end of input until the stream has drained.
- Rate detection: the pending frames, the first 6 (5 intervals) at stream start; after a segment
  break, every frame held while the engine drained, which can be more (with fewer than 6, detection
  waits for more unless input ended; a window that changes resolution first passes its leading
  same-size frames through). Each interval must be within 15% of the
  median; the source rate is the window mean, snapped to a common rate within 0.3%; when both an
  integer rate and its 1000/1001 rate are within 0.3% (millisecond timestamps over 5 intervals
  cannot tell 24 from 23.976), use the integer rate if every interval matches its period within
  1 microsecond. Otherwise use the 1000/1001 rate. A window with
  an irregular interval passes the frames before the break through unchanged and retries; more
  than 4 irregularities per stream switches the stream to bypass. With a refined interval (segment
  breaks, below) and the window median within 15% of it, the rate is 1e6 / refined interval, unsnapped.
- Output: `firstPts + round(originUs + (k - originIndex) * 1e6 / outputFps)`, where the origin is
  (0, 0) and `outputFps` the target at segment start, and each ladder step sets them from native
  `retarget`; strictly increasing, never later than the last real input PTS. The engine renders directly into a bounded pool of owned RGBA textures (without the texture path,
  into a CPU buffer that is then uploaded).
  A texture is reused only after `releaseOutputFrame`. Output is pumped from
  `queueInputFrame`, `releaseOutputFrame` and `signalEndOfCurrentInputStream`.
- Duplicate or backward input timestamps are dropped until timestamps advance again; a seek
  must flush the pipeline to reset this guard. This applies to interpolation and bypass.
- Segment breaks (resolution change, interval off by >15%, drift >½ interval
  from the constant-rate clock): the native engine is ended and drained to the last real frame,
  destroyed, and detection restarts with the new frames. A drift break after the minimum refinement window (and at
  least twice the previous refinement length) refines the source interval for the next segment
  instead of counting as an irregularity; the refinement survives seeks within a stream.
- Bypass (original timestamps kept, no extra frames): HDR (`useHdr`, i.e. not tone-mapped), source rate ≥ 99% of target,
  native library/engine unavailable, persistently irregular timing. Live input textures are
  forwarded and returned upstream when released downstream; previously copied frames are uploaded.
- At decoder end on the final item, the renderer also signals end of input to the graph.
  Vulkan waits for registered decoder images before draining. Each arrival restarts a
  two-second timer while images remain outstanding. A timeout requests the single GL retry.
  Seeking or releasing the processor cancels the timer.
  Legacy GL emits each grid point as soon as the engine and output pool allow. If the
  last grid point precedes the final input, the engine copies the retained source frame
  at its actual timestamp. An exact match or a mid-stream segment break adds no frame.
- End of stream: pending frames are interpolated if they can start a segment (≥2 same-size frames
  with regular timing, rate below 99% of target, engine created; so clips
  shorter than 6 frames still drain), otherwise passed through; `onCurrentOutputStreamEnded` is
  sent once everything is emitted, then state resets for the next stream.
- Flush: destroys the native engine, drops pending/passthrough/forwarded frames, reclaims all
  output textures, resets the detection state and irregularity count, clears a failure, calls
  `onFlush` and re-issues credits; no output is emitted during `flush`. The ladder rung and wait,
  the interval refinement and the last status text survive it.
- Release: native engine, textures, FBO and buffers are freed exactly once.
- Native failures after creation are reported through the `ErrorListener` executor.

## Open points

- ExoPlayer constructs `DefaultVideoFrameProcessor.Factory` itself. Its constructor selects
  `WORKING_COLOR_SPACE_DEFAULT`, and the factory keeps SDR input in the original gamma space.
  This follows the implementation in Media3 1.11.1; the `GlEffect` interface comment and the
  builder setter's default-value comment describe linear space and do not match that constructor.
  Device colour comparison remains required.
- `DefaultVideoFrameProcessor` still reports the source frame rate to the platform; the display
  mode request above is what selects the output rate.

- Own-engine quality must be judged on generated frames, including object boundaries, occlusions,
  large motion and cuts. Compilation, shader execution and throughput do not establish quality
  parity with other interpolation engines. Real held-out decoded frames and visible samples
  accompany the synthetic motion contracts.
