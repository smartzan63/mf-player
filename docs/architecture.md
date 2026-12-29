# MF Player architecture

This page explains how frame interpolation is built, for an engineer reading the repo. The behaviour it implements is in [spec.md](spec.md). The reasons behind the main choices are in [adr/](adr/README.md).

## The short version

MF Player is Just Player with one extra stage in the video path. Media3 decodes the video as usual. Before a frame reaches the screen, an interpolation stage looks at each pair of source frames, estimates motion between them, and renders the in-between frames the display rate needs. The Java side plugs into Media3. The heavy work runs in a Rust library, `libsmoothframes.so`, on the GPU, and optionally on the Qualcomm NPU.

There are two frame paths:

- Vulkan (default for interpolation). The decoder writes into an `ImageReader`. Rust converts, interpolates and presents each frame with Vulkan. No GL runs.
- Legacy OpenGL (manual or automatic fallback). Media3's GL effect chain carries frames. The interpolation stage is a Media3 `GlShaderProgram`, and the Rust engine reads and writes GL textures through shared hardware buffers.

## Components

| Component | Where | Job |
|---|---|---|
| `PlayerActivity` | `app/src/main/java/com/brouken/player/` | Builds the player, picks the target rate, installs the effect, handles the popup and rebuilds. |
| `FrameInterpolationEffect` | `.../interpolation/` | Media3 `GlEffect`. Creates the shader program and relays status to the activity. |
| `FrameInterpolationShaderProgram` (FISP) | `.../interpolation/` | GL path stage: rate detection, segments, bypass, output timestamps, frame rate ladder, input credits. |
| `HdrToneMappingVideoRenderer` | `.../interpolation/` | Replaces Media3's video renderer. Requests HDR-to-SDR tone mapping, counts drops for the ladder, and builds the Vulkan frame path graph. |
| `VulkanVideoFrameProcessor`, `VulkanFramePath` | `.../interpolation/` | Media3 `VideoFrameProcessor` for the Vulkan frame path. One worker thread forwards each call to native code. |
| `NativeInterpolator` | `.../interpolation/` | The JNI declarations. All native entry points are listed there. |
| `NpuSupport` | `.../interpolation/` | Copies and checks the NPU model, probes it on a background worker, and repairs the backend setting. |
| `PerformanceTest` | `.../interpolation/` | First-run device test on its own EGL context and thread. |
| `smooth-timeline` crate | `native/timeline/` | Pure decision logic. No GPU, no JNI, no Android. |
| `smooth-frame-bridge` crate | `native/framebridge/` | The JNI library `libsmoothframes.so`: Vulkan and GLES engines, NPU session, presenter, ADPF hint. |

### `smooth-timeline`: pure scheduling logic

This crate holds every decision that does not need a GPU:

- `program.rs`: the stream state machine (detection, bypass, segments, output timestamps, ladder, flush, end of stream). It is a port of FISP and runs the Vulkan frame path.
- `rate.rs`: source-rate snapping, ladder rungs and all ladder constants.
- `limit.rs`: performance-test plan, cost fit, start prediction, ADPF engage rule.
- `session.rs`: the Media3 `VideoFrameProcessor` contract on top of `Program`.
- `target.rs`, `geometry.rs`, `decoder_color.rs`, `hdr_tone.rs`, `hdr_output.rs`: display-mode choice, aspect, colour maps and HDR references.

It has no dependencies, so `cargo test -p smooth-timeline` runs on any host. Tests under `native/timeline/tests/` replay real ladder window sequences captured from devices.

The GL path keeps its ladder in Java (FISP). The rule exists twice, once in FISP and once in `program.rs`. Both copies change together. Java calls `limit.rs` through JNI (`limitPlan`, `fitCost`, `firstRunNeeded`), so that part exists once.

### `smooth-frame-bridge`: GPU and NPU

- `lib.rs`: JNI entry points and engine selection.
- `vulkan.rs`: the Vulkan compute engine: luma pyramids, coarse-to-fine bidirectional motion search, cut test, mid field, warp, NPU hybrid blend, cost model and governor.
- `motion.rs`: the GLES engine, used when Vulkan cannot start.
- `shaders.rs`, `build.rs`: GLSL sources, compiled to SPIR-V at build time with `glslangValidator`.
- `ycbcr.rs`: converts a decoder `AHardwareBuffer` into an engine source (Vulkan frame path).
- `present.rs`: draws an output into an `ANativeWindow` swapchain the way Media3's final GL draw does.
- `display.rs`, `vfp.rs`: the Vulkan frame path's long-lived device and its JNI side.
- `neural.rs`, `qnn.rs`, `qnn_session.c`, `rpcmem.rs`: the optional NPU model through Qualcomm QNN, with shared memory between GPU and NPU.
- `hint.rs`: Android performance hint (ADPF) for cost-limited streams.
- `src/bin/`: device probes that run the engine outside the app.

## One frame on the GL path

```mermaid
flowchart TD
    A[MediaCodec decoder] --> B[Media3 GL input stage<br/>external texture to RGBA8]
    B --> C[FrameInterpolationShaderProgram<br/>detect rate, segment, bypass]
    C -->|bypass| H[Media3 final draw]
    C -->|queueTexture| D[Rust engine via JNI]
    D --> E{NPU backend<br/>active?}
    E -->|yes| F[NPU worker: RIFE flow at t=0.5<br/>seeds the GPU search]
    F --> G
    E -->|no| G[Vulkan compute: pyramids, motion,<br/>cut test, mid field, warp]
    G -->|NPU or Vulkan failure| G2[GLES engine or GPU-only output]
    G --> I[Output texture in FISP pool]
    G2 --> I
    I --> H
    H --> J[Surface]
    J -. dropped frames .-> K[HdrToneMappingVideoRenderer<br/>drop counter]
    K -. every 0.5 s .-> C
```

1. Media3 decodes a frame and its GL input stage draws it into an RGBA8 texture.
2. FISP decides what to do with it. During detection it holds frames. In bypass it forwards them. While interpolating it calls `queueTexture`.
3. The Vulkan engine copies the borrowed texture into an owned hardware buffer that both GL and Vulkan can see. It never keeps the borrowed texture.
4. FISP asks for output `k` with `renderTexture`. The engine returns false until the source pair for that output is queued.
5. For the first output of a pair, the engine runs the analysis: luma pyramids, forward and backward motion search, cut test. Each output then runs the mid field and the warp at full resolution. Outputs at a source time, cut outputs and outputs the quality level does not generate show a source.
6. The engine writes the result straight into FISP's output texture. That texture's storage is an engine-owned hardware buffer bound as an EGLImage, so no copy is needed.
7. FISP sends the texture down the chain with its timestamp. Media3 draws it and releases it to the surface at its time.
8. The renderer counts frames Media3 drops. FISP reads the count every 0.5 s of output and moves the ladder. A step calls native `retarget`, which moves the output clock without restarting the engine.

On the Vulkan frame path, steps 1 to 3 become: the decoder writes into an `ImageReader`, and `ycbcr.rs` converts the hardware buffer into an engine source in one compute pass. Steps 6 and 7 become: `present.rs` draws the output into the window's swapchain at Media3's release time. `program.rs` replaces FISP.

## Threading

| Thread | Owner | Runs |
|---|---|---|
| Main thread | Android | UI, popup, settings, toasts. Never waits for native work. |
| Media3 GL thread | Media3 | FISP and every native engine call on the GL path. Native calls need its GL context current. |
| Vulkan frame path worker | `VulkanVideoFrameProcessor` | One per processor. Owns the native session and the `ImageReader`. Records, submits and waits for GPU work. |
| NPU worker | `neural.rs` | One per engine with the NPU active. Opens, runs and closes the QNN session. GPU-only engines start none. |
| NPU support worker | `NpuSupport` | Model copy, SHA-256 check and availability probe. Delivers results on the main looper. |
| Performance test worker | `PerformanceTest` | Own EGL context and a 1x1 pbuffer. |
| FPS overlay sampler | `FpsOverlayView` | `system` mode only, once per second, while the overlay runs. |

Rules that keep this safe:

- The engine has no callbacks into Java and no thread of its own except the NPU worker.
- Hybrid rendering shares a deadline across the NPU results for one output. A late result leaves the worker running and routes the rest of the source pair to Vulkan. Only the diagnostic path without this deadline treats a 2 s wait as a model failure.
- Teardown cancels queued NPU jobs and joins the worker before it frees any shared buffer.
- Vulkan fence waits are bounded at 2 s. A timeout or device loss marks the engine lost. A lost engine keeps its resources until process exit, because the GPU may still write them.

## GPU and NPU paths, and their fallbacks

Engine choice happens per engine, at segment start:

1. NPU requested and the probe passed: the Vulkan engine with the NPU in hybrid mode.
2. Otherwise the Vulkan compute engine.
3. If Vulkan cannot start: the GLES engine. It runs the same motion method in fragment shaders, with no cost model and no rate changes.
4. If no engine can start: bypass, original frames.

At run time:

- An NPU failure turns the NPU off for that engine. The pending output renders on the GPU, and no frame or queued input is lost.
- When the engine falls behind, a cost governor inside the engine sheds work first: flagged NPU pairs lose their blend, or a GPU-only engine generates one output per pair.
- When that is not enough, the frame rate ladder lowers the output rate, and at last the reduced motion search or plain playback.
- Unsupported input at startup uses Media3's GL processor. For a later stream rejection or processor failure, Media3 wraps `VulkanPathFailure` in a playback error. The activity posts one rebuild on GL for the same player and item, keeping the user's preference. Both fallbacks show the reason.

The NPU path keeps the GPU in charge of timing. The model runs once per pair at t = 0.5 and seeds the GPU motion search. The GPU renders every output. The model's own warp is blended in only where forward and backward motion disagree. NPU input and output live in FastRPC shared memory imported into Vulkan, so neither side copies through the CPU when the driver supports it.

## Why Rust

- The GPU code works with raw Vulkan handles, hardware buffers and foreign queue ownership. Rust's ownership rules make "who frees this, and when" explicit, which matters for a lost engine that must keep its resources.
- The decision logic sits in a crate with no Android dependency. The same code runs in the app and in host tests, so ladder rules are tested against captured device sequences in seconds.
- One `cdylib` serves the app, the probes and the tests. `ash` gives direct Vulkan access without a C++ layer.

[ADR 0001](adr/0001-native-core-in-rust.md) and [ADR 0002](adr/0002-pure-timeline-crate.md) have the full reasoning.

## Where to start reading

1. [spec.md](spec.md), sections "Quality levels" and "Frame rate ladder".
2. `native/timeline/src/program.rs`: the whole stream lifecycle in plain Rust. Read it with `rate.rs`.
3. `app/src/main/java/com/brouken/player/interpolation/FrameInterpolationShaderProgram.java`: the same lifecycle on the GL path, with the Media3 contract.
4. `native/framebridge/src/lib.rs`, then `vulkan.rs` from the render entry point: one output from queue to warp.
5. `native/framebridge/src/vfp.rs` and `present.rs` for the Vulkan frame path.
6. `native/framebridge/src/neural.rs` for the NPU worker.

## Build and test

- Shaders compile during the Rust build with `glslangValidator`. No shader compiler ships in the APK.
- `cargo test -p smooth-timeline` and `cargo test -p smooth-frame-bridge --lib` run on the host.
- Without the `qnn` feature the library builds a stub NPU adapter and plays video GPU-only. The feature needs the QNN SDK headers through `QNN_SDK_INCLUDE`. The QNN runtime libraries are not in the repo.
- CI (`.github/workflows/ci.yml`) runs the host tests, builds the arm64 library, builds and lints the app, and checks 16 KB page alignment.
