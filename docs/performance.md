# Performance

This page says what the player measures, on which devices, what the results show, and how to measure it yourself. The rules that act on these numbers are in [spec.md](spec.md), section "Frame rate ladder".

## What is measured

- Pair cost: the time per source frame pair the engine spends to render its outputs. The budget is 0.85 x the source interval: 35.5 ms at 23.976 fps. The engine measures the first generated output of a pair (analysis plus one warp) and each further output (one warp) as moving averages.
- Busy share: pair cost over the source interval. On the Vulkan frame path it also counts the fixed work per pair (decoder input conversion, source copies, presents). A share above 0.85 does not fit.
- Ladder rungs: which output rate the ladder holds, and why it stepped.
- Pass timing: GPU time of each compute pass, from Vulkan timestamps.
- Power: the player does not measure power. It only requests power profiles (NPU votes, the Android performance hint). The FPS overlay shows temperatures and clocks, not watts.

## Devices

- A Snapdragon 8 Elite class phone (Adreno 840 GPU, Hexagon V81 NPU), 1080p and 4K content, displays up to 120 Hz.
- A Galaxy S10e (Mali-G76 GPU, no supported NPU), 1080p content, 60 Hz panel.

## Main results

- The Snapdragon phone fits Maximum quality at 120 fps for 1080p on the GPU path, with room to spare (predicted busy share about 0.74 even with a 1.6x safety factor and the S10e's fixed work as an upper bound).
- On the S10e the normal motion search costs about 65 ms per 1080p pair against a 41.7 ms interval. Fine motion search at 1/4 resolution is about two thirds of that. No rung fits, so it plays plain at Low through Maximum.
- On the S10e the reduced motion search (Saver) brings 1080p to about 26-35 ms per pair at 30 fps. Whether 30 fps holds depends on the fixed work of the frame path. On the Vulkan frame path it often does not.
- The quality level changes only the number of warps. When the analysis dominates, Medium costs about as much as Maximum.
- Playback runs the same passes 1.6x to 1.8x slower than the performance test. The start prediction uses 1.6.
- Workgroup-shared loads cut the cut-detection pass from about 4.6 ms to 0.3-0.45 ms per 4K pair, and the blend confidence pass from about 1.5 ms to 0.5-0.6 ms. Outputs stayed byte-identical.
- The NPU hybrid path costs about 1.7x more on flagged pairs (fast thin objects) than the plain hybrid path. The governor drops that extra work first when the engine falls behind.

These are measurements on two devices, not guarantees. Other GPUs, drivers, resolutions and 10-bit content can differ a lot.

## How to reproduce

### In the app

1. Turn on Settings > General > FPS counter.
2. To see temperatures, clocks and GPU load too, set FPS counter mode to `system`.
3. Play a video with interpolation on. The counter shows frames released per second. The reference line is the current output rate.
4. Open the frame rate popup. `Now: N fps` shows the current rung when it is below the target.
5. Run Settings > General > Run performance test. Its summary shows the measured result and the conditions it applies to.

### From logcat

Read these tags:

- `SmoothInterpolation`: performance test passes and choice, renderer drop windows.
- `smoothframes`: `governor second=...` lines with the pair cost, `Ladder window ...` and `Output rate A -> B fps ...` lines, and on the Vulkan frame path the `Vulkan frame path window ...` lines with busy share per rung.

Debug system properties, read when an engine or path is created:

- `adb shell setprop debug.smooth.pass_timing 1`: GPU time per pass, logged after every governor line.
- `adb shell setprop debug.smooth.hold_rung 30,20`: holds the 30 fps rung for 20 s of output (Vulkan frame path), to measure one rung on purpose.
- `adb shell setprop debug.smooth.perf_hint 0` or `1`: turns the Android performance hint off or forces it on.

### Probes and host tests

- `native/framebridge/src/bin/` holds device probes that run the engine on captured frames outside the app.
- `cargo test -p smooth-timeline` replays captured ladder windows on the host.
