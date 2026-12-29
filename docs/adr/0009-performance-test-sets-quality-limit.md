# 9. Measure the device once, then let live costs decide

Status: Accepted

## Context

Without any prior cost, the first video starts at the target rate and drops frames until the ladder steps down. The engine's own cost model needs several outputs before it predicts anything. Users also pick a quality the device cannot sustain and see only stutter.

## Decision

Run a short performance test (under 20 s, cancellable) the first time a video opens with interpolation on. It runs the real engine through the player's JNI path on a bundled 1080p clip and stores two costs per backend and search. From them it locks the slider steps that would end in plain playback, and gives the ladder a start prediction (raised by 1.6, because playback runs slower than the test). The live cost model and the ladder stay in charge during playback. A user switch allows settings above the limit.

## Consequences

- The first video starts near the right rung.
- The result is tied to the engine version, power saving and refresh rate. A change of any of them unlocks the slider until the test runs again.
- The test measures the GL-hosted engine. The Vulkan frame path adds fixed work it cannot see, so that path adds its own readings.
- The lock scales cost by pixel count. 4K and 10-bit content can cost more than that, and the live model handles the rest.
