# 2. Pure timeline crate, separate from GPU code

Status: Accepted

## Context

Most bugs in the player were timing decisions, not pixels: when to step the frame rate down, when to try up again, how a seek or a segment break affects the ladder, which rung a new video starts at. These rules depend on drop counts and costs measured on real devices. Testing them on a phone takes minutes per run and is hard to repeat.

## Decision

Put every decision that does not need a GPU into its own crate, `smooth-timeline` (`native/timeline/`), with no dependencies. It holds the stream state machine (`program.rs`), ladder arithmetic (`rate.rs`), performance limits (`limit.rs`), the Media3 processor contract (`session.rs`) and colour references. The GPU crate `smooth-frame-bridge` depends on it, never the reverse.

## Consequences

- `cargo test -p smooth-timeline` runs on any host in seconds. Tests replay ladder window sequences captured on devices, so a device regression becomes a host test.
- The Vulkan frame path runs `program.rs` directly.
- The GL path still keeps its ladder in Java (`FrameInterpolationShaderProgram`). The ladder rule therefore exists twice and both copies must change together. The performance-limit logic is shared through JNI.
- Colour and HDR maps have an f64 host reference that device probes compare against.
