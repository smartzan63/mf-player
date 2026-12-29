# 1. Native core in Rust

Status: Accepted

## Context

Frame interpolation needs direct GPU access: Vulkan compute, Android hardware buffers shared with GL, foreign queue ownership, and a QNN session for the NPU. The app is Java on top of Media3. Java cannot drive Vulkan, so the engine has to be native code behind JNI.

The native code owns many raw handles whose lifetime is tricky. After a fence timeout or device loss, the GPU may still write some images. Those must stay alive until process exit, while normal teardown must free everything exactly once.

## Decision

Write the native core in Rust, as one `cdylib` (`libsmoothframes.so`) loaded through JNI. Use `ash` for Vulkan and the `jni` crate for the boundary. Keep C only where a vendor SDK needs it (`qnn_session.c`).

## Consequences

- Ownership of each GPU resource is explicit in types. The lost-engine quarantine is a move of ownership, not a convention.
- The same crate builds the app library, device probes (`src/bin/`) and host tests.
- Contributors need a Rust toolchain and the Android NDK in addition to the Java build.
- JNI calls are plain functions over a `long` handle. Java holds no native objects beyond that handle.
- Dependencies are pinned (`ash = "=0.38.0"`, `jni = "=0.21.1"`), so Vulkan binding updates are deliberate.
