# 6. Interpolate in SDR, tone-map HDR first

Status: Accepted

## Context

The engine works on RGBA8 images. HDR in half-float or 10-bit images would need about twice the memory and bandwidth for every source, output and warp pass. Media3 already has an OpenGL HDR-to-SDR tone mapper.

## Decision

Interpolate only SDR frames. While interpolation is on, the video renderer asks Media3 for HDR-to-SDR tone mapping (BT.709), so HDR video is interpolated as SDR. On the Vulkan frame path the decoder input pass applies Media3's own tone-mapping math. HDR that reaches the effect as HDR is bypassed. A debug switch shows HDR as HDR on capable displays, without interpolation.

## Consequences

- HDR brightness is lost while interpolation is on. Users who want HDR turn interpolation off.
- One engine format, one set of passes, one cost model.
- The Vulkan tone map must match Media3's. A host reference in `hdr_tone.rs` and a device probe check it.
