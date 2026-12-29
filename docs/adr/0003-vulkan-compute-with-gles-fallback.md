# 3. Vulkan compute as the main path, GLES as fallback

Status: Accepted

## Context

Motion estimation and warping run on every source pair at up to 4K. Media3's effect chain is OpenGL ES, but fragment shaders cannot share data inside a workgroup. Several passes (cut test, blend confidence, coarse search) read the same samples many times per tile. Not every device has a usable Vulkan driver with the features the engine needs.

## Decision

Use Vulkan by default for both motion computation and frame delivery. The Vulkan frame path takes decoder buffers directly and presents to the window. Keep Legacy OpenGL for compatibility. It shares Media3's GL textures with Vulkan through Android hardware buffers, so no pixels pass through the CPU. The GLES engine (`motion.rs`) handles motion when Vulkan compute cannot start.

## Consequences

- Workgroup-shared loads cut several passes by 3x to 15x at 4K.
- The GLES engine has no cost model and cannot change rate, so the frame rate ladder is off there.
- GL and Vulkan must agree on pixels. The decoder input pass reproduces Media3's GL input stage, and probes compare the two within 1 LSB.
- Every Vulkan wait is bounded at 2 s. A lost device quarantines its resources until process exit.
- Unsupported streams use Media3's own GL processor. A change to an unsupported stream requires rebuilding the player once. Users can force Legacy OpenGL in Settings.
