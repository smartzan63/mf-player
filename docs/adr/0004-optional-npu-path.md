# 4. Optional NPU path, proprietary libraries outside the repo

Status: Accepted

## Context

Block-matching motion search fails on very fast thin objects and on repeating patterns. A learned flow model (RIFE 4.25 lite, MIT licence) handles those better. Qualcomm phones can run it on the Hexagon NPU through QNN. The QNN runtime libraries and SDK headers are proprietary and cannot be published in an open-source repo. Most devices have no supported NPU.

## Decision

Make the NPU an optional backend, off by default (`interpolation_backend = gpu`).

- Hybrid mode: the model runs once per pair at t = 0.5 and seeds the GPU search. The GPU renders every output and stays in charge of timing.
- The NPU is selectable only after a background probe opens, runs and checks the model.
- Any NPU failure falls back to the GPU for the same output.
- The Cargo feature `qnn` builds the QNN adapter. Without it, a stub adapter is built and the app plays GPU-only.
- QNN runtime libraries and headers stay out of git (`jniLibsOwn/` and `vendor/` are ignored). CI extracts the headers from a checksummed private archive. It takes the four runtime libraries and the original notice from the pinned Maven Central AAR. The release check compares their hashes in the final packages.
- The model's MIT licence ships with the model in `assets/npu/`.

## Consequences

- A clone of the public repo builds and runs without any Qualcomm files.
- Builds with the NPU need separately obtained QNN files.
- GPU-only playback never loads the NPU runtime.
- The compiled model contexts in `assets/npu/` are QNN-specific binaries. Their redistribution terms need a check before release.
