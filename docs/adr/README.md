# Architecture decision records

Each record states one decision: its context, the decision, and what follows from it. A superseded record stays, with its status changed.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-native-core-in-rust.md) | Native core in Rust | Accepted |
| [0002](0002-pure-timeline-crate.md) | Pure timeline crate, separate from GPU code | Accepted |
| [0003](0003-vulkan-compute-with-gles-fallback.md) | Vulkan compute as the main path, GLES as fallback | Accepted |
| [0004](0004-optional-npu-path.md) | Optional NPU path, proprietary libraries outside the repo | Accepted |
| [0005](0005-degrade-instead-of-dropping-frames.md) | Adaptive quality ladder that degrades instead of dropping frames | Accepted |
| [0006](0006-sdr-interpolation-hdr-tone-mapped.md) | Interpolate in SDR, tone-map HDR first | Accepted |
| [0007](0007-free-app-no-tracking.md) | Free app with no ads, tracking or analytics | Accepted |
| [0008](0008-release-signed-aab-from-ci.md) | Release as a signed AAB built in CI | Proposed |
| [0009](0009-performance-test-sets-quality-limit.md) | Measure the device once, then let live costs decide | Accepted |

To add a record, copy the shape of an existing one, take the next number, and add a row here.
