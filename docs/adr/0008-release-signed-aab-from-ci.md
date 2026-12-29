# 8. Release as a signed AAB built in CI

Status: Proposed

## Context

Store releases need an Android App Bundle signed with an upload key. The key must never be in the repo. A release built on a developer machine cannot be reproduced or audited. The native library depends on QNN files that are not in git.

Gradle reads the signing properties from `-PsigningProps`. Without that file the release build is unsigned. The public workflow (`.github/workflows/ci.yml`) checks the GPU build and uploads test reports only.

## Decision

Build release AABs only in CI:

- Build `libsmoothframes.so` from source in the same job. Never commit it.
- Supply the SDK headers privately and verify the QNN runtime from Maven Central.
- Pass the upload key to Gradle through CI secrets and `-PsigningProps`. The key never touches the repo.
- Keep the 16 KB page alignment check.

## Consequences

- Every release is traceable to a commit and a CI run.
- A clone without the secrets still builds an unsigned release and a debug APK.
- The release job must be added to the workflow before this ADR can be Accepted.
