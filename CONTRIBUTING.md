# Contributing

Bug reports, ideas and pull requests are welcome. The [code of conduct](CODE_OF_CONDUCT.md) applies to all project discussions. For a large change, open an issue first so the approach can be agreed before you write the code.

## Build

The steps and tool versions are in the "Build from source" section of [README.md](README.md). In short: build the Rust library for `aarch64-linux-android`, copy it to `app/src/main/jniLibsOwn/arm64-v8a/`, then run:

```sh
python3 scripts/ci/fetch-media3.py
./gradlew -PabiFilter=arm64-v8a :app:assembleLatestUniversalDebug
```

## Checks before a pull request

Run these and make sure they pass:

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --locked -p smooth-timeline
cargo test --locked -p smooth-frame-bridge --lib
./gradlew -PabiFilter=arm64-v8a :app:testLatestUniversalDebugUnitTest
./gradlew -PabiFilter=arm64-v8a :app:lintLatestUniversalDebug
```

The `smooth-frame-bridge` host tests need EGL and GLES development libraries (`libegl-dev` and `libgles-dev` on Debian or Ubuntu).

Test behaviour, not implementation. Scheduling and rate logic belongs in `native/timeline`, where it runs as plain host tests without a device.

## Commits and pull requests

- Keep one pull request to one topic.
- Write the commit subject in the imperative mood ("Fix seek after rate change"), at most about 70 characters. Use the body to say why the change is needed.
- Describe in the pull request what you tested and on which device.
- Do not add generated files, build output, or the Qualcomm SDK files.

## Behaviour changes and the spec

`docs/spec.md` describes how the app behaves. If your change alters behaviour, update the spec in the same pull request. A pull request that changes behaviour without a spec update will not be merged.

## Code comments

A comment explains why the code does something: a constraint, a device quirk, a measured result. Do not describe what the next line does; the code already says that.

## Licence

By contributing, you agree that your contribution is under the MIT licence of this project.
