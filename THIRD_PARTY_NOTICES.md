# Third-party notices

The MF Player authors release their contributions under the MIT licence (see `LICENSE`). It uses the components below. Each one stays under its own licence.

## Just Player

- Source: https://github.com/moneytoo/Player/tree/c593ac3f5ca0784d06f424984abf8650f5bd1f8b (0.218)
- Author: Marcel Dopita
- Licence: Unlicense (public domain). The full text is in `LICENSE`.

MF Player derives from Just Player. The file chooser and double tap resources come from this revision. For local builds, `scripts/ci/fetch-media3.py` downloads six AARs from the same revision into `app/libs/`. Java packages and resources keep the `com.brouken.player` namespace.

## AndroidX and Media3

- Media3 1.11.1: session, datasource, decoder, common, container, extractor, effect, exoplayer-dash, exoplayer-hls, exoplayer-smoothstreaming, exoplayer-rtsp.
- Just Player supplies modified ExoPlayer and UI libraries in `app/libs/`. MF Player uses their Dolby Vision profile 7 mapping, seek progress display and immediate controller hiding.
- AndroidX: documentfile, recyclerview, coordinatorlayout, core, appcompat, preference.
- Licence: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).

## CI preview

The CI preview uses Android platform codecs. It omits the FFmpeg, AV1, IAMF and MPEG-H decoder extensions described below.

## Media3 FFmpeg decoder extension

The arm64 release uses FFmpeg 6.1.7 under LGPL 2.1 or later and the AndroidX Media3 1.11.1 wrapper under Apache 2.0. The release includes a separate source archive with the library sources, build script and instructions for relinking. See `app/libs/README.md` in the source tree. The bundled licences follow in the offline licences dialog.

The enabled decoders are `vorbis opus flac alac pcm_mulaw pcm_alaw mp3 amrnb amrwb aac ac3 eac3 dca mlp truehd`.

Development builds without the source kit use the inherited decoder AAR. Its FFmpeg configuration and corresponding source remain unverified.

## AV1 decoder

The arm64 release uses dav1d 1.5.5 (BSD 2-Clause), the cpu_features ARM64 header from Google (Apache 2.0) and the Media3 1.11.1 AV1 wrapper (Apache 2.0). The offline licences include the notices for dav1d, cpu_features and the NDK C++ runtime. Development builds without the AV1 source kit use the inherited AV1 AAR.

## Other Media3 decoder extensions

- `app/libs/lib-decoder-iamf-release.aar`, `lib-decoder-mpegh-release.aar`.
- The Media3 wrappers use Apache 2.0. The native libraries have separate terms. The exact sources and licence notices for these two prebuilt decoders still need verification before distribution.

## RIFE model weights

- Optional NPU builds use a compiled context derived from [Practical-RIFE 4.25 lite](https://github.com/hzwer/Practical-RIFE) for the Qualcomm NPU. The public source preview excludes that context.
- Licence: MIT, Copyright (c) 2021 hzwer. The full text is in `app/src/main/assets/npu/LICENSE.rife.txt` and ships inside the APK.

## Qualcomm QNN runtime

- Proprietary. Copyright Qualcomm Technologies, Inc.
- NPU builds include four arm64 libraries from com.qualcomm.qti:qnn-runtime:2.49.0. The original NOTICE.txt is bundled as QNN_NOTICE.txt and displayed with these licences.
- The libraries and SDK headers are not in this repository. A build from source without them has the GPU backend only.

## Library modules in this repository

- `android-file-chooser/`: Android File Chooser Library by Hedzr Yeh (https://github.com/hedzr/android-file-chooser). Licence: Apache License 2.0, see `android-file-chooser/LICENSE` for the text and copyright notice.
- `doubletapplayerview/` and the gesture code in `app/src/main/java/com/brouken/player/dtpv/` derive from [DoubleTapPlayerView](https://github.com/vkay94/DoubleTapPlayerView) by Viktor Krez. Just Player imported the resources and ported the Kotlin code to Java.

The [project licence](https://github.com/vkay94/DoubleTapPlayerView/blob/28123412b33e9486f7fc69ddbe73239b69e004d1/LICENSE) follows.

MIT License

Copyright (c) 2019 Viktor Krez

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Other Java libraries

- OkHttp 5.5.0 (`com.squareup.okhttp3:okhttp`)
- chardet4j 78.1.0 (`com.sigpwned:chardet4j`)
- TapTargetView 1.13.3 (`com.getkeepsafe.taptargetview:taptargetview`)
- Material Components 1.14.0 (`com.google.android.material:material`)

See each project's published licence.

## Rust crates

Licences below come from each crate's `Cargo.toml` metadata (versions from `Cargo.lock`). The Windows-only crates (`windows-*`, `winapi-util`) are not listed.

Direct dependencies of `smooth-frame-bridge`:

- ash 0.38.0+1.3.281: MIT OR Apache-2.0
- jni 0.21.1: MIT OR Apache-2.0

Transitive dependencies:

- bytes 1.12.1: MIT
- cesu8 1.1.0: Apache-2.0 OR MIT
- cfg-if 1.0.5: MIT OR Apache-2.0
- combine 4.6.9: MIT
- jni-sys 0.3.1 and 0.4.1: MIT OR Apache-2.0
- jni-sys-macros 0.4.1: MIT OR Apache-2.0
- libloading 0.8.9: ISC
- log 0.4.34: MIT OR Apache-2.0
- memchr 2.8.3: Unlicense OR MIT
- proc-macro2 1.0.107: MIT OR Apache-2.0
- quote 1.0.47: MIT OR Apache-2.0
- same-file 1.0.6: Unlicense OR MIT
- syn 2.0.119: MIT OR Apache-2.0
- thiserror 1.0.69 and thiserror-impl 1.0.69: MIT OR Apache-2.0
- unicode-ident 1.0.27: (MIT OR Apache-2.0) AND Unicode-3.0
- walkdir 2.5.0: Unlicense OR MIT

`smooth-timeline` has no dependencies.
