"""Fetch verified decoder sources or check and archive a release build."""
import argparse
import hashlib
from pathlib import Path
import re
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
MEDIA = "8c6678b657ede1e7883fc164ef73ed483c7796c3"
FFMPEG = "64f08760e20e4b48b5278f1cc1f8829f3c198f5c"
HASHES = {
    "LICENSE.media3": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "ffmpeg.tar.gz": "208a9fa8baadd5d073c7cacd355236e62d33a6613418aa7aacdcd01fe00c8c8f",
    "java/ExperimentalFfmpegVideoRenderer.java": "a1c90e367beaf5f72b58103e066f7ed6cfa5015f2b2975079dcf27d4db8711ab",
    "java/FfmpegAudioDecoder.java": "64b5ff45fd9f60b6775d542bda141698e5d32cacdd04ddd96141e86f2c0a51f8",
    "java/FfmpegAudioRenderer.java": "230bcaef26ddd233f7f2ac0cdd7a5896d98e7d8dd8d4c9b2ea1942c483b05c48",
    "java/FfmpegDecoderException.java": "9e73968d0802b2d7f8add911ec4dc5a6e621777e997eca74332e173c5463ad7a",
    "java/FfmpegLibrary.java": "a0843232be53210aefe97d8bc0a0268ac781cc7ce72e2d47bf42cd07f8048880",
    "java/package-info.java": "1d75d02151fcec7a1c0036ee4a216e885ae91e1f85e8c9ddfbd72b4def6709be",
    "jni/ffmpeg_jni.cc": "68e6919f91cf810a86ee44ca8d045e60df2e45b31a75ed2985b8100043e4ad4b",
    "proguard-rules.txt": "49b9ae90e4409e8cf12ee555ef308c92cb56516bb767e13b34cd051e3c9cd982",
}


def url(name):
    if name == "ffmpeg.tar.gz":
        return f"https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/{FFMPEG}"
    base = f"https://raw.githubusercontent.com/androidx/media/{MEDIA}/"
    if name == "LICENSE.media3":
        return base + "LICENSE"
    base += "libraries/decoder_ffmpeg/"
    if name == "proguard-rules.txt":
        return base + name
    if name.startswith("java/"):
        name = "java/androidx/media3/decoder/ffmpeg/" + Path(name).name
    return base + "src/main/" + name


def sources(root, fetch):
    for name, expected in HASHES.items():
        path = root / "src" / name
        if not path.exists() and fetch:
            with urllib.request.urlopen(url(name), timeout=45) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise SystemExit(f"{path}: SHA-256 {digest}, expected {expected}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        print(f"Verified {digest} {path}", flush=True)


def verify(root, package):
    prefix = "base/" if package.suffix == ".aab" else ""
    files = {
        "lib/arm64-v8a/libffmpegJNI.so": "jni/arm64-v8a/libffmpegJNI.so",
        "assets/COPYING.LGPLv2.1": "ffmpeg/COPYING.LGPLv2.1",
        "assets/LICENSE.media3": "src/LICENSE.media3",
    }
    with zipfile.ZipFile(package) as z:
        for entry, src in files.items():
            name = prefix + entry
            if z.namelist().count(name) != 1 or z.read(name) != (root / src).read_bytes():
                raise SystemExit(f"{package}: missing, duplicate or different {name}")
        # R8 must preserve the names used in JNI_OnLoad and by the renderer factory.
        source = (root / "src/jni/ffmpeg_jni.cc").read_text()
        methods = re.findall(r'\{"(ffmpeg\w+)"', source)
        if not methods:
            raise SystemExit("No FFmpeg JNI registrations found in ffmpeg_jni.cc")
        names = methods + [
            "growOutputBuffer",
            "Landroidx/media3/decoder/ffmpeg/FfmpegAudioDecoder;",
            "Landroidx/media3/decoder/ffmpeg/FfmpegLibrary;",
            "Landroidx/media3/decoder/ffmpeg/FfmpegAudioRenderer;",
            "Landroidx/media3/decoder/SimpleDecoderOutputBuffer;",
        ]
        dex = [z.read(n) for n in z.namelist() if n.endswith(".dex")]
        missing = [n for n in names if not any(n.encode() + b"\0" in d for d in dex)]
        if missing:
            raise SystemExit(f"{package}: missing FFmpeg DEX names {missing}")
    print(f"Verified FFmpeg, JNI names and licences in {package}")


def archive(root, output):
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in HASHES:
            z.write(root / "src" / name, "src/" + name)
        z.write(HERE / "build-ffmpeg.sh", "build-ffmpeg.sh")
        z.write(HERE / "../../app/libs/README.md", "README.md")
        z.write(root / "obj/wrapper.o", "obj/wrapper.o")
        z.write(root / "ffmpeg/COPYING.LGPLv2.1", "COPYING.LGPLv2.1")
    print(f"Created {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("packages", nargs="*", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    sources(args.work, fetch=not args.packages and not args.archive)
    for package in args.packages:
        verify(args.work, package)
    if args.archive:
        archive(args.work, args.archive)
