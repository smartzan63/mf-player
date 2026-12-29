"""Stage QNN or verify the runtime, RIFE model and notices in an APK/AAB."""
import argparse
import hashlib
import urllib.request
from io import BytesIO
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "app/src/main/jniLibsOwn"
URL = "https://repo.maven.apache.org/maven2/com/qualcomm/qti/qnn-runtime/2.49.0/qnn-runtime-2.49.0.aar"
AAR_SHA256 = "fbb55c5680da8c44398fd78dfbaa50473b17a1cb35a10126d85fd93ea47787b0"
LIBS = {
    "libQnnHtp.so": "4c13d31eff0d86336faceeaf0b3e8c6c2ccafc14e3d9fee72d5f1de441c6901d",
    "libQnnHtpV81Skel.so": "b3453265c4574c69bb446bcb98dda117ded531b86b2307e0f02c595050fab8b1",
    "libQnnHtpV81Stub.so": "a5235e7927a5074c4d22244696f84f2c007d90f2f609c6ba0f047e2f0c6abf65",
    "libQnnSystem.so": "a78a9b637ed814d5a4dc49219c673a794d9fca94e1149430530040aff925509a",
}
NOTICE = "0c5e8aad3506d0ab881cabaf0dae8de64e1784dc1ee6c873caf24a78fbf01924"
NPU_ASSETS = {
    "rife-v81-standard.bin": "8e16b273f4562124552e4d52c0c9526e9fc1436c2d8fe000579c67b34ee4fede",
    "model-manifest.json": "c45b039953c32b0f37b2e77281c1cef31187b77dd7ee401b3fa8977586a2670e",
    "LICENSE.rife.txt": "7932fb49341512b959b1744a6d9cbb39e5a1ec89da438a34d0454d5d8df9fecd",
}


def check(path, data, expected):
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path}: SHA-256 {digest}, expected {expected}")
    return data


def stage(aar):
    if aar.exists():
        data = check(aar, aar.read_bytes(), AAR_SHA256)
    else:
        with urllib.request.urlopen(URL, timeout=30) as src:
            data = check(URL, src.read(67_007_460 + 1), AAR_SHA256)
        with aar.open("xb") as out:
            out.write(data)
    with zipfile.ZipFile(BytesIO(data)) as source:
        files = {ROOT / "arm64-v8a" / name: check(name, source.read("jni/arm64-v8a/" + name), digest)
                 for name, digest in LIBS.items()}
        files[ROOT / "QNN_NOTICE.txt"] = check(aar, source.read("NOTICE.txt"), NOTICE)
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"Unexpected existing file: {path}")
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
    print(f"Verified QNN 2.49.0 from {aar} in {ROOT}")


def verify(path):
    base = "base/" if path.suffix == ".aab" else ""
    expected = {base + "lib/arm64-v8a/" + name: digest for name, digest in LIBS.items()}
    expected[base + "assets/QNN_NOTICE.txt"] = NOTICE
    expected.update({base + "assets/npu/" + name: digest for name, digest in NPU_ASSETS.items()})
    with zipfile.ZipFile(path) as package:
        found = [n for n in package.namelist() if Path(n).name.startswith("libQnn")
                 or Path(n).name == "QNN_NOTICE.txt" or "/assets/npu/" in "/" + n]
        if sorted(found) != sorted(expected):
            raise SystemExit(f"{path}: NPU entries {found}, expected {list(expected)}")
        for name, digest in expected.items():
            check(f"{path}:{name}", package.read(name), digest)
    print(f"Verified QNN 2.49.0, RIFE model, manifest and notices in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, help="Local AAR path, downloaded if absent")
    parser.add_argument("packages", nargs="*", type=Path)
    args = parser.parse_args()
    if args.stage:
        stage(args.stage)
    elif not args.packages:
        parser.error("Provide --stage or at least one APK/AAB")
    for package in args.packages:
        verify(package)
