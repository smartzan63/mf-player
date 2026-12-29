"""Stage QNN or verify the runtime, RIFE model and notices in an APK/AAB."""
import argparse
import hashlib
import tempfile
import urllib.request
from io import BytesIO, RawIOBase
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


VENDOR = ROOT.parents[3] / "vendor/npu"
SDK = "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.49.0.260730/v2.49.0.260730.zip"
MODEL = "rife-v81-standard.bin"
MODEL_URL = "https://github.com/smartzan63/mf-player/releases/download/rife-v81-v1/rife-v81-standard.zip"
MODEL_ZIP_SHA256 = "33e315269373df240ed73b95106020b44241e6df5c6c98c1dc5d139c2786a0fb"


class HeaderArchive(RawIOBase):
    """Expose just the header records and central directory of the pinned SDK ZIP."""
    size = 2414977444

    def __init__(self):
        self.pos = 0
        self.blocks = {}
        for start, length, digest in (
            (319260707, 1000000, "baccf594c10f64a12af1dbed5ae42204dd9e20968ef75859b02c256390622d6d"),
            (2412977444, 2000000, "942a404ae93f068f910874c8570e209a50214c562a6db7590e3748a0bb811d91"),
        ):
            span = f"{start}-{start + length - 1}"
            req = urllib.request.Request(SDK, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=30) as response:
                actual = response.headers.get("Content-Range")
                if response.status != 206 or actual != f"bytes {span}/{self.size}":
                    raise SystemExit(f"SDK range {span}: HTTP {response.status}, Content-Range {actual}")
                self.blocks[start] = check(span, response.read(length + 1), digest)

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.pos + n, self.size)
        for start, data in self.blocks.items():
            if start <= self.pos <= end <= start + len(data):
                result = data[self.pos-start:end-start]
                self.pos = end
                return result
        raise OSError(f"Unexpected SDK ZIP range {self.pos}-{end}")


def install(files):
    for path, data in files.items():
        if path.exists() and path.read_bytes() != data:
            raise SystemExit(f"Unexpected existing file: {path}")
    for path, data in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)


def headers():
    dest = VENDOR / "include/QNN"
    if dest.exists():
        files = {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    else:
        prefix = "qairt/2.49.0.260730/include/QNN/"
        with zipfile.ZipFile(HeaderArchive()) as source:
            files = {name[len(prefix):]: source.read(name) for name in source.namelist()
                     if name.startswith(prefix) and name.endswith(".h")}
    manifest = "".join(f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files))
    check(dest, manifest.encode(), "553f0291f36c1b57ae4229e1ce05ab9d395b904b589de90a1655facde814b112")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            tree = Path(tmp) / "QNN"
            install({tree / name: data for name, data in files.items()})
            tree.rename(dest)
    print(f"Verified {len(files)} SDK headers in {dest}")


def fetch(path, url, size, digest):
    if path.exists():
        return check(path, path.read_bytes(), digest)
    with urllib.request.urlopen(url, timeout=30) as src:
        if not src.geturl().startswith("https://"):
            raise SystemExit(f"Insecure redirect downloading {path.name}")
        data = check(path.name, src.read(size + 1), digest)
    install({path: data})
    return data


def prepare_model():
    path = VENDOR / "assets/npu" / MODEL
    if path.exists():
        check(path, path.read_bytes(), NPU_ASSETS[MODEL])
        return
    archive = fetch(VENDOR / "rife-v81-standard.zip", MODEL_URL, 12519974, MODEL_ZIP_SHA256)
    with zipfile.ZipFile(BytesIO(archive)) as source:
        check("LICENSE.rife.txt", source.read("LICENSE.rife.txt"), NPU_ASSETS["LICENSE.rife.txt"])
        install({path: check(MODEL, source.read(MODEL), NPU_ASSETS[MODEL])})


def prepare():
    for name, digest in NPU_ASSETS.items():
        if name != MODEL:
            path = ROOT.parent / "assets/npu" / name
            check(path, path.read_bytes(), digest)
    headers()
    stage(VENDOR / "qnn-runtime-2.49.0.aar", VENDOR / "jni")
    prepare_model()


def stage(aar, root=ROOT):
    data = fetch(aar, URL, 67007460, AAR_SHA256)
    with zipfile.ZipFile(BytesIO(data)) as source:
        files = {root / "arm64-v8a" / name: check(name, source.read("jni/arm64-v8a/" + name), digest)
                 for name, digest in LIBS.items()}
        files[root / "QNN_NOTICE.txt"] = check(aar, source.read("NOTICE.txt"), NOTICE)
    install(files)
    print(f"Verified QNN 2.49.0 from {aar} in {root}")


def verify(path, preview=False):
    base = "base/" if path.suffix == ".aab" else ""
    expected = {base + "lib/arm64-v8a/" + name: digest for name, digest in LIBS.items()}
    expected[base + "assets/QNN_NOTICE.txt"] = NOTICE
    expected.update({base + "assets/npu/" + name: digest for name, digest in NPU_ASSETS.items()})
    with zipfile.ZipFile(path) as package:
        bridge = package.read(base + "lib/arm64-v8a/libsmoothframes.so")
        for symbol in (b"QnnInterface_getProviders", b"QnnSystemInterface_getProviders"):
            if symbol not in bridge:
                raise SystemExit(f"{path}: missing QNN provider lookup {symbol!r} in libsmoothframes.so")
        if preview:
            libs = sorted(n for n in package.namelist() if n.endswith(".so"))
            allowed = sorted("lib/arm64-v8a/" + n for n in [*LIBS, "libsmoothframes.so"])
            if libs != allowed:
                raise SystemExit(f"{path}: native libraries {libs}, expected {allowed}")
            for prefix in (b"/home/", b"/Users/", b"/data/data/"):
                if prefix in bridge:
                    raise SystemExit(f"{path}: local build path {prefix!r} in libsmoothframes.so")
        found = [n for n in package.namelist() if Path(n).name.startswith("libQnn")
                 or Path(n).name == "QNN_NOTICE.txt" or "/assets/npu/" in "/" + n]
        if sorted(found) != sorted(expected):
            raise SystemExit(f"{path}: NPU entries {found}, expected {list(expected)}")
        for name, digest in expected.items():
            check(f"{path}:{name}", package.read(name), digest)
    print(f"Verified QNN 2.49.0, RIFE model, manifest and notices in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Prepare the isolated NPU build")
    mode.add_argument("--stage", type=Path, help="Local AAR path, downloaded if absent")
    parser.add_argument("--preview", action="store_true", help="Check CI APK library list and build paths")
    parser.add_argument("packages", nargs="*", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.stage:
        stage(args.stage)
    elif not args.packages:
        parser.error("Provide --stage or at least one APK/AAB")
    for package in args.packages:
        verify(package, preview=args.preview)
