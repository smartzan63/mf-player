"""Fetch the pinned arm64 AV1 sources or verify the packaged decoder."""
import argparse
import hashlib
from pathlib import Path
import re
import urllib.request
import zipfile

MEDIA = "https://raw.githubusercontent.com/androidx/media/8c6678b657ede1e7883fc164ef73ed483c7796c3/libraries/decoder_av1/"
DAV1D = "https://codeload.github.com/videolan/dav1d/tar.gz/6c7bee685677fd997a431302be4fea8ea4017606"
CPU = "https://codeload.github.com/google/cpu_features/tar.gz/81d13c49649f0714dd41fb56bb246398b6584085"
HASHES = {
    "dav1d.tar.gz": "725d0ebe5bd19316aaaeee84a170b0f6f3930fc7cf53fa0c5bbe3c86ba1c2b15",
    "cpu_features.tar.gz": "744ecdadf7aba0fa9225dfd42ef21e5d45731bfe2d407bacdeb6609c9a96e934",
    "proguard-rules.txt": "ada3af8a23822906cea86a56b4a6f5cf0d577959a77323906cc6b045cce9b225",
    "java/Dav1dDecoder.java": "8e653a9d7e8faed58fd7ac51800f399fc5b7784f1f25e35a58333dcf7cb33312",
    "java/Dav1dDecoderException.java": "2822bcae1bafdcfb9f0d3ac6ff306bace7fb7694fd0e7773f37bc5088e21e62b",
    "java/Dav1dLibrary.java": "3b8fe940818f88f5a9b8b4d86116c2d3fe42e85921a6f2aa35529623435fab17",
    "java/Libdav1dVideoRenderer.java": "9661ff2437625ebd2ced8bef1cf1521ce9b792260993835d1ee42c802a809967",
    "java/package-info.java": "98e4c36aba97f2764ce410d6009ad637ac583d28fb27ec752f2bdb6789f09c59",
    "jni/cpu_info.cc": "41db66995f123ef9ef1ea72236dfd01f97d74d5f5016952d4dff7f3f77e51771",
    "jni/cpu_info.h": "bdb430e980c9bf54f6fac50beedd0d60dc072143a079681e7ebe59c482b89b9d",
    "jni/dav1d_jni.cc": "1b5256284bcf938e8bf71fd6a8b0e42409315f7e25a93d467068746973f8f62c",
}


def source_url(name):
    if name == "dav1d.tar.gz":
        return DAV1D
    if name == "cpu_features.tar.gz":
        return CPU
    if name == "proguard-rules.txt":
        return MEDIA + name
    return MEDIA + "src/main/" + name.replace("java/", "java/androidx/media3/decoder/av1/")


def prepare(root):
    for name, digest in HASHES.items():
        path = root / "src" / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(source_url(name), timeout=30) as response:
                data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest:
            raise SystemExit(f"{path}: SHA-256 {actual}, expected {digest}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        print(f"Verified {digest} {path}", flush=True)


def verify(root, package):
    prefix = "base/" if package.suffix == ".aab" else ""
    with zipfile.ZipFile(package) as z:
        for entry, src in [("lib/arm64-v8a/libdav1dJNI.so", "jni/arm64-v8a/libdav1dJNI.so"),
                           ("assets/AV1_NOTICES.txt", "AV1_NOTICES.txt")]:
            name = prefix + entry
            if z.namelist().count(name) != 1 or z.read(name) != (root / src).read_bytes():
                raise SystemExit(f"{package}: missing, duplicate or different {name}")
        code = (root / "src/jni/dav1d_jni.cc").read_text()
        names = re.findall(r'\{"(\w+)"', code.split("JNI_OnLoad(JavaVM", 1)[1])
        if not names:
            raise SystemExit("No AV1 JNI registrations found")
        names.extend(["Landroidx/media3/decoder/av1/Dav1dDecoder;",
                      "Landroidx/media3/decoder/av1/Libdav1dVideoRenderer;",
                      "releaseInputBuffer", "initForOffsetFrames", "initForYuvFrame"])
        dex = [z.read(n) for n in z.namelist() if n.endswith(".dex")]
        missing = [n for n in names if not any(n.encode() + b"\0" in d for d in dex)]
        if missing:
            raise SystemExit(f"{package}: missing AV1 DEX names {missing}")
    print(f"Verified AV1 library, JNI names and notices in {package}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("packages", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.packages:
        prepare(args.work)
    for package in args.packages:
        verify(args.work, package)
