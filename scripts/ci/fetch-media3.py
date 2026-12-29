"""Restore the inherited Just Player AARs for a local development build."""
import hashlib
import json
import re
import urllib.request
from pathlib import Path


def restore(directory):
    manifest = json.loads((directory / "inherited.json").read_text(encoding="utf-8"))
    revision = manifest["revision"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise SystemExit(f"Invalid Just Player revision: {revision}")
    base = f"https://raw.githubusercontent.com/moneytoo/Player/{revision}/app/libs/"
    for name, expected in manifest["sha256"].items():
        if not re.fullmatch(r"lib-[a-z0-9-]+[.]aar", name):
            raise SystemExit(f"Invalid library name: {name}")
        path = directory / name
        existing = path.exists()
        if existing:
            data = path.read_bytes()
        else:
            print(f"Downloading {base}{name}", flush=True)
            with urllib.request.urlopen(base + name, timeout=30) as source:
                data = source.read(64 * 1024 * 1024)
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise SystemExit(f"{path}: SHA-256 {digest}, expected {expected}")
        if not existing:
            with path.open("xb") as out:
                out.write(data)
        print(f"Verified {name} {digest}")


if __name__ == "__main__":
    restore(Path(__file__).resolve().parents[2] / "app/libs")
