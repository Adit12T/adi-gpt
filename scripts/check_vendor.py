"""Fails if a vendored front-end file differs from the official release recorded in static/vendor/VENDOR.md.

    python scripts/check_vendor.py
"""
import hashlib
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "static" / "vendor"
EXPECTED = {
    "marked.umd.js": "bb95d4c15f1289f78486eaacebf3bb18688475ed58a040ef762ed49337090542",
    "purify.min.js": "8053ee2a6a09f9d50f7fcd6fb7f07072f52c7f3fa9aa12147cab4feaf65ee970",
    "highlight.min.js": "8ab71eb09c51f501e5e25157d9cff100e46cc29bcbfc744d0b746d451fca7f53",
    "github-dark.min.css": "9f208d022102b1d0c7aebfecd8e42ca7997d5de636649d2b31ea63093d809019",
}


def main() -> int:
    bad = []
    for name, digest in EXPECTED.items():
        path = VENDOR / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        if actual != digest:
            bad.append(f"{name}: expected {digest[:16]}..., got {actual[:16]}")
    print("\n".join(bad) if bad else f"{len(EXPECTED)} vendored files match their official releases")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
