"""Image-build-only checkpoint download; SHA-256 verified before completion."""
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path("/opt/models")
ASSETS = {
    "weights/esm2_t12_35M_UR50D.pt": (
        "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t12_35M_UR50D.pt",
        "7f21e80e61d16a71735163ef555d3009afb0c98da74c48e29df08606973cc55e",
    ),
    "weights/esm2_t12_35M_UR50D-contact-regression.pt": (
        "https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t12_35M_UR50D-contact-regression.pt",
        "16641e05d830d0ce863dd152dbb8c2f3ddfa3c3ec2a66080152c8abad01d8585",
    ),
}

if __name__ == "__main__":
    for rel, (url, expected_sha256) in ASSETS.items():
        dest = ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as resp:
            dest.write_bytes(resp.read())
        if hashlib.sha256(dest.read_bytes()).hexdigest() != expected_sha256:
            raise RuntimeError(f"Checkpoint hash mismatch: {rel}")
