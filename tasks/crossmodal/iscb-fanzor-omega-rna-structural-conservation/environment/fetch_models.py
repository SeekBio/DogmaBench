"""Image-build-only downloads; immutable SHA-256 hashes verified before model use."""
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path("/opt/models")
ASSETS = {
    "weights/proteinmpnn_v_48_020.pt": (
        "https://raw.githubusercontent.com/dauparas/ProteinMPNN/8907e6671bfbfc92303b5f79c4b5e6ce47cdef57/vanilla_model_weights/v_48_020.pt",
        "c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd",
    ),
    "proteinmpnn/protein_mpnn_utils.py": (
        "https://raw.githubusercontent.com/dauparas/ProteinMPNN/8907e6671bfbfc92303b5f79c4b5e6ce47cdef57/protein_mpnn_utils.py",
        "74c8f9b7553422a7a0bbd705874844ee103c8926c2c96f154a87e0b824071e1b",
    ),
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
    for relative, (url, digest) in ASSETS.items():
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as response:
            path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Model hash mismatch: " + relative)
