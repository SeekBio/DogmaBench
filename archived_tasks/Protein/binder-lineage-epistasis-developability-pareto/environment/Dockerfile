FROM python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 && pip install --no-cache-dir -r /tmp/requirements.txt && mkdir -p /app/results
COPY data /app/data

ENV MCB_MODELS_DIR=/opt/models
RUN mkdir -p /opt/models/weights && python - <<'PYCODE'
import hashlib, urllib.request
from pathlib import Path
files = {
    'models/esm2_t12_35M_UR50D.pt': '7f21e80e61d16a71735163ef555d3009afb0c98da74c48e29df08606973cc55e',
    'regression/esm2_t12_35M_UR50D-contact-regression.pt': '16641e05d830d0ce863dd152dbb8c2f3ddfa3c3ec2a66080152c8abad01d8585',
}
for source, expected in files.items():
    destination = Path('/opt/models/weights') / source.split('/')[-1]
    urllib.request.urlretrieve('https://dl.fbaipublicfiles.com/fair-esm/' + source, destination)
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == expected
PYCODE
