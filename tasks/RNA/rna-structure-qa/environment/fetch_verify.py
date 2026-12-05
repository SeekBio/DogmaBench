#!/usr/bin/env python3
"""Download a file and verify its SHA-256 and MD5 (build-time helper). usage: fetch_verify.py URL OUT SHA256 MD5"""
import hashlib
import sys
import time
import urllib.request

url, out, sha, md5 = sys.argv[1:5]
for attempt in range(1, 6):
    try:
        h_sha, h_md5 = hashlib.sha256(), hashlib.md5()
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) task-build"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                h_sha.update(chunk)
                h_md5.update(chunk)
        if h_sha.hexdigest() == sha and h_md5.hexdigest() == md5:
            print("verified", out, sha)
            sys.exit(0)
        print(f"attempt {attempt}: checksum mismatch ({h_sha.hexdigest()}, {h_md5.hexdigest()})", file=sys.stderr)
    except OSError as exc:
        print(f"attempt {attempt}: {exc}", file=sys.stderr)
    time.sleep(10)
sys.exit("download failed or checksum mismatch")
