"""
Downloads and verifies all 13 standard OR-Library Aircraft Landing Problem (ALP)
benchmark files (airland1.txt through airland13.txt) into the data/ directory.

Usage:
    python scripts/download_data.py
"""
from __future__ import annotations

import ssl
from pathlib import Path
import urllib.request

EXPECTED_N = {
    "airland1": 10,
    "airland2": 15,
    "airland3": 20,
    "airland4": 20,
    "airland5": 20,
    "airland6": 30,
    "airland7": 44,
    "airland8": 50,
    "airland9": 100,
    "airland10": 150,
    "airland11": 200,
    "airland12": 250,
    "airland13": 500,
}

BASE_URLS = [
    "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/{name}.txt",
    "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/{name}.txt",
]


def download_all(data_dir: str = "data") -> None:
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading OR-Library ALP instances (airland1..airland13) into '{out_dir}/'...")

    for name, expected_n in EXPECTED_N.items():
        target = out_dir / f"{name}.txt"
        if target.exists() and target.stat().st_size > 20:
            tokens = target.read_text(encoding="utf-8", errors="ignore").split()
            n_val = int(tokens[0])
            assert n_val == expected_n, f"{name}: expected N={expected_n}, got {n_val}"
            print(f"  [OK - cached]     {target} (N = {n_val})")
            continue

        downloaded = False
        for template in BASE_URLS:
            url = template.format(name=name)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                ctx = ssl.create_default_context() if url.startswith("https") else None
                with urllib.request.urlopen(req, timeout=20, context=ctx) as resp:
                    raw = resp.read()
                if len(raw) > 20 and b"<html" not in raw[:200].lower():
                    target.write_bytes(raw)
                    tokens = target.read_text(encoding="utf-8", errors="ignore").split()
                    n_val = int(tokens[0])
                    assert n_val == expected_n, f"{name}: expected N={expected_n}, got {n_val}"
                    print(f"  [OK - downloaded] {target} (N = {n_val})")
                    downloaded = True
                    break
            except Exception:
                continue

        if not downloaded:
            raise RuntimeError(f"Failed to download {name}.txt from OR-Library.")

    print("All 13 OR-Library ALP instances are ready in data/.")


if __name__ == "__main__":
    download_all("data")
