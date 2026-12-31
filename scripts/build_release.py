"""Generate SHA256SUMS.txt and clean Zenodo release ZIP for Glypton-Dendron-H2 v2.0.0."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP_NAME = "Glypton-Dendron-H2-2.0.0-Zenodo-Release.zip"

EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache"}
EXCLUDE_EXTS = {".pt", ".olean", ".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".zip"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files() -> list[Path]:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in EXCLUDE_EXTS:
            continue
        if rel.name in {"SHA256SUMS.txt", ZIP_NAME}:
            continue
        files.append(p)
    return files


def main() -> None:
    files = collect_files()
    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
    (ROOT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote SHA256SUMS.txt ({len(lines)} files)")

    zip_path = ROOT / ZIP_NAME
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files + [ROOT / "SHA256SUMS.txt"]:
            zf.write(p, arcname=f"glypton-dendron-h2-2.0.0/{p.relative_to(ROOT).as_posix()}")
    print(f"Built {zip_path.name} ({zip_path.stat().st_size:,d} B, sha256={sha256_file(zip_path)[:16]}...)")


if __name__ == "__main__":
    main()
