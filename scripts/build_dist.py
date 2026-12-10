#!/usr/bin/env python3
"""Deterministic wheel & sdist builder with normalized SOURCE_DATE_EPOCH timestamps."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_wheel(wheel_path: Path, epoch: int) -> None:
    """Rewrite a .whl ZIP archive with sorted entries and fixed timestamps/permissions."""
    gm = time.gmtime(epoch)
    fixed_dt = (max(1980, gm.tm_year), gm.tm_mon, gm.tm_mday, gm.tm_hour, gm.tm_min, gm.tm_sec)
    tmp_path = wheel_path.with_suffix(".whl.repro")
    with zipfile.ZipFile(wheel_path, "r") as zin, zipfile.ZipFile(
        tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zout:
        for name in sorted(zin.namelist()):
            data = zin.read(name)
            zi = zipfile.ZipInfo(filename=name, date_time=fixed_dt)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zi.create_system = 3  # Unix
            zout.writestr(zi, data)
    shutil.move(str(tmp_path), str(wheel_path))


def _build_deterministic_sdist(out_dir: Path, version: str, epoch: int) -> Path:
    """Create a bit-for-bit reproducible source tarball of tracked/package files."""
    name = f"continuum_eval-{version}"
    tar_path = out_dir / f"{name}.tar.gz"

    include_files: list[Path] = []
    for rel in [
        "pyproject.toml",
        "README.md",
        "LICENSE",
        ".python-version",
        "requirements-dev.txt",
        "requirements-mlx.txt",
        "requirements-inkling.txt",
    ]:
        p = ROOT / rel
        if p.exists():
            include_files.append(p)

    for folder in ["src", "tests", "docs", "scripts", "examples"]:
        base = ROOT / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                include_files.append(p)

    # Deduplicate and sort deterministically by POSIX relative path.
    unique_sorted = sorted(
        {p.resolve() for p in include_files},
        key=lambda p: p.relative_to(ROOT.resolve()).as_posix(),
    )

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for fpath in unique_sorted:
            rel_posix = fpath.relative_to(ROOT.resolve()).as_posix()
            data = fpath.read_bytes()
            ti = tarfile.TarInfo(name=f"{name}/{rel_posix}")
            ti.size = len(data)
            ti.mtime = epoch
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            ti.mode = 0o755 if fpath.suffix == ".sh" else 0o644
            tf.addfile(ti, io.BytesIO(data))

    with tar_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=epoch, compresslevel=9) as gz:
            gz.write(buf.getvalue())

    return tar_path


def build_artifacts(out_dir: Path, epoch: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*"):
        if old.is_file():
            old.unlink()

    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = str(epoch)
    env["PYTHONHASHSEED"] = "0"
    env["TZ"] = "UTC"

    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            tmp,
            str(ROOT),
        ]
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        wheels = sorted(Path(tmp).glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected 1 built wheel, found {wheels}")
        dest_whl = out_dir / wheels[0].name
        shutil.copy2(wheels[0], dest_whl)
        _normalize_wheel(dest_whl, epoch)

    # Extract version from wheel filename: continuum_eval-<version>-py3-none-any.whl
    version = dest_whl.name.split("-")[1]
    sdist = _build_deterministic_sdist(out_dir, version=version, epoch=epoch)

    artifacts = sorted([dest_whl, sdist], key=lambda p: p.name)
    sums_lines = [f"{_sha256_file(p)}  {p.name}" for p in artifacts]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic wheel & sdist for continuum-eval.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--epoch",
        type=int,
        default=int(os.environ.get("SOURCE_DATE_EPOCH", "1735689600")),
    )
    args = parser.parse_args()
    artifacts = build_artifacts(args.out_dir, args.epoch)
    for p in artifacts:
        print(f"Built {p.name} ({p.stat().st_size} bytes) sha256={_sha256_file(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
