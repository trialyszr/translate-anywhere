"""Build Windows PyInstaller bundle, portable ZIP, and Inno Setup installer."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PACKAGING = ROOT / "packaging"
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
BUNDLE_DIR = DIST_DIR / "Translate Anywhere"
RELEASE_DIR = DIST_DIR / "release"

sys.path.insert(0, str(PACKAGING))
from make_icon import save_icon  # noqa: E402


def normalize_version(raw):
    value = raw.strip()
    if value.startswith(("v", "V")):
        value = value[1:]
    if not value:
        raise ValueError("Version must not be empty.")
    return value


def find_iscc():
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return Path(found)
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Inno Setup compiler (ISCC.exe) not found.")


def run(command):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True)


def build_portable_zip(version):
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RELEASE_DIR / f"Translate-Anywhere-Portable-v{version}.zip"
    root_folder = f"Translate-Anywhere-v{version}"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for file_path in sorted(BUNDLE_DIR.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(BUNDLE_DIR)
                archive.write(file_path, arcname=f"{root_folder}/{rel.as_posix()}")
    return archive_path


def write_checksums(artifacts):
    lines = []
    for artifact in sorted(artifacts, key=lambda p: p.name):
        digest = sha256(artifact.read_bytes()).hexdigest()
        lines.append(f"{digest}  {artifact.name}")
    checksums = RELEASE_DIR / "SHA256SUMS.txt"
    checksums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums


def main():
    parser = argparse.ArgumentParser(description="Build Translate Anywhere Windows release artifacts.")
    parser.add_argument("--version", default="1.0.0", help="Release version (e.g. 1.0.0 or v1.0.0).")
    parser.add_argument("--skip-installer", action="store_true", help="Skip Inno Setup installer build.")
    args = parser.parse_args()
    version = normalize_version(args.version)

    icon_path = save_icon(BUILD_DIR / "app.ico")
    print(f"Generated icon: {icon_path}", flush=True)

    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", PACKAGING / "TranslateAnywhere.spec"])

    exe_path = BUNDLE_DIR / "Translate Anywhere.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected executable not found: {exe_path}")
    run([exe_path, "--smoke-test"])

    if RELEASE_DIR.exists():
        shutil.rmtree(RELEASE_DIR)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = [build_portable_zip(version)]
    if not args.skip_installer:
        iscc = find_iscc()
        run([iscc, f"/DAppVersion={version}", PACKAGING / "installer.iss"])
        setup_exe = RELEASE_DIR / f"Translate-Anywhere-Setup-v{version}.exe"
        if not setup_exe.is_file():
            raise FileNotFoundError(f"Expected installer not found: {setup_exe}")
        artifacts.append(setup_exe)

    checksums = write_checksums(artifacts)
    print("Release artifacts:", flush=True)
    for item in (*artifacts, checksums):
        print(f"  - {item.name} ({item.stat().st_size / 1048576:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
