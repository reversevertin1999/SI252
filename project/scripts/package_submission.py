"""Package the report, presentation, replay code and frozen experimental evidence."""

import hashlib
from pathlib import Path
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT = Path(__file__).resolve().parents[1]
PREFIX = "SI252_Project/"
ARCHIVE = PROJECT / "SI252_Project_Submission.zip"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if Path(sys.prefix).resolve() != (PROJECT / ".venv").resolve():
        sys.exit("Run make submission in the project directory.")

    manifest = PROJECT / "frozen_inputs.sha256"
    frozen = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        frozen[PROJECT / name] = digest

    paths = set(frozen)
    for name in (
        ".gitignore", "Makefile", "README.md", "pyproject.toml", "requirements.lock",
        "frozen_inputs.sha256", "docs/theory.tex", "report/main.tex",
        "report/SI252_Project_Report.pdf", "slides/main.tex",
        "slides/SI252_Project_Slides.pdf", "slides/speaker_notes.md",
    ):
        paths.add(PROJECT / name)
    for pattern in (
        "src/*.py", "scripts/*.py", "scripts/*.sh", "report/*.bib", "slides/*.bib",
        "slides/theme/*.sty", "slides/theme/LICENSE",
    ):
        paths.update(PROJECT.glob(pattern))

    checksums = []
    scratch = PROJECT / ".cache/phase5"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        candidate = Path(temporary) / ARCHIVE.name
        with ZipFile(candidate, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(paths):
                name = path.relative_to(PROJECT).as_posix()
                digest = sha256(path)
                if path in frozen and frozen[path] != digest:
                    sys.exit(f"Frozen input checksum mismatch: {name}")
                archive.write(path, PREFIX + name)
                checksums.append(f"{digest}  {name}\n")
            archive.writestr(PREFIX + "SHA256SUMS", "".join(checksums))

        # Read the finished archive before atomically replacing the last good package.
        with ZipFile(candidate) as archive:
            lines = archive.read(PREFIX + "SHA256SUMS").decode("utf-8").splitlines()
            for line in lines:
                expected, name = line.split("  ", 1)
                with archive.open(PREFIX + name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        sys.exit(f"Archive checksum mismatch: {name}")
        candidate.replace(ARCHIVE)
    print(f"{ARCHIVE.name}: {len(paths) + 1} entries, {ARCHIVE.stat().st_size:,} bytes")
    print(f"SHA-256  {sha256(ARCHIVE)}")


if __name__ == "__main__":
    main()
