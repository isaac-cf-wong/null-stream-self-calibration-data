"""Download the data products of the paper from Zenodo and verify them.

The archive is downloaded to ``data/``, its SHA-256 is checked, it is extracted, and the
SHA-256 of every extracted file is checked against the ``SHA256SUMS`` list in the archive.

Usage:
    python scripts/fetch_data.py                # download from Zenodo
    python scripts/fetch_data.py --archive PATH # use a local copy of the archive
"""

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "null-stream-self-calibration-data-products.tar.gz"
ARCHIVE_SHA256 = "683a428647f68d9b8725f8d0cc0ee092840efd52e33bf11e5ad97d0992517d70"
# Set to the Zenodo record ID once the record is published.
ZENODO_RECORD = None
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    partial = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as file:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(CHUNK):
            file.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{done / total:6.1%} of {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(file=sys.stderr)
    partial.replace(destination)


def verify_tree(root: Path) -> None:
    lines = (root / "SHA256SUMS").read_text().splitlines()
    failed = []
    for line in lines:
        expected, name = line.split(maxsplit=1)
        if sha256(root / name) != expected:
            failed.append(name)
    if failed:
        sys.exit(f"checksum mismatch for {len(failed)} file(s): {', '.join(failed)}")
    print(f"verified {len(lines)} files in {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, help="Use this local copy of the archive instead of downloading it.")
    parser.add_argument("--data-dir", type=Path, default=REPO / "data", help="Directory to extract into.")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = args.data_dir / ARCHIVE_NAME
    if args.archive is not None:
        shutil.copyfile(args.archive, archive)
    elif not archive.exists():
        if ZENODO_RECORD is None:
            sys.exit("the Zenodo record is not published yet: pass --archive with a local copy")
        download(f"https://zenodo.org/records/{ZENODO_RECORD}/files/{ARCHIVE_NAME}?download=1", archive)

    if sha256(archive) != ARCHIVE_SHA256:
        sys.exit(f"{archive} does not have the expected SHA-256; delete it and download it again")
    print(f"verified {archive.name}")

    with tarfile.open(archive) as tar:
        tar.extractall(args.data_dir, filter="data")
    verify_tree(args.data_dir / ARCHIVE_NAME.removesuffix(".tar.gz"))


if __name__ == "__main__":
    main()
