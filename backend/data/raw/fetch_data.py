"""Download and extract the FoodGo dataset from Zenodo into backend/data/raw."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DOI_URL = "https://doi.org/10.5281/zenodo.3801643"
ARCHIVE_NAME = "foodgo-test-data.zip"
RAW_DIR = Path(__file__).resolve().parent
CHECKSUMS_FILE = RAW_DIR / "CHECKSUMS.txt"


def compute_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(checksums_path: Path = CHECKSUMS_FILE) -> dict[str, str]:
    """Parse `<sha256>  <filename>` entries from CHECKSUMS.txt."""
    if not checksums_path.exists():
        raise FileNotFoundError(f"Checksum manifest not found: {checksums_path}")

    entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(
        checksums_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line {line_no} in {checksums_path}: {raw_line!r}")
        expected_hash, filename = parts[0].lower(), parts[1].strip()
        entries[filename] = expected_hash
    return entries


def verify_checksums(
    raw_dir: Path = RAW_DIR, checksums_path: Path | None = None
) -> dict[str, str]:
    """Verify vendored or re-downloaded raw files match expected SHA-256 digests.

    Raises FileNotFoundError if a listed file is missing or ValueError on mismatch,
    preventing silent dataset drift across Zenodo re-downloads or local edits.
    """
    manifest = checksums_path if checksums_path is not None else raw_dir / "CHECKSUMS.txt"
    expected = load_checksums(manifest)
    if not expected:
        raise ValueError(f"No checksum entries found in {manifest}")

    verified: dict[str, str] = {}
    for filename, expected_hash in expected.items():
        target = raw_dir / filename
        if not target.exists():
            raise FileNotFoundError(f"Missing expected raw file: {target}")
        actual_hash = compute_sha256(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}"
            )
        verified[filename] = actual_hash
    return verified


def resolve_zenodo_file_url(doi_url: str, filename: str) -> str:
    """Resolve a Zenodo DOI URL to the direct file download URL."""
    req = urllib.request.Request(doi_url, headers={"User-Agent": "ServeBeforeSpoil/0.1"})
    with urllib.request.urlopen(req) as resp:
        final_url = resp.geturl()

    match = re.search(r"/records?/(\d+)", final_url)
    if not match:
        raise RuntimeError(f"Could not extract Zenodo record ID from resolved URL: {final_url}")

    record_id = match.group(1)
    api_url = f"https://zenodo.org/api/records/{record_id}"
    api_req = urllib.request.Request(api_url, headers={"User-Agent": "ServeBeforeSpoil/0.1"})
    with urllib.request.urlopen(api_req) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    for file_entry in record.get("files", []):
        if file_entry.get("key") == filename:
            return file_entry["links"]["self"]

    return f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"


def download_and_extract(download_url: str, dest_dir: Path) -> None:
    """Download the zip archive, extract into dest_dir, and remove any __MACOSX folder."""
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)

    try:
        req = urllib.request.Request(download_url, headers={"User-Agent": "ServeBeforeSpoil/0.1"})
        with urllib.request.urlopen(req) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        with zipfile.ZipFile(tmp_path, "r") as zf:
            zf.extractall(dest_dir)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    for macosx_dir in dest_dir.rglob("__MACOSX"):
        if macosx_dir.is_dir():
            shutil.rmtree(macosx_dir)


def print_csv_row_counts(root_dir: Path) -> None:
    """Count and print data rows (excluding header) for each CSV under root_dir."""
    csv_files = sorted(root_dir.rglob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            row_count = sum(1 for _ in csv.DictReader(f))
        rel_path = csv_path.relative_to(root_dir)
        print(f"{rel_path}: {row_count} rows")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Re-download FoodGo CSVs from Zenodo and verify SHA-256 checksums."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify vendored CSVs against CHECKSUMS.txt without downloading.",
    )
    args = parser.parse_args(argv)

    if not args.verify_only:
        print(f"Resolving {DOI_URL} ...")
        download_url = resolve_zenodo_file_url(DOI_URL, ARCHIVE_NAME)
        print(f"Downloading {ARCHIVE_NAME} from {download_url} ...")
        download_and_extract(download_url, RAW_DIR)

    verified = verify_checksums(RAW_DIR)
    print(f"Verified SHA-256 checksums for {len(verified)} files.")
    print("Row counts:")
    print_csv_row_counts(RAW_DIR)


if __name__ == "__main__":
    main()
