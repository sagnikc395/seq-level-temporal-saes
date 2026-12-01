"""Streaming hashes for datasets and activation artifacts."""

from hashlib import file_digest
from pathlib import Path


def compute_file_sha256(filepath: str | Path) -> str:
    with open(filepath, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
