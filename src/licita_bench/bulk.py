"""Read ChileCompra's monthly bulk tender files (Descarga Masiva, container `lic-da`)."""

import csv
import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

BLOB = "https://transparenciachc.blob.core.windows.net/lic-da/{year}-{month}.zip"
# cp1252 leaves these five bytes undefined. The files contain a few of them
# (double-encoded UTF-8 fragments), so they decode to U+FFFD and get counted.
UNDEFINED_CP1252 = frozenset(b"\x81\x8d\x8f\x90\x9d")

csv.field_size_limit(2**31 - 1)


@dataclass(frozen=True)
class Month:
    year: int
    month: int

    @classmethod
    def parse(cls, text: str) -> "Month":
        year, month = text.split("-")
        return cls(int(year), int(month))

    def __str__(self) -> str:
        return f"{self.year}-{self.month}"


def fetch(month: Month, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"lic-{month}.zip"
    if not target.exists():
        url = BLOB.format(year=month.year, month=month.month)
        part = target.with_suffix(".part")
        with urllib.request.urlopen(url) as resp, part.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        part.replace(target)
    return target


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def decode(raw: bytes) -> tuple[str, int]:
    """Decode a bulk file. Returns the text and the count of undecodable bytes."""
    bad = sum(raw.count(bytes([b])) for b in UNDEFINED_CP1252)
    return raw.decode("cp1252", errors="replace"), bad


def iter_rows(zip_path: Path) -> tuple[Iterator[dict[str, str]], int]:
    with zipfile.ZipFile(zip_path) as z:
        (name,) = z.namelist()
        text, bad = decode(z.read(name))
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=";")
    return reader, bad
