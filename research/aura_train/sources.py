"""The approved training data (2026-12-20), its licences, and a resumable verified download.

Only CC0 and CC-BY 4.0 material may enter. FSD50K mixes licences per clip: its CC-BY clips are
version 3.0, so prepare.py keeps nothing but the CC0 ones.
"""

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ALLOWED_LICENCES = frozenset({"CC0-1.0", "CC-BY-4.0"})
_CHUNK = 1 << 20
_RETRIES = 50


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int
    md5: str


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    authors: str
    record: int  # Zenodo record number
    licence: str  # SPDX, of the part that is used
    use: str
    files: tuple[RemoteFile, ...]

    @property
    def doi(self) -> str:
        return f"10.5281/zenodo.{self.record}"

    def url(self, file: RemoteFile) -> str:
        name = urllib.parse.quote(file.name)
        return f"https://zenodo.org/api/records/{self.record}/files/{name}/content"


SOURCES = (
    Source(
        "vocalset",
        "VocalSet: A Singing Voice Dataset",
        "Julia Wilkins, Prem Seetharaman, Alison Wahl, Bryan Pardo",
        1442513,
        "CC-BY-4.0",
        "singing voices",
        (RemoteFile("VocalSet11.zip", 2077243579, "0c09396242f946e7111ad7d8fc649b81"),),
    ),
    Source(
        "annotated_vocalset",
        "Annotated-VocalSet: A Singing Voice Dataset",
        "Behnam Faghih, Joseph Timoney",
        7061507,
        "CC-BY-4.0",
        "pitch annotations",
        (RemoteFile("Annotated VocalSet.zip", 411531853, "f4324592f5edebcb9e572c01531ac63b"),),
    ),
    Source(
        "waivops",
        "WaivOps HH-LFBB: Open Audio Resources for Machine Learning in Music",
        "Patchbanks",
        7523435,
        "CC-BY-4.0",
        "drum bleed",
        (
            RemoteFile(
                "hh_lfbb_lps_mid_001-009.tar.gz", 7081175951, "6790db5d32a851a067a943cb5afb8716"
            ),
        ),
    ),
    Source(
        "rsoanu",
        "RSoANU: RIR Dataset",
        "Grace Chesworth, Amy Bastine, Thushara Abhayapala",
        10720345,
        "CC-BY-4.0",
        "studio acoustics",
        (
            RemoteFile(
                "RSoANU_RIRs_Bformat_RodeNTSF1.zip", 3127340019, "f7beb63bf995a538022b97063ee65560"
            ),
        ),
    ),
    Source(
        "arvedi",
        "The Sound of the Violin's Home: A Higher-Order Room Impulse Response Dataset of the "
        "Arvedi Auditorium in Cremona",
        "Federico Miotello, Gioele Greco, Paolo Ostan, Francesca Del Gaudio, Luca Comanducci, "
        "Raffaele Malvermi, Mirco Pezzoli, Fabio Antonacci",
        20098848,
        "CC-BY-4.0",
        "hall acoustics",
        (
            RemoteFile(
                "arvedi_auditorium_dataset.zip", 903979414, "35b50f8e1b173f9a436a481032c45705"
            ),
        ),
    ),
    Source(
        "fsd50k",
        "FSD50K (evaluation set, CC0 clips only)",
        "Eduardo Fonseca, Xavier Favory, Jordi Pons, Frederic Font, Xavier Serra",
        4060432,
        "CC0-1.0",
        "acoustic drum, guitar and crowd bleed",
        (
            RemoteFile("FSD50K.metadata.zip", 6700838, "b9ea0c829a411c1d42adb9da539ed237"),
            RemoteFile("FSD50K.ground_truth.zip", 334701, "ca27382c195e37d2269c4c866dd73485"),
            RemoteFile("FSD50K.eval_audio.z01", 3221225472, "3090670eaeecc013ca1ff84fe4442aeb"),
            RemoteFile("FSD50K.eval_audio.zip", 3037675767, "6fa47636c3a3ad5c7dfeba99f2637982"),
        ),
    ),
)


def total_bytes() -> int:
    return sum(file.size for source in SOURCES for file in source.files)


def _digest(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _fetch(url: str, partial: Path, size: int) -> None:
    """Appends to `partial` until it holds `size` bytes, resuming after dropped connections."""
    failures = 0
    while (done := partial.stat().st_size if partial.exists() else 0) < size:
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                resumed = response.status == 206
                shown = time.monotonic()
                with partial.open("ab" if resumed else "wb") as stream:
                    while chunk := response.read(_CHUNK):
                        stream.write(chunk)
                        if time.monotonic() - shown > 10.0:
                            shown = time.monotonic()
                            print(f"    {100 * stream.tell() / size:5.1f} %", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            print(f"    {error}; resuming", flush=True)
        progressed = partial.exists() and partial.stat().st_size > done
        failures = 0 if progressed else failures + 1
        if failures >= _RETRIES:
            raise RuntimeError(f"{url} keeps failing; run the command again later")
        if failures:
            time.sleep(min(60, 2**failures))


def download(raw_dir: Path) -> None:
    """Fetches what is missing, checks it against the published MD5 and records its SHA-256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    record_path = raw_dir / "checksums.json"
    recorded: dict[str, str] = (
        json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    )
    for source in SOURCES:
        if source.licence not in ALLOWED_LICENCES:
            raise RuntimeError(f"{source.key}: licence {source.licence} is not approved")
        for file in source.files:
            path = raw_dir / file.name
            if path.exists() and file.name in recorded:
                print(f"  {file.name}: already verified", flush=True)
                continue
            if not path.exists():
                partial = path.with_name(path.name + ".part")
                print(f"  {file.name}: {file.size / 1e9:.2f} GB", flush=True)
                _fetch(source.url(file), partial, file.size)
                partial.replace(path)
            md5, sha256 = _digest(path)
            if md5 != file.md5:
                path.unlink()
                raise RuntimeError(f"{file.name}: wrong checksum, deleted; run download again")
            recorded[file.name] = sha256
            record_path.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")


def checksums(raw_dir: Path) -> dict[str, str]:
    path = raw_dir / "checksums.json"
    if not path.exists():
        raise RuntimeError("no checksums.json: run the download step first")
    recorded: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
    return recorded
