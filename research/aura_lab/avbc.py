"""Ingestion and verification of the AVBC-v1 studio corpus.

The corpus is described by a JSON manifest; audio stays outside the repository.

    {"schema_version": 1, "corpus": "AVBC-v1", "takes": [
        {"id": "s01-tenor-001", "scenario": "S01", "singer_id": "T03", "license": "CC0-1.0",
         "mic_wav": "s01/tenor-001.mic.wav", "mic_sha256": "...",
         "egg_wav": "s01/tenor-001.egg.wav", "egg_sha256": "..."}]}

Every take must carry the sync markers described in aura_lab.egg_sync. Usage:
python -m aura_lab.avbc path/to/manifest.json
"""

import hashlib
import json
import sys
import wave
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from aura_lab.egg_sync import SyncReport, measure_sync

SCENARIOS = {
    "S01": "Male & Female Core Voices",
    "S02": "Vocal Registers",
    "S03": "Falsetto & Whistle Register",
    "S04": "Natural & Operatic Vibrato",
    "S05": "Glissandi & Vocal Slides",
    "S06": "Fast Melisma & Note Transitions",
    "S07": "Stage & Studio Background Bleed",
    "S08": "Breaths, Aspirations & Sibilants",
    "S09": "Distorted, Gritty & Vocal-Fry Takes",
    "S10": "Extreme Pitch Deviations",
    "S11": "Cross-Genre Production Styles",
}
PERMITTED_LICENSES = frozenset({"CC0-1.0", "CC-BY-4.0", "LicenseRef-AURA-Commissioned"})
SAMPLE_RATE_HZ = 96000
SAMPLE_WIDTH_BYTES = 3
SYNC_TOLERANCE_SAMPLES = 1.0


class CorpusError(ValueError):
    """The manifest or an audio file violates the corpus contract."""


@dataclass(frozen=True)
class Take:
    id: str
    scenario: str
    singer_id: str
    license: str
    mic_wav: str
    mic_sha256: str
    egg_wav: str
    egg_sha256: str


def _parse_take(entry: object, index: int) -> Take:
    if not isinstance(entry, dict):
        raise CorpusError(f"take {index}: expected an object")
    expected = {field.name: field.type for field in fields(Take)}
    if entry.keys() != expected.keys():
        raise CorpusError(f"take {index}: fields must be exactly {sorted(expected)}")
    for name, kind in expected.items():
        if type(entry[name]) is not kind:
            raise CorpusError(f"take {index}: {name} has the wrong type")
    take = Take(**entry)
    if take.scenario not in SCENARIOS:
        raise CorpusError(f"{take.id}: unknown scenario {take.scenario}")
    if take.license not in PERMITTED_LICENSES:
        raise CorpusError(f"{take.id}: license {take.license} is not permitted (ADR-004)")
    return take


def load_manifest(path: Path) -> list[Take]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != 1
        or document.get("corpus") != "AVBC-v1"
        or not isinstance(document.get("takes"), list)
    ):
        raise CorpusError("not an AVBC-v1 manifest of schema version 1")
    takes = [_parse_take(entry, index) for index, entry in enumerate(document["takes"])]
    if len({take.id for take in takes}) != len(takes):
        raise CorpusError("take ids must be unique")
    return takes


def missing_scenarios(takes: list[Take]) -> list[str]:
    return sorted(SCENARIOS.keys() - {take.scenario for take in takes})


def read_track(root: Path, relative: str, expected_sha256: str) -> NDArray[np.float64]:
    """Reads a 96 kHz / 24-bit mono WAV file after checking its location and hash."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise CorpusError(f"{relative}: path leaves the corpus directory")
    if not path.is_file():
        raise CorpusError(f"{relative}: file not found")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256.lower():
            raise CorpusError(f"{relative}: SHA-256 mismatch")
    with wave.open(str(path), "rb") as audio:
        layout = (audio.getframerate(), audio.getsampwidth(), audio.getnchannels())
        if layout != (SAMPLE_RATE_HZ, SAMPLE_WIDTH_BYTES, 1):
            raise CorpusError(f"{relative}: expected 96 kHz / 24-bit mono, found {layout}")
        raw = np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.uint8)
    # Place each 24-bit word in the upper bytes of an int32, which also extends its sign.
    words = np.zeros((raw.size // SAMPLE_WIDTH_BYTES, 4), dtype=np.uint8)
    words[:, 1:] = raw.reshape(-1, SAMPLE_WIDTH_BYTES)
    return words.view("<i4")[:, 0].astype(np.float64) / 2.0**31


def verify_take(root: Path, take: Take) -> SyncReport:
    """Checks files, format and EGG-to-microphone alignment of one take."""
    mic = read_track(root, take.mic_wav, take.mic_sha256)
    egg = read_track(root, take.egg_wav, take.egg_sha256)
    if mic.size != egg.size:
        raise CorpusError(f"{take.id}: tracks differ in length ({mic.size} and {egg.size})")
    try:
        sync = measure_sync(mic, egg, SAMPLE_RATE_HZ)
    except ValueError as error:
        raise CorpusError(f"{take.id}: {error}") from error
    if sync.worst_lag_samples > SYNC_TOLERANCE_SAMPLES:
        raise CorpusError(
            f"{take.id}: microphone lag is {sync.start_lag_samples:+.2f} samples at the start and "
            f"{sync.end_lag_samples:+.2f} at the end (limit {SYNC_TOLERANCE_SAMPLES})"
        )
    return sync


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        print("usage: python -m aura_lab.avbc MANIFEST", file=sys.stderr)
        return 2
    manifest = Path(arguments[0])
    failures = 0
    try:
        takes = load_manifest(manifest)
    except (CorpusError, json.JSONDecodeError, OSError) as error:
        print(f"FAIL {manifest}: {error}")
        return 1
    for take in takes:
        try:
            sync = verify_take(manifest.parent, take)
            print(
                f"ok   {take.id}: lag {sync.start_lag_samples:+.2f} samples, "
                f"drift {sync.drift_samples:+.2f}"
            )
        except (CorpusError, wave.Error, OSError) as error:
            print(f"FAIL {error}")
            failures += 1
    missing = missing_scenarios(takes)
    if missing:
        print(f"FAIL no takes for {', '.join(missing)}")
    return 1 if failures or missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
