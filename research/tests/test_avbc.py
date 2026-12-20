import hashlib
import json
import wave
from pathlib import Path
from typing import Any

import aura_py
import numpy as np
import pytest
from numpy.typing import NDArray

from aura_lab.avbc import SCENARIOS, CorpusError, load_manifest, main, missing_scenarios
from aura_lab.egg_sync import measure_sync

RATE = 96000


def sync_marker(count: int, centre_samples: float) -> NDArray[np.float64]:
    """Band-limited click at a possibly fractional position."""
    time_sec = (np.arange(count) - centre_samples) / RATE
    envelope = np.exp(-0.5 * (time_sec / 40.0e-6) ** 2)
    return np.asarray(envelope * np.cos(2.0 * np.pi * 9000.0 * time_sec))


def take_tracks(
    start_lag: float = 0.0, end_lag: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Microphone and EGG tracks: marker, sung note, marker, with noise and unequal levels."""
    spec = aura_py.LfVocalSpec()
    spec.duration_sec = 0.5
    vocal = aura_py.synthesize_lf_vocal(spec)
    silence = np.zeros(RATE // 4)
    voice = np.concatenate((silence, np.asarray(vocal.audio).astype(np.float64), silence))
    contact = np.concatenate((silence, np.asarray(vocal.excitation), silence))
    count = voice.size
    first, last = 0.1 * RATE, count - 0.1 * RATE
    rng = np.random.default_rng(9)
    mic = (
        voice
        + 0.5 * sync_marker(count, first + start_lag)
        + 0.5 * sync_marker(count, last + end_lag)
        + 1.0e-4 * rng.standard_normal(count)
    )
    egg = (
        0.2 * contact
        - 0.3 * sync_marker(count, first)  # Inverted input
        - 0.3 * sync_marker(count, last)
        + 1.0e-4 * rng.standard_normal(count)
    )
    return mic, egg


@pytest.mark.parametrize("lag", [-37.0, -1.0, 0.0, 0.5, 1.0, 112.25])
def test_marker_lag_is_measured_to_a_fraction_of_a_sample(lag: float) -> None:
    sync = measure_sync(*take_tracks(lag, lag), RATE)
    assert sync.start_lag_samples == pytest.approx(lag, abs=0.1)
    assert sync.end_lag_samples == pytest.approx(lag, abs=0.1)


def test_clock_drift_shows_up_between_the_markers() -> None:
    sync = measure_sync(*take_tracks(0.0, 3.0), RATE)
    assert sync.drift_samples == pytest.approx(3.0, abs=0.1)
    assert sync.worst_lag_samples == pytest.approx(3.0, abs=0.1)


def test_missing_markers_are_reported_rather_than_measured() -> None:
    mic, egg = take_tracks()
    with pytest.raises(ValueError, match="silent"):
        measure_sync(np.zeros(RATE), np.zeros(RATE), RATE)
    without_marker = egg.copy()
    without_marker[: RATE // 4] = 1.0e-4 * np.random.default_rng(2).standard_normal(RATE // 4)
    with pytest.raises(ValueError, match="no sync marker common"):
        measure_sync(mic, without_marker, RATE)
    with pytest.raises(ValueError, match="too short"):
        measure_sync(mic[:1000], egg[:1000], RATE)


def write_wav(path: Path, signal: NDArray[np.float64], rate: int = RATE) -> str:
    """Writes 24-bit mono PCM and returns the file's SHA-256."""
    scaled = np.rint(signal / np.max(np.abs(signal)) * 0.5 * 2**23).astype("<i4")
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(3)
        audio.setframerate(rate)
        audio.writeframes(scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """A complete manifest whose takes share one aligned recording."""
    mic, egg = take_tracks()
    mic_hash = write_wav(tmp_path / "mic.wav", mic)
    egg_hash = write_wav(tmp_path / "egg.wav", egg)
    takes = [
        {
            "id": f"take-{scenario}",
            "scenario": scenario,
            "singer_id": "synthetic",
            "license": "CC0-1.0",
            "mic_wav": "mic.wav",
            "mic_sha256": mic_hash,
            "egg_wav": "egg.wav",
            "egg_sha256": egg_hash,
        }
        for scenario in SCENARIOS
    ]
    return tmp_path / "manifest.json", {"schema_version": 1, "corpus": "AVBC-v1", "takes": takes}


def check(path: Path, document: dict[str, Any]) -> int:
    path.write_text(json.dumps(document), encoding="utf-8")
    return main([str(path)])


def test_complete_synchronised_corpus_passes(
    corpus: tuple[Path, dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    assert check(*corpus) == 0
    assert capsys.readouterr().out.count("ok ") == 11


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("mic_sha256", "0" * 64, "SHA-256 mismatch"),
        ("mic_wav", "../outside.wav", "leaves the corpus"),
        ("mic_wav", "absent.wav", "not found"),
        ("license", "CC-BY-NC-4.0", "not permitted"),
        ("scenario", "S12", "unknown scenario"),
        ("singer_id", 5, "wrong type"),
        ("id", "take-S02", "unique"),
    ],
)
def test_each_violation_fails_with_its_reason(
    corpus: tuple[Path, dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    field: str,
    value: object,
    message: str,
) -> None:
    path, document = corpus
    document["takes"][0][field] = value
    assert check(path, document) == 1
    assert message in capsys.readouterr().out


def test_misaligned_take_fails(
    corpus: tuple[Path, dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    path, document = corpus
    mic, _ = take_tracks(start_lag=2.0, end_lag=2.0)
    document["takes"][0]["mic_wav"] = "late.wav"
    document["takes"][0]["mic_sha256"] = write_wav(path.parent / "late.wav", mic)
    assert check(path, document) == 1
    output = capsys.readouterr().out
    assert "microphone lag is +2.0" in output
    assert output.count("ok ") == 10


def test_wrong_sample_rate_and_missing_scenarios_fail(
    corpus: tuple[Path, dict[str, Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    path, document = corpus
    mic, _ = take_tracks()
    document["takes"] = document["takes"][:1]
    document["takes"][0]["mic_sha256"] = write_wav(path.parent / "mic.wav", mic, rate=48000)
    assert check(path, document) == 1
    output = capsys.readouterr().out
    assert "96 kHz" in output
    assert "S02" in output


def test_manifest_shape_is_validated(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(CorpusError, match="schema version 1"):
        load_manifest(path)
    assert missing_scenarios([]) == sorted(SCENARIOS)
