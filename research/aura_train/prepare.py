"""Turns the raw archives and the LF synthesizer into the training cache."""

import csv
import io
import itertools
import json
import tarfile
import zipfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import aura_py
import numpy as np
import soundfile
from numpy.typing import NDArray
from scipy.signal import resample_poly

from aura_train import corpus
from aura_train.corpus import LABEL_HOP, Clip, to_pcm
from aura_train.split_zip import SplitZip

RATE_HZ = 16000
SYNTH_RATE_HZ = 192000  # The synthesizer aliases audibly at 48 kHz

# Whole singers, drum packs, loudspeaker positions and clips are held out, never parts of them.
HELD_OUT_SINGERS = frozenset({"f2", "f8", "m4", "m11"})
HELD_OUT_DRUM_PACK = "mid_009"
HELD_OUT_RIR_SOURCES = ("rir-S4-", "Source3/")

DRUM_LABELS = frozenset(
    [
        "Drum",
        "Drum_kit",
        "Snare_drum",
        "Bass_drum",
        "Hi-hat",
        "Cymbal",
        "Crash_cymbal",
        "Percussion",
        "Tabla",
    ]
)
OTHER_LABELS = frozenset(
    [
        "Guitar",
        "Acoustic_guitar",
        "Electric_guitar",
        "Bass_guitar",
        "Piano",
        "Crowd",
        "Cheering",
        "Applause",
        "Clapping",
    ]
)
# A second voice is not bleed that the models should learn to ignore.
VOICE_LABELS = frozenset(
    [
        "Human_voice",
        "Speech",
        "Singing",
        "Male_singing",
        "Female_singing",
        "Chatter",
        "Conversation",
        "Male_speech_and_man_speaking",
        "Female_speech_and_woman_speaking",
        "Child_speech_and_kid_speaking",
    ]
)

VOWELS_HZ = np.array(
    [
        [700.0, 1220.0, 2600.0, 3500.0],
        [530.0, 1840.0, 2480.0, 3500.0],
        [290.0, 2250.0, 3000.0, 3600.0],
        [500.0, 900.0, 2500.0, 3400.0],
        [320.0, 800.0, 2400.0, 3400.0],
    ]
)


def to_sidechain(audio: NDArray[np.float32], rate_hz: int) -> NDArray[np.float32]:
    """Mono mix through the production decimator."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if rate_hz not in (44100, 48000, 88200, 96000, 176400, 192000):
        mono = resample_poly(mono, 48000, rate_hz)
        rate_hz = 48000
    contiguous = np.ascontiguousarray(mono, dtype=np.float32)
    return np.array(aura_py.SidechainDecimator(float(rate_hz)).process(contiguous))


def _read_wav(data: bytes) -> tuple[NDArray[np.float32], int]:
    audio, rate_hz = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio, int(rate_hz)


@lru_cache(maxsize=4)
def _zip(path: Path) -> zipfile.ZipFile:
    return zipfile.ZipFile(path)  # One handle per worker process


# --- Real singing -------------------------------------------------------------------------------


def _annotation(data: bytes) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rows = [line.split(",")[:2] for line in data.decode("utf-8", "replace").splitlines()[1:]]
    values = np.array([[float(a), float(b)] for a, b in rows if a.strip() and b.strip()])
    return values[:, 0], values[:, 1]


def label_voice(
    audio: NDArray[np.float32], times: NDArray[np.float64], published_f0: NDArray[np.float64]
) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
    """Labels from our detector on the clean take, kept only where the published curve agrees."""
    hops = audio.size // LABEL_HOP
    grid = np.arange(hops) * LABEL_HOP / RATE_HZ

    tracked, delay = aura_py.track_pitch(audio, aura_py.LatencyProfile.LiveDeepBass)
    described = (np.arange(tracked.size) + 1) * 8 / RATE_HZ - delay
    voiced = tracked > 0.0
    ours = np.zeros(hops)
    if np.any(voiced):
        order = np.argsort(described[voiced])
        ours = _nearest(described[voiced][order], tracked[voiced][order], grid, 0.004)
    spacing = float(np.median(np.diff(times)))
    theirs = _nearest(times, published_f0, grid, 0.6 * spacing)

    both = (ours > 0.0) & (theirs > 0.0)
    distance = np.full(hops, np.inf)
    distance[both] = np.abs(1200.0 * np.log2(ours[both] / theirs[both]))
    f0_hz = np.full(hops, -1.0, dtype=np.float32)
    # The published curves are coarse (12 ms or 23 ms), so steep vibrato needs some room.
    f0_hz[distance < 100.0] = ours[distance < 100.0]
    f0_hz[(ours == 0.0) & (theirs == 0.0)] = 0.0

    level = np.sqrt(np.mean(audio[: hops * LABEL_HOP].reshape(hops, LABEL_HOP) ** 2, axis=1))
    is_silent = level < 10.0 ** (-50.0 / 20.0) * float(np.max(level, initial=0.0))
    classes = np.full(hops, corpus.UNKNOWN, dtype=np.int8)
    classes[f0_hz > 0.0] = corpus.MODAL
    classes[f0_hz == 0.0] = corpus.UNVOICED
    classes[(f0_hz == 0.0) & is_silent] = corpus.SILENCE
    return f0_hz, classes


def _nearest(
    times: NDArray[np.float64],
    values: NDArray[np.float64],
    grid: NDArray[np.float64],
    max_distance: float,
) -> NDArray[np.float64]:
    right = np.clip(np.searchsorted(times, grid), 1, max(times.size - 1, 1))
    if times.size < 2:
        return np.zeros_like(grid)
    index = np.where(grid - times[right - 1] < times[right] - grid, right - 1, right)
    return np.where(np.abs(times[index] - grid) <= max_distance, values[index], 0.0)


def _voice_clip(job: tuple[Path, str, Path, str]) -> Clip:
    voices, member, annotations, curve = job
    audio = to_sidechain(*_read_wav(_zip(voices).read(member)))
    f0_hz, classes = label_voice(audio, *_annotation(_zip(annotations).read(curve)))
    singer = member.rsplit("/", 1)[1].split("_")[0].lower()
    return Clip(to_pcm(audio), corpus.REAL_VOICE, singer in HELD_OUT_SINGERS, f0_hz, classes)


def _voice_jobs(raw_dir: Path) -> list[tuple[Path, str, Path, str]]:
    voices = raw_dir / "VocalSet11.zip"
    annotations = raw_dir / "Annotated VocalSet.zip"
    with zipfile.ZipFile(annotations) as archive:
        # "raw 1" to "raw 4" hold the same curves.
        curves = {
            Path(name).stem.lower(): name
            for name in archive.namelist()
            if "/raw 1/csv/" in name and name.endswith(".csv")
        }
    with zipfile.ZipFile(voices) as archive:
        members = sorted(
            name
            for name in archive.namelist()
            if name.startswith("FULL/") and name.lower().endswith(".wav")
        )
    jobs = [
        (voices, member, annotations, curves[Path(member).stem.lower()])
        for member in members
        if Path(member).stem.lower() in curves and not Path(member).name.startswith("._")
    ]
    print(f"  VocalSet: {len(jobs)} of {len(members)} takes have a published curve", flush=True)
    return jobs


# --- Synthetic singing --------------------------------------------------------------------------


def _random_segment(rng: np.random.Generator) -> tuple[aura_py.LfVocalSpec, int]:
    spec = aura_py.LfVocalSpec()
    spec.sample_rate_hz = float(SYNTH_RATE_HZ)
    spec.duration_sec = float(rng.uniform(0.25, 1.2))
    tract = rng.uniform(0.85, 1.2)
    first, last = VOWELS_HZ[rng.integers(len(VOWELS_HZ), size=2)] * tract
    spec.formant_start_hz = first.tolist()
    spec.formant_end_hz = last.tolist()
    spec.rd = float(rng.uniform(0.6, 2.5))
    spec.seed = int(rng.integers(1, 2**31))
    kind = rng.choice([corpus.MODAL, corpus.FRY, corpus.UNVOICED], p=[0.72, 0.16, 0.12])
    if kind == corpus.FRY:
        spec.f0_hz = float(np.exp(rng.uniform(np.log(95.0), np.log(200.0))))
        spec.period_doubling = float(rng.uniform(0.08, 0.25))
        spec.amplitude_alternation = float(rng.uniform(0.1, 0.5))
        spec.aspiration_level = float(rng.uniform(0.0, 0.01))
    elif kind == corpus.MODAL:
        spec.f0_hz = float(np.exp(rng.uniform(np.log(60.0), np.log(1300.0))))
        spec.aspiration_level = float(rng.choice([0.0, rng.uniform(0.0, 0.03)]))
        if rng.random() < 0.5:
            spec.vibrato_rate_hz = float(rng.uniform(4.5, 7.0))
            spec.vibrato_depth_cents = float(rng.uniform(20.0, 150.0))
        elif rng.random() < 0.4:
            spec.glide_st_per_sec = float(rng.uniform(-12.0, 12.0))
    else:
        spec.voicing_level = 0.0
        spec.aspiration_level = float(rng.uniform(0.1, 0.3))
    return spec, int(kind)


def synthetic_clip(job: tuple[int, int, bool]) -> Clip:
    """A few sung, creaky or breathed segments with pauses. The labels are exact."""
    seed, index, is_held_out = job
    rng = np.random.default_rng([seed, index])
    audio: list[NDArray[np.float32]] = []
    f0_hz: list[NDArray[np.float64]] = []
    classes: list[NDArray[np.int8]] = []
    for _ in range(int(rng.integers(2, 5))):
        spec, kind = _random_segment(rng)
        vocal = aura_py.synthesize_lf_vocal(spec)
        sound = np.array(vocal.audio) * float(rng.uniform(0.3, 1.0))
        fade = np.linspace(0.0, 1.0, SYNTH_RATE_HZ // 200, dtype=np.float32)
        sound[: fade.size] *= fade
        sound[-fade.size :] *= fade[::-1]
        pause = int(rng.choice([0.0, rng.uniform(0.02, 0.4)]) * SYNTH_RATE_HZ)
        audio += [sound, np.zeros(pause, np.float32)]
        f0_hz += [np.array(vocal.f0_hz), np.zeros(pause)]
        classes += [np.full(sound.size, kind, np.int8), np.zeros(pause, np.int8)]
    sidechain = to_sidechain(np.concatenate(audio), SYNTH_RATE_HZ)
    pcm = to_pcm(sidechain)
    at = np.arange(pcm.size // LABEL_HOP) * LABEL_HOP * (SYNTH_RATE_HZ // RATE_HZ)
    return Clip(
        pcm,
        corpus.SYNTHETIC_VOICE,
        is_held_out,
        np.concatenate(f0_hz)[at].astype(np.float32),
        np.concatenate(classes)[at],
    )


# --- Bleed and rooms ----------------------------------------------------------------------------


def _bleed_clip(job: tuple[bytes, int, bool]) -> Clip:
    data, group, is_held_out = job
    return Clip(to_pcm(to_sidechain(*_read_wav(data))), group, is_held_out)


def _drum_jobs(raw_dir: Path, limit: int | None) -> Iterator[tuple[bytes, int, bool]]:
    path = raw_dir / "hh_lfbb_lps_mid_001-009.tar.gz"
    count = 0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not name.endswith(".wav") or name.startswith("._"):
                continue
            stream = archive.extractfile(member)
            if stream is None:
                continue
            yield stream.read(), corpus.DRUMS, HELD_OUT_DRUM_PACK in name
            count += 1
            if limit is not None and count >= limit:
                return


def cc0_bleed_clips(raw_dir: Path) -> list[tuple[str, int]]:
    """(clip id, bleed group) of the usable FSD50K clips. Everything that is not CC0 is dropped."""
    with zipfile.ZipFile(raw_dir / "FSD50K.metadata.zip") as archive:
        info = json.loads(archive.read("FSD50K.metadata/eval_clips_info_FSD50K.json"))
    with zipfile.ZipFile(raw_dir / "FSD50K.ground_truth.zip") as archive:
        table = archive.read("FSD50K.ground_truth/eval.csv").decode()
    chosen = []
    for row in csv.DictReader(io.StringIO(table)):
        labels = set(row["labels"].split(","))
        is_cc0 = "//creativecommons.org/publicdomain/zero/1.0/" in info[row["fname"]]["license"]
        if not is_cc0 or labels & VOICE_LABELS:
            continue
        if labels & DRUM_LABELS:
            chosen.append((row["fname"], corpus.DRUMS))
        elif labels & OTHER_LABELS:
            chosen.append((row["fname"], corpus.OTHER_BLEED))
    return sorted(chosen)


def _fsd50k_jobs(raw_dir: Path) -> Iterator[tuple[bytes, int, bool]]:
    parts = [raw_dir / "FSD50K.eval_audio.z01", raw_dir / "FSD50K.eval_audio.zip"]
    if not all(part.exists() for part in parts):
        print("  FSD50K audio not found: skipped", flush=True)
        return
    with parts[0].open("rb") as first, parts[1].open("rb") as second:
        archive = SplitZip([first, second])
        for clip_id, group in cc0_bleed_clips(raw_dir):
            data = archive.read(f"FSD50K.eval_audio/{clip_id}.wav")
            yield data, group, int(clip_id) % 10 == 0


def _room(job: tuple[Path, str]) -> tuple[NDArray[np.float32], bool]:
    """The omnidirectional channel from the direct sound on, with unit energy."""
    path, member = job
    audio, rate_hz = _read_wav(_zip(path).read(member))
    response = to_sidechain(audio[:, :1], rate_hz)
    start = max(0, int(np.argmax(np.abs(response))) - 8)
    tail = response[start : start + corpus.RIR_SAMPLES]
    room = np.zeros(corpus.RIR_SAMPLES, np.float32)
    room[: tail.size] = tail
    room *= np.minimum(1.0, np.linspace(4.0, 0.0, room.size, dtype=np.float32))
    energy = float(np.sqrt(np.sum(room**2)))
    if energy == 0.0:
        raise ValueError(f"{member} is silent")
    return room / energy, any(source in member for source in HELD_OUT_RIR_SOURCES)


def _room_jobs(raw_dir: Path) -> list[tuple[Path, str]]:
    jobs = []
    for name in ("RSoANU_RIRs_Bformat_RodeNTSF1.zip", "arvedi_auditorium_dataset.zip"):
        with zipfile.ZipFile(raw_dir / name) as archive:
            jobs += [
                (raw_dir / name, member)
                for member in sorted(archive.namelist())
                if member.endswith(".wav") and "Outlier" not in member
            ]
    return jobs


# --- Entry point --------------------------------------------------------------------------------


def _in_order(
    pool: ProcessPoolExecutor, function: Callable[[Any], Any], jobs: Iterable[Any], title: str
) -> Iterator[Any]:
    """Like pool.map, but keeps only a few jobs in memory."""
    source = iter(jobs)
    done = 0
    while batch := list(itertools.islice(source, 64)):
        yield from pool.map(function, batch)
        done += len(batch)
        if done % 512 < 64:
            print(f"    {title}: {done}", flush=True)


def prepare(
    raw_dir: Path,
    cache_dir: Path,
    *,
    seed: int,
    synthetic_clips: int,
    workers: int,
    max_drum_loops: int | None = None,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    complete = cache_dir / "complete.json"
    complete.unlink(missing_ok=True)
    held_out_from = synthetic_clips - max(1, synthetic_clips // 20)
    synthetic = [(seed, i, i >= held_out_from) for i in range(synthetic_clips)]
    with ProcessPoolExecutor(workers) as pool:
        rooms = list(_in_order(pool, _room, _room_jobs(raw_dir), "rooms"))
        np.savez(
            cache_dir / "rooms.npz",
            responses=np.stack([room for room, _ in rooms]),
            is_held_out=np.array([held_out for _, held_out in rooms]),
        )
        voices = write_clips_chain(
            cache_dir,
            "voices",
            _in_order(pool, _voice_clip, _voice_jobs(raw_dir), "takes"),
            _in_order(pool, synthetic_clip, synthetic, "synthetic clips"),
        )
        bleed = write_clips_chain(
            cache_dir,
            "bleed",
            _in_order(pool, _bleed_clip, _drum_jobs(raw_dir, max_drum_loops), "drum loops"),
            _in_order(pool, _bleed_clip, _fsd50k_jobs(raw_dir), "FSD50K clips"),
        )
    summary = {
        "seed": seed,
        "voices": voices,
        "synthetic": synthetic_clips,
        "bleed": bleed,
        "rooms": len(rooms),
    }
    complete.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"  cache ready: {summary}", flush=True)


def write_clips_chain(directory: Path, name: str, *sources: Iterator[Clip]) -> int:
    return corpus.write_clips(directory, name, itertools.chain(*sources))
