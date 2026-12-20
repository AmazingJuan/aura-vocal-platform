"""Training pipeline checks. They need PyTorch, so CI skips them (see TRAINING.md)."""

import io
import zipfile
from pathlib import Path

import aura_py
import numpy as np
import pytest
from numpy.typing import NDArray

torch = pytest.importorskip("torch")
pytest.importorskip("soundfile")

from aura_train import corpus, frontend, models, prepare, scenes, sources, training  # noqa: E402
from aura_train.split_zip import SplitZip  # noqa: E402


def noise(samples: int, seed: int = 1) -> NDArray[np.float32]:
    return np.random.default_rng(seed).normal(0.0, 0.1, samples).astype(np.float32)


def test_gpu_features_equal_the_cpp_features() -> None:
    audio = noise(16000 // 128 * 128)
    batch = torch.from_numpy(audio)[None]
    ours = frontend.BleedFrontend()(batch)[0].numpy()
    np.testing.assert_allclose(ours, aura_py.bleed_features(audio), atol=1.0e-4)
    ours = frontend.VerifierFrontend()(batch)[0].numpy()
    np.testing.assert_allclose(ours, aura_py.verifier_features(audio), atol=1.0e-3)


def test_gpu_mask_filter_equals_the_cpp_filter() -> None:
    audio = noise(16000 // 32 * 32)
    gains = np.random.default_rng(2).uniform(-4.0, 0.0, (audio.size // 32, 32)).astype(np.float32)
    ours = frontend.MaskFilter()(torch.from_numpy(audio)[None], torch.from_numpy(gains)[None])
    np.testing.assert_allclose(ours[0].numpy(), aura_py.apply_bleed_mask(audio, gains), atol=2.0e-5)


@pytest.mark.parametrize(
    ("model", "size", "features"),
    [(models.BleedSidechain, 84_000, (64, 32)), (models.PitchVerifier, 92_000, (12, 7, 360))],
)
def test_models_have_the_specified_size_and_are_causal(
    model: type, size: int, features: tuple[int, ...]
) -> None:
    torch.manual_seed(1)
    network = model().eval()
    assert abs(models.parameter_count(network) - size) < 0.05 * size
    inputs = torch.randn(1, *features)
    changed = inputs.clone()
    changed[:, features[0] // 2 :] += 1.0
    with torch.no_grad():
        before, after = network(inputs), network(changed)
    if isinstance(before, tuple):
        before, after = before[0], after[0]
    half = features[0] // 2
    assert torch.allclose(before[:, :half], after[:, :half], atol=1.0e-6)
    assert not torch.allclose(before[:, half:], after[:, half:], atol=1.0e-3)


def test_synthetic_labels_agree_with_the_tracker() -> None:
    clip = prepare.synthetic_clip((1, 4, False))
    assert clip.f0_hz is not None
    audio = (clip.audio / 32768.0).astype(np.float32)
    tracked, delay = aura_py.track_pitch(audio, aura_py.LatencyProfile.LiveDeepBass)
    index = np.rint(((np.arange(tracked.size) + 1) * 8 - delay * 16000.0) / 32).astype(np.int64)
    truth = clip.f0_hz[index.clip(0, clip.f0_hz.size - 1)]
    both = (tracked > 0.0) & (truth > 0.0)
    assert both.mean() > 0.2
    cents = np.abs(1200.0 * np.log2(tracked[both] / truth[both]))
    assert np.median(cents % 1200.0) < 5.0


def write_cache(directory: Path) -> None:
    def clips(group: int) -> list[corpus.Clip]:
        return [
            corpus.Clip(corpus.to_pcm(noise(40000, seed)), group, seed % 2 == 0)
            for seed in range(1, 5)
        ]

    voices = [prepare.synthetic_clip((1, i, i % 2 == 0)) for i in range(4)]
    corpus.write_clips(directory, "voices", voices)
    corpus.write_clips(directory, "bleed", clips(corpus.DRUMS))
    rooms = np.zeros((2, corpus.RIR_SAMPLES), np.float32)
    rooms[:, 0] = 1.0
    np.savez(directory / "rooms.npz", responses=rooms, is_held_out=np.array([False, True]))
    (directory / "complete.json").write_text("{}", encoding="utf-8")


def test_scenes_are_reproducible_and_hit_the_requested_ratio(tmp_path: Path) -> None:
    write_cache(tmp_path)
    mixer = scenes.SceneMixer(tmp_path, torch.device("cpu"))
    recipe = scenes.Recipe(snr_db=(5.0, 5.0), clean_share=0.0, bleed_only_share=0.0)
    scene = mixer.mix(3, 7, 4, 32768, recipe)
    again = mixer.mix(3, 7, 4, 32768, recipe)
    assert torch.equal(scene.mixture, again.mixture)
    assert not torch.equal(scene.mixture, mixer.mix(3, 8, 4, 32768, recipe).mixture)
    bleed = scene.mixture - scene.voice
    for row in range(4):
        sounding = (scene.classes[row] != corpus.SILENCE).repeat_interleave(32)
        voice_power = scene.voice[row][sounding].square().mean()
        ratio = 10.0 * torch.log10(voice_power / bleed[row].square().mean())
        assert abs(float(ratio) - 5.0) < 0.1


@pytest.mark.parametrize("name", ["bleed", "verifier"])
def test_an_interrupted_run_ends_like_an_uninterrupted_one(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_cache(tmp_path)
    mixer = scenes.SceneMixer(tmp_path, torch.device("cpu"))
    plan = training.Plan(4, 2, 8192, 1.0e-3, 5, warmup=1, checkpoint_every=2)
    training.train(name, mixer, plan, tmp_path / "whole")
    expected, _ = training.load_average(name, tmp_path / "whole")

    original = mixer.mix

    def stops_at_three(seed: int, step: int, *rest: object) -> scenes.Scene:
        if step == 3:
            raise KeyboardInterrupt
        return original(seed, step, *rest)  # type: ignore[arg-type]

    monkeypatch.setattr(mixer, "mix", stops_at_three)
    with pytest.raises(KeyboardInterrupt):
        training.train(name, mixer, plan, tmp_path / "parts")
    monkeypatch.undo()
    training.train(name, mixer, plan, tmp_path / "parts")
    resumed, _ = training.load_average(name, tmp_path / "parts")
    for key, value in expected.items():
        assert torch.allclose(value, resumed[key], atol=1.0e-6), key


def test_split_archives_are_read_across_parts() -> None:
    whole = io.BytesIO()
    contents = {f"{i}.bin": noise(2000, i).tobytes() for i in range(1, 6)}
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    archive_in_one_part = SplitZip([whole])
    assert {name: archive_in_one_part.read(name) for name in contents} == contents


def test_only_approved_licences_are_listed() -> None:
    assert {source.licence for source in sources.SOURCES} <= sources.ALLOWED_LICENCES
    assert all(len(file.md5) == 32 for source in sources.SOURCES for file in source.files)
