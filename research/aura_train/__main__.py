"""python -m aura_train {check,download,prepare,train,evaluate,export,all}"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEED = 9


def _find_aura_py() -> None:
    """Uses the module from build/python unless one is already importable."""
    for folder in ("build/python/python/Release", "build/python/python"):
        path = str(REPO / folder)
        if importlib.util.find_spec("aura_py") is None:
            sys.path.insert(0, path)
            os.environ["PYTHONPATH"] = os.pathsep.join(
                filter(None, [path, os.environ.get("PYTHONPATH")])
            )  # For the worker processes
            importlib.invalidate_caches()
            if importlib.util.find_spec("aura_py") is None:
                sys.path.remove(path)
    if importlib.util.find_spec("aura_py") is None:
        sys.exit("aura_py is not built; see step 2 of research/TRAINING.md")


def _commit() -> str:
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    is_modified = bool(git("status", "--porcelain", "--untracked-files=no"))
    return git("rev-parse", "HEAD") + ("-modified" if is_modified else "")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aura_train", description=__doc__)
    steps = ("check", "download", "prepare", "train", "evaluate", "export", "all")
    parser.add_argument("step", choices=steps)
    parser.add_argument("--data", type=Path, default=REPO / "corpus", help="data and checkpoints")
    parser.add_argument("--device", default="cuda", help="cuda (default) or cpu")
    parser.add_argument("--model", choices=("bleed", "verifier"), help="train only this one")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--smoke", action="store_true", help="tiny run that tests the pipeline")
    options = parser.parse_args()

    _find_aura_py()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from aura_train import evaluation, export, prepare, sources, training
    from aura_train.scenes import SceneMixer

    torch.use_deterministic_algorithms(True, warn_only=True)
    raw_dir = options.data / "raw"
    name = "smoke" if options.smoke else "full"
    cache_dir = options.data / f"cache-{name}"
    run_dir = options.data / f"runs-{name}"
    options.data.mkdir(parents=True, exist_ok=True)

    def runs(step: str) -> bool:
        return options.step in (step, "all")

    uses_device = any(runs(step) for step in ("check", "train", "evaluate"))
    if uses_device and options.device == "cuda" and not torch.cuda.is_available():
        sys.exit(f"PyTorch {torch.__version__} sees no CUDA GPU; see step 1 of TRAINING.md")
    if runs("check"):
        if options.device == "cuda":
            gpu = torch.cuda.get_device_properties(0)
            print(f"GPU: {gpu.name}, {gpu.total_memory / 1e9:.1f} GB", flush=True)
        free = shutil.disk_usage(options.data).free
        print(f"PyTorch {torch.__version__}, {free / 1e9:.0f} GB free in {options.data}")
        present = sum(
            (raw_dir / file.name).stat().st_size
            for source in sources.SOURCES
            for file in source.files
            if (raw_dir / file.name).exists()
        )
        needed = sources.total_bytes() - present + 8_000_000_000
        if not options.smoke and free < needed:
            sys.exit(f"{needed / 1e9:.0f} GB of free space are needed")
    if runs("download"):
        print(f"Downloading {sources.total_bytes() / 1e9:.1f} GB", flush=True)
        sources.download(raw_dir)
    if options.step == "prepare" or (
        options.step == "all" and not (cache_dir / "complete.json").exists()
    ):
        print("Preparing the cache", flush=True)
        prepare.prepare(
            raw_dir,
            cache_dir,
            seed=SEED,
            synthetic_clips=60 if options.smoke else 3000,
            workers=options.workers,
            max_drum_loops=40 if options.smoke else None,
        )
    if runs("train") or runs("evaluate"):
        mixer = SceneMixer(cache_dir, torch.device(options.device))
        if runs("train"):
            small = options.smoke
            plans = {
                "bleed": training.Plan(
                    steps=300 if small else 40_000,
                    batch=8 if small else 48,
                    samples=32768,
                    learning_rate=1.0e-3,
                    seed=SEED,
                    warmup=50 if small else 500,
                    checkpoint_every=100 if small else 1000,
                ),
                "verifier": training.Plan(
                    steps=300 if small else 40_000,
                    batch=8 if small else 32,
                    samples=32768,
                    learning_rate=1.0e-3,
                    seed=SEED + 1,
                    warmup=50 if small else 500,
                    checkpoint_every=100 if small else 1000,
                ),
            }
            for model, plan in plans.items():
                if options.model in (None, model):
                    training.train(model, mixer, plan, run_dir)
        if runs("evaluate"):
            print("Evaluating on held-out data", flush=True)
            evaluation.evaluate(mixer, run_dir, batches=2 if options.smoke else 20)
    if runs("export"):
        if options.smoke:
            print("Smoke run: nothing is exported", flush=True)
        else:
            export.export(REPO, raw_dir, run_dir, _commit())
            print("Wrote models/weights, models/manifest.json and ThirdPartyNotices.txt")


if __name__ == "__main__":
    main()
