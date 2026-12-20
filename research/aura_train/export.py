"""Writes the weights, their provenance and the attributions into the repository."""

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from aura_train.models import BleedSidechain, PitchVerifier, parameter_count
from aura_train.sources import SOURCES, checksums
from aura_train.training import load_average

NOTICES_BEGIN = "=== Neural model training data ==="


def write_weights(state: dict[str, torch.Tensor], dtype: torch.dtype, path: Path) -> list[Any]:
    """Little-endian tensors back to back in row-major order. Returns their layout."""
    layout = []
    data = bytearray()
    for name, value in state.items():
        raw = value.to(dtype).contiguous().cpu().numpy()
        layout.append({"name": name, "shape": list(raw.shape), "offset": len(data)})
        data += raw.astype(raw.dtype.newbyteorder("<")).tobytes()
    path.write_bytes(bytes(data))
    return layout


def provenance(raw_dir: Path) -> list[dict[str, Any]]:
    recorded = checksums(raw_dir)
    datasets: list[dict[str, Any]] = [
        {
            "title": source.title,
            "authors": source.authors,
            "doi": source.doi,
            "licence": source.licence,
            "use": source.use,
            "sha256": {file.name: recorded[file.name] for file in source.files},
        }
        for source in SOURCES
    ]
    datasets.append(
        {
            "title": "AURA LF vocal synthesizer (research/native)",
            "licence": "Proprietary",
            "use": "synthetic singing voices",
        }
    )
    return datasets


def notices() -> str:
    lines = [
        NOTICES_BEGIN,
        "",
        "The neural models in models/weights were trained on adapted versions of these works. The",
        "recordings themselves are not distributed. Changes made: resampling to 16 kHz, mixing,",
        "filtering and level changes.",
        "",
    ]
    for source in SOURCES:
        link = {
            "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
            "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
        }[source.licence]
        lines += [
            source.title,
            f"  {source.authors}",
            f"  https://doi.org/{source.doi}",
            f"  {source.licence}, {link}",
            "",
        ]
    return "\n".join(lines)


def export(repo: Path, raw_dir: Path, run_dir: Path, commit: str) -> None:
    report = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    manifest_path = repo / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {entry["id"]: entry for entry in manifest["models"]}
    datasets = provenance(raw_dir)
    weights_dir = repo / "models" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    models: tuple[tuple[str, nn.Module, torch.dtype], ...] = (
        ("bleed", BleedSidechain(), torch.float16),
        ("verifier", PitchVerifier(), torch.float32),
    )
    for name, model, dtype in models:
        state, plan = load_average(name, run_dir)
        model.load_state_dict(state)
        path = weights_dir / f"{model.model_id}.bin"
        layout = write_weights(state, dtype, path)
        entries[str(model.model_id)].update(
            {
                "status": "trained",
                "params": parameter_count(model),
                "weights": {
                    "file": path.relative_to(repo).as_posix(),
                    "dtype": str(dtype).removeprefix("torch."),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "tensors": layout,
                },
                "training": {"commit": commit, "torch": torch.__version__, "plan": plan},
                "evaluation": report[name] | ({"gate": report["gate"]} if name == "bleed" else {}),
                "datasets": datasets,
            }
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    notices_path = repo / "ThirdPartyNotices.txt"
    previous = notices_path.read_text(encoding="utf-8") if notices_path.exists() else ""
    kept = previous.split(NOTICES_BEGIN)[0].rstrip()
    notices_path.write_text((kept + "\n\n" if kept else "") + notices(), encoding="utf-8")
