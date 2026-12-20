# Training the real-time neural models (issue #9)

Trains `AuraBleedSidechain-RT` and `AuraPitchVerifier-RT` on one NVIDIA GPU. It was written for an
RTX 3080 with 10 GB. You need about 20 GB of downloads and 30 GB of free disk space.

Use Ubuntu 24.04, either installed directly or inside WSL2 on Windows. Other systems may work, but
the pipeline was only tested in an Ubuntu 24.04 container, on the CPU.

## 1. Install

```bash
sudo apt install git clang cmake ninja-build python3.12-venv python3.12-dev
git clone --branch feat/9-neural-training https://github.com/AmazingJuan/aura-vocal-platform.git
cd aura-vocal-platform
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r research/requirements-dev.txt -r research/requirements-train.txt
```

## 2. Build the C++ features

The models are trained on the features of the C++ engine itself (ADR-001), through `aura_py`.

```bash
CC=clang CXX=clang++ cmake --preset python -G Ninja -DPython_EXECUTABLE="$(which python)"
cmake --build build/python --parallel
PYTHONPATH=build/python/python python -m pytest research/tests/test_training.py
```

All tests must pass, and none may be skipped.

## 3. Train

```bash
cd research
python -m aura_train check     # GPU, PyTorch and free disk space
python -m aura_train all
```

`all` runs these steps, which can also be called one by one:

| Step | What it does |
| :--- | :--- |
| `download` | Fetches the approved data from Zenodo and verifies it. Resumes if interrupted. |
| `prepare` | Converts everything to 16 kHz, labels it and renders the synthetic voices. |
| `train` | Trains both models. Resumes from the last checkpoint. `--model bleed` trains only one. |
| `evaluate` | Scores both models on singers, drum packs and rooms that training never used. |
| `export` | Writes `models/weights/`, `models/manifest.json` and `ThirdPartyNotices.txt`. |

After an interruption, run `python -m aura_train all` again. Data and checkpoints live in `corpus/`,
which git ignores; `--data /other/disk` moves them, and must then be given every time. The log
shows the remaining time and the GPU memory in use. If memory runs out, lower the `batch` values in
`aura_train/__main__.py`, delete `corpus/runs-full` and start again.

## 4. Hand over the result

`evaluate` ends with the acceptance gate of issue #9: at +5 dB of drum bleed, gross pitch errors
must fall by at least 65 %, and no more than 2 points of voiced frames may be lost. `export` writes
the weights whether or not the gate passed; the manifest records the result.

```bash
git add models ThirdPartyNotices.txt
git commit -m "feat(models): add trained sidechain and verifier weights"
git push
```

Please also keep `corpus/runs-full/`: it holds the checkpoints and `evaluation.json`.

## What is trained on what

| Data | Licence | Use |
| :--- | :--- | :--- |
| VocalSet 1.2 and Annotated-VocalSet | CC-BY 4.0 | Real singing |
| LF synthesizer in `research/native` | Own | Singing, fry and breath with exact labels |
| WaivOps HH-LFBB (packs 001 to 009) | CC-BY 4.0 | Drum loops |
| FSD50K evaluation set, CC0 clips only | CC0 1.0 | Acoustic drums, guitar, piano and crowd |
| RSoANU and Arvedi Auditorium | CC-BY 4.0 | Room acoustics |

- The CC-BY clips of FSD50K are version 3.0, which was not approved, so they are dropped.
- Real pitch labels come from our own detector on the clean take. They are kept only where the
  published curve agrees; the rest is neither trained on nor scored. The reference is therefore not
  independent of the detector, and recordings with EGG are still needed for the final figures.
- Takes without a published curve are not used. That includes the vocal fry of VocalSet, so real
  fry is missing and the fry class is learned from synthetic voices alone.

## Design notes for the C++ inference

- The bleed model returns 32 log gains per 2 ms hop. `BleedMaskFilter` applies them to the next hop
  as a minimum-phase filter, so the sidechain gets no extra block delay.
- The verifier sees 64 ms of audio every 8 ms. Its answer describes the middle of that window, so
  it is about 32 ms old when it is posted.
- Weight files hold the tensors back to back, little-endian and row-major, in the order listed in
  `models/manifest.json`. GRU tensors follow the PyTorch layout.
