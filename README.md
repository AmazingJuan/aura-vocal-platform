# AURA

[![CI](https://github.com/AmazingJuan/aura-vocal-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmazingJuan/aura-vocal-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599c)

AURA is a real-time vocal tuner written in C++20. It detects the pitch of a singing voice and moves
it to the notes of a scale. It runs as a plugin (VST3, CLAP, and AU on macOS), as a standalone
application and as a command-line tool.

It is an early-stage personal project: it works, but it has not been tested by other people.

![Pitch of a test phrase before and after tuning](docs/demo/pitch.png)

A synthetic voice sings six notes, each 30 to 44 cents out of tune. After `aura_cli`, the mean
distance to the target note falls from 37 to 7 cents. Most of what is left is the singer's vibrato,
which AURA keeps. Listen: [before](docs/demo/before.wav) · [after](docs/demo/after.wav). The figures
cover the steady part of each note and come from
[`research/demo/pitch_demo.py`](research/demo/pitch_demo.py), which measures pitch without using
AURA's own detector.

## Try it

You need CMake 3.25 or later, Ninja and a C++20 compiler.

```bash
git clone https://github.com/AmazingJuan/aura-vocal-platform.git && cd aura-vocal-platform
cmake --preset release -G Ninja && cmake --build build/release --parallel
./build/release/tools/aura_cli voice.wav tuned.wav --key a --scale minor --retune-ms 10
```

`--retune-ms 0` gives the hard, robotic effect; 15 to 40 sounds natural. `aura_cli --help` lists
every option.

To build the plugins and the standalone application as well (they end up in `build/plugins/dist`):

```bash
cmake --preset plugins -G Ninja && cmake --build build/plugins --config Release --parallel
```

On Linux, first install the packages named in [`ci.yml`](.github/workflows/ci.yml).

## How it works

```text
input ─┬─ 16 kHz sidechain ─ pitch, glottal closures, vibrato, vocal fry ─ retune law ─┐
       └─ full-rate signal ─────────────────── pitch-synchronous resynthesis ◄─────────┴─► output
```

- **Analysis:** an NSDF pitch detector and a glottal closure tracker. A small neural network checks
  for octave errors, and another one can reduce the sound of a band that leaks into the microphone.
- **Correction:** the retune law adds only the correction, so vibrato and glides survive if you want
  them to.
- **Resynthesis:** pitch-synchronous overlap-add on the glottal residual, with independent formant
  shifting.

The audio thread never allocates memory, takes a lock or makes a system call. Data crosses threads
through a lock-free ring buffer, a sequence lock and an RCU handle that frees memory on another
thread.

## How it is tested

CI builds on Linux, macOS and Windows and runs more than 300 tests. On Linux it also runs them under
AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer and Clang's RealtimeSanitizer, which
fails if the audio thread does something that can block. The plugins go through pluginval,
clap-validator and auval.

## What is missing

- The latency and quality figures in `docs/` are design targets. They have not been measured on
  audio hardware or in listening tests.
- The ARA2 plugin is a skeleton: it proves the integration with the host and does not change the
  sound.
- The offline editor described in the documents does not exist yet.

## Repository

| Path | Contents |
| --- | --- |
| `include/aura`, `src` | The engine, in pure C++20 without JUCE |
| `plugins` | JUCE 9 plugin, standalone application and ARA2 skeleton |
| `tools/aura_cli` | Command-line tool |
| `research` | Python bridge, voice synthesizer, benchmark harness and network training |
| `docs` | Design documents. Start with the [decision records](docs/06_architecture_decision_records.md) |

## Contributing and license

Read [CONTRIBUTING.md](CONTRIBUTING.md) first, and report security problems as
[SECURITY.md](SECURITY.md) explains.

The code is under the [MIT license](LICENSE) © Juan Avendaño. The plugins also contain third-party
components with their own terms, JUCE among them: see
[ThirdPartyNotices.txt](ThirdPartyNotices.txt).
