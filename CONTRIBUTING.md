# Contributing & Engineering Standards — Project AURA

Project AURA is a commercial-grade real-time and offline vocal processing platform. Every pull request must uphold the architectural contracts defined in `docs/01` through `docs/06`.

## Branching & Workflow
- `main`: Always release-grade, passing all multi-OS builds, unit tests, and sanitizer gates.
- `development`: Primary integration branch for active milestone work.
- Feature branches: `feat/<issue-id>-short-slug`, `fix/<issue-id>-short-slug`, `research/<issue-id>-short-slug`.
- Commit format: Conventional Commits (`feat(core): ...`, `feat(dsp-rt): ...`, `perf(simd): ...`, `test(benchmark): ...`).

## Non-Negotiable Code Boundaries
1. **Pure C++20 Core Isolation**: `include/aura/` and `src/{core,analysis,synthesis,model}` must never `#include` JUCE headers or OS GUI headers, and must compile cleanly with `-fno-exceptions -fno-rtti -Werror`.
2. **Real-Time Sanitizer Compliance**: All real-time entry points must carry `AURA_RT_SAFE` (`[[clang::nonblocking]]`) and pass `ASan`, `UBSan`, `TSan`, and `RTSan`.
3. **Zero-Shift Null Law (`ADR-006`)**: Any DSP change touching resynthesis must include an automated phase-inverted null-test assertion at `0 cents` pitch shift and `0 st` formant shift.
4. **License & IP Cleanliness (`ADR-004`)**: Never copy GPL/AGPL code or non-commercial academic neural checkpoints into this repository.
