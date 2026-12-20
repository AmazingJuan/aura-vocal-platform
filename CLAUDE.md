# CLAUDE.md — Project AURA Engineering Constitution

You are operating inside **Project AURA** (`AmazingJuan/aura-vocal-platform`), a commercial-grade dual-engine C++20/SIMD + Hybrid ML vocal processing platform engineered to outperform Antares Auto-Tune Pro, Waves MetaTune, Celemony Melodyne 5, and Synchro Arts RePitch 2.

## Mandatory Pre-Flight Reading
Before designing or writing code for any task, read the authoritative specifications relevant to your ticket:
1. `docs/06_architecture_decision_records.md` — **Locked ADRs (`ADR-001` through `ADR-009`)**. Never violate a locked ADR.
2. `docs/08_coding_standards_and_engineering_rules.md` — **Mandatory C++20, DSP, Real-Time, SIMD, and Testing Standards**.
3. `docs/03_dsp_specification_and_cpp_interfaces.md` — Mathematical equations and exact C++20 public API contracts.
4. `docs/04_threading_rt_safety_and_ml_architecture.md` — Lock-free concurrency (`SpscRingBuffer`, `SeqLock`, off-RT RCU `ReclamationWorker`), 10 Real-Time Commandments, and hybrid ML budgets.
5. `docs/05_qa_benchmarks_ip_risk_and_roadmap.md` — 5-tier testing gates, `AVBC-v1` benchmark scenarios, and IP/SBOM rules.

## Non-Negotiable Engineering Invariants
1. **Strict Layer Isolation**: `aura_core` -> `aura_analysis` -> `aura_synthesis` -> `aura_document_model` -> `plugins/` (JUCE 9). Layers L1–L4 are pure ISO C++20 (`-fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror`) with **zero JUCE dependencies**.
2. **Hard Real-Time Safety (`AURA_RT_SAFE` / `[[clang::nonblocking]]`)**:
   - Zero heap allocations/deallocations (`new`, `delete`, `malloc`, `free`, container growth) after `prepare(spec, arena)`.
   - Zero locks (`std::mutex`, spinlocks, condition variables) and zero OS syscalls/I/O on audio paths.
   - Never decrement the final `std::shared_ptr` reference on the audio thread; route retiring CoW snapshots to `ReclamationWorker`.
   - Always use `FP64` (`double`) for recursive filter coefficients/resonators (`44.1..192 kHz` stability), `ScopedFlushDenormals`, and `OutputCircuitBreaker`.
3. **Sample-Rate & Variable Block Invariance**: Derive all window/filter constants analytically from `sample_rate_hz` (`44.1..192 kHz`). Output must be bit-identical (`< 1e-6f`) across arbitrary host block sizes `B in [1..4096]`.
4. **Zero-Shift Bit-Transparency (`ADR-006`)**: Pure neural/parametric vocoders never replace the primary signal path. At `0 cents` pitch shift and `0 st` formant shift, resynthesis must pass the phase-inverted null test (`<= -120 dBFS` Studio RT, `<= -130 dBFS` ARA2).
5. **IP & License Hygiene (`ADR-004`)**: Clean-room C++20 implementations only. Zero `GPL`, `AGPL`, `LGPL` static, or `CC-BY-NC` code/weights. Never use competitor trademarks (`Auto-Tune`, `Melodyne`, `Flex-Tune`, etc.) in code identifiers or UI strings.

## Build, Verification & Git Commands
- Configure & test (Debug / Release / Sanitizers):
  ```bash
  cmake --preset dev && cmake --build build/dev --parallel && ctest --test-dir build/dev --output-on-failure
  cmake --preset asan && cmake --build build/asan --parallel && ctest --test-dir build/asan --output-on-failure
  cmake --preset tsan && cmake --build build/tsan --parallel && ctest --test-dir build/tsan --output-on-failure
  ```
- Issue & PR Workflow:
  - Inspect assigned GitHub issues with `gh issue view <id>`.
  - Branch from `development`: `git checkout development && git checkout -b feat/<id>-short-slug`.
  - Follow Conventional Commits, keep files modular (`< 250` lines `.hpp`, `< 500` lines `.cpp`), verify all 5 GitHub Actions CI matrix legs pass green, and reference `Closes #<id>` in PRs targeting `development`.
