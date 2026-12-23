# 08 — Repository-Wide Coding Standards & Engineering Rules

This document is the binding engineering constitution for **Project AURA**. Every human engineer and AI coding agent modifying this repository must strictly adhere to these standards to guarantee **maintainability, scalability, deterministic real-time safety, and studio-grade audio quality**.

---

## 1. Architectural Layering & Dependency Law (Strict Acyclic Graph)

The codebase is partitioned into 5 concentric layers. **Dependencies may only point inward (downward); upward or circular includes are build-breaking violations.**

| Layer | Namespace | Include Path | Allowed Dependencies | Forbidden Dependencies |
| :---: | :--- | :--- | :--- | :--- |
| **L1** | `aura::core` | `include/aura/core/` | C++20 STL headers (`<span>`, `<array>`, `<atomic>`, `<cstdint>`, `<cmath>`, `<type_traits>`), Google Highway SIMD, PFFFT | JUCE, ONNX Runtime, OS GUI/Audio APIs, `<iostream>`, `<fstream>`, `<mutex>` in RT headers |
| **L2** | `aura::analysis` | `include/aura/analysis/` | `aura::core`, `RTNeural` (RT module), `ONNX Runtime` (strictly isolated inside `offline/` internal `.cpp` files) | `aura::synthesis`, `aura::model`, JUCE |
| **L3** | `aura::synthesis` | `include/aura/synthesis/` | `aura::core`, `aura::analysis` (POD data structs only, except `RealTimeVocalEngine`, `ADR-013`) | `aura::model` (except read-only `ScaleMask` / LUT views), JUCE |
| **L4** | `aura::model` | `include/aura/model/` | `aura::core`, `aura::analysis` (POD structs), standard allocator types on UI/worker threads | JUCE, OS Windowing APIs |
| **L5** | `aura::host`, `aura::ui` | `plugins/` | Layers L1–L4, JUCE 9, `clap-juce-extensions`, ARA2 SDK | Direct mutation of internal DSP state bypassing `SeqLock` / RCU handles |

### File & Directory Layout Rules
- **Public Interfaces**: `include/aura/<layer>/<module_name>.hpp` — minimal `#include` footprint, forward declarations preferred, zero implementation bloat unless `constexpr` / template / critical force-inlined SIMD math.
- **Private Implementations**: `src/<layer>/<module_name>.cpp` and private internal headers `src/<layer>/detail/<helper>.hpp`.
- **One Primary Responsibility per Header/Source Pair**: Never create monolithic 2,000-line "god files." Keep `.hpp` files under `~250` lines and `.cpp` files under `~500` lines; decompose complex DSP stages into focused composable sub-processors (e.g., `zff_epoch_detector.hpp`, `burg_ar_predictor.hpp`, `ekf_vibrato_filter.hpp`).
- **Tests Mirror Source Tree**: Every `src/<layer>/<module>.cpp` must have a matching `tests/<layer>/test_<module>.cpp`.

---

## 2. C++20 Language & Naming Conventions

### 2.1 Naming Rules (Enforced by `.clang-tidy`)
- **Namespaces**: `snake_case` (`aura::core`, `aura::analysis::detail`).
- **Types, Classes, Structs, Concepts, Enums**: `PascalCase` (`PreallocatedArena`, `VocalAnalysisFrame`, `PhonationState`).
- **Interfaces (Pure Abstract)**: `IPascalCase` (`IRealTimeVocalAnalyzer`) — use **only** at coarse module boundaries, never inside per-sample inner DSP loops (use C++20 `concepts` + static polymorphism for inner loops).
- **Functions & Methods**: `snake_case` (`analyze_hop()`, `required_arena_bytes()`, `latency_samples()`).
- **Variables & Struct POD Fields**: `snake_case` (`sample_rate_hz`, `carrier_cents`, `num_frames`).
- **Private Class Member Variables**: `snake_case_` with trailing underscore (`write_idx_`, `arena_ptr_`, `sample_rate_`).
- **Compile-Time Constants & `constexpr`**: `kPascalCase` (`kMaxBlockFrames`, `kCacheLineBytes = 64`).
- **Enum Values**: `Scoped enum class` in `PascalCase` (`PhonationState::VocalFryM0`). Unscoped C `enum` is banned.
- **Macros**: Screaming `AURA_UPPER_SNAKE_CASE` (`AURA_RT_SAFE`, `AURA_FORCE_INLINE`). Macros are restricted exclusively to compiler attributes and platform intrinsics; never use macros for constants or math functions.
- **Physical Units in Identifiers**: Always suffix physical quantities explicitly (`_hz`, `_ms`, `_sec`, `_samples`, `_cents`, `_st`, `_db`, `_dbfs`, `_rad`, `_bytes`) to prevent catastrophic unit-conversion bugs!

### 2.2 Modern C++20 Idioms & Restrictions
1. **No Exceptions & No RTTI in Layers L1–L3**: Compile with `-fno-exceptions -fno-rtti` (`/GR- /EHs-c-` on MSVC). Propagate fallible setup/IO outcomes via `[[nodiscard]] Status` enums or `Result<T, ErrorCode>`.
2. **Views over Ownership**: Pass contiguous buffers via `std::span<const float>` / `std::span<float>` or explicit `AudioBlockView`, never `const std::vector<float>&` in DSP functions.
3. **`[[nodiscard]]` & `noexcept` Discipline**: Mark all pure getters, allocation queries, status-returning functions, and math helpers `[[nodiscard]]`. Mark every real-time function `noexcept AURA_RT_SAFE`.
4. **No Implicit Narrowing or Signed/Unsigned Mixing**: `-Wconversion -Wsign-conversion -Werror` is enforced globally. Use explicit `static_cast<...>()` when narrowing sample counts or indices.
5. **RAII & Explicit Ownership**: Raw owning pointers (`new`/`delete`) are strictly banned across the entire repository. Use `PreallocatedArena` views for deterministic DSP state, `std::unique_ptr` for single-owner non-RT objects, and `AtomicRcuHandle` + `ReclamationWorker` for cross-thread immutable snapshots.

---

## 3. Real-Time Audio & DSP Numerical Standards

1. **Two-Phase Lifecycle (`prepare` vs. `process`)**:
   - Every DSP component must expose:
     1. `[[nodiscard]] std::size_t required_arena_bytes(const StreamSpec&) const noexcept;`
     2. `void prepare(const StreamSpec&, PreallocatedArena&) noexcept;`
     3. `void reset() noexcept AURA_RT_SAFE;`
     4. `void process(...) noexcept AURA_RT_SAFE;`
   - Calling `prepare()` sizes and zeroes all buffers from `PreallocatedArena`. Once `prepare()` returns, **zero bytes** may be allocated on the heap.
2. **Cache-Line Alignment & False-Sharing Prevention**:
   - Align all SIMD arrays and atomic producer/consumer cursors to `alignas(64)`. Separate `head_` and `tail_` atomics in `SpscRingBuffer` onto distinct 64-byte cache lines.
   - Prefer **Structure-of-Arrays (SoA)** over Array-of-Structures (AoS) for harmonic partials, filter banks, and multi-voice oscillators so Highway SIMD registers load 4/8/16 contiguous floats without gather/scatter penalties.
3. **Numerical Stability & Denormal Hygiene**:
   - Always compute recursive filter coefficients (biquads, ZFF resonators, Levinson-Durbin / Burg reflections, EKF covariance updates) in **`double` (`FP64`)** precision, converting state/audio samples to `float` (`FP32`) only where stability is analytically proven at `192 kHz`! (At `192 kHz`, low-frequency poles near $z = 1$ lose precision catastrophically in `FP32`!).
   - Wrap top-level audio entry points in `ScopedFlushDenormals` and pass final outputs through `OutputCircuitBreaker`.
4. **Parameter Smoothing (Zero Zipper Noise)**:
   - Never apply step changes of user parameters (`formant_shift_st`, `dry_wet_mix`, `retune_speed_ms`, `gain_db`) instantaneously across block boundaries. Use sample-accurate 1-pole exponential or linear ramps (`LinearSmoothedValue` / `OnePoleSmoother`, $5\text{--}15\text{ ms}$ time constant) unless `retune_speed_ms == 0.0f` specifically targets pitch quantization.
5. **Sample-Rate & Block-Size Invariance**:
   - Never hardcode magic constants tuned only for `44100` or `48000` Hz (e.g., `hop = 24`, `lpc_order = 24`, `r_z = 0.992`). Every time constant, filter pole, FFT size, and LPC order must derive analytically from `spec.sample_rate_hz`.
   - Every stateful processor must produce sample-identical output (`max_abs_diff < 1e-6f`) regardless of whether input arrives in chunks of `1`, `17`, `64`, or `2048` samples.

---

## 4. Python / PyTorch Research & `nanobind` Standards (`research/`)

- **Python 3.12+**, strict `ruff` formatting/linting, and `mypy --strict` type annotations on all modules under `research/`.
- **Single Source of Feature Extraction (`ADR-001`)**: PyTorch training pipelines must import `aura_py` (`nanobind` C++ extension) for STFT, ERB bands, decimation, ZFF-GCI, and NSDF features. Re-implementing feature math in pure Python/librosa with subtly different window centering or padding is forbidden.
- **Reproducibility & Clean Provenance**: Fix RNG seeds in training configs, log exact dataset SHA-256 hashes and license SPDX identifiers in `models/manifest.json`, and export inference weights via deterministic static shapes.

---

## 5. Testing, Benchmarking & Git Workflow Rules

1. **No Untested Code Merges**: Every new class/algorithm requires unit tests covering:
   - Nominal analytical accuracy.
   - Edge cases (`0`-length block, `1`-sample block, silence `-140 dBFS`, full-scale `0 dBFS`, injected `NaN`/`Inf`/denormals, `44.1 kHz` through `192 kHz`).
   - Real-time allocation-trap assertion (`0` heap allocations inside `process()`).
   - Where applicable, **0-shift phase-inverted null test** (`ADR-006`).
2. **One Issue = One Focused Branch & PR**:
   - Branch from `development`: `feat/<issue-number>-concise-slug` (e.g., `feat/2-rt-arena-and-circuit-breaker`).
   - Keep PRs atomic (`< 600` lines of production C++ per PR whenever possible) so code review and bisection remain razor-sharp.
   - All 5 CI matrix jobs (Linux Release, Linux ASan+UBSan, Linux TSan, macOS ARM64, Windows MSVC) must pass green before merging.
3. **Architecture Decision Records (`ADR`)**:
   - Any deviation from `docs/01`–`docs/08` requires adding or superseding an explicit `ADR-00X` entry in `docs/06_architecture_decision_records.md` with mathematical/benchmark justification—never silent ad-hoc divergence.
