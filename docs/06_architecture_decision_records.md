# 06 — Architecture Decision Records (ADRs) — Locked Decisions

These Architecture Decision Records lock the foundational strategic and technical choices for **Project AURA v1.0**.

---

## ADR-001: Co-Execution Kickoff Strategy (Coupled Phase 1 + Phase 2 via `nanobind`)
- **Status**: **LOCKED**
- **Decision**: Execute Phase 1 (DSP/ML validation & LF-glottal synthetic testbench) and Phase 2 (C++20 `aura_core` repository, CMake, Highway SIMD, lock-free primitives, Clang `RTSan`, and `nanobind` Python bindings) **simultaneously as a unified foundation** rather than writing disposable Python-only DSP prototypes first.
- **Rationale**: Writing core DSP primitives directly in clean-room C++20 and exposing them to Python/PyTorch via `nanobind` eliminates train/serve feature drift (the exact C++ STFT/ERB/NSDF/ZFF-GCI math feeds PyTorch training and C++ production) and prevents wasting 2 months rewriting Python DSP loops into SIMD C++.

## ADR-002: Continuous Pitch-Floor Adaptive Latency Profile (Solving Risk `R-01`)
- **Status**: **LOCKED**
- **Decision**: Expose three deterministic real-time tracking profiles rather than a single compromised lookahead window:
  1. **`Live High / Mid Voice` ($F_{0,\min} = 95\text{ Hz}$, $G_2$ and up — Tenor, Alto, Mezzo, Soprano, Rap/Pop)**: **$2.2\text{ ms}$** algorithmic latency ($106\text{ samples}$ @ $48\text{ kHz}$).
  2. **`Live Universal` ($F_{0,\min} = 70\text{ Hz}$, $C\#_2$ and up — Default Live Stage)**: **$2.8\text{ ms}$** algorithmic latency ($134\text{ samples}$ @ $48\text{ kHz}$) using Burg AR(10) forward linear prediction + ZFF-GCI epoch anchoring.
  3. **`Live Deep Bass` ($F_{0,\min} = 45\text{ Hz}$, $F\#_1$ and up — Basso Profundo)**: **$4.4\text{ ms}$** algorithmic latency ($211\text{ samples}$ @ $48\text{ kHz}$), still safely below the `~6 ms` singer bone-conduction comb-filtering threshold.
- **Rationale**: Respects the physical Gabor observability limit without penalizing 90% of pop/tenor/female vocalists with bass-register window delays.

## ADR-003: Commercial Plugin Wrapper & UI Stack (JUCE 8 Commercial + Pure C++20 Core)
- **Status**: **LOCKED**
- **Decision**:
  - `aura_core`, `aura_analysis`, `aura_synthesis`, and `aura_document_model` remain **100% pure ISO C++20 with zero JUCE headers**.
  - Host integration uses **JUCE 8 (Commercial License)** + `clap-juce-extensions`, targeting **CLAP, VST3, AUv2, Standalone, and ARA2** from day one, plus a built-in **Non-ARA Transfer Cache** fallback for DAWs lacking native ARA2 support; Avid **AAX** wrapper signing joins in Phase 7/9.
  - Graphics rendering uses JUCE 8 hardware-accelerated **Direct2D (Windows) / Metal & CoreGraphics (macOS)** custom immediate-mode vector timeline canvas at 60/120 FPS (avoiding heavy embedded Chromium/WebView memory bloat across 50 plugin instances).

## ADR-004: IP-Clean Monophonic + Multi-Track Stack + Bleed-Isolated Scope for v1.0
- **Status**: **LOCKED**
- **Decision**: AURA v1.0 targets **monophonic vocal channels, synchronized multi-track ARA2 vocal stacks (lead + doubles + harmonies across DAW tracks), real-time sidechain stage-bleed suppression, and offline stem bleed separation**, while **explicitly excluding single-file polyphonic chord-note editing** (e.g., editing individual guitar strings inside a mixed stereo chord file).
- **Rationale**: Keeps 100% of engineering focus on vocal supremacy while maintaining clear Freedom-to-Operate (FTO) separation from polyphonic sound-object patent families (such as Celemony DNA US8022286 continuations) and replaces amorphous "blob" trade dress with AURA's original **Vector Pitch-Expression Ribbon & Phoneme Contour UI**.

## ADR-005: CPU-Only SIMD on Real-Time Path; Opportunistic Hardware ML Offline Only
- **Status**: **LOCKED**
- **Decision**: Engine A executes 100% on **CPU SIMD (AVX2 / AVX-512 / ARM64 NEON)** via Google Highway and `RTNeural` static buffers. GPU/NPU calls are strictly prohibited in Engine A. Engine B (Offline ARA2) defaults to multi-core CPU SIMD ONNX Runtime and opportunistically enables Apple CoreML (ANE) / Windows DirectML on background worker threads.
- **Rationale**: Eliminates `1–6 ms` PCIe/driver command-queue tail latency spikes that cause real-time DAW audio dropouts at 32/64-sample buffers.

## ADR-006: Zero-Shift Bit-Transparency Law
- **Status**: **LOCKED**
- **Decision**: Pure end-to-end neural/parametric vocoders (WORLD, NSF-HiFiGAN, SiFi-GAN, raw DDSP) are **banned from replacing the full-band primary vocal signal**. At `0 cents` pitch shift and `0 st` formant shift, Engine B copies unedited regions bit-for-bit (`< -130 dBFS` null residual) and Engine A phase-locks back onto its integer delay line (`< -120 dBFS` Studio / `< -110 dBFS` Live).
