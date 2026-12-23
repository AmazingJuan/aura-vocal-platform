# 02 — Product Requirements Document (PRD) & System Architecture

*Codename: **AURA Vocal Platform** (Adaptive Unified Real-Time & Analytical Vocal Processing)*

---

## 1. Product Requirements Document (Deliverable 1)

### 1.1 Product Vision & Value Proposition
AURA is a dual-engine professional vocal processing platform uniting **ultra-low-latency live stage/tracking pitch & timbre processing (`< 3.0 ms`)** and **mastering-grade ARA2 graphical note, formant, timing, and expression surgery** inside a single coherent architecture.

Unlike fragmented workflows that force producers to discard real-time tracking plugins when moving to offline graphical editing, AURA maintains a **Unified Continuous Pitch-Expression Trajectory**: real-time dial parameters (Retune Speed, Carrier vs. Vibrato Balance, Phoneme Transition Physics, Formant Shift, Throat Openness) continuously generate a non-destructive analytical model that opens instantaneously as editable vector curves and note objects in ARA2 Studio Mode.

### 1.2 Target User Personas & Critical Workflows

| Persona | Primary Environment | Critical Pain Point Today | Must-Have AURA Capability |
| :--- | :--- | :--- | :--- |
| **Live FOH / Monitor Engineer** | Touring consoles, LiveProfessor, Waves SuperRack, Ableton Live @ 48/96 kHz | Drum/PA bleed causes catastrophic wrong-note tuning snaps; > 4 ms latency causes singer IEM bone-conduction comb filtering. | `< 3.0 ms` Live Stage Mode + Sidechain-Only Neural Bleed Isolator + Panic Footswitch/MIDI Scale Lock + 0 dynamic allocations. |
| **Tracking Producer & Recording Artist** | Pro Tools, Logic, Studio One, Ableton @ 32–64 sample buffer | Wants inspiring 0 ms pop/trap snap or invisible safety tuning in headphones without baking destructive glitches into raw audio. | Instant switch between *Classic Glottal Snap* and *Organic Source-Filter* modes; background trajectory logging for later ARA tweaks. |
| **Vocal Mix / Post Engineer** | Pro Tools, Cubase/Nuendo, Reaper, Studio One, Logic (ARA2) | Spending 3+ hours manually cutting sibilants, fixing vocal-fry octave drops, and fighting phasy formants on 40+ vocal stacks. | Automatic Fuzzy-STN sibilant/breath isolation, M0 Fry protection, multi-track ARA lead-to-double pitch/time alignment, 0-shift bit transparency. |
| **Sound Designer & Pop Arranger** | Any DAW + MIDI controller | Separate tools needed for tuning, formant bending, harmonies, and micro-doubling. | Real-time 4-voice formant-aware MIDI/scale harmonizer + phase-decorrelated vocal doubler + creative throat/glottal morphing. |

### 1.3 Functional Requirements

1. **Dual Processing Modes with Shared State**:
   - **Engine A (`RealTimeLive` / `RealTimeStudio`)**: Causal streaming insert plugin (`< 3.0 ms` Live / `< 7.5 ms` Studio HQ) driven by live audio + optional MIDI input.
   - **Engine B (`OfflineARA` / `OfflineGraph`)**: Full random-access timeline engine via ARA2 (plus built-in fallback transfer cache for non-ARA hosts) supporting poly-track overlay, note splitting, time-warping (WSOLA + aQHM), and independent macro/micro curve editing.
2. **Musical Intelligence & Scale System**:
   - Automatic Key & Scale Detection (streaming Bayesian chroma accumulator + global cross-track ARA key sync bus).
   - 36+ built-in scales, microtonal `.scl` / `.tun` Scala file import, custom cent offsets per scale degree ($A_4 \in [400, 480]\text{ Hz}$), and dynamic MIDI chord/note target routing.
3. **Expression-Decoupled Pitch Control**:
   - Independent control over **Note Center Retune Speed** ($0.0\text{--}400\text{ ms}$), **Consonant-to-Vowel Transition Scoop** ($0\text{--}100\%$), **Vibrato Depth** ($0\text{--}200\%$, zero-delay decoupled via EKF), **Pitch Drift Stabilization**, and **Humanize** (pitch-velocity adaptive relaxation).
4. **Timbre & Formant Suite**:
   - Formant Preservation toggle + continuous **Formant Shift** ($\pm 12\text{ st}$), **Vocal Tract LengthWarp** ($70\%\text{--}140\%$), and **Glottal Open Quotient ($O_q$) / Breathiness Tilt** control.
5. **Multi-Voice & Doubling Suite**:
   - Up to 4 intelligent diatonic or MIDI-driven harmony voices with independent formant shift, pan, humanize micro-pitch/timing LFOs, and Haas-safe phase decorrelation.
6. **Host & Format Matrix**:
   - **Formats**: VST3, AUv2, AAX Native (64-bit), CLAP, plus Standalone Desktop Application (macOS CoreAudio, Windows ASIO/WASAPI, Linux JACK/PipeWire).
   - **Extensions**: ARA2 (`ARA::PlugIn::DocumentController`), MIDI In/Out (real-time audio-to-MIDI pitch bend output).

---

## 2. Measurable Engineering Performance Targets (Section 7)

No architecture decision is accepted unless it satisfies these hard quantitative gates on reference baseline hardware (**Desktop Baseline**: Apple M2 Base / AMD Ryzen 5 5600X or Intel i5-12600K single P-core, 16 GB RAM):

| Metric | Engine A: Live Stage Profile | Engine A: Studio RT Profile | Engine B: Offline / ARA2 Profile | Verification Method |
| :--- | :--- | :--- | :--- | :--- |
| **Algorithmic Processing Latency** | **$\le 2.8\text{ ms}$** ($134\text{ samples}$ @ 48 kHz) | **$\le 7.5\text{ ms}$** ($360\text{ samples}$ @ 48 kHz) | **$0\text{ ms}$** host-compensated playback (unconstrained offline lookahead) | Impulse response cross-correlation vs `getLatencySamples()` |
| **End-to-End Roundtrip Latency** | **$\le 5.5\text{ ms}$** (@ 48 kHz, 64-sample ASIO/CoreAudio buffer + RME-class converter) | **$\le 10.5\text{ ms}$** (@ 48 kHz, 64-sample buffer) | Host PDC compensated to $\pm 0\text{ samples}$ | Loopback hardware RTL cable test |
| **Gross Pitch Error (GPE, > 50c)** | **$\le 1.2\%$** clean; **$\le 3.5\%$** @ $+5\text{ dB}$ drum/stage bleed SNR | **$\le 0.7\%$** clean; **$\le 2.2\%$** @ $+5\text{ dB}$ SNR | **$\le 0.25\%$** clean; **$\le 0.9\%$** @ $+5\text{ dB}$ SNR | PTDB-TUG + Studio EGG ground-truth corpus |
| **Fine Pitch RMSE (Voiced Steady)** | **$\le 3.5\text{ cents}$** | **$\le 2.0\text{ cents}$** | **$\le 0.6\text{ cents}$** | Synthetic SpeechSynth + EGG reference |
| **Vocal Fry (`M0`) Octave-Drop Rate** | **$\le 2.0\%$** of creaky onset frames | **$\le 1.0\%$** | **$\le 0.2\%$** | Curated 200-phrase M0 fry corpus |
| **Single-Core CPU Utilization** | **$\le 1.5\%$** of 1 core (@ 48 kHz, 64-sample buffer, mono) | **$\le 3.0\%$** of 1 core (@ 48 kHz, 64-sample buffer) | **$\le 1.2\%$** cached playback; analysis speed **$\ge 35\times$ real-time** | Deterministic RDTSC / `mach_absolute_time` p99 block budget |
| **Worst-Case Callback P99.99 Jitter** | **$\le 35\%$** of buffer duration ($< 460\text{ }\mu\text{s}$ @ 64 samples / 48 kHz) | **$\le 45\%$** of buffer duration | **$\le 30\%$** of buffer duration during playback | 24-hour stress test under OS thread contention |
| **Memory Footprint** | **$\le 18\text{ MB}$** base + **$\le 4\text{ MB}$** per additional instance | **$\le 28\text{ MB}$** base + **$\le 6\text{ MB}$** per instance | **$\le 45\text{ MB}$** shared weights + **$\le 8\text{ MB}$** per minute of mono 48k ARA audio | Heap profiler (`heaptrack` / Instruments) |
| **0-Shift Null Transparency** | **$\le -110\text{ dBFS}$** difference residual (all dry when unshifted) | **$\le -120\text{ dBFS}$** | **$\le -130\text{ dBFS}$** on unedited notes | Phase-inverted null test @ 24-bit / 96 kHz |
| **THD+N on Pure Harmonic Shift** (Engine A: processed band only, `ADR-011`) | **$\le -72\text{ dB}$** ($\pm 2\text{ st}$ glottal pulse train) | **$\le -80\text{ dB}$** | **$\le -92\text{ dB}$** | Swept synthetic LF-glottal vowel testbench |
| **Sample Rate Support** | $44.1, 48, 88.2, 96, 176.4, 192\text{ kHz}$ | $44.1\text{--}192\text{ kHz}$ | $44.1\text{--}192\text{ kHz}$ | Automated sample-rate matrix suite |
| **Host Buffer Size Support** | **$16$ to $4096$ samples** (including non-power-of-two odd block sizes, e.g., FL Studio variable buffers: 1, 13, 47, 119 samples) | **$16$ to $4096$ samples** (arbitrary variable size) | Arbitrary host playback block size | Randomized variable-block fuzz test (`1..4096`) |

---

## 3. Technical Stack Evaluation & Justification (Section 6)

### 3.1 Core Language: **C++20 (with Targeted C++23 Backports)**
- **Decision**: **C++20** as mandatory baseline across Clang 17+ (macOS Xcode 15/16), MSVC 19.38+ (VS 2022), and GCC 13+ (Linux), selectively adopting portable C++23 features (`std::expected` or zero-overhead polyfill, `mdspan` view semantics).
- **Justification**: `std::span`, `constexpr` math tables, C++20 `concepts` (enforcing compile-time `SampleType` and `SimdRegister` constraints without virtual dispatch overhead in inner DSP loops), and `<atomic>` wait/notify (strictly on non-RT worker threads) provide clean zero-cost modularity while preserving 100% ABI stability across macOS 12+ and Windows 10/11 commercial DAW hosts. Full C++23 standard library mandates risk breaking older macOS deployment targets (`MACOSX_DEPLOYMENT_TARGET=11.0/12.0`).

### 3.2 Plugin & UI Framework: **JUCE 9 (proprietary licence, `ADR-014`) + `clap-juce-extensions`**
- **Decision**: Adopt **JUCE 9** strictly for **plugin wrapper layers (VST3, AU, AAX, ARA2), cross-platform windowing, hardware-accelerated 2D canvas rendering (Direct2D / Metal / CoreGraphics), and parameter tree serialization**, while maintaining **zero JUCE dependency inside `aura_dsp_core`**.
- **Justification**:
  - Native battle-tested **ARA2 SDK integration** (`juce::ARAProcessor`, `juce::ARADocumentControllerSpecialisation`) saves 12+ engineer-months of fragile host-quirk workarounds across Logic, Studio One, Pro Tools, Reaper, and Cubase.
  - Decoupling `aura_dsp_core` into pure ISO C++20 ensures deterministic headless benchmarking, Python `nanobind` bindings for rapid ML/DSP research loops, and future embedded DSP hardware portability (e.g., touring vocal floor pedals / live mixing console DSP cards).

### 3.3 Custom DSP & SIMD Acceleration Stack
- **SIMD**: **Highway (`google/highway`, Apache-2.0)** or **`xsimd` (BSD-3)** multi-target dynamic dispatch compiling single-source C++ kernels to **AVX2, AVX-512, and ARMv8.2-A NEON** at runtime.
- **FFT**: **PFFFT** (BSD-like, ultra-fast SIMD real/complex power-of-two & mixed-radix 32-bit float FFT with pre-allocated setup structs—zero runtime allocation) for real-time sub-blocks, paired with **PocketFFT / Accelerate `vDSP`** on macOS where advantageous.

### 3.4 Machine Learning Research & Production Inference Engine
- **Research Stack**: **Python 3.12 + PyTorch 2.5+ + `torchaudio` + `nanobind` C++ bridge** (ensuring the exact same C++ STFT/CQT/feature extraction code runs during PyTorch training and C++ production—eliminating train/serve skew!).
- **Production Real-Time Inference (Engine A)**: **Custom Pre-Allocated SIMD Inference Micro-Runtime (`RTNeural` BSD-3 + custom Conv2D/Depthwise-Conv1D Highway kernels)**.
  - *Why NOT ONNX Runtime on the Real-Time Audio Thread?* General-purpose ONNX Runtime sessions invoke internal arena allocators, mutex/spinlock thread pools, and dynamic shape checks that violate strict real-time WCET (Worst-Case Execution Time) guarantees at 32/64-sample buffers. For our `< 180k` parameter causal pitch verifier and sidechain bleed filter, statically compiled `RTNeural` + Highway AVX2/NEON fixed-buffer execution runs in `< 65 µs` with **zero heap allocations and zero locks**.
- **Production Offline Inference (Engine B)**: **ONNX Runtime (MIT License, statically/privately bundled)** running exclusively on background ARA worker threads.
  - *Justification*: Offline multi-second stem bleed separation (Mel-Band RoFormer-lite) and bidirectional RMVPE/PESTO pitch posteriorgrams benefit massively from ONNX Runtime's graph fusions and optional OS-native hardware execution providers (**CoreML / Apple Neural Engine** on macOS, **DirectML / AVX-512 VNNI** on Windows) without ever touching the real-time audio callback.

### 3.5 GPU vs. CPU Evaluation
- **Real-Time Engine (Engine A) — Strictly 100% CPU SIMD (GPU Forbidden)**:
  PCIe / Unified Memory command-buffer submission, driver scheduling, and kernel wakeup jitter routinely exhibit $0.8\text{--}6.0\text{ ms}$ tail latency spikes when a DAW UI repaints at 60/120 Hz or another GPU-accelerated plugin runs. At a 64-sample buffer ($1.33\text{ ms}$ @ 48 kHz), a single $1.5\text{ ms}$ GPU driver stall causes an audible audio dropout/click. Furthermore, touring consoles and lean recording laptops may lack discrete GPUs. CPU AVX2/NEON executes our lightweight DSP + micro-CNN pipeline in `< 40 µs/ms` deterministically.
- **Offline ARA Engine (Engine B) — CPU Default with Opportunistic Async Hardware Acceleration**:
  Engine B defaults to multi-threaded SIMD CPU execution (guaranteeing identical output everywhere) and opportunistically offloads heavy initial offline stem-bleed separation / full-song pitch posteriorgrams to CoreML (ANE/Metal) or DirectML when available, falling back seamlessly to CPU if unavailable or disabled.

### 3.6 Build & Test Infrastructure
- **Build**: **CMake 3.28+** with `CMakePresets.json`, `vcpkg`/CPM locked deterministic dependencies, and clang-tidy / sanitizers (`ASan`, `TSan`, `UBSan`, plus **RTSan** — Clang's Real-Time Sanitizer `[[clang::nonblocking]]`!).
- **Testing**: **GoogleTest + Catch2 micro-benchmarks** + automated Python psychoacoustic & objective regression suite (`pytest` invoking C++ engine via `nanobind`).

---

## 4. System Architecture Document & Diagrams (Deliverables 2, 4, 5)

### 4.1 High-Level Dual-Engine Architectural Overview

AURA divides strictly into five concentric rings with unidirectional dependency rules:
1. **`aura::core`**: Zero-dependency real-time primitives (lock-free SPSC/SeqLock containers, SIMD math, fixed-capacity arenas, ring buffers, resampling).
2. **`aura::analysis`**: Causal and bidirectional pitch, GCI epoch, formant, vibrato, Fuzzy-STN, vocal-fry, and scale/key analyzers.
3. **`aura::synthesis`**: Causal Glottal-LP-PSOLA engine (Engine A), Offline aQHM-RSF + WSOLA engine (Engine B), Formant Warper, and Multi-Voice Harmonizer.
4. **`aura::model`**: Unified `VocalDocumentModel` & `ContinuousPitchTrajectory` bridging real-time stream snapshots and ARA2 timeline regions via immutable Copy-On-Write (CoW) RCU pointers.
5. **`aura::host` & `aura::ui`**: Thin JUCE 9 adapter implementing VST3/AU/AAX/CLAP/ARA2 interfaces and the 60/120 FPS GPU-rendered Note & Spectrogram Canvas.

### 4.2 Module Dependency Diagram (Deliverable 4)

```mermaid
flowchart TD
    subgraph UI_AND_HOST["Layer 5: Host Adapters and Presentation (JUCE 9)"]
        HOST_WRAP["aura_host_plugin — VST3, AU, AAX, CLAP, Standalone"]
        ARA_CTRL["aura_ara_controller — ARA2 DocumentController and PlaybackRenderer"]
        UI_VIEW["aura_ui_editor — Direct2D and Metal Note Graph Canvas"]
    end

    subgraph MODEL_LAYER["Layer 4: Unified State and Trajectory Model (Pure C++20)"]
        DOC_MODEL["aura_document_model — CoW Timeline, Note Objects, Bezier Lanes"]
        SCALE_ENG["aura_musical_brain — Scale Engine, Scala .scl, MIDI Router"]
    end

    subgraph SYNTH_LAYER["Layer 3: Vocal Resynthesis and Effects (Pure C++20 + SIMD)"]
        RT_SYNTH["aura_synth_realtime — Glottal LP-PSOLA and Sub-Band Formant Filter"]
        OFF_SYNTH["aura_synth_offline — aQHM-RSF, Fuzzy-STN Merger, WSOLA Time-Warp"]
        HARMONY["aura_harmony_doubler — 4-Voice Formant Harmonizer and Doubler"]
    end

    subgraph ANALYSIS_LAYER["Layer 2: Vocal Signal Analysis and ML (Pure C++20 + SIMD)"]
        RT_ANALYZER["aura_analysis_realtime — AR-NSDF, ZFF-GCI, EKF Vibrato, M0 Fry"]
        RT_ML["aura_ml_realtime — RTNeural Sidechain Bleed Filter and Pitch Verifier"]
        OFF_ANALYZER["aura_analysis_offline — Viterbi-CRF Pitch, True Envelope, Fuzzy STN"]
        OFF_ML["aura_ml_offline — ONNX Runtime Bleed Separator and VQT Posterior"]
    end

    subgraph CORE_LAYER["Layer 1: Deterministic Infrastructure (Zero External Deps)"]
        CORE["aura_core — Highway SIMD, PFFFT, SPSC Queues, Arena Allocator"]
    end

    UI_VIEW --> DOC_MODEL
    HOST_WRAP --> ARA_CTRL
    HOST_WRAP --> DOC_MODEL
    HOST_WRAP --> RT_SYNTH
    HOST_WRAP --> RT_ANALYZER
    ARA_CTRL --> DOC_MODEL
    ARA_CTRL --> OFF_SYNTH
    ARA_CTRL --> OFF_ANALYZER

    RT_SYNTH --> SCALE_ENG
    OFF_SYNTH --> SCALE_ENG
    OFF_SYNTH --> DOC_MODEL
    HARMONY --> RT_SYNTH
    HARMONY --> OFF_SYNTH

    RT_ANALYZER --> RT_ML
    OFF_ANALYZER --> OFF_ML

    DOC_MODEL --> CORE
    SCALE_ENG --> CORE
    RT_SYNTH --> CORE
    OFF_SYNTH --> CORE
    HARMONY --> CORE
    RT_ANALYZER --> CORE
    RT_ML --> CORE
    OFF_ANALYZER --> CORE
    OFF_ML --> CORE
```

### 4.3 Dual-Engine Audio Processing Data Flow (Deliverable 5)

#### A. Engine A — Real-Time Low-Latency Streaming Data Flow (`< 3.0 ms` Live / `< 7.5 ms` Studio)

```mermaid
flowchart LR
    IN["Host Audio In (16..4096 samples, 44.1..192 kHz)"] --> RING["Lock-Free Sub-Block Framer (0.5 ms hop)"]

    RING --> DRY_DELAY["Phase-Aligned Lookahead Delay (2.5 ms Live / 6.5 ms HQ)"]
    RING --> DS["16 kHz Analysis Decimator"]

    DS --> BLEED["Causal ERB Bleed Suppressor (Sidechain Only)"]
    BLEED --> NSDF["Predictive AR-NSDF + ZFF Glottal Epoch (GCI)"]
    BLEED -.->|"SPSC 8ms Frame"| ASYNC_CNN["Async Worker: SIMD SwiftF0-PESTO Octave Prior"]
    ASYNC_CNN -.->|"Atomic SeqLock Prior"| FUSION["Bayesian Pitch and M0 Fry State Fusion"]
    NSDF --> FUSION

    FUSION --> EKF["Zero-Delay EKF Carrier + Vibrato Decomposer"]
    MIDI["MIDI, Scale, and Retune Physics"] --> TARGET["Target Pitch and Formant Ratio Solver"]
    EKF --> TARGET

    DRY_DELAY --> STN_GATE["Causal Transient and Sibilant Detector"]
    DRY_DELAY --> GIF["Pitch-Adaptive WLP Inverse Formant Filter"]

    GIF --> PSOLA["Glottal-Synchronous Excitation PSOLA"]
    TARGET --> PSOLA
    TARGET --> FORM_WARP["Warped Forward Vocal Tract Filter + Oq Tilt"]
    PSOLA --> FORM_WARP

    STN_GATE -->|"Unvoiced / Plosive Bypass"| X_FADE["Phase-Coherent Voicing Crossfader"]
    FORM_WARP -->|"Voiced Stream"| X_FADE

    X_FADE --> HARM["Optional 4-Voice Harmonizer and Doubler"]
    HARM --> OUT["Host Audio Out + SPSC Trajectory Telemetry"]
```

#### B. Engine B — Offline / ARA2 High-Fidelity Random-Access Data Flow

```mermaid
flowchart TD
    ARA_SRC["ARA2 Host AudioSource (Full Clip Random Access)"] --> SEP["Optional Stem Bleed Separator (ONNX Mel-Band RoFormer-Lite)"]
    SEP --> STN["Multi-Resolution Fuzzy STN Decomposition (Sine + Transient + Noise)"]

    STN -->|"X_Sine + X_Noise"| BI_PITCH["Bidirectional VQT Neural Posterior + Subsample GCI Refiner"]
    BI_PITCH --> NOTE_SEG["CRF Note and Phoneme Segmenter (Scoop, Sustain, Vibrato, M0 Fry)"]
    STN -->|"X_Sine"| TE["Iterative True Envelope and Glottal Open Quotient Extractor"]

    NOTE_SEG --> GRAPH["Unified CoW VocalDocumentModel (Note Objects and Bezier Curves)"]
    TE --> GRAPH

    GRAPH --> DIFF{"Is Region Edited?"}
    DIFF -->|"No (Unedited Region)"| BIT_COPY["Direct Bit-Exact Source Read (<-130 dBFS Null Guarantee)"]
    DIFF -->|"Yes (Modified Region)"| AQHM["aQHM Harmonic Phase-Continuous Resynthesis + Warped True Envelope"]

    STN -->|"X_Trans (Plosives)"| WSOLA_T["Transient Anchor Repositioner (Zero Pitch Shift)"]
    STN -->|"X_Noise (Breath/Sibilants)"| NOISE_W["WSOLA Envelope-Morphing Stochastic Stream"]

    AQHM --> SUM["Sample-Accurate Crossfade and Multi-Stream Recombiner"]
    WSOLA_T --> SUM
    NOISE_W --> SUM
    BIT_COPY --> OUT_CACHE["Lock-Free Tile Render Cache -> Zero-Latency ARA PlaybackRenderer"]
    SUM --> OUT_CACHE
```
