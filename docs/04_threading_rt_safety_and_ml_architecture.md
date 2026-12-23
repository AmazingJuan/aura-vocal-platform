# 04 — Threading, Real-Time Safety & Machine Learning Architecture

---

## 1. Threading and Concurrency Design (Deliverable 7)

### 1.1 System Thread Topology

AURA operates across five strictly isolated execution domains with zero shared mutexes touching the audio callback:

| Thread Domain | Created By | Priority Class | Allowed Operations | Communication Primitives |
| :--- | :--- | :--- | :--- | :--- |
| **1. Host Audio Thread(s)** | DAW Host | Real-Time (`SCHED_FIFO` / `THREAD_TIME_CRITICAL` / CoreAudio IOProc) | Deterministic SIMD math, pre-allocated array reads/writes, `memory_order_acquire/release` atomics. | Lock-free `SpscRingBuffer`, `SeqLock<T>`, RCU atomic pointer swap (no `delete`!). |
| **2. RT Neural Verifier Worker** | AURA Plugin (1 shared pool across instances) | High Worker (`QoS_CLASS_USER_INTERACTIVE`, below Audio IOProc) | Runs `< 100k`-param SwiftF0/PESTO-derived CNN every $8\text{ ms}$ on pre-allocated scratch buffers. | Reads 16 kHz audio from `SpscAudioTap`; posts `NeuralPitchPrior` via `SeqLock`. |
| **3. ARA2 Offline Analysis & Tile Render Pool** | AURA DocumentController (`N-2` cores max) | Background Compute (`QoS_CLASS_UTILITY`) | ONNX Runtime bleed separation, bidirectional VQT pitch, Fuzzy-STN, aQHM tile rendering ($2.0\text{ s}$ audio tiles with $50\text{ ms}$ overlap crossfades). | Publishes completed immutable `AudioTile` blocks to lock-free concurrent tile map. |
| **4. Garbage Collector / Reclamation Thread** | AURA Core (`1` lightweight sleeper thread) | Low Background (`15 ms` wakeup / semaphore) | Frees retired Copy-On-Write `RegionSnapshot` and `AudioTile` heap allocations once `ref_count == 1`. | Receives retired pointers via lock-free MPSC pointer queue; **prevents `free()` on RT thread**. |
| **5. UI & Host Message Thread** | DAW UI / Main Loop | Normal GUI (60/120 Hz VSync) | Direct2D/Metal canvas drawing, user mouse bezier edits, preset file I/O, license checks. | Reads `SpscTelemetryQueue` for pitch meter/graph; commits CoW `RegionSnapshot` edits. |

### 1.2 Lock-Free Inter-Thread Synchronization Diagram

```mermaid
sequenceDiagram
    participant UI as UI / Message Thread
    participant GC as Reclamation Worker
    participant RT as Host Real-Time Audio Thread
    participant ML as RT Neural Verifier Thread
    participant ARA as ARA2 Tile Render Pool

    UI->>RT: Update RetuneParameters via SeqLock<RetuneParameters> (wait-free)
    RT->>ML: Push decimated 16kHz sub-block via SpscRingBuffer<float>
    Note over RT: Continues immediately (< 45 us DSP pass, zero wait on ML worker)
    ML->>ML: SIMD CNN Forward Pass (~60 µs)
    ML->>RT: Publish NeuralPitchPrior via SeqLock<NeuralPitchPrior>
    RT->>UI: Push VocalAnalysisFrame (128B) via SpscRingBuffer

    Note over UI,ARA: ARA2 Graphical Edit Flow
    UI->>UI: Clone RegionSnapshot (CoW), modify NoteObject Bezier curve
    UI->>ARA: Dispatch invalidated 2.0s TileRange [T_a, T_b]
    ARA->>ARA: Render aQHM-RSF + Fuzzy-STN Tile
    ARA->>RT: Atomic swap TileTable pointer (release)
    RT->>GC: Push old RegionSnapshot/Tile pointer to RetireQueue (if outdated)
    GC->>GC: Deallocate retired memory safely off-RT thread
```

### 1.3 Solving the Subtle `std::shared_ptr` Real-Time Trap
A classic failure in commercial C++ audio plugins occurs when the UI thread replaces a `std::shared_ptr<Snapshot>` while the Audio Thread holds the last reference: when the Audio Thread exits `processBlock()`, decrementing the atomic reference count hits zero and triggers `operator delete()` (`free()` acquires the OS heap lock on glibc/Windows/macOS!).
- **AURA Mandate**: The Audio Thread **never invokes `delete`**. Instead, `AtomicRcuHandle<T>` swaps raw generation-tagged pointers or transfers retiring `shared_ptr` instances into a pre-allocated fixed-capacity `SpscRetireRing<std::shared_ptr<const void>, 1024>` drained every $15\text{ ms}$ by the dedicated Reclamation Worker. If the UI edits faster than 1024 times in $15\text{ ms}$, the UI thread coalesces edits before publishing.

---

## 2. Real-Time Safety Specification (Deliverable 8)

### 2.1 The Ten Non-Negotiable Real-Time Commandments
Every function reachable from `RealTimeVocalEngine::process()` or `ARAPlaybackRenderer::processBlock()` is marked `AURA_RT_SAFE` (`[[clang::nonblocking]]`) and enforced at compile-time and CI test-time:

1. **Zero Dynamic Memory Allocation / Deallocation**: No `new`, `delete`, `malloc`, `free`, `std::vector::push_back`, `std::string` construction, or `std::function` heap capture after `prepare()`. All DSP scratch buffers live inside `PreallocatedArena`.
2. **Zero Blocking Synchronization**: No `std::mutex`, `pthread_mutex_lock`, `os_unfair_lock`, spinlocks, condition variables, or `std::atomic::wait`. Only wait-free (`O(1)` bounded steps) atomics and SeqLocks with maximum 2-retry fallback to cached state.
3. **Zero System Calls or I/O**: No file reads, logging (`printf`/`spdlog` sync), registry reads, socket calls, thread creation, or clock syscalls that trap to kernel mode.
4. **Hardware Denormal & Floating-Point Hygiene**: Every `process()` entry instantiates an RAII `ScopedFlushDenormals` guard setting `MXCSR` (`FTZ | DAZ` on x86_64) and `FPCR.FZ` (on ARM64), restoring the host register state on scope exit. Filter feedback states additionally add a $10^{-25}\text{ f}$ DC-free alternating guard if hardware flags are stripped by poorly behaved hosts.
5. **NaN / Inf Output Circuit Breaker**: The final output stage executes a branchless SIMD finiteness + $+18\text{ dBFS}$ ($8.0\text{f}$) hard-clamp check. If any internal numerical divergence produces `NaN`/`Inf`, the engine zeroes the corrupted block, triggers a fast $2\text{ ms}$ state reset, and sets an atomic `EngineFaultBit` read by telemetry—protecting studio monitors and singer IEMs from full-scale digital blasts.
6. **No Exceptions or RTTI in DSP Core**: `aura_core`, `aura_analysis`, and `aura_synthesis` compile with `-fno-exceptions -fno-rtti`. Error states propagate via `enum class Status` or `std::expected<T, ErrorCode>`.
7. **Strict Cache Locality & Alignment**: All SIMD buffers and filter state arrays are 64-byte cache-line aligned (`alignas(64)`) and packed in Structure-of-Arrays (SoA) layout to eliminate false sharing across multi-instance DAW track threads.
8. **Host Buffer Size Agnosticism**: Algorithmic output must be sample-for-sample identical (within $10^{-6}$ float rounding) whether the host passes $B = 64$ fixed blocks or randomized $B \in \{1, 7, 19, 64, 513, 2048\}$ blocks.
9. **Graceful Async Fallback**: If the background `RT Neural Verifier Worker` is starved by OS CPU throttling and misses its $8\text{ ms}$ deadline, the Real-Time Audio Thread never waits; it decays the stale `NeuralPitchPrior` confidence exponentially ($\tau = 25\text{ ms}$) and runs purely on causal AR-NSDF + GCI tracking with zero audio glitches.
10. **Automated CI Enforcement via Clang RTSan & Allocator Hooks**: Every GoogleTest audio-callback test runs under Clang Real-Time Sanitizer (`-fsanitize=realtime`) plus custom `malloc`/`free` thread-local trap hooks that immediately `abort()` the test suite on any allocation or syscall inside an `AURA_RT_SAFE` scope.

---

## 3. Hybrid Machine Learning Architecture (Deliverable 9)

### 3.1 Philosophical Boundary: Where ML Wins vs. Where Classical DSP Wins

| Task | Pure DSP | Pure Neural | AURA Hybrid Choice | Architectural Rationale |
| :--- | :---: | :---: | :--- | :--- |
| **Sub-3ms Phase-Accurate Epoch ($T_0$) Measurement** | **Wins** | Fails (frame delay + bin jitter) | **Classical ZFF-GCI + AR-NSDF** | Sample-accurate glottal zero-crossings cannot be beaten by 16–32 ms spectrogram CNNs. |
| **Octave Disambiguation & Drum-Bleed Rejection** | Fails ($F_1$ formant & snare confusion) | **Wins** | **Neural Prior + Sidechain Mask** | Learned harmonic-comb context effortlessly separates a human voice from a snare drum at $0\text{ dB}$ SNR. |
| **0–4 Semitone Vocal Resynthesis @ 96/192 kHz** | **Wins** | Fails (bandwidth loss, phase drift, fails null test) | **Classical Glottal LP-PSOLA (RT) / aQHM-RSF (Offline)** | Preserves exact microphone air, transient crest factor, and $-130\text{ dB}$ null-test identity. |
| **Offline Bleed Stem Isolation (Guitar/Drum in Vocal Mic)** | Fails | **Wins** | **Offline ONNX Mel-Band RoFormer-Lite** | Enables clean ARA editing of live acoustic singer-songwriter recordings previously deemed uneditable. |
| **Extreme Shift ($> \pm 6\text{ st}$) Spectral Texture Inpainting** | Degrades (formant stretching gaps) | Strong | **Optional Offline DDSP/Sub-Band Residual Enhancer** | Only fills missing high-frequency stochastic/formant energy when shifting beyond $\pm 5\text{ st}$. |

---

### 3.2 Production Neural Model Specifications

#### Model M1: `AuraBleedSidechain-RT` (Real-Time Stage Mic Analysis Denoiser)
- **Purpose**: Cleans *only* the $16\text{ kHz}$ pitch-analysis sidechain stream when `sidechain_bleed_filter == true`; **never touches the output audio signal path**.
- **Architecture**: Causal 32-band ERB-scale Complex/Magnitude Masking Micro-GRU + Depthwise Separable Conv1D (`128 samples` = $8\text{ ms}$ window, $32\text{ samples}$ = $2\text{ ms}$ hop).
- **Footprint**: `84,000` parameters (`FP16` weights / `FP32` SIMD activations = `168 KB` fits entirely inside L2 CPU cache!).
- **Execution Time**: `~18 µs` per $2\text{ ms}$ hop on single M2 / Ryzen 5600X core via Highway SIMD. The gains are applied as a minimum-phase filter without block delay (`ADR-010`).

#### Model M2: `AuraPitchVerifier-RT` (Asynchronous Octave & Voicing Verifier)
- **Purpose**: Eliminates octave/fifth errors and voiced/unvoiced chatter in noisy or raspy singing without adding latency to the audio buffer.
- **Architecture**: Hybrid SwiftF0/PESTO-inspired pruned-band Log-Spectrogram + CQT-Toeplitz 2D Depthwise-Separable CNN (`46 Hz – 2100 Hz`, 360 pitch bins @ 20-cent spacing + 4 phonation class heads: `Silence`, `Unvoiced`, `Modal`, `VocalFryM0`).
- **Footprint**: `92,000` parameters (`~368 KB` FP32).
- **Execution**: Runs every $8\text{ ms}$ on the `RT Neural Verifier Worker` (`~139 µs` inference), posting `(f0_prior_hz, voicing_prob, octave_probs)` via `SeqLock` to guide the causal NSDF lag selection. The prior only chooses between measured peaks (`ADR-010`).

#### Model M3: `AuraPitchCRF-Offline` (ARA2 Bidirectional Pitch & Note Segmenter)
- **Purpose**: Studio-grade offline pitch curve and automatic phoneme/note-blob boundary segmentation.
- **Architecture**: Multi-scale Variable-Q Transform (VQT, 60 bins/octave) -> Dilated Residual U-Net + Bidirectional GRU + Linear-Chain Conditional Random Field (CRF) head jointly predicting:
  1. Sub-cent pitch posteriorgram (refined to $< 0.5\text{ cent}$ via time-domain QHM phase slope).
  2. Note segmentation boundaries (`NoteOnset`, `VowelNucleusStart`, `Sustain`, `Release`, `SibilantIsland`).
- **Footprint**: `3.4M` parameters (`~6.8 MB` FP16 ONNX), executing at `> 60x` real-time on 4 CPU threads (or `> 200x` real-time on Apple Neural Engine / DirectML).

#### Model M4: `AuraStemClean-Offline` (Optional ARA2 Accompaniment Bleed Separator)
- **Purpose**: Isolates vocal from heavy acoustic guitar/piano/stage bleed inside ARA2 mode.
- **Architecture**: Distilled 6-layer Mel-Band RoFormer (`~11.5M` parameters, `23 MB` FP16 ONNX, shipped as an on-demand downloadable or bundled Studio pack).
- **Smart Delta Re-Injection**: Rather than outputting raw separated audio (which can contain subtle musical-noise artifacts), Engine B computes the *modification delta* $\Delta v[n] = \text{PitchShift}(\hat{v}_{\text{clean}}[n]) - \hat{v}_{\text{clean}}[n]$ (with phase cancellation mask on shifted bins) or lets the engineer blend dry room bleed intact around unedited phrases.

---

### 3.3 Dataset Strategy, Ground-Truth Integrity & Licensing Hygiene
1. **Zero GPL / Non-Commercial Weight Contamination**: Models M1–M4 are trained *exclusively* from scratch on commercially licensed, permissively licensed (CC0 / CC-BY 4.0), custom-recorded studio datasets, and synthetic corpora—**never** fine-tuned from non-commercial academic weights (e.g., strictly avoiding GPL/CC-BY-NC RVC/RMVPE checkpoints).
2. **Eliminating Ground-Truth Label Bias**:
   - **Proprietary Multi-Singer Studio EGG Corpus**: Commission 40 hours of diverse professional vocalists (bass, baritone, tenor, alto, mezzo, soprano; pop, trap, metal grit, R&B melisma, country twang, classical vibrato, heavy vocal fry) recorded simultaneously with a studio condenser mic ($96\text{ kHz} / 24\text{-bit}$) and a **two-channel Electroglottograph (EGG)** neck collar providing direct physical vocal-fold contact ground truth for GCI epochs and true $F_0$.
   - **Exact-Pitch Differentiable Synthetic Augmentation (`SpeechSynth` + LF-Glottal Synthesis)**: Mathematical Liljencrants-Fant (LF) glottal waveforms + time-varying vocal-tract filters with exact analytical $F_0(t)$ ground truth (`0.00 cent` label error).
   - **Realistic Acoustic Bleed Augmentation**: Convolve clean vocals with real multi-mic stage/studio room impulse responses (RIRs) and mix off-axis drum kits, acoustic guitars, piano, and PA monitor wedge feedback at $-5\text{ dB}$ to $+25\text{ dB}$ SNR during training.
