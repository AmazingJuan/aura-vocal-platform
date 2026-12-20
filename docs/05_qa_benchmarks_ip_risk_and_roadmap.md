# 05 — Testing Strategy, Vocal Benchmark Lab, IP/Security, Roadmap & Risk Register

---

## 1. Automated Testing Strategy (Deliverable 10)

AURA enforces a 5-tier continuous verification pyramid across Linux (CI headless fast runners), macOS (ARM64 + x86_64 Universal), and Windows (x64):

1. **Tier 1 — Mathematical & Algorithmic Unit Tests (`GoogleTest`)**:
   - Analytic verification of PFFFT roundtrip error ($< -140\text{ dB}$), Levinson-Durbin / Weighted-LP filter stability (all poles strictly inside unit circle $|z_i| \le 0.9995$), ZFF GCI epoch accuracy on synthetic LF-glottal pulses ($\le \pm 1\text{ sample}$), EKF vibrato separation on modulated chirp signals, and Fuzzy-STN perfect reconstruction ($X_S + X_T + X_N - X < -135\text{ dBFS}$).
2. **Tier 2 — Real-Time Safety & Chaos Fuzzing (`Clang RTSan` + Custom Harness)**:
   - Every `AURA_RT_SAFE` path runs under `-fsanitize=realtime,address,undefined` and a parallel `TSan` build.
   - **Chaos Host Fuzzer**: Feeds 100,000 randomized host callbacks varying buffer size ($1\dots 4096$), mid-stream sample-rate resets ($44.1 \leftrightarrow 192\text{ kHz}$), simultaneous rapid UI parameter automation sweeps (all parameters modulated at audio-rate step boundaries), denormal sub-threshold tails ($10^{-39}\text{ f}$), and injected `NaN`/`+Inf` input bursts. Asserts bit-deterministic parity between block-size `17` and block-size `512`.
3. **Tier 3 — Golden Audio & Objective Psychoacoustic Regression (`pytest` + `nanobind`)**:
   - Runs nightly over the 11-scenario Vocal Benchmark Corpus, tracking GPE, Fine Pitch Error, Cepstral/Formant Spectral Distortion (LSD / MCD), Transient Crest-Factor Error, and 0-shift Null Residual. Any PR regressing any metric beyond tolerance (`> 0.05%` GPE or `> 0.3 dB` spectral envelope drift) fails CI automatically.
4. **Tier 4 — Plugin Format & DAW Host Validation**:
   - Automated CLI validation via Steinberg `validator` (VST3), Apple `auval -v` (AU), `pluginval --strictness-level 10` (all formats), `clap-validator` (CLAP), and Steinberg/Celemony **ARA2 Test Host** verifying document save/restore, region split/copy, and undo/redo lifecycle leaks.
5. **Tier 5 — Double-Blind Human Listening Panels (MUSHRA)**:
   - Executed at Phase 4, Phase 5, Phase 6, and Phase 8 release gates.

---

## 2. Vocal Benchmark Laboratory & Performance Benchmark Specification (Section 8 & Deliverable 11)

### 2.1 The 11 Standardized Vocal Test Scenarios

The **AURA Vocal Benchmark Corpus (`AVBC-v1`)** consists of $96\text{ kHz} / 24\text{-bit}$ dry studio recordings paired with synchronous **Electroglottograph (EGG)** physical ground-truth tracks across 11 mandatory stress categories:

**Mandatory sync markers**: every take must begin and end with one broadband electrical marker (for example a $0.1\text{ ms}$ click) fed simultaneously into the microphone and EGG recorder inputs. Each marker sits alone, without voice, within the first or last $250\text{ ms}$ of the take. Ingestion (`aura_lab.avbc`) rejects any take whose microphone lag exceeds $\pm 1\text{ sample}$ at either marker; comparing the two also exposes clock drift. Aligning on the voice instead is not accepted: one sample at $96\text{ kHz}$ equals $3.6\text{ mm}$ of acoustic path, less than a singer's head moves.

| ID | Scenario Category | Technical Stress Target | Corpus Composition & Ground Truth |
| :--- | :--- | :--- | :--- |
| **S01** | **Male & Female Core Voices** | Fundamental coverage $55\text{ Hz}\text{--}1100\text{ Hz}$; $F_1 / F_0$ collision handling | 8 male (bass, baritone, tenor) + 8 female (contralto, mezzo, soprano), sustained & lyrical phrases + EGG. |
| **S02** | **Vocal Registers (Chest M1, Mixed, Head M2)** | Spectral tilt shift & sudden harmonic energy drop across *passaggio* breaks | Ascending/descending octave sirens and register flips across *primo/secondo passaggio*. |
| **S03** | **Falsetto & Whistle Register** | Sparse harmonics ($F_0 > F_1$, near-sinusoidal waveform starving LPC of upper formants) | Male falsetto ($280\text{--}650\text{ Hz}$) & female high head/whistle ($700\text{--}1600\text{ Hz}$). |
| **S04** | **Natural & Operatic Vibrato** | Carrier vs. modulation decoupling ($4.2\text{--}7.8\text{ Hz}$, $\pm 40\text{ to }\pm 140\text{ cents}$) under fast retune | Classical, gospel, and musical theatre sustained vibrato with flat/sharp carrier centers. |
| **S05** | **Glissandi & Vocal Slides** | Continuous portamento tracking without staircase quantization artifacts | Country/R&B scoops, octave slides ($15\text{--}90\text{ st/s}$), blues microtonal bends. |
| **S06** | **Fast Melisma & Note Transitions** | Sub-40 ms R&B/pop runs (`16th/32nd` notes @ 140 BPM); latency lag test | Rapid pentatonic/chromatic vocal runs testing transient hysteresis & note segmentation boundaries. |
| **S07** | **Stage & Studio Background Bleed** | Off-axis snare, hi-hat, acoustic guitar, and PA wedge monitor bleed at $+15, +5, 0\text{ dB}$ SNR | Clean EGG vocal stems digitally and acoustically re-amped with calibrated drum/band bleed. |
| **S08** | **Breaths, Aspirations & Sibilants** | Preventing metallic pitch-shifted `/s/`, `/sh/`, `/f/`, `/h/` and audible inhale gasps | Intimate close-mic whisper-pop vocals with heavy condenser high-shelf boost ($+8\text{ dB}$ @ $10\text{ kHz}$). |
| **S09** | **Distorted, Gritty & Vocal-Fry (`M0`) Takes** | Preamp tube saturation (5% THD), rock scream/growl subharmonics, creaky vocal fry onsets | Rock/metal harsh vocals, clipped dynamic mic takes, and 200 intimate M0 vocal fry phrase starts. |
| **S10** | **Extreme Pitch Deviations** | Transparent surgical rescue ($\pm 150\text{ cents}$) & creative transposition ($\pm 5, \pm 7, \pm 12\text{ st}$) | Out-of-tune raw amateur takes + intentional harmony interval generation tests. |
| **S11** | **Cross-Genre Production Styles** | End-to-end musicality across Top-40 Pop, Trap/Hip-Hop (0 ms snap), R&B, Country, Indie Acoustic, Metal, Classical | Complete 8-bar multitrack mix stems (lead + doubles + harmonies + full instrumental backing). |

### 2.2 Objective Evaluation Metrics

1. **Pitch Detection Suite** (evaluated against EGG epoch reference):
   - **Gross Pitch Error ($\text{GPE}_{50c}$)**: % of voiced frames where $|\hat{p} - p_{\text{EGG}}| > 50\text{ cents}$.
   - **Octave Error Rate ($\text{OER}$)**: % of voiced frames with $|\hat{p} - p_{\text{EGG}}| \in [1150, 1250]\text{ cents}$.
   - **Fine Pitch Error ($\text{FPE}_{\text{RMSE}}$)**: RMS cent error across non-GPE voiced frames.
   - **Voicing Decision Error ($\text{VDE}$)**: False-positive voicing on sibilants/bleed + false-negative dropout on breathy/fry notes.
2. **Audio Resynthesis & Artifact Suite**:
   - **Zero-Shift Null Residual ($\text{SNR}_{\text{null}}$)**: $20 \log_{10}\!\left(\|x_{\text{out}} - x_{\text{delayed}}\|_2 / \|x_{\text{delayed}}\|_2\right)$ when shift $= 0$.
   - **True-Envelope Formant Drift ($\Delta E_{\text{TE}}$)**: RMS dB deviation between original and pitch-shifted vocal-tract True Envelope across $200\text{ Hz}\text{--}5\text{ kHz}$.
   - **Sibilant & Plosive Preservation Index**: High-band ($5\text{--}16\text{ kHz}$) modulation spectrum coherence and temporal crest-factor ratio on unvoiced segments.
3. **System Performance Suite**:
   - **Hardware Loopback Latency**: Measured via physical DAC $\to$ ADC impulse loopback at $44.1, 48, 96\text{ kHz}$ across buffer sizes $32, 64, 128, 256$.
   - **CPU Distribution Histogram**: Mean, P95, P99, and **P99.99** execution time in microseconds per callback over 100,000 blocks with cold/contested LLC cache stressors.

### 2.3 Blind Competitor Shootout & MUSHRA Protocol
- **Controlled Equivalent-Settings Calibration**: Because "Retune Speed = 15" in Auto-Tune Pro, Waves MetaTune, and AURA do not share identical knob tapers, calibration step curves are matched objectively first using a synthesized $100\text{-cent}$ pitch step wave so all tested plugins exhibit an identical $10\%\text{--}90\%$ pitch step response rise time ($\tau_{10-90} = 20\text{ ms}$ for Natural Pop, $0.5\text{ ms}$ for Hard Snap).
- **ITU-R BS.1534 (MUSHRA) Double-Blind Listening Test**:
  - Panel of $N \ge 20$ vetted mixing/tracking engineers (screened for normal audiometry & critical artifact discrimination).
  - Randomized, loudness-matched ($-18.0\text{ LUFS} \pm 0.05\text{ LU}$ integrated via ITU-R BS.1770-4) blind A/B/C/D/E/Ref trials comparing AURA against Auto-Tune Pro 11, Melodyne 5 Studio, RePitch 2, Waves MetaTune, hidden reference (skilled human re-sung in-tune reference or 0-shift reference), and mandatory anchors.
  - Statistical significance requires paired Wilcoxon signed-rank / Friedman ANOVA $p < 0.01$ before claiming parity or superiority on any scenario.

---

## 3. Security, Licensing & Intellectual Property Considerations (Deliverable 12)

### 3.1 Patent Landscape & Freedom-to-Operate (FTO) Strategy

| Domain / Patent Family | Legal Status & Scope | AURA Architectural FTO Posture |
| :--- | :--- | :--- |
| **Antares Early Real-Time ACF Pitch Correction** (e.g., US5973252, filed 1997) | **Expired** (entered public domain after 20-year statutory term). | Core autocorrelation / time-domain resampling math is public domain; however, newer Antares patents on specific UI workflows, throat modeling variants, or auto-key ecosystems must be audited individually. |
| **Celemony Polyphonic DNA & Sound-Object Editing** (e.g., US8022286 & continuations; ARA specification) | Polyphonic note separation inside mixed polyphonic tracks carries active/recent IP claims; **ARA2 SDK** is open-licensed by Celemony (Apache-2.0 compatible SDK terms). | 1) Use official Celemony **ARA2 SDK** under its published commercial license agreement.<br/>2) **Do not replicate DNA polyphonic chord-note separation** inside single mixed polyphonic instrument files in v1.0; focus strictly on monophonic vocal streams + sidechain bleed suppression.<br/>3) Design an original **Vector Contour + Phoneme Ribbon UI** rather than cloning Celemony's signature "orange amorphous pulsating blob" visual trade dress. |
| **Academic DSP & ML Algorithms** (YIN, pYIN, MPM, Fuzzy-STN, QHM, SwiftF0, PESTO) | Verify patent vs. open academic publication status per algorithm prior to Phase 3 code freeze. (Note: check institutional patents on specific university publications—e.g., Sony CSL PESTO code is Apache-2.0/MIT-check; train proprietary architecture weights cleanly). | Re-implement all DSP math cleanly from first-principles academic papers in clean-room C++20; train proprietary neural architectures from scratch on clean-licensed + commissioned EGG datasets. |
| **Trademarks** | "Auto-Tune", "Melodyne", "MetaTune", "RePitch", "Flex-Tune", "VariAudio" are protected registered trademarks. | Strictly avoid protected terminology in UI labels, parameter names, presets, and documentation (e.g., use *Retune Time*, *Snap Mode*, *Expression Relax*, *AURA*). |

> [!WARNING]
> Before Phase 9 commercial release, retain specialized audio DSP patent counsel to conduct a formal **Freedom-to-Operate (FTO) clearance opinion** against active US/EPO patents filed between 2007 and 2026 in CPC classes `G10L 25/90`, `G10H 1/00`, and `G10L 21/003`.

### 3.2 Third-Party Software Bill of Materials (SBOM) Compliance
- **Permitted in Core Binary**: `Apache-2.0` (Google Highway, ARA2 SDK), `MIT` (ONNX Runtime, CLAP, VST3 MIT option), `BSD-3-Clause` (RTNeural, PFFFT, PocketFFT), and **Proprietary License** (JUCE 9 Starter, `ADR-014`; Steinberg ASIO; Pace/Custom Cryptographic SDK, Avid AAX Developer Signing).
- **Strictly Forbidden**: `GPLv2`, `GPLv3`, `AGPLv3` (unless dual-licensed commercially like JUCE), `LGPL` static linking, and `CC-BY-NC` model weights. Automated CI license scanner (`cargo-deny` / `FOSSA` / CMake SBOM checker) blocks any non-permissive dependency merge.

### 3.3 Security & Non-Intrusive License Activation
- Cryptographic Ed25519 signed offline/online machine-lease license tokens (`license.aurakey`), supporting offline air-gapped studio machines and touring live consoles without mandatory cloud dongles.
- **Strict Real-Time Isolation**: Signature verification runs **once** asynchronously on a background low-priority thread during plugin instantiation/editor open. It **never** runs inside `processBlock()`, never phones home over sockets during live sessions, and never fails closed mid-show if Wi-Fi drops.
- Fuzz all preset parsers (`.aurapreset` JSON/CBOR, `.scl`/`.tun` Scala files, ARA archive chunks) with `libFuzzer` to eliminate buffer overflows from untrusted DAW session files.

---

## 4. Incremental 9-Phase Development Roadmap (Section 10 & Deliverable 13)

```mermaid
flowchart LR
    P1["Phase 1: Research and Corpus (M1-M2)"] --> P2["Phase 2: Core RT Infra (M3-M4)"]
    P2 --> P3["Phase 3: Hybrid Pitch Engine (M5-M7)"]
    P3 --> P4["Phase 4: RT Correction Proto (M8-M10)"]
    P3 --> P5["Phase 5: Offline Hi-Fi DSP (M9-M12)"]
    P4 --> P6["Phase 6: Advanced Vocal FX (M13-M14)"]
    P5 --> P6
    P5 --> P7["Phase 7: UI and ARA2 DAW (M12-M16)"]
    P6 --> P8["Phase 8: MUSHRA QA and Opt (M17-M19)"]
    P7 --> P8
    P8 --> P9["Phase 9: Release and FTO (M20-M21)"]
```

### Detailed Phase Specifications

| Phase | Timeline | Key Deliverables | Dependencies | Top Technical Risks | Quantitative Acceptance Criteria & Testing Gates |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Phase 1: Research & Feasibility** | Months 1–2 | • Python/PyTorch research sandbox<br/>• Commissioned 40h Studio EGG + 11-scenario `AVBC-v1` corpus<br/>• Prototypes of AR-NSDF+GCI, EKF Vibrato, Glottal LP-PSOLA, and aQHM-RSF | None | EGG collar sync drift; poor soprano formant envelope stability in early Python prototypes | • EGG-to-audio sample sync verified within $\pm 1\text{ sample}$ at both electrical sync markers (§2.1)<br/>• Python aQHM-RSF passes $-120\text{ dB}$ 0-shift null test and outperforms WORLD vocoder in internal blind A/B |
| **Phase 2: Fundamental DSP Architecture** | Months 3–4 | • `aura_core` C++20 repo + CMake + CI<br/>• `PreallocatedArena`, `SpscRingBuffer`, `SeqLock`, RCU GC thread<br/>• Highway SIMD FFT/filter kernels + `nanobind` bridge | Phase 1 math sign-off | False sharing or subtle ABA bug in custom lock-free RCU reclamation | • 100% pass under Clang `RTSan`, `TSan`, `ASan`<br/>• Variable block fuzzing ($1\dots 4096$ samples) bit-identical to $< 10^{-6}$ across x86 AVX2 & ARM64 NEON |
| **Phase 3: Initial Pitch Detection Engine** | Months 5–7 | • Causal `aura_analysis_realtime` (AR-NSDF + ZFF-GCI + M0 Fry PDI + EKF Vibrato)<br/>• Trained & quantized `AuraBleedSidechain-RT` & `AuraPitchVerifier-RT` in C++ SIMD | Phase 1 EGG corpus + Phase 2 SIMD core | Low-frequency ($65\text{ Hz}$) AR prediction bias; bleed filter false-gating whisper vocals | • Live GPE $\le 1.2\%$ clean, $\le 3.5\%$ @ $+5\text{ dB}$ drum bleed<br/>• Vocal Fry M0 octave-drop rate $\le 2.0\%$<br/>• Analysis CPU $< 0.6\%$ of single M2/Ryzen core @ 48 kHz |
| **Phase 4: Real-Time Pitch Correction Prototype** | Months 8–10 | • `aura_synth_realtime` (Glottal WLP-PSOLA + Sub-Band Warped Formant + Classic Snap Mode)<br/>• Headless CLI + minimal VST3/AU test plugin + MIDI target routing | Phase 3 Pitch & EKF Engine | Phase comb-filtering at voiced/unvoiced crossfade boundaries or high-pitch soprano shifts | • Algorithmic latency $\le 2.8\text{ ms}$ (Live) / $\le 7.5\text{ ms}$ (Studio)<br/>• Total single-core CPU $\le 1.5\%$ (Live) @ 48k/64 samples<br/>• Internal MUSHRA milestone: statistical parity with Auto-Tune Pro & MetaTune on real-time vocals |
| **Phase 5: High-Fidelity Offline Processing** | Months 9–12 *(parallel)* | • `aura_analysis_offline` (`AuraPitchCRF-Offline` + Iterative True Envelope + Fuzzy-STN)<br/>• `aura_synth_offline` (aQHM-RSF + WSOLA Time-Warp + `AuraStemClean` ONNX) | Phase 1–3 foundations | Audible boundary seams between unedited bit-exact regions and modified aQHM tiles | • Unedited note null residual $\le -130\text{ dBFS}$<br/>• Offline analysis speed $\ge 35\times$ real-time<br/>• Zero clicks/seams across 10,000 randomized tile edit boundaries |
| **Phase 6: Advanced Vocal Processing** | Months 13–14 | • 4-Voice Formant-Aware Harmonizer & Phase-Safe Doubler<br/>• Automatic Bayesian Key/Scale Detector + Scala `.scl` support<br/>• Unified RT-to-ARA Trajectory Promotion (`from_realtime_telemetry`) | Phase 4 & Phase 5 engines | Mono-compatibility phase cancellation when summing 4 pitch-shifted harmony voices with lead | • Mono fold-down correlation $\ge +0.35$ with zero hollow comb sweeps<br/>• Key detector accuracy $\ge 91\%$ on vocal-only commercial hook benchmark<br/>• Seamless RT telemetry promotion verified to $\pm 0.5\text{ cent}$ |
| **Phase 7: Graphical Interface & DAW Integration** | Months 12–16 *(parallel)* | • JUCE 9 Direct2D/Metal 60/120 FPS Vector Note & Spectrogram Canvas<br/>• Full VST3, AU, AAX, CLAP, Standalone + **ARA2** multi-track overlay integration | Phase 2–6 model & DSP APIs | Host-specific ARA2 lifecycle bugs across Pro Tools, Logic (Rosetta/Native), Studio One, Reaper, Cubase | • 120 FPS UI panning/zooming with 50 ARA tracks loaded (`< 3%` GPU/UI thread)<br/>• Zero crashes or leaks across 72-hour automated DAW session open/edit/undo/save/reload soak test |
| **Phase 8: Professional Testing & Optimization** | Months 17–19 | • External Double-Blind MUSHRA Shootout ($N \ge 20$ pro mix engineers)<br/>• Worst-case P99.99 SIMD cache & memory footprint optimization<br/>• Beta program with 50 touring FOH & studio vocal engineers | Phases 1–7 feature complete | Blind MUSHRA reveals subtle formant roughness on specific voice types requiring DSP tuning iterations | • MUSHRA blind scores statistically match or beat leading incumbents across all 11 `AVBC-v1` scenarios<br/>• Zero P99.99 audio dropouts @ 32/64 samples over 24-hour soak test |
| **Phase 9: Commercial Release Preparation** | Months 20–21 | • Formal Patent FTO sign-off & SBOM legal audit<br/>• AAX/Apple Notarization/Windows EV signing & installer<br/>• Factory preset library, user manual, telemetry opt-in crash reporter | Phase 8 QA sign-off | Last-minute DAW point-release compatibility regression or notarization delay | • 100% pass on `pluginval` L10, `auval`, Steinberg `validator`, Avid Pace signing<br/>• Crash-free session rate $\ge 99.95\%$ across Release Candidate beta fleet |

---

## 5. Minimum Viable Team & Development Resources (Section 12.10)

Building a genuine Melodyne + Auto-Tune competitor requires an elite, high-density senior team rather than bloated junior headcount:

### 5.1 Core Engineering & Product Roster (8–10 FTE Core + Part-Time Specialists)
1. **Principal DSP Architect / Tech Lead (1 FTE)** — Owns Glottal LP-PSOLA, aQHM-RSF, True Envelope, EKF Vibrato, and overall audio quality bar.
2. **Senior Real-Time C++ / SIMD Systems Engineer (1 FTE)** — Owns `aura_core`, Highway AVX2/NEON kernels, lock-free RCU concurrency, RTSan enforcement, and RTNeural C++ micro-runtime.
3. **Senior Audio ML Research Engineer (1 FTE)** — Owns EGG dataset pipeline, `AuraBleedSidechain-RT`, `AuraPitchVerifier-RT`, `AuraPitchCRF-Offline`, distillation, and quantization.
4. **Principal Plugin & ARA2 Host Integration Engineer (1–2 FTE)** — Owns VST3/AU/AAX/CLAP wrappers and the notoriously intricate ARA2 host compatibility matrix across Pro Tools, Studio One, Logic, Cubase, and Reaper.
5. **Senior Graphics / Audio UI Engineer (1–2 FTE)** — Owns JUCE 9 Direct2D/Metal 120 FPS timeline canvas, bezier curve interaction physics, and ergonomic vocal editing workflows.
6. **Audio QA, DAW Compatibility & Vocal Benchmark Lead (1 FTE)** — Owns the automated 5-tier CI lab, DAW farm automation, and blind MUSHRA listening test execution.
7. **Product Manager / Resident Grammy-Caliber Vocal Producer Advisor (1 FTE + 0.5 Advisory)** — Translates real mix/stage pain points into knob tapers, transition physics, presets, and beta feedback loops.
8. **Specialized External Counsel (Retainer)** — Patent FTO attorney (audio DSP class) + commercial dataset/artist release contracts.

### 5.2 Compute, Hardware & Studio Infrastructure Budget
- **Studio Recording & EGG Ground-Truth Acquisition**: ~\$35k–\$50k (hiring 40 diverse professional session singers across genres + Laryngograph/VoceVista EGG hardware + multi-mic studio/stage bleed sessions).
- **ML Training Compute**: Modest by LLM standards — 4x to 8x NVIDIA L40S / H100 node (or ~\$15k–\$25k total cloud GPU spend over 18 months), as vocal 1D/2D audio models (`84k` to `11.5M` parameters) train in hours to days rather than months.
- **Cross-Platform CI & Real-Time Hardware Benchmark Farm**: Dedicated bare-metal benchmark nodes (Mac Mini M2/M4, Intel i5/i9 Windows ASIO node with RME RayDAT physical loopback, AMD Ryzen Windows/Linux node) running deterministic nightly latency & P99.99 jitter tests (~\$18k).

---

## 6. Technical Risk Register (Deliverable 14)

| Risk ID | Risk Description | Likelihood | Impact | Early Warning Indicator | Concrete Engineering Mitigation & Fallback |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **R-01** | **Low-Frequency (`< 85 Hz`) Causal Latency vs. Accuracy Conflict**: AR-extended NSDF produces pitch wobble on bass voices at `< 3 ms` Live Latency. | Medium | High | Phase 1/3 bass baritone FPE $> 6\text{ cents}$ in `2.8 ms` profile. | Dynamic pitch-floor adaptive lookahead: offer `Vocal Range = Soprano/Alto/Tenor (2.2 ms)` vs `Bass/Low Baritone (4.5 ms)`, keeping singer IEM delay still well below the `6 ms` comb-filter threshold. |
| **R-02** | **GCI Pitch-Mark Jitter in Raspy / Distorted Rock Vocals**: Missed or double glottal epochs cause PSOLA buzz ("talking into a fan"). | Medium | Critical | Phase 4 S09 distorted corpus shows buzz artifacts. | Dual-mode epoch fallback: when local crest-factor / periodicity confidence drops below `0.55`, seamlessly crossfade PSOLA grain synthesis to phase-locked constant-hop all-pass overlap-add until clean epochs resume. |
| **R-03** | **ARA2 Host Implementation Bugs & Fragmentation**: Different DAWs fire ARA2 `notifyAudioModificationContentChanged` and playback pre-roll callbacks inconsistently. | High | High | Phase 7 crashes or stale audio renders in Logic (AU-ARA bridge) or Pro Tools. | Start headless/minimal ARA2 skeleton integration in **Month 5** (not Month 14!); maintain a non-ARA built-in "Transfer/Capture Cache" fallback mode so Logic Native AU users have 100% reliability even without Rosetta. |
| **R-04** | **High-Shift (`> +5 st`) Soprano Formant Thinning**: Extreme upward pitch shifts leave sparse harmonics unable to outline narrow $F_1$ resonances. | Medium | Medium | Phase 5 S10 MUSHRA scores lag Melodyne/RePitch on $+7\text{ st}$ harmonies. | Activate subtle sub-band DDSP harmonic-envelope excitation damping + glottal open-quotient spectral tilt compensation specifically when $|\Delta p| > 4\text{ st}$. |
| **R-05** | **OS Thread Starvation of Async RT Neural Verifier**: Laptop thermal throttling delays the $8\text{ ms}$ verifier worker under heavy 120-track DAW load. | Medium | Medium | Chaos stress test triggers stale neural prior timestamps (`> 24 ms`). | Non-blocking exponential prior decay (`Rule #9` in RT Safety Spec): primary AR-NSDF + ZFF-GCI continues uninterrupted on the audio thread with zero clicks or stalls. |
| **R-06** | **Patent Contention on Graphical UI Metaphors or Specific DSP Sub-Claims**: Competitor IP challenge upon commercial announcement. | Low–Med | Critical | Pre-Phase 6 patent landscape review flags overlapping claim language. | Conduct initial patent claim chart review during Phase 2 before UI/DSP freeze; use clean-room published literature math (ZFF, Fuzzy-STN, aQHM, Iterative True Envelope) and distinct Vector Contour Ribbon UI. |
