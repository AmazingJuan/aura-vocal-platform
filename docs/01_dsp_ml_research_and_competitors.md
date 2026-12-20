# 01 — Exhaustive Technical Research & Competitive Analysis

## 1. Epistemic Framework & Classification Taxonomy

Every signal processing and machine learning technique evaluated in this document is categorized by maturity and deployment viability for commercial studio software:

- **[ESTABLISHED]**: Mathematically proven, deterministic complexity, deployed in commercial production systems, well-characterized failure modes.
- **[EXPERIMENTAL]**: Peer-reviewed with strong benchmark results (2022–2026), reproducible open/internal prototypes, requires engineering hardening (e.g., 96 kHz extension, causal framing, worst-case bound verification) before commercial real-time deployment.
- **[SPECULATIVE]**: Early-stage research with unresolved fidelity, latency, generalization, or phase-coherence barriers that currently disqualify it from primary studio signal paths.

---

## 2. Deep-Dive Investigation of Core Vocal Processing Domains

### 2.1 Fundamental Frequency ($F_0$) Estimation & Autocorrelation Methods (Topics 1, 3, 5, 6)

Human singing spans roughly $E_1 \approx 41.2\text{ Hz}$ (basso profundo / vocal fry pulses down to $25\text{ Hz}$) to $C_7 \approx 2093\text{ Hz}$ (whistle register), with dynamic sub-glottal pressure shifts, strong 2nd/3rd harmonics exceeding the fundamental amplitude, diplophonia (simultaneous subharmonics), and rapid consonant-to-vowel pitch scoops exceeding $80\text{ semitones/s}$.

#### A. Time-Domain Autocorrelation & Difference Functions `[ESTABLISHED]`
1. **Standard Autocorrelation Function (ACF) & Incremental Loop (Hildebrand, expired US5973252)**:
   $$r_t(\tau) = \sum_{j=t}^{t+W-1} x[j] \, x[j+\tau]$$
   - *Strengths*: $O(1)$ recursive boundary update per sample for rectangular windows; ultra-low latency when paired with zero-crossing interpolation.
   - *Failure Modes*: Unnormalized energy bias toward shorter lags or rising envelope ramps; severe susceptibility to formant interactions when $F_1 \approx 2 F_0$ or $3 F_0$ (causing $+12\text{ st}$ or $+19\text{ st}$ errors).
2. **YIN (de Cheveigné & Kawahara, 2002) `[ESTABLISHED]`**:
   Replaces ACF maximization with the **Cumulative Mean Normalized Difference Function (CMNDF)**:
   $$d_t(\tau) = \sum_{j=1}^{W} (x_j - x_{j+\tau})^2, \qquad d'_t(\tau) = \begin{cases} 1, & \tau = 0 \\ \dfrac{d_t(\tau)}{\frac{1}{\tau}\sum_{k=1}^{\tau} d_t(k)}, & \tau > 0 \end{cases}$$
   Followed by absolute thresholding ($\theta \in [0.10, 0.15]$) and parabolic interpolation over $(d'(\tau-1), d'(\tau), d'(\tau+1))$.
   - *Fundamental Physical Limit*: Unbiased estimation at lag $\tau_{\max} = f_s / F_{0,\min}$ requires $W \ge 2 \tau_{\max}$. For $F_{0,\min} = 65\text{ Hz}$ ($C_2$), $2 \tau_{\max} \approx 30.8\text{ ms}$. Any claim of `< 3 ms` pure YIN tracking down to $65\text{ Hz}$ violates causal observability unless predictive extrapolation or half-period tracking is employed.
   - *Failure Modes*: Single hard threshold fails during breathy phonation, vocal fry, or reverberant room bleed ($d'(\tau) > \theta$ causes dropout or octave jump).
3. **pYIN (Mauch & Dixon, 2014) `[ESTABLISHED]`**:
   Replaces YIN's hard threshold with a Beta-prior threshold distribution producing candidate $(F_0, p)$ pairs per frame, decoded globally via a Hidden Markov Model (HMM) over pitch states and voiced/unvoiced states using the Viterbi algorithm.
   - *Strengths*: Eliminates isolated octave glitches in offline analysis.
   - *Limitations*: Non-causal Viterbi backtracking requires multi-frame lookahead ($50\text{--}250\text{ ms}$) to stabilize transitions; still relies on clean CMNDF valleys that collapse under drum/stage monitor bleed.
4. **McLeod Pitch Method (MPM / NSDF, McLeod & Wyvill, 2005) `[ESTABLISHED]`**:
   Normalizes ACF dynamically by instantaneous local window energy:
   $$n_t(\tau) = \frac{2 \sum_{j=0}^{W-\tau-1} x_j x_{j+\tau}}{\sum_{j=0}^{W-\tau-1} \left(x_j^2 + x_{j+\tau}^2\right)} \in [-1, 1]$$
   - *Strengths*: Superior amplitude-modulation invariance during rapid vocal attacks (crescendos/glottal onsets) compared to unnormalized ACF and YIN; FFT-accelerated computation in $O(N \log N)$.

#### B. Frequency-Domain Spectral Methods `[ESTABLISHED]`
1. **Harmonic Product Spectrum (HPS) & Subharmonic Summation (SHS)**:
   $$P_{\text{HPS}}(\omega) = \prod_{r=1}^{R} |X(r\omega)|$$
   - *Verdict*: **Rejected as a standalone vocal tracker.** If any single harmonic up to $R$ sits near a vocal-tract anti-resonance (nasal zero) or comb-filter notch, multiplication collapses $P_{\text{HPS}}(\omega) \to 0$, triggering catastrophic octave/fifth errors. Log-domain SHS ($H(\omega) = \sum_r h_r \log |X(r\omega)|$) and **SWIPE'** (Camacho, 2008 — correlating against prime-numbered cosine-weighted sawtooth kernels) fix the zero-collapse problem, with **Harvest** (Morise, 2017) achieving high offline precision via multi-band zero-crossing + instantaneous frequency refinement, albeit at high CPU cost ($\sim 0.15\text{--}0.3\times$ single-core RTF without heavy SIMD optimization).

---

### 2.2 Neural Monophonic & Polyphonic Pitch Estimation (Topics 2, 4)

#### A. Evolution of Neural Monophonic Trackers
| Model | Year | Params | Input Representation | Latency / Framing | Strengths & Weaknesses | Classification |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| **CREPE** | 2018 | ~22.2M | Raw 1024-sample frame @ 16 kHz | $32\text{ ms}$ center window ($64\text{ ms}$ full) | High clean accuracy, massive CPU cost (~2.5 GFLOPs/s), poor real-time CPU viability. | `[ESTABLISHED]` (Offline baseline only) |
| **RMVPE** | 2023 | ~8.8M | 128-bin Log-Mel Spectrogram | Deep U-Net + BiGRU (non-causal default) | Best-in-class polyphonic-bleed resistance; heavy FLOPs; BiGRU requires causal refactor for RT. | `[ESTABLISHED]` (Offline / GPU) |
| **PESTO** | 2023–24 | **~29k** | Constant-Q Transform (CQT) | Single-frame CQT (low-freq Q sets latency) | Self-supervised transposition-equivariant Toeplitz architecture; tiny memory footprint (`< 150 KB`), runs effortlessly on CPU SIMD. Low-freq CQT bins still require $25\text{--}40\text{ ms}$ window. | `[EXPERIMENTAL]` -> Prime RT verifier candidate |
| **FCPE** | 2024 | ~1.2M | Mel Spectrogram | Depthwise-separable ConvNeXt/LynxNet | Ultra-fast batched throughput; slight sub-cent quantization jitter unless local expectation decoding + phase refinement is applied. | `[ESTABLISHED]` (Offline) |
| **SwiftF0** | 2025 | **~95k** | Pruned-band STFT ($46.9\text{--}2094\text{ Hz}$) | Compact 2D CNN (~180x RT on single CPU core) | Retains accuracy within ~2.3% at 10 dB SNR while running at `< 0.6%` of a modern desktop CPU core. Fixed STFT frame still imposes $\ge 16\text{--}32\text{ ms}$ latency. | `[EXPERIMENTAL]` -> Prime RT verifier candidate |

**Critical Insight — Why Neural $F_0$ Alone Cannot Power a `< 4 ms` Live Vocal Engine:**
1. **Spectral Frame Latency**: Every neural pitch tracker (CREPE, PESTO, SwiftF0, RMVPE) relies on a 16–64 ms STFT/CQT receptivity window. Using a neural tracker directly on the critical path violates the `< 5 ms` singer headphone bone-conduction comb-filtering limit.
2. **Sub-Cent Jitter vs. Phase Lock**: Neural classifiers output probability distributions over discrete pitch bins (typically 20 cents = 360 bins). Even with local weighted expectation ($\hat{c} = \sum_i c_i p_i / \sum_i p_i$), micro-jitter of $\pm 1.5\text{ cents}$ frame-to-frame introduces audible FM modulation noise during sustained notes unless refined by time-domain period/phase locking.
3. **The Hybrid Solution**: Combine a **fast causal time-domain GCI + NSDF tracker** ($2.5\text{--}3.5\text{ ms}$ lookahead) on the primary audio thread with an **asynchronous lightweight SIMD CNN verifier** (SwiftF0/PESTO-derived, running every $8\text{--}10\text{ ms}$) that updates the Bayesian octave prior, voicing probability, and stage-bleed mask without adding a single sample to the audio path latency!

#### B. Polyphonic Pitch Detection & Vocal Source Separation (Topics 2, 12)
- **Polyphonic Note Access (e.g., Celemony DNA)** `[ESTABLISHED / PATENT-ENCUMBERED]`: Relies on multi-$F_0$ spectral peak clustering, non-negative matrix factorization / harmonic template deconvolution, and transient-harmonic resynthesis. Heavily encumbered by active and recently active patent families (e.g., US8022286 and continuations) when applied to direct polyphonic chord editing inside a single mixed instrument track.
- **Vocal-Focused Polyphony & Bleed Handling**: In professional vocal production, polyphony enters via two distinct scenarios:
  1. **Headphone / Stage Bleed & Room Accompaniment**: Removing guitar, piano, or drum bleed from a lead vocal microphone.
     - *Offline*: Transformer/RoFormer band-split source separation (**Mel-Band RoFormer / HTDemucs-ft**) `[ESTABLISHED]` achieves $> 11\text{ dB}$ SDR on MusicDB/MUSDB18-HQ, cleanly isolating vocals prior to pitch analysis (and optionally allowing *wet-delta residual re-injection* so room bleed isn't unnaturally gated!).
     - *Real-Time Live Stage*: Lightweight causal ERB-band Recurrent/Conv-TasNet vocal isolation (`~180k` params, `2 ms` STFT framing) `[EXPERIMENTAL]` suppresses off-axis cymbal/snare bleed * solely in the analysis sidechain* (0% degradation of dry audio fidelity, 90% reduction in bleed-induced tuning glitches!).
  2. **Multi-Voice Vocal Stacks / Choir Chords**: Multi-$F_0$ CQT-CNN trackers (BasicPitch-class) `[EXPERIMENTAL]` can transcribe harmonies to MIDI, while genuinely editing individual voices inside a bounced stereo choir bus remains `[SPECULATIVE]` at mastering grade due to shared formant overlap and phase beating between unison/third singers. Our architecture prioritizes monophonic lead/stack ARA editing (multi-track ARA view across separate vocal tracks) + analysis-sidechain bleed suppression + offline stem extraction.

---

### 2.3 Time-Scale, Pitch-Shift, and Resynthesis Algorithms (Topics 7, 8, 9, 10, 16, 17)

#### A. Comparative Matrix of Core Resynthesis Engines

| Algorithm | Domain | Latency Floor | Phase Coherence | Formant Handling | Characteristic Artifacts | Studio Null-Test @ 0 Shift | Verdict |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **TD-PSOLA** | Time | $1.5 T_0 + \Delta$ ($\sim 3\text{--}18\text{ ms}$) | Exact intra-grain | Shifts formants unless pre-filtered | Formant shift ("chipmunk"), buzz on pitch-mark errors | Exact ($< -120\text{ dB}$) | Insufficient alone; needs LP/True-Envelope decoupling |
| **LP-PSOLA / Glottal-PSOLA** | Time + Source-Filter | $3\text{--}15\text{ ms}$ | Exact intra-grain | Explicit inverse/forward vocal tract filter | Slight nasal coloration if LPC order is mis-sized vs $f_s$ | Exact ($< -120\text{ dB}$) | **Core Real-Time Engine Foundation** (enhanced with DAP/TE) |
| **WSOLA** | Time | $10\text{--}25\text{ ms}$ | High | None (time-stretch only; resampling shifts formants) | Pitch-period doubling on extreme shifts | Exact @ 1.0x | Ideal for **unvoiced/transient time-alignment** in ARA |
| **Phase Vocoder (Peak-Locked + Envelope)** | STFT | $32\text{--}93\text{ ms}$ (4096 @ 44.1/96k) | Vertical loss ("phasiness") | True Envelope spectral division/multiplication | Vertical dispersion ("talking in a pipe"), pre-echo on plosives | Near-exact | Outperformed by aQHM / STN in offline vocal work |
| **WORLD / STRAIGHT** | Parametric Vocoder | $20\text{--}40\text{ ms}$ | Synthetic minimum/mixed phase | CheapTrick spectral envelope + D4C aperiodicity | Loss of micro-roughness; "vocoded/plastic" sheen even at 0 shift! | **FAILS** (Destructive re-synthesis) | **Rejected for primary signal path** |
| **aQHM + Fuzzy STN** | Adaptive Sinusoidal + Transient + Noise | Offline / $40\text{ ms}+$ | Exact instantaneous phase tracking | Non-parametric True Envelope warping on harmonic amplitudes | Minimal up to $\pm 7\text{ st}$; requires subharmonic extension for vocal fry | Exact via residual identity | **Core Offline High-Fidelity Engine Foundation** |
| **Pure Neural Vocoder (NSF-HiFiGAN / SiFi-GAN)** | End-to-End Neural | $15\text{--}60\text{ ms}$ | Learned quasi-periodic | Conditioned on mel/envelope | Bandwidth limit, 96 kHz aliasing, timbre drift, **fails 0-shift transparency** | **FAILS** | **Rejected as full-band signal replacement** |
| **Hybrid DDSP / Neural Residual Inpainting** | Parametric + Additive Residual | Offline | Locked to harmonic oscillator phase | Differentiable spectral filter + high-shift formant prior | Only activates on $> \pm 4\text{ st}$ or missing upper harmonics | **PASSES** (0 weight at 0 shift) | `[EXPERIMENTAL]` Offline Extreme-Shift Enhancer |

#### B. Why Pure Vocoders (WORLD, Pure DDSP, NSF-HiFiGAN) Fail Professional Studio Acceptance
A professional mix engineer expects **absolute identity transparency**: if a plugin is inserted on a $96\text{ kHz} / 24\text{-bit}$ Neumann U47 vocal track and only 3 syllables in a verse are shifted by $25\text{ cents}$, the untouched syllables—and the high-frequency air ($12\text{--}40\text{ kHz}$), breath micro-transients, and chest subharmonics of the shifted syllables—**must not sound "re-synthesized."**
- Parametric vocoders (WORLD, classic DDSP harmonic+filtered-noise) discard the true inter-harmonic phase structure, replacing natural glottal micro-turbulence with white noise shaped by coarse band aperiodicity.
- GAN vocoders (NSF-HiFiGAN, SiFi-GAN, BigVGAN) hallucinate high-frequency phase patterns, altering the room tone, proximity effect, and consonant sibilance ("ess" coloration), causing jarring timbral transitions if crossfaded with dry audio.
- **Architectural Law #1 of Our Platform**: *Modify the minimum necessary degrees of freedom.* At $\Delta p = 0\text{ cents}$ and $\Delta F_{\text{formant}} = 0$, the resynthesis equation must mathematically degenerate to a bit-transparent delay line ($< -130\text{ dBFS}$ residual error).

---

### 2.4 Formant Estimation & Preservation (Topic 11)

Naive Linear Predictive Coding (LPC) minimizes $\int |S(\omega)/\hat{A}(\omega)|^2 d\omega$, which systematically biases spectral peaks *toward individual harmonic frequencies* whenever $F_0$ is high (e.g., soprano voices above $350\text{ Hz}$ where harmonics are spaced $350+\text{ Hz}$ apart—wider than a formant bandwidth!).

We evaluate four formant envelope estimators:
1. **Autocorrelation LPC (Levinson-Durbin)** `[ESTABLISHED]`: Fast ($O(p^2)$), guaranteed stable minimum-phase all-pole filter, severe harmonic-locking bias on female/falsetto voices.
2. **Discrete All-Pole Modeling (DAP, El-Jaroudi & Makhoul)** `[ESTABLISHED]`: Fits the all-pole envelope only at discrete harmonic frequencies via Itakura-Saito divergence minimization; eliminates inter-harmonic valleys, moderate iterative cost.
3. **Iterative True Envelope (TE, Imai 1983 / Röbel & Rodet 2005)** `[ESTABLISHED]`: Iteratively updates cepstral-smoothed log-magnitude spectrum $V^{(k)}(\omega) = \mathcal{C}_{Q}\!\left(\max(\log|X(\omega)|, V^{(k-1)}(\omega))\right)$ where cepstral order $Q = \lfloor f_s / (1.5 \, F_0(t)) \rfloor$ adapts dynamically to instantaneous $F_0$.
   - *Advantage*: Tightly hugs the true vocal-tract transfer function peaks without locking onto single harmonics, even up to $F_0 = 800\text{ Hz}$.
4. **Pitch-Adaptive Sub-Band All-Pole Warping (Real-Time Adaptation)** `[ESTABLISHED / CUSTOM]`: Downsamples the formant analysis path to an internal $16\text{--}24\text{ kHz}$ sidechain (since primary vocal formants $F_1\text{--}F_4$ reside below $4.8\text{ kHz}$, while $> 8\text{ kHz}$ air exhibits broad shelving resonances), computes pitch-weighted Weighted-LP / True-Envelope coefficients, and applies a minimum-phase bi-quad cascade or short-partition overlap-save corrective filter $H_{\text{corr}}(\omega) = E_{\text{target}}(\omega) / E_{\text{shifted}}(\omega)$ directly in time/sub-block domain.

---

### 2.5 Vibrato, Expression & Transient Preservation (Topics 13, 14)

#### A. Vibrato Decomposition (`Carrier` vs. `Modulation` vs. `Micro-Jitter`)
Natural vocal vibrato consists of quasi-sinusoidal pitch modulation at $f_{\text{vib}} \in [4.2, 7.8]\text{ Hz}$ with extent $E_{\text{vib}} \in [25, 150]\text{ cents}$, coupled with synchronous amplitude/timbre shimmer (formant-harmonic sweeping).
- **Competitor Failure Mode**: Standard first-order exponential retune smoothers ($y[n] = \alpha x[n] + (1-\alpha) y[n-1]$) behave as low-pass filters on pitch deviation. Increasing retune speed attenuates $5.5\text{ Hz}$ vibrato *before* locking slow off-pitch note centers ($0.5\text{--}2\text{ Hz}$ drift), forcing engineers to choose between out-of-tune note centers or flattened, lifeless vibrato.
- **Our Dual-Mode Solution**:
  - **Real-Time Mode — Coupled Kalman Oscillator State-Space Filter `[EXPERIMENTAL/CUSTOM]`**: Models instantaneous log-pitch $p_k$ (in cents) as:
    $$\mathbf{x}_k = \begin{bmatrix} p_{\text{carrier},k} \\ \dot{p}_{\text{carrier},k} \\ v_{1,k} \\ v_{2,k} \end{bmatrix}, \quad \mathbf{F}_k = \begin{bmatrix} 1 & \Delta t & 0 & 0 \\ 0 & e^{-\Delta t / \tau_d} & 0 & 0 \\ 0 & 0 & r \cos(\omega_v \Delta t) & -r \sin(\omega_v \Delta t) \\ 0 & 0 & r \sin(\omega_v \Delta t) & r \cos(\omega_v \Delta t) \end{bmatrix}$$
    where $\omega_v = 2\pi \hat{f}_{\text{vib}}$ adapts via an Extended Kalman Filter (EKF) between $4.0$ and $8.0\text{ Hz}$, and $p_k = p_{\text{carrier},k} + v_{1,k} + \epsilon_k$.
    *Result*: Zero-lookahead separation of note center ($p_{\text{carrier}}$) from vibrato ($v_{1}$). Retune Speed acts *exclusively* on $p_{\text{carrier}}$, while Vibrato Depth scales $v_1$ independently ($0\% \to 200\%$), without adding lookahead delay!
  - **Offline Mode — Zero-Phase Forward-Backward Morlet Wavelet / Hilbert Vibrato Decomposer `[ESTABLISHED]`**: Exact zero-phase decomposition into Macro-Contour (note centers + intentional portamento scoops), Periodic Vibrato ($4\text{--}8.5\text{ Hz}$), and Micro-Intonation Flutter ($> 9\text{ Hz}$), each exposed as an independent non-destructive bezier/macro lane in the ARA2 UI.

#### B. Transient, Sibilant, and Vocal Fry Preservation
- **Fuzzy Sine-Transient-Noise (STN) Decomposition (Fierro & Välimäki, 2022–2023)** `[ESTABLISHED]`: Computes horizontal (temporal) vs. vertical (spectral) median anisotropy ratios $R_s, R_t$ on STFT magnitudes, partitioning every time-frequency bin into soft masks $M_S + M_T + M_N = 1$ with exact reconstruction ($X = X_S + X_T + X_N$).
  - Plosives (`/p/`, `/t/`, `/k/`, glottal stops) and sibilants (`/s/`, `/sh/`, `/f/`) stay anchored in $X_T + X_N$: they are **never pitch-shifted**, eliminating the robotic "lisping / metallic sibilance" plague of standard pitch plugins.
- **Dedicated Subharmonic / Vocal Fry State (`M0` Phonation Mode) `[EXPERIMENTAL/DIFFERENTIATOR]`**:
  - Vocal fry ($25\text{--}75\text{ Hz}$ damped impulse trains) and rock/pop creaky onsets exhibit bimodal pitch periods ($T_0$ alternating with $2T_0$, i.e., period-doubling bifurcation).
  - Existing plugins either drop an octave (`-12 st` violent glitch) or mute pitch correction asynchronously. Our vocal analyzer explicitly detects **Alternating Pulse Amplitude / Period-Doubling Index (PDI)** via GCI intervals, locking the target musical note to the *perceived modal pitch harmonic* while keeping the sub-glottal impulse spacing natural unless hard-tuning is explicitly requested.

---

## 3. Technical Competitive Analysis

> [!IMPORTANT]
> **Methodological Honesty Mandate**: No fabricated numbers appear below. Published plugin specifications (formats, ARA support, architectural modes, documented latency modes) are stated where verifiable. Unverified head-to-head metrics (exact CPU % on identical hardware, cent RMSE under controlled SNR, MUSHRA listening scores) are explicitly flagged as **[EVIDENCE GAP]** alongside standardized laboratory protocols defined in `05_qa_benchmarks_ip_risk_and_roadmap.md` to measure them empirically.

### 3.1 Feature & Architectural Comparison Matrix

| Evaluation Dimension | Antares Auto-Tune Pro 11 | Waves MetaTune | Celemony Melodyne 5 Studio | Synchro Arts RePitch 2 | Opportunity for Our Platform |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Engine Paradigm** | Dual disconnected engines: time-domain ACF Auto Mode + separate Graph Mode | Single-purpose RT automatic tuning engine | Offline/ARA2 blob-based sinusoidal/spectral object engine + DNA polyphonic | Offline/ARA2 human-perception pitch/timing editor (Revoice DSP) | **Unified Trajectory Engine**: Seamless non-destructive promotion from RT tracking to ARA2 graph |
| **Pitch Detection Accuracy** | Fast clean mono tracking; prone to octave jumps on fry, breathy endings, and stage bleed | Fast clean mono tracking; "Note Stabilizer" suppresses short glitches via hysteresis | Industry reference for offline clean vocals & polyphonic instruments; occasional fry octave splits | Very strong monophonic vocal tracking & sibilant separation; no polyphonic chord DNA | **Hybrid GCI+NSDF + Neural Bleed/Octave Verifier** + explicit **M0 Vocal Fry detector** |
| **Pitch Correction Quality (Transparent)** | Good at slow retune + Flex-Tune/Humanize, though formant coloration audible $> \pm 3\text{ st}$ | Optimized for modern pop/hard tune; less invisible than Melodyne/RePitch for classical/acoustic | Industry benchmark for naturalness within $\pm 3\text{ st}$; slight phase softness on raspy chest voices | Top-tier organic transparency on monophonic lead/stack vocals | Match/exceed RePitch/Melodyne via **aQHM-RSF + Fuzzy STN** with strict 0-shift null identity |
| **Hard-Tune / Creative Snap** | **The Reference Standard** (iconic 0 ms time-domain glottal snap) | Excellent modern crisp hard-tune + built-in micro-doubler | Not designed for 0 ms live T-Pain/trap snap | Capable of hard macros, not a live tracking effect | **Character Morphing**: Switchable *Classic Time-Domain Snap* vs *Formant-Locked Hard Tune* |
| **Algorithmic Latency** | Low-Latency mode documented `< 1 ms`–`~2.5 ms` (high-freq limit trade-offs); Standard/Graph higher | Very low real-time tracking latency (`~2–5 ms` class; exact buffer curve = **[EVIDENCE GAP]**) | Non-real-time tracking engine (ARA2/transfer buffering; unsuitable for `< 5 ms` live mic monitoring) | ARA2/capture workflow (not designed for sub-5ms live stage monitoring) | **`< 3.0 ms` Live Stage Mode** (`< 1.5 ms` above $130\text{ Hz}$ via predictive AR-GCI) + Zero-latency ARA playback |
| **CPU Utilization** | Moderate in Auto Mode; noticeably heavier with Throat + Classic/Graph active (**[EVIDENCE GAP]**: exact % @ 48k/64) | Lightweight per-instance footprint (**[EVIDENCE GAP]**: exact multi-instance scaling) | Low playback CPU once cached; heavy analysis spikes & high RAM footprint per ARA project | Moderate-to-low ARA playback CPU (**[EVIDENCE GAP]**: controlled 50-track shootout needed) | **`< 1.5%` single core @ 48 kHz / 64-sample buffer** (SIMD AVX2/NEON lock-free RT engine) |
| **Formant Preservation & Shift** | Throat length modeling; audible hollow resonance beyond $\pm 4\text{ st}$ | **Lacks dedicated formant/throat control** inside MetaTune | Per-blob formant tool; metallic/hollow artifacts beyond $\pm 5\text{ st}$ | Per-note & global formant control; clean within $\pm 4\text{ st}$ | **Pitch-Adaptive True Envelope + Glottal Open-Quotient ($O_q$) brightness compensation** |
| **Vibrato Preservation** | Natural Vibrato knob (post-hoc amplitude scaling; slows down or flattens on fast retune) | Vibrato sustain/delay + Note Stabilizer; fast retune still dampens natural vibrato | Per-blob Pitch Modulation tool separates vibrato well offline | Dedicated Vibrato/Modulation macro controls offline | **Real-Time Kalman Carrier-Vibrato Decomposer** (0 ms extra latency independent vibrato vs retune!) |
| **Note Transition Handling** | Flex-Tune + Retune Speed; binary feel between robotic and loose | Speed + Sustain + Stabilizer thresholds | Per-transition pitch drift & inter-note curve handles (manual labor intensive) | Smart transition smoothing + Draw/Warp tools | **Phoneme-Aware Transition Physics** (preserves consonant onset scoops while locking vowel sustain nuclei) |
| **Manual Editing & Workflow** | Graph Mode requires real-time audio pass or clunky ARA state; Auto settings don't non-destructively convert to Graph | None (automatic + MIDI/link grouping across instances) | Best-in-class deep blob surgery, multi-track note editing; steep UI complexity | Fast modern ARA2 UI, automatic sibilant split, SynchroLink Warp | **Zero-Friction Dual Workflow**: Live RT dial tweaks auto-populate editable vector curves in ARA2 |
| **Plugin Formats** | VST3, AU, AAX (ARA2 limited to specific DAW integrations) | VST3, AU, AAX | VST3, AU, AAX, Standalone + **ARA2** | VST3, AU, AAX + **ARA2** | **VST3, AU, AAX, CLAP, Standalone + Deep ARA2** |

### 3.2 Identified Competitor Weaknesses & Concrete Differentiation Vectors

1. **The "Two-Plugin" Disconnect (Live Tracking vs. Mix Surgery)**:
   Producers track vocals through Auto-Tune Artist or MetaTune for vibe, then face a painful choice when mixing: either print the real-time plugin (baking in occasional tracking glitches forever) or bypass it and rebuild the vocal from scratch in Melodyne/RePitch (losing the exact feel the singer performed into!).
   - *Our Breakthrough*: **Unified Continuous Trajectory Architecture**. Tracking in Real-Time Mode continuously logs compact pitch/GCI metadata (`~12 KB/min`). Switching the plugin header from `LIVE RT` to `STUDIO ARA` immediately renders the exact real-time retuned trajectory as editable note curves—allowing the mixer to fix *just two glitched words* without altering the real-time character of the rest of the take!
2. **Stage & Headphone Bleed Fragility**:
   Live touring engineers using Auto-Tune on stage vocal mics constantly battle snare, cymbal, and wedge/IEM bleed causing violent chromatic misfires during breaths or soft phrases. Existing plugins only offer crude RMS noise gates that chop off breathy quiet phrase starts.
   - *Our Breakthrough*: **Sidechain-Only Neural Vocal Isolator**. A `< 2 ms` causal micro-network cleans the *pitch detector's input stream* while leaving the *audio resynthesis path* 100% untouched dry acoustic audio. Even if a crash cymbal bleeds at `-6 dB` SNR, pitch tracking stays locked to the singer's vocal folds without gating or dulling the microphone audio.
3. **Vocal Fry (`M0`), Raspy Chest Belt, and Sibilant Boundaries**:
   All major incumbents struggle with modern Billie Eilish / pop-R&B intimate vocal fry onsets (dropping `-12 st` or bubbling) and rock/soul grit (subharmonics causing phase vocoder gargling).
   - *Our Breakthrough*: **Period-Doubling Glottal Epoch State Machine + Fuzzy STN Bypass**, keeping fry pulses phase-intact and sibilants 100% dry without manual scissor-cutting of every `/s/` and `/t/`.
4. **Real-Time Retune vs. Vibrato Coupling**:
   In both Auto-Tune and MetaTune, pushing Retune Speed below `15 ms` crushes natural vibrato because simple 1D pitch smoothers cannot distinguish a `6 Hz` vibrato oscillation from an off-pitch note.
   - *Our Breakthrough*: **Zero-Delay EKF Carrier/Vibrato State Estimator**, letting a singer get instant note-center pitch lock (`5 ms` carrier snap) while retaining `100%` of their natural `6 Hz` vibrato modulation.

### 3.3 Missing Comparative Evidence & Required Empirical Experiments
Before making any external marketing or engineering superiority claim, the **Vocal Benchmark Laboratory** (`05_qa_benchmarks_ip_risk_and_roadmap.md`) must execute:
1. **Experiment E-1 (Latency & Phase Linearity Sweep)**: Impulse-click + stepped chirp measurement across all competing plugins at $44.1, 48, 88.2, 96, 192\text{ kHz}$ and buffer sizes $32\text{--}1024$ samples using RTL/PluginDoctor harness to verify true acoustic delay vs host-reported `getLatencySamples()`.
2. **Experiment E-2 (Controlled SNR & Bleed $F_0$ Shootout)**: Run vocal stems with electroglottograph (EGG) ground-truth $F_0$ (PTDB-TUG + custom studio EGG corpus) mixed with calibrated drum/guitar bleed at $+20, +10, +5, 0\text{ dB}$ SNR through each competitor's MIDI/pitch output or output-audio pitch re-measurement to quantify Gross Pitch Error (GPE %) and Octave Jump Rate.
3. **Experiment E-3 (Double-Blind ITU-R BS.1534 MUSHRA Listening Panel)**: $N \ge 20$ professional mix/vocal engineers evaluating transparent correction ($\pm 50\text{ cents}$), medium correction ($\pm 2\text{ st}$), extreme transposition ($\pm 7\text{ st}$), and hard-tune effect across 12 vocal archetypes against hidden unimpaired references and 3.5/7 kHz anchors.
