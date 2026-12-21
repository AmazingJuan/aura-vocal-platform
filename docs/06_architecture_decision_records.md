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

## ADR-003: Commercial Plugin Wrapper & UI Stack (JUCE 9 Commercial + Pure C++20 Core)
- **Status**: **LOCKED** (framework version and licence tier amended by `ADR-014`)
- **Decision**:
  - `aura_core`, `aura_analysis`, `aura_synthesis`, and `aura_document_model` remain **100% pure ISO C++20 with zero JUCE headers**.
  - Host integration uses **JUCE 9 (proprietary licence, `ADR-014`)** + `clap-juce-extensions`, targeting **CLAP, VST3, AUv2, Standalone, and ARA2** from day one, plus a built-in **Non-ARA Transfer Cache** fallback for DAWs lacking native ARA2 support; Avid **AAX** wrapper signing joins in Phase 7/9.
  - Graphics rendering uses JUCE 9 hardware-accelerated **Direct2D (Windows) / Metal & CoreGraphics (macOS)** custom immediate-mode vector timeline canvas at 60/120 FPS (avoiding heavy embedded Chromium/WebView memory bloat across 50 plugin instances).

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

## ADR-007: 16 kHz Analysis Sidechain with a 5.3 kHz Clean Band
- **Status**: **LOCKED**
- **Decision**: The analysis sidechain of Engine A runs at **$16\text{ kHz}$** for all real-time pitch, epoch and neural features (Issues `#7`–`#9`). Its guaranteed clean band is **$0\text{--}5.3\text{ kHz}$**, replacing the earlier $7.5\text{ kHz}$ figure in `docs/03` §1.1.
- **Contract**, at every supported host rate and in every polyphase branch of `SidechainDecimator`:
  - Group delay $< 0.35\text{ ms}$, exactly linear phase.
  - Passband ripple $\le 0.1\text{ dB}$ up to $5.3\text{ kHz}$.
  - Rejection $\ge 60\text{ dB}$ from $10.7\text{ kHz} = 16 - 5.3\text{ kHz}$, so cymbal and sibilant energy above that edge cannot alias into the clean band.
  - $5.3\text{--}8\text{ kHz}$ is a transition region: attenuated, possibly aliased, and not to be used as a feature.
- **Rationale**: A linear-phase filter with less than $0.35\text{ ms}$ of delay spans less than $0.7\text{ ms}$, and the time-bandwidth limit of that span makes a $7.5\text{ kHz}$ passband at a $16\text{ kHz}$ output rate impossible at $60\text{ dB}$ rejection. The $5.3\text{ kHz}$ band covers $F_0 \le 2.1\text{ kHz}$ and $F_1\text{--}F_4$.
- **Alternative rejected**: A $24\text{ kHz}$ sidechain would reach $7.5\text{ kHz}$ within the same delay, at roughly $1.5\times$ the analysis and inference cost and with changed neural model specifications. Revisit only if the voicing features of Issue `#9` prove to need content above $5.3\text{ kHz}$, and before its models are trained.

## ADR-008: Measured-Sample NSDF and Residual-Anchored Epochs (Amends ADR-002)
- **Status**: **LOCKED**
- **Decision**: The three latency profiles of `ADR-002` stay unchanged. Within them:
  1. The NSDF correlates **measured samples only**. The $3.5\text{ ms}$ AR(10) forward extrapolation named in `ADR-002` and `docs/03` §1.2.A is removed.
  2. The Burg AR(10) model is kept as an **inverse filter**. Glottal closures are read from the pulse of its prediction residual; the zero-frequency filter only selects which pulse belongs to each period.
- **Rationale** (numpy prototype, LF testbench, steady voices from $45$ to $1600\text{ Hz}$):
  - Extrapolated samples in the correlation window raised the pitch error to as much as $5.4\text{ cents}$ with the best window tried, above the $2.5\text{ cent}$ limit. Measured samples alone stayed within $0.53\text{ cents}$.
  - Using the extrapolation only to choose the pitch candidate did not speed up voice onsets: of 28 cases it locked earlier in 6, equally fast in 9 and later in 13.
  - Zero crossings of the zero-frequency filter alone missed the closure by $1\text{--}106$ samples, depending on pitch and voice quality.
- **Limits**:
  - The $\pm 1.5\text{ sample}$ epoch accuracy holds up to $280\text{ Hz}$. With strong aspiration noise on a breathy /u/, about $0.1\%$ of the closures at $45\text{ Hz}$ still miss it. Above $280\text{ Hz}$ the detector can pick a neighbouring residual pulse, so consumers must space their pitch marks by the NSDF period.
  - An epoch can be confirmed up to $7\text{ ms}$ after the closure at the lowest pitches, which exceeds the audio latency. Pitch marks there must be predicted from earlier epochs.
  - Aspiration noise on a pressed /u/ above about $1.1\text{ kHz}$ can cause octave errors.
  - All figures come from synthetic voices; recorded EGG takes do not exist yet.

## ADR-009: Fry Detection on the Glottal Residual and Delay-Compensated Vibrato
- **Status**: **LOCKED**
- **Decision** (replaces the detection rules of `docs/03` §1.2.B, extends §1.2.C):
  1. **Fry**: the period-doubling index is measured on the AR(10) residual, not on consecutive detected epochs. In fry the NSDF reports two glottal cycles as one period; a residual pulse in the middle half of that period, at least $0.7$ times as strong as the main one, marks the doubling. The pitch is then corrected to the modal $2 F_0$.
  2. **Vibrato**: the Kalman filter output is extrapolated by the known age of the pitch measurement.
  3. **Note changes**: a cumulative sum test on the innovations assigns them to the carrier, and the measurement noise is estimated online.
- **Rationale** (LF testbench):
  - Once the NSDF locks to the doubled period, usually only one closure per doubled cycle is detected, so an index over consecutive epochs sees no alternation.
  - The NSDF describes pitch $10\text{--}25\text{ ms}$ in the past. Uncompensated, a $5.5\text{ Hz}$ vibrato arrives $21^\circ\text{--}50^\circ$ late; compensated, at most $3.4^\circ$.
  - Without the note test, a $200\text{ cent}$ step appeared as a false vibrato of up to $119\text{ cents}$ and the carrier needed $0.3\text{ s}$ to settle.
- **Limits**:
  - Doubling is only considered below $110\text{ Hz}$ of doubled rate. Fry whose doubled rate lies below the profile's pitch floor is reported as unvoiced.
  - Strong aspiration on a breathy /u/ near $45\text{ Hz}$ can be mistaken for fry.
  - Slides of about $60\text{ ms}$ still leak up to $27\text{ cents}$ into the vibrato.
  - The spectral centroid rule of §1.2.B is not used. `S04` and `S09` recordings do not exist yet; all figures are synthetic.

## ADR-010: Minimum-Phase Sidechain Mask and Advisory Neural Prior
- **Status**: **LOCKED**
- **Decision** (details `docs/04` §3.2 M1–M2):
  1. `AuraBleedSidechain-RT` returns 32 band gains per $2\text{ ms}$ hop. They act on the **next** hop as a 64-tap **minimum-phase** filter, sample by sample, so the sidechain gains no block delay. Pitch and epoch detection both read the filtered signal. The output audio never passes through it.
  2. `AuraPitchVerifier-RT` hears the **unfiltered** sidechain, as in training. One polling worker ($2\text{ ms}$ period) serves all instances, because waking a thread from the audio thread takes a system call.
  3. The prior is **advisory**: it may only choose between peaks that the NSDF measured itself, within four semitones of the prior and at most $0.3$ below the highest peak. It never creates a pitch and never mutes one. Its weight decays with $\tau = 25\text{ ms}$ once it is older than $46\text{ ms}$, the age that a worker in good health delivers.
  4. Both networks run on our own Highway kernels instead of RTNeural. The weights are compiled into the library, and the build stops if a file differs from its SHA-256 in `models/manifest.json`.
- **Rationale**:
  - Gate of Issue `#9` on singers, drum packs and rooms held out of training, at $+5\text{ dB}$: gross pitch errors fall from $12.0\,\%$ to $3.5\,\%$ ($-71\,\%$), and voiced recall rises by $5.8$ points.
  - Complete C++ tracker on a smaller held-out sample at $48\text{ kHz}$, $+5\text{ dB}$: $7.6\,\%$ alone, $2.05\,\%$ with the mask, $2.02\,\%$ with mask and verifier; voicing errors $11.5\,\%$, $2.6\,\%$ and $2.2\,\%$.
  - On synthetic voices under synthetic drums at $+5\text{ dB}$, $62\,\%$ of the glottal closures are found in the filtered signal and $49\,\%$ in the unfiltered one.
- **Limits**:
  - The reference pitch comes from our own detector on the clean take, checked against published curves. Recordings with EGG do not exist yet.
  - With the verifier connected, output depends on when its answers arrive. Block-size invariance is guaranteed without it. With host blocks well above $46\text{ ms}$ the prior has little influence.
  - The verifier needs $139\text{ µs}$ per $8\text{ ms}$ on an i7-1185G7, not the planned $55\text{ µs}$. The bleed network needs $2.6\text{ µs}$ per $2\text{ ms}$.
  - The plugin layer still has to raise the worker's thread priority (`docs/04` §1.1).

## ADR-011: Untouched Air Band and Band-Limited THD+N Measurement
- **Status**: **LOCKED**
- **Decision** (clarifies `docs/02` §2 and `docs/03` §1.2.D for Engine A):
  1. The band above the $11\text{ kHz}$ crossover is **never transposed**. It passes as $H_{\text{high}} = 1 - H_{\text{low}}$ of a complementary linear-phase FIR, delayed together with the processed band.
  2. The THD+N limits ($\le -72\text{ dB}$ Live, $\le -80\text{ dB}$ Studio) apply to the **processed band only**: from $0\text{ Hz}$ to the clean passband edge, up to which $H_{\text{high}}$ rejects $\ge 80\text{ dB}$. The crossover's transition ramp lies above that edge and is not measured.
  3. The FIR's group delay is part of the synthesis delay line. It never adds to the latency of the profile ($2.2$ / $2.8$ / $4.4\text{ ms}$, `ADR-002`).
  4. The test vowels must be band-limited, so that aliasing of the LF source does not hide the result.
- **Rationale** (numpy prototype, steady LF vowels at $48\text{ kHz}$, $110\text{--}883\text{ Hz}$): under a pitch shift the untouched air keeps the original harmonics. Measured over the full band it contributes $-51$ to $-58\text{ dB}$ on its own, so no synthesizer could meet $-72\text{ dB}$.
- **Alternative rejected**: transposing the full band would meet the original wording, but would lose the microphone's original air whenever a correction is active.
- **Limits**: the figure says nothing about how the original air sounds next to a transposed voice. That is left to the listening tests.

---

## ADR-012: Waveform-Locked Pitch Marks and Refitted Formant Warping
- **Status**: **LOCKED**
- **Decision** (refines `docs/03` §1.2.D and Risk `R-02`):
  1. **Pitch marks** are spaced by a period measured on the host-rate waveform: least squares between neighbouring cycles, started from the NSDF period. Detected closures only place the marks within the period, below $280\text{ Hz}$ and outside a dead zone of $0.15$ periods.
  2. **Tract model**: autocorrelation of a Hann segment of whole periods ($\ge 20\text{ ms}$) that ends on a pitch mark, with a Gaussian lag window of $\max(40\text{ Hz}, 0.5 F_0)$. The lag window takes the place of the comb weighting in §1.2.D. Reflection coefficients are averaged over $20\text{ ms}$, weighted by energy.
  3. **Formant shift**: the envelope is sampled along the bilinear all-pass frequency curve and refitted as an all-pole filter in direct form. Lowering formants by a factor $r$ raises the order to $P / r$, at most $128$.
  4. **Low confidence** ($< 0.55$): the same grains are taken from the waveform instead of the residual, with the period held. Both sources share their marks, so the crossfade is coherent.
  5. **Return to the delay line**: at neutral settings the output marks slide onto the input marks by at most $1\,\%$ of a period each. Once they coincide, the shifted signal fades into the delayed input.
- **Rationale** (C++, real tracker in the loop, steady band-limited vowels /a i u/, $82\text{--}883\text{ Hz}$, $\pm 2\text{ st}$):
  - THD+N is at most $-80\text{ dB}$ at $44.1\text{ kHz}$ and $-82\text{ dB}$ at $48\text{ kHz}$ (Live and Studio), $-86\text{ dB}$ at $96$ and $192\text{ kHz}$ (Studio).
  - $0.01\text{ samples}$ of mark jitter already cost about $-60\text{ dB}$, and detected closures jitter by whole samples.
  - An order-48 refit misses formants lowered by an octave by $4\text{ dB}$ rms; order 96 by $0.03\text{ dB}$. A filter built from 48 all-passes would be exact, but took $132\text{ ns}$ per sample.
- **Cost** (i7-1185G7, $48\text{ kHz}$, 64-sample blocks, synthesizer only): $0.8\,\%$ of one core, $1.04\,\%$ with moved formants. The tracker adds $0.41\,\%$ (Universal, bleed filter off), which stays below the $1.5\,\%$ budget. At $192\text{ kHz}$ the synthesizer needs $3.0\text{--}3.6\,\%$.
- **Limits**:
  - Pitch and formants moved together reach only $-67\text{ to }-76\text{ dB}$ THD+N.
  - At $192\text{ kHz}$ a formant lowered by an octave lands up to $4\,\%$ off.
  - Returning to bit-exact output takes up to 50 periods after a shift ends.
  - The tracker rarely reports voice below a confidence of $0.6$, so strongly distorted voice mostly takes the dry bypass instead of the fallback.
  - The THD+N measurement does not see modulation within $10\text{ Hz}$ of a harmonic. All figures are synthetic: no `S09` recordings and no listening tests yet.

---

## ADR-013: Retune Law that Adds Only the Correction, and the Engine that Joins It
- **Status**: **LOCKED** (pull request `#39` of Issue `#12` merged; amended by `ADR-015`)
- **Decision** (refines `docs/03` §1.2.C and §2.3):
  1. The shift of a hop is $s = k + (\beta_{\text{vib}} - 1)\,v$, where $k$ follows $q(c) - c$ with the time constant `retune_speed_ms`. It replaces $p^{\text{target}} - z$: the measured pitch $z$ is not needed, so its noise never reaches the sound and an uncorrected voice gets a shift of exactly $0$ (`ADR-006`).
  2. Carrier and vibrato are evaluated for the **moment the synthesizer is working on**, one audio latency before the newest sample.
  3. The scale quantizer holds its note until another one is $20\text{ cents}$ nearer. (Replaced by `ADR-015`.)
  4. **Transition Scoop** lengthens the time constant up to $21\times$ while the carrier moves fast; **Humanize** up to $9\times$ on notes held beyond $0.15\text{ s}$. Both multiply it, so a retune time of $0$ stays instantaneous.
  5. Vocal fry is not corrected while `protect_vocal_fry` is set, except in Classic Snap. Modern Pop never corrects more slowly than $5\text{ ms}$.
  6. `RealTimeVocalEngine` takes one or two channels, which share the analysis of their mean. `prepare()` also takes the `LatencyProfile` and returns `bool`. It is the one class of `aura::synthesis` that owns an object of `aura::analysis`.
- **Results** (synthetic voice, $48\text{ kHz}$, $60\text{ s}$ of one-second notes $30\text{--}35\text{ cents}$ off, vibrato $\pm 40\text{ cents}$): the note centres are $33.2\text{ cents}$ off before and $0.5$ after correction at default settings, with the vibrato intact. Hard snap leaves $0.3\text{ cents}$ and $\pm 5\text{ cents}$ of vibrato.
- **Cost** (i7-1185G7, one core, mono, $48\text{ kHz}$, command-line tool including file access): $1.47\,\%$ at default settings. Moved formants or the bleed filter raise it to $1.7\,\%$, **above** the $1.5\,\%$ budget. Stereo runs two synthesizers.
- **Limits**: the slowdown factors were chosen by calculation, not by listening. No recorded voices were used.

---

## ADR-014: JUCE 9 under the Starter Licence (Amends ADR-003)
- **Status**: **LOCKED** (decided by the project owner on 2026-12-20)
- **Decision**:
  1. JUCE **9.0.7** replaces JUCE 8. It is used under the proprietary **JUCE 9 End User Licence Agreement, Starter tier** (`LicenseRef-JUCE-9-Starter`): closed source, for revenue below USD 20k. The AGPL-3.0 alternative is **not** used (`ADR-004`).
  2. Pinned with it: `clap-juce-extensions` `cacbc07`, whose own CI builds against JUCE 9, and ARA SDK **2.3.0**, the version JUCE 9 requires. `cmake/AuraPluginDependencies.cmake` holds commits and hashes, `cmake/third_party.json` the licences.
  3. The ARA2 skeleton is a **separate plugin**. Hosts switch an ARA plugin to playing clips, which would bypass the live engine.
  4. ASIO is offered in the Windows standalone application under Steinberg's proprietary licence; its GPL-3.0 alternative is excluded by `ADR-004`.
- **Obligations**:
  - Move to a paid JUCE tier before the revenue limit is exceeded.
  - Sign Steinberg's ASIO agreement **before publishing** any Windows build, or build with `AURA_ENABLE_ASIO=OFF`.
- **Limits**: the tier's terms are recorded as stated by the project owner; the text of the agreement was not checked here.

---

## ADR-015: Note Changes Tuned on Recorded Voices (Amends ADR-013)
- **Status**: **PROPOSED** (locks when its pull request is merged)
- **Context**: on 57 VocalSet takes and one home recording, the corrected pitch jumped between notes while the singer passed slowly through a pitch that the scale does not hold, and whenever the pitch detector misread a few milliseconds.
- **Decision**:
  1. **Takeover**: another note replaces the current one only after it has been nearer by more than $30\,\%$ of the distance between the two. The lead, as a share of that distance, is integrated over time and has to reach $10\text{ ms}$: a pitch exactly on the new note takes $10\text{ ms}$, one that has just passed the threshold about $33\text{ ms}$. Falling below the threshold starts over. This replaces the fixed $20\text{ cents}$ of `ADR-013`.
  2. **Doubt**: until the takeover is settled, the shift rests, so the voice moves as it was sung.
  3. **Glide**: the line that the carrier follows then moves from the pitch being heard to the note, with a time constant of $0.1\text{ s}$ times **Transition Scoop**. Retune times below $5\text{ ms}$ shorten it in proportion; at $0$ notes still jump.
  4. Without any target note the line is the carrier itself, so the shift stays exactly $0$ (`ADR-006`).
- **Results** (default scoop, C minor, all 58 takes; a bounce is a note left and taken again within $0.2\text{ s}$, a step is a shift that moves by more than $80\text{ cents}$ in $20\text{ ms}$):

| | Before | After |
| :--- | ---: | ---: |
| Bounces | 4339 | 198 |
| Steps, Modern Pop $5\text{ ms}$ | 1080 | 169 |
| Steps, Organic $25\text{ ms}$ | 193 | 2 |
| Mean error on held notes, Modern Pop | $2.1$ cents | $2.5$ cents |
| Mean error on held notes, Organic | $4.5$ cents | $5.0$ cents |
| Mean distance from the scale with glides, Modern Pop | $7.8$ cents | $14.4$ cents |
| Mean distance from the scale with glides, Organic | $17.5$ cents | $21.2$ cents |

- **Independent validation** (constants frozen beforehand; none of these recordings was used to choose them; C minor; the data only measures and ships with nothing):

| Recordings | Voiced minutes | Bounces | Steps, Modern Pop | Steps, Organic | Held-note error, Modern Pop | Held-note error, Organic |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| vocadito, 40 takes | 10.5 | 8650 → 570 | 2418 → 698 | 327 → 11 | 2.9 → 3.6 cents | 5.8 → 6.8 cents |
| RAVDESS song, 23 actors | 47.7 | 84549 → 2542 | 11317 → 4233 | 725 → 33 | 4.3 → 5.2 cents | 7.6 → 9.0 cents |
| Choral Singing Dataset, 48 files | 100.7 | 97569 → 2593 | 11384 → 3483 | 2182 → 49 | 2.1 → 2.5 cents | 4.2 → 4.6 cents |
| VocalSet, the 16 other singers | 380.4 | 253395 → 16720 | 59394 → 14779 | 8854 → 203 | 2.4 → 2.9 cents | 4.7 → 5.4 cents |

- **Limits**:
  - More than half of the remaining bounces are smooth moves to a neighbouring note and back; the others follow jumps of the pitch detector.
  - The command-line tool needs about $1.5\,\%$ more processor time than before, relative to its former time.
  - Vocal fry is unchanged: in the nine fry takes only $6$ of $193$ steps came from the phonation class.
  - In hard snap notes change $10\text{--}33\text{ ms}$ later than before, and later still if the pitch keeps falling back below the threshold.
  - Judged by these counts, not by a listening test.
  - Modern Pop keeps $25\text{--}37\,\%$ of its steps on the unseen recordings, against $16\,\%$ on the tuning takes.
  - Lip trills are not solved: they are $4\,\%$ of the unseen VocalSet time and hold $29\,\%$ of its remaining Modern Pop steps. Their held-note error in Modern Pop rises from about $13$ to $27\text{--}30\text{ cents}$.
  - Rap, noisy rooms and poor microphones were not tested.
  - The constants were chosen on the same 58 takes that the **Results** table reports, so that table is **not an independent validation**; the **Independent validation** table is. The 58 takes hold five voices, and the VocalSet ones are sung vowels without lyrics. Changing one constant at a time left 93--436 bounces and the same trend for each VocalSet singer.
