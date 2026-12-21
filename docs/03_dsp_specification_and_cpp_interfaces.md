# 03 — DSP Architecture Specification & C++20 Interface Design

---

## 1. DSP Architecture Specification (Deliverable 3)

### 1.1 Multi-Rate Front-End & Arbitrary Host Block Decoupling
DAW hosts deliver arbitrary block sizes $B \in [1, 4096]$ (including dynamic mid-playback changes in FL Studio and Logic Pro) at sample rates $f_s \in \{44.1, 48, 88.2, 96, 176.4, 192\}\text{ kHz}$.
- **Internal Micro-Hop Framing**: The real-time engine decouples host `processBlock()` size from DSP analysis cadence via a pre-allocated power-of-two SIMD ring buffer advancing at fixed physical time hops $\Delta t_{\text{hop}} = 0.5\text{ ms}$ ($24\text{ samples}$ @ $48\text{ kHz}$, $48\text{ samples}$ @ $96\text{ kHz}$).
- **Dual-Path Sample Rate Strategy**:
  - **Analysis Sidechain** (`ADR-007`): Linear-phase polyphase FIR decimation to $f_{s,\text{ana}} = 16\text{ kHz}$ (`0.345 ms` group delay, budget `< 0.35 ms`). The clean band is $0\text{--}5.3\text{ kHz}$: flat within `0.1 dB`, with everything that would fold into it ($\ge 10.7\text{ kHz}$) rejected by $\ge 60\text{ dB}$. It covers vocal $F_0$ ($40\text{--}2100\text{ Hz}$) and the $F_1\text{--}F_4$ formants, cutting correlation and CNN FLOPs by $3\times\text{--}12\times$ at $48\text{--}192\text{ kHz}$. The $5.3\text{--}8\text{ kHz}$ range is attenuated and may hold aliases; analysis features must not depend on it.
  - **Audio Synthesis Signal Path**: Runs **100% natively at the full host sample rate $f_s$** ($44.1\text{--}192\text{ kHz}$). We never downsample and upsample the primary vocal signal; ultrasonic harmonics and $10\text{--}40\text{ kHz}$ condenser microphone air remain untouched.

---

### 1.2 Engine A (Real-Time) DSP Pipeline

#### A. Breaking the 2-Period Latency Barrier: NSDF + ZFF Glottal Epoch Tracking (`ADR-008`)
Standard YIN/NSDF requires $2 T_0$ of causal samples ($25\text{ ms}$ at $80\text{ Hz}$) before emitting an unbiased pitch estimate. In **Live Stage Mode (`2.8 ms` total latency)**, we beat this naive delay using three coupled mechanisms:
1. **Zero-Frequency Filtering (ZFF) Glottal Closure Instant (GCI) Detector**:
   Passes the differentiated speech signal $s[n] = x[n] - x[n-1]$ through a cascade of two leaky zero-frequency resonators ($y_k[n] = 2 r_z y_k[n-1] - r_z^2 y_k[n-2] + y_{k-1}[n]$, $r_z = 0.992$ @ $16\text{ kHz}$) minus a causal local running-mean trend over the prior pitch period estimate $\hat{T}_{0,k-1}$. Negative-to-positive zero crossings of the trend-removed signal yield one coarse instant per period. The **glottal closure epoch $t_m$** is the AR(10) residual pulse next to it, within $\pm 1.5\text{ samples}$ ($< 0.1\text{ ms}$) for $F_0 \le 280\text{ Hz}$.
2. **Burg AR(10) Inverse Filter**:
   Every $5\text{ ms}$ a Lattice-Burg $p=10$ autoregressive model is fitted to the last $10\text{--}25\text{ ms}$. Its prediction residual removes the vocal tract and exposes each closure as an isolated pulse. The NSDF itself correlates measured samples only, over one period of the profile's pitch floor.
3. **Subsample Parabolic + Instantaneous Phase Lock**:
   Peak lag $\hat{\tau}$ of the NSDF is refined via 3-point parabolic interpolation, then phase-locked to the inter-epoch interval $\Delta t_m = t_m - t_{m-1}$, achieving `< 2.5 cent` tracking accuracy on sustained vowels.

#### B. Vocal Fry (`M0`) & Subharmonic Bifurcation Detector (`ADR-009`)
For consecutive glottal epochs $\{t_{m-3}, t_{m-2}, t_{m-1}, t_m\}$ with peak excitation amplitudes $\{a_{m-3}, a_{m-2}, a_{m-1}, a_m\}$, we compute the **Period-Doubling Index (PDI)**:
$$\text{PDI}_m = \frac{|(t_m - t_{m-1}) - (t_{m-1} - t_{m-2})|}{t_m - t_{m-2}} + \lambda_a \frac{|a_m - a_{m-1}|}{a_m + a_{m-1}}$$
The two intervals and amplitudes are read from the AR(10) residual within one NSDF period, because the NSDF reports both cycles as one period in fry. When the second pulse is at least $0.7$ times as strong as the first:
- Phonation state transitions to `PhonationState::VocalFryM0`.
- Instead of chasing the $-12\text{ st}$ subharmonic period, the target pitch quantizer locks to the modal $2 F_0$ harmonic continuation (or holds `ratio = 1.0` in Natural Mode), completely eliminating octave-drop glitches on intimate pop/R&B vocal onsets.

#### C. Coupled Extended Kalman Filter (EKF) Carrier-Vibrato Decomposer
The output is extrapolated by the age of the pitch measurement, and note changes are assigned to the carrier by a cumulative sum test (`ADR-009`).

At each $0.5\text{ ms}$ hop, measured pitch in cents $z_k = 1200 \log_2(\hat{F}_{0,k} / 440)$ updates a 5-state EKF:
$$\mathbf{x}_k = \begin{bmatrix} c_k & \dot{c}_k & v_k & v_{\perp,k} & \omega_{v,k} \end{bmatrix}^\top$$
where $c_k$ is the **Note Carrier Center** (cents), $\dot{c}_k$ is intentional portamento velocity (cents/s), $(v_k, v_{\perp,k})$ is the quadrature vibrato oscillator state, and $\omega_{v,k} \in [2\pi \cdot 4.0, 2\pi \cdot 8.2]\text{ rad/s}$ is the adaptive vibrato angular frequency:
$$z_k = c_k + v_k + \eta_k, \qquad \text{Var}(\eta_k) = \sigma_0^2 / \max(\text{conf}_k^2, 0.05)$$
- **Zero-Delay Decoupled Correction Law**:
  Let $q(c_k)$ be the musically quantized target scale note (in cents) and $\gamma_{\text{retune}}(\dot{c}_k)$ be the Phoneme-Velocity-Adaptive retune gain:
  $$c_k^{\text{out}} = c_k + g_k \cdot \big(q(c_k) - c_k\big), \qquad p_k^{\text{target}} = c_k^{\text{out}} + \beta_{\text{vib}} \, v_k$$
  - Setting $\tau_{\text{retune}} = 2\text{ ms}$ and $\beta_{\text{vib}} = 1.0$ snaps the note center to exact equal/custom temperament in $2\text{ ms}$ while preserving **100% of natural vibrato depth and phase** with zero lookahead!
  - Setting $\tau_{\text{retune}} = 0\text{ ms}$ and $\beta_{\text{vib}} = 0.0$ yields instant iconic hard-tuning.

The shift that is applied, the hysteresis of $q$, and the meaning of the retune parameters are defined in `ADR-013`, as amended by `ADR-015`. The implementation is `RetuneLaw` in `aura/synthesis/retune_law.hpp`.

#### D. Glottal Source-Filter LP-PSOLA + Sub-Band Formant Warping
The band above the crossover is never transposed, and THD+N is measured below it (`ADR-011`).
Pitch marks, the tract model, the formant refit and the low-confidence fallback are detailed in `ADR-012`. The implementation is `GlottalPsola` in `aura/synthesis/glottal_psola.hpp`.

1. **Pitch-Adaptive Weighted Linear Prediction (WLP) Inverse Filtering**:
   To avoid LPC locking onto soprano harmonics, autocorrelation lags are weighted by an attenuated short-time pitch-lag comb window before Levinson-Durbin recursion of order $P = \text{clamp}(\lfloor f_s / 1000 \rfloor + 4, 14, 48)$ (operating on the $< 12\text{ kHz}$ vocal-tract band via a complementary linear-phase Linkwitz-Riley / FIR crossover at $11\text{ kHz}$, keeping $> 11\text{ kHz}$ air phase-coherent!).
   Inverse filtering $e[n] = x_{\text{low}}[n] + \sum_{i=1}^P a_i x_{\text{low}}[n-i]$ produces the flattened **glottal excitation residual $e[n]$**.
2. **Epoch-Synchronized Asymmetric Hanning PSOLA on Excitation $e[n]$**:
   Synthesis pitch marks $t_s$ advance by $\Delta t_s = T_{0,\text{detected}} / \rho_k$ where pitch shift ratio $\rho_k = 2^{(p_k^{\text{target}} - z_k)/1200}$.
   Each synthesis grain extracts an asymmetric pitch-synchronous window ($1.0 T_0$ pre-GCI, $1.2 T_0$ post-GCI) around the nearest causal input GCI $t_m$, preserving the sharp glottal closure discontinuity without double-pulsing.
   - *Classic Snap Mode*: Bypasses the inverse/forward vocal-tract filter and runs single-cycle GCI-anchored resampling directly on $x[n]$ for authentic 1990s/2000s formant-coupled hard-tune character when desired by hip-hop/pop producers.
3. **Warped Forward All-Pole Synthesis + Open-Quotient ($O_q$) Spectral Tilt Compensation**:
   When pitch shifts upward by $\rho_k > 1$, human singers naturally increase glottal closure sharpness (+2 to +4 dB/oct spectral tilt); naive formant preservation sounds dull/muffled on big upward shifts. We apply a warped frequency-domain bilinear all-pole filter $\tilde{A}(z)$ (controlling Formant Shift $\alpha_F \in [0.5, 2.0]$ via 1st-order all-pass frequency warping $z^{-1} \leftarrow \frac{z^{-1} - \mu}{1 - \mu z^{-1}}$) cascaded with a subtle 1-pole physiologic glottal tilt shelf proportional to $\log_2(\rho_k)$.
4. **0-Shift Bit-Transparency Crossfade**:
   Whenever $|\rho_k - 1.0| < 10^{-4}$, $|\alpha_F - 1.0| < 10^{-4}$, and synthesis phase offset $\Delta \phi \to 0$, the synthesis read pointer smoothly phase-locks back onto the exact integer delay line $x[n - D]$, yielding bit-transparent dry pass-through ($< -120\text{ dBFS}$).

---

### 1.3 Engine B (Offline / ARA2 High-Fidelity) DSP Pipeline

1. **Two-Stage Fuzzy Sine-Transient-Noise (STN) Decomposition**:
   - Multi-resolution STFT ($N_1 = 2048$, $N_2 = 512$ scaled linearly with $f_s / 48000$).
   - Median filter anisotropy along time ($L_t = 17$ frames) vs. frequency ($L_f = 17$ bins):
     $$R_s(k,m) = \frac{H_{\text{time}}(k,m)}{H_{\text{time}}(k,m) + H_{\text{freq}}(k,m)}, \quad R_t(k,m) = 1 - R_s(k,m)$$
   - Smooth raised-cosine fuzzy membership functions partition $X(k,m) = M_S X + M_T X + M_N X$ with **exact identity sum** $M_S + M_T + M_N \equiv 1$.
2. **Adaptive Quasi-Harmonic Model with Residual Source-Filter (aQHM-RSF)**:
   - On edited vocal regions, harmonic partials $h = 1 \dots H$ ($H = \lfloor \min(16000, f_s/2) / F_0(t) \rfloor$) are tracked via iterative QHM least-squares amplitude/frequency/slope refinement around the bidirectional $F_0(t)$ curve.
   - Instantaneous synthesis phase of harmonic $h$ integrates continuously:
     $$\Phi_h(t) = \Phi_h(t_0) + 2\pi h \int_{t_0}^{t} F_0^{\text{target}}(\tau(u)) \, du + \Delta\phi_{h,\text{tract}}\!\left(h F_0^{\text{target}}(t)\right)$$
     where $\tau(u)$ is the ARA time-warp mapping and $\Delta\phi_{h,\text{tract}}$ is the minimum-phase response derived via Hilbert transform (cepstral causal projection) of the Iterative True Envelope $V_{\text{TE}}(\omega, t)$—**preserving vertical inter-harmonic glottal pulse shape** and completely eliminating phase-vocoder dispersion!
   - Transient stream $x_T[n]$ is translated intact to warped anchor timestamps via sample-accurate peak alignment (0% stretching of plosive burst envelopes).
   - Noise/aspiration stream $x_N[n]$ is time-scaled via pitch-decorrelated WSOLA and spectrally reshaped only if Formant Shift $\alpha_F \neq 1.0$.

---

## 2. C++20 API & Interface Specifications (Deliverable 6)

All core headers reside under `include/aura/` and compile cleanly with `-fno-exceptions -fno-rtti -Wall -Wextra -Werror` and Clang Real-Time Sanitizer `[[clang::nonblocking]]` annotations.

### 2.1 Core Types & Real-Time Memory Arena (`aura/core/types.hpp`)

```cpp
#pragma once
#include <cstdint>
#include <cstddef>
#include <span>

#if defined(__clang__) && __has_cpp_attribute(clang::nonblocking)
  #define AURA_RT_SAFE [[clang::nonblocking]]
#else
  #define AURA_RT_SAFE
#endif

namespace aura {

enum class EngineQualityProfile : uint8_t {
    RealTimeLiveStage = 0,   // <= 2.8 ms algorithmic latency
    RealTimeStudioHQ  = 1,   // <= 7.5 ms algorithmic latency
    OfflineARAStudio  = 2    // Unconstrained lookahead, tile-rendered
};

enum class PhonationState : uint8_t {
    Silence    = 0,
    Unvoiced   = 1,  // Sibilants /f/, /s/, /sh/, aspiration
    Plosive    = 2,  // Sharp transient burst /p/, /t/, /k/, glottal click
    ModalVoice = 3,  // Normal periodic phonation (M1/M2/Falsetto)
    VocalFryM0 = 4   // Subharmonic / period-doubled creaky voice
};

struct StreamSpec {
    double   sample_rate_hz   = 48000.0;
    uint32_t max_block_frames = 4096;
    uint32_t num_channels     = 1;
    EngineQualityProfile profile = EngineQualityProfile::RealTimeLiveStage;
};

// Pre-allocated linear bump arena used exclusively during prepare()
class PreallocatedArena {
public:
    explicit PreallocatedArena(std::span<std::byte> backing) noexcept;
    [[nodiscard]] void* allocate_aligned(std::size_t bytes, std::size_t alignment = 64) noexcept;
    void reset() noexcept;
    [[nodiscard]] std::size_t bytes_used() const noexcept;
};

struct AudioBlockView {
    const float* const* inputs  = nullptr;
    float* const*       outputs = nullptr;
    uint32_t            num_channels = 1;
    uint32_t            num_frames   = 0;
    int64_t             timeline_sample_pos = 0; // Host transport position
};

} // namespace aura
```

### 2.2 Vocal Analysis Frame & Analyzer Interface (`aura/analysis/vocal_analyzer.hpp`)

```cpp
#pragma once
#include "aura/core/types.hpp"
#include <array>

namespace aura::analysis {

// Fixed-size POD (128 bytes, cache-line aligned) emitted every 0.5 ms hop
struct alignas(64) VocalAnalysisFrame {
    int64_t        sample_timestamp     = 0;
    float          f0_hz                = 0.0f;   // Raw instantaneous F0
    float          carrier_cents        = 0.0f;   // EKF-separated note center (rel A4=440)
    float          carrier_vel_cents_s  = 0.0f;   // Portamento velocity
    float          vibrato_cents        = 0.0f;   // EKF-separated 4..8 Hz modulation
    float          vibrato_rate_hz      = 5.5f;
    float          pitch_confidence     = 0.0f;   // [0.0, 1.0] fused NSDF + CNN posterior
    float          period_doubling_idx  = 0.0f;   // M0 vocal fry indicator
    float          transient_ratio      = 0.0f;   // Fuzzy-STN transient membership [0, 1]
    float          noise_ratio          = 0.0f;   // Aspiration / sibilant ratio [0, 1]
    float          rms_dbfs             = -120.f;
    float          open_quotient_est    = 0.6f;   // Glottal spectral tilt proxy
    int32_t        latest_gci_offset    = -1;     // Sample offset of GCI within hop (-1 if none)
    PhonationState phonation            = PhonationState::Silence;
    uint8_t        midi_note_nearest    = 69;
    uint16_t       reserved_pad         = 0;
    std::array<float, 4> formants_hz    = {500.f, 1500.f, 2500.f, 3500.f}; // F1..F4 telemetry
};
static_assert(sizeof(VocalAnalysisFrame) == 128);

// Asynchronous neural prior posted lock-free from verifier worker to RT thread
struct NeuralPitchPrior {
    int64_t reference_sample_pos = 0;
    float   f0_prior_hz          = 0.0f;
    float   voicing_prob         = 0.0f;
    float   octave_up_prob       = 0.0f;
    float   octave_down_prob     = 0.0f;
};

class IRealTimeVocalAnalyzer {
public:
    virtual ~IRealTimeVocalAnalyzer() = default;

    [[nodiscard]] virtual std::size_t required_arena_bytes(const StreamSpec& spec) const noexcept = 0;
    virtual void prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept = 0;
    virtual void reset() noexcept AURA_RT_SAFE = 0;

    // Incorporates latest async neural verifier prior without blocking
    virtual void apply_neural_prior(const NeuralPitchPrior& prior) noexcept AURA_RT_SAFE = 0;

    // Processes one 0.5 ms sub-block and writes analysis telemetry
    virtual VocalAnalysisFrame analyze_hop(
        std::span<const float> mono_hop_samples,
        int64_t sample_timestamp) noexcept AURA_RT_SAFE = 0;
};

} // namespace aura::analysis
```

### 2.3 Musical Brain, Retune Parameters & Synthesizer Interfaces (`aura/synthesis/vocal_engine.hpp`)

```cpp
#pragma once
#include "aura/analysis/vocal_analyzer.hpp"

namespace aura {

enum class CharacterMode : uint8_t {
    OrganicSourceFilter = 0, // Transparent DAP/True-Envelope formant-decoupled
    ClassicGlottalSnap  = 1, // Iconic 0ms formant-coupled hard-tune snap
    HybridModernPop     = 2  // Tight carrier snap + preserved natural chest formants
};

struct ScaleMask {
    // 12-tone or up to 36-tone microtonal active degree bitmask + cent offsets
    uint64_t active_degrees_mask   = 0xFFF; // Chromatic default
    uint8_t  degrees_per_octave    = 12;
    uint8_t  root_key              = 0;     // 0 = C .. 11 = B
    float    concert_a4_hz         = 440.0f;
    std::array<float, 36> degree_cent_offsets{};
};

struct RetuneParameters {
    ScaleMask     scale{};
    CharacterMode character              = CharacterMode::OrganicSourceFilter;
    float         retune_speed_ms        = 15.0f;  // [0.0, 400.0] acts on carrier_cents
    float         transition_scoop_pct   = 35.0f;  // [0.0, 100.0] preserves consonant onset glides
    float         humanize_pct           = 20.0f;  // [0.0, 100.0] relaxes sustained notes
    float         vibrato_depth_pct      = 100.0f; // [0.0, 200.0] acts on EKF vibrato_cents
    float         formant_shift_st       = 0.0f;   // [-12.0, +12.0] semitones
    float         throat_length_pct      = 100.0f; // [70.0, 140.0] bilinear warp
    bool          preserve_formants      = true;
    bool          protect_vocal_fry      = true;
    bool          sidechain_bleed_filter = false;  // Live stage mic bleed isolation
    bool          midi_target_override   = false;
    float         midi_target_cents      = 0.0f;
    float         dry_wet_mix            = 1.0f;
};

// Unified Engine A Real-Time Processor
class RealTimeVocalEngine {
public:
    [[nodiscard]] std::size_t required_arena_bytes(const StreamSpec& spec) const noexcept;
    void prepare(const StreamSpec& spec, PreallocatedArena& arena) noexcept;
    void reset() noexcept AURA_RT_SAFE;

    [[nodiscard]] uint32_t latency_samples() const noexcept AURA_RT_SAFE;

    // Guaranteed lock-free, allocation-free, bounded WCET
    void process(
        const AudioBlockView& block,
        const RetuneParameters& params) noexcept AURA_RT_SAFE;
};

} // namespace aura
```

### 2.4 Unified Document & ARA2 Note-Trajectory Graph (`aura/model/vocal_document.hpp`)

```cpp
#pragma once
#include "aura/analysis/vocal_analyzer.hpp"
#include <memory>
#include <vector>

namespace aura::model {

struct NoteObject {
    uint64_t note_id              = 0;
    int64_t  start_sample         = 0;
    int64_t  vowel_nucleus_sample = 0; // Separates unvoiced/scoop attack from tonal core
    int64_t  end_sample           = 0;
    float    detected_mean_cents  = 0.0f;
    float    target_pitch_cents   = 0.0f; // User drag offset + scale snap
    float    pitch_drift_macro    = 1.0f; // [0.0 = flat line, 1.0 = original drift]
    float    vibrato_macro        = 1.0f; // [0.0 = flat, 1.0 = natural, 2.0 = exaggerated]
    float    formant_shift_st     = 0.0f;
    float    gain_db              = 0.0f;
    float    time_warp_end_ratio  = 1.0f;
    bool     is_sibilant_or_breath = false;
};

// Immutable Copy-On-Write Region Snapshot shared atomically with ARA PlaybackRenderer
struct RegionSnapshot {
    uint64_t                            revision_id = 0;
    double                              sample_rate = 48000.0;
    std::vector<NoteObject>             notes;
    std::vector<float>                  fine_pitch_offset_lut_cents; // 0.5 ms resolution
    std::vector<float>                  fine_formant_lut_st;
    std::vector<int64_t>                time_anchor_map;

    // Promotes captured Real-Time telemetry directly into editable ARA NoteObjects!
    static std::shared_ptr<const RegionSnapshot> from_realtime_telemetry(
        std::span<const analysis::VocalAnalysisFrame> frames,
        const RetuneParameters& active_rt_params);
};

} // namespace aura::model
```
