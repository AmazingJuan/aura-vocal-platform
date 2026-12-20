# AURA — Next-Generation Professional Vocal Processing Platform

**AURA** (*Adaptive Unified Real-Time & Analytical Vocal Processing*) is the research and systems architecture blueprint for a commercial dual-engine vocal processing platform engineered to compete with and surpass Antares Auto-Tune, Waves MetaTune, Celemony Melodyne, and Synchro Arts RePitch.

## Architecture Specification Index

All 14 required Software Architecture Deliverables, the 17-topic DSP/ML Research Survey, Competitive Analysis, Vocal Benchmark Laboratory, and 9-Phase Roadmap are organized across five core engineering documents:

1. **[01_dsp_ml_research_and_competitors.md](docs/01_dsp_ml_research_and_competitors.md)**
   - Epistemic taxonomy (`[ESTABLISHED]`, `[EXPERIMENTAL]`, `[SPECULATIVE]`).
   - Deep-dive survey of all 17 DSP & ML vocal domains ($F_0$ trackers, YIN/pYIN/NSDF, SwiftF0/PESTO/RMVPE/FCPE, PSOLA/LP-PSOLA, WSOLA, Phase Vocoders, aQHM, Fuzzy STN, True Envelope, DDSP, neural vocoders, source separation, vibrato EKF, vocal fry `M0`).
   - 14-dimension Competitive Analysis & Evidence Gap experimental protocols.
2. **[02_prd_and_system_architecture.md](docs/02_prd_and_system_architecture.md)**
   - **Deliverable 1**: Product Requirements Document (PRD).
   - **Section 7**: Measurable Engineering Performance Targets (Real-Time Live, Studio RT, Offline ARA2).
   - **Section 6**: Technical Stack Evaluation & Justification (C++20, JUCE 9, Highway SIMD, RTNeural vs. ONNX Runtime, CPU vs. GPU analysis).
   - **Deliverables 2, 4, 5**: System Architecture Document, 5-Layer Module Dependency Graph, and Dual-Engine Audio Processing Data Flows.
3. **[03_dsp_specification_and_cpp_interfaces.md](docs/03_dsp_specification_and_cpp_interfaces.md)**
   - **Deliverable 3**: Mathematical DSP Architecture Specification (Predictive AR-NSDF + ZFF Glottal Closure Epochs, M0 Fry Period-Doubling Index, Zero-Delay EKF Carrier/Vibrato State-Space Decomposer, Glottal WLP-PSOLA, Fuzzy STN + aQHM-RSF).
   - **Deliverable 6**: C++20 API & Interface Header Specifications (`[[clang::nonblocking]]` real-time contracts, `PreallocatedArena`, `VocalAnalysisFrame`, `RealTimeVocalEngine`, Copy-On-Write `RegionSnapshot`).
4. **[04_threading_rt_safety_and_ml_architecture.md](docs/04_threading_rt_safety_and_ml_architecture.md)**
   - **Deliverable 7**: Lock-Free Concurrency & Threading Design (SPSC queues, SeqLocks, off-RT RCU pointer reclamation solving the `std::shared_ptr` audio-thread `free()` trap).
   - **Deliverable 8**: Real-Time Safety Specification (10 Commandments, FTZ/DAZ denormal hygiene, NaN/Inf circuit breaker, Clang RTSan CI enforcement).
   - **Deliverable 9**: Hybrid Machine Learning Architecture (`AuraBleedSidechain-RT`, `AuraPitchVerifier-RT`, `AuraPitchCRF-Offline`, `AuraStemClean-Offline`, Studio EGG ground-truth corpus strategy).
5. **[05_qa_benchmarks_ip_risk_and_roadmap.md](docs/05_qa_benchmarks_ip_risk_and_roadmap.md)**
   - **Deliverable 10**: 5-Tier Automated Testing & Chaos Fuzzing Strategy.
   - **Deliverable 11**: Vocal Benchmark Laboratory (`AVBC-v1` 11 vocal stress scenarios, EGG ground-truth metrics, calibrated ITU-R BS.1534 MUSHRA double-blind listening protocol).
   - **Deliverable 12**: Intellectual Property, Patent FTO Landscape, SBOM License Hygiene & Non-Intrusive Cryptographic Activation.
   - **Deliverable 13**: 9-Phase Incremental Development Roadmap & MV-Team/Compute Resource Plan.
   - **Deliverable 14**: Technical Risk Register & Fallback Mitigations.
6. **[06_architecture_decision_records.md](docs/06_architecture_decision_records.md)**
   - **Locked ADRs (`ADR-001` to `ADR-014`)**: Co-execution C++20/`nanobind` kickoff, pitch-floor adaptive latency profiles (`2.2 ms` / `2.8 ms` / `4.4 ms`), JUCE 9 + pure C++20 core split, IP-clean vocal FTO boundary, CPU-SIMD real-time law, and 0-shift bit-transparency mandate.
7. **[07_commercial_pricing_and_valuation.md](docs/07_commercial_pricing_and_valuation.md)**
   - **Commercial Strategy & M&A Valuation**: Competitor price benchmarking, 3-tier B2C/Pro + Rent-to-Own + OEM Embedded C++ SDK pricing strategy, and realistic music-tech M&A exit valuation multiples.
8. **[08_coding_standards_and_engineering_rules.md](docs/08_coding_standards_and_engineering_rules.md)** & **[CLAUDE.md](CLAUDE.md)** / **[AGENTS.md](AGENTS.md)**
   - **Repository Coding Constitution**: Strict 5-layer dependency graph, C++20 `-fno-exceptions -fno-rtti` rules, physical unit naming suffixes, `FP64` filter-coefficient hygiene, two-phase `prepare/process` zero-allocation contracts, variable-block determinism, and PR/Issue workflow.

## Building and Trying It

```bash
cmake --preset plugins && cmake --build build/plugins --config Release --parallel
```

`build/plugins/dist` then holds AURA Live (VST3, CLAP, standalone application, AU on macOS), the ARA2 skeleton and the command-line tool. Ready-made builds are attached to every CI run as artifacts. On Linux, install the packages named in `.github/workflows/ci.yml` first.

```bash
aura_cli voice.wav tuned.wav --key A --scale minor --retune-ms 10
```
