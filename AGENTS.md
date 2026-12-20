# AGENTS.md — Universal AI Agent & Engineering Rules

All AI coding agents (Claude, Antigravity, Codex, Cursor) working in this repository must follow the exact engineering constitution defined in:

- **[CLAUDE.md](CLAUDE.md)** — Operational quick-reference, build/test commands, and non-negotiable invariants.
- **[docs/08_coding_standards_and_engineering_rules.md](docs/08_coding_standards_and_engineering_rules.md)** — Full C++20, DSP, SIMD, Real-Time Safety, Python/`nanobind`, and Git/PR coding standards.
- **[docs/06_architecture_decision_records.md](docs/06_architecture_decision_records.md)** — Locked Architecture Decision Records (`ADR-001` to `ADR-008`).

Never bypass compiler warnings (`-Werror`), sanitizer failures (`ASan`, `UBSan`, `TSan`, `RTSan`), real-time zero-allocation traps, or `0`-shift null-test assertions.
