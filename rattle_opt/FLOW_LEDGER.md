# Flow Ledger — `rust-ndarray/ndarray` (`unrolled_dot`)

## 1. Session & Project Rules

- **Upstream repo:** `https://github.com/rust-ndarray/ndarray` (`master` @ `53df84ade302c5d4d49b91aa6e4a18d252d26cc2`)
- **Fork repo:** `https://github.com/offlineartisan/ndarray`
- **Effective license:** `MIT OR Apache-2.0` (root and `src/numeric_util.rs`). Permissive; `rattle-opt` may stay local or be published if requested.
- **AI policy:** None present in repository (`AI_POLICY.md` / `CONTRIBUTING.md` absent). Standard AI disclosure included in PR draft.
- **Issue-first rule:** None.
- **Base branch & template:** `master`; no PR template present.
- **Required checks:** `cargo test --release`, `cargo test --no-default-features`, `cargo +nightly fmt --all --check`, `cargo clippy -F "approx,serde,rayon"` with `RUSTFLAGS="-D warnings"`.
- **Open/recent PR overlap:** Open `#1602` touches `src/linalg/impl_linalg.rs`. Keeping native changes strictly in `src/numeric_util.rs` avoids all conflicts.
- **Host environment:** Linux `x86_64`, AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512), `rustc 1.100.1`, `cargo 1.100.1`, `rustfmt 1.11.0`, `clippy 0.1.100`, `bazel 8.4.2`.
- **Jev match (from scout dossier):** `cov=1.65`, `head=2.81`, `family=csr_dot_linalg (p=0.92)`. Local `jev_proof_match.py` invocation failed to locate body for `pub fn load_f64x4`; inspected `@rattle_dsp_proofs//dsp_core` directly.

## 2. Precision Regime & Contract

- **Regime C:** Exact rational equivalence (`dot_4way_eq_seq_q`) + finite-value & forward rounding error bound (`Near` / `Estimate`).
- Reused `@rattle_dsp_proofs//dsp_core` primitives and lemmas (0 duplicates):
  - `fir_mac64`, `fir_mac32`, `dot_seq_q`
  - `load_f64x4`, `fir_mac_fma_f64x4`, `dot4_fma64`, `dot_4way_eq_seq_q`
  - `load_f32x8`, `fir_mac_fma_f32x8`
  - `Near`, `Estimate`, `Near-of-canon`, `Near-self`, `add`, `add_product`, `check`, `given`, `mul`

## 3. Oracle & Baseline Measurements (Pending Execution)

_(To be populated after running oracle and baseline benchmark harness.)_

## 4. Proved Rattle Crates & Verification (Pending Execution)

_(To be populated after Bazel tests, dup_scan, planted-bug check, and objdump audit.)_

## 5. Optimization Triage & Native Backport (Pending Execution)

_(To be populated after implementing `perf/unrolled-dot-avx2`, running tests, planted-bug check, accuracy vs `ℚ`, cost audit, and pinned CPU-0 benchmarks.)_
