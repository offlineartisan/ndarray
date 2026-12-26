# Flow Ledger — `rust-ndarray/ndarray` (`unrolled_dot`)

## 1. Session & Project Rules

- **Upstream repo:** `https://github.com/rust-ndarray/ndarray` (`master` @ `53df84ade302c5d4d49b91aa6e4a18d252d26cc2`)
- **Fork repo:** `https://github.com/offlineartisan/ndarray`
- **Topic branch (clean native Rust):** `perf/unrolled-dot-avx2` @ `2ffd4270bbe40f94d8395280370efe6c0c4e672f`
- **Effective license:** `MIT OR Apache-2.0` (root `LICENSE-MIT`, `LICENSE-APACHE`, and `src/numeric_util.rs` lines 1–7). Permissive; no copyleft flags or dependencies.
- **AI policy:** None present (`AI_POLICY.md` and `CONTRIBUTING.md` absent). Standard AI disclosure included in `PR_BODY.md`.
- **Issue-first rule:** None.
- **Base branch & template:** `master`; no PR template present.
- **Required checks:** `cargo +nightly fmt --all --check`, `RUSTFLAGS="-D warnings" cargo clippy -F "approx,serde,rayon"`, `cargo test -p ndarray --no-default-features --lib`, `cargo test -p ndarray --release --lib --test oper --test numeric`, cross-compile checks (`thumbv7em-none-eabi`, `wasm32-unknown-unknown`, `aarch64-unknown-linux-musl`).
- **Open/recent PR overlap:** Open `#1602` touches `src/linalg/impl_linalg.rs`. Keeping the native change strictly inside `src/numeric_util.rs` avoids all overlap.
- **Host environment:** Linux `x86_64`, AMD Ryzen 9 7900X3D 12-Core Processor (AVX2, FMA, AVX-512), `rustc 1.100.1`, `cargo 1.100.1`, `rustfmt 1.11.0`, `clippy 0.1.100`, `bazel 8.4.2`.
- **Jev match (scout dossier):** `cov=1.65`, `head=2.81`, `family=csr_dot_linalg (p=0.92)`. Local `jev_proof_match.py` invocation failed to locate body for `pub fn load_f64x4`; inspected `@rattle_dsp_proofs//dsp_core` directly.

## 2. Precision Regime & Contract

- **Regime C:** Exact rational equivalence (`dot_4way_eq_seq_q`) + finite-value & forward rounding error bounds (`Near` / `Estimate`).
- Reused `@rattle_dsp_proofs//dsp_core` primitives and lemmas (**0 duplicates** verified by `dup_scan.py`):
  - `add32`, `add64`, `fir_mac32`, `fir_mac64`, `dot_seq_q`
  - `load_f64x4`, `fir_mac_fma_f64x4`, `dot4_fma64`, `dot_4way_eq_seq_q`, `dot_4way_assoc_q`
  - `load_f32x8`, `fir_mac_fma_f32x8`, `fir_mac_fma64`, `fir_mac_fma32`
  - `Near`, `Estimate`, `Near-of-canon`, `Near-self`, `add`, `add_product`, `check`, `given`, `mul`

## 3. Frozen Upstream Oracle

- **Golden file:** `rattle_opt/harness/golden_upstream.txt` (128 `f64` cases + 128 `f32` cases across 32 lengths `0..=4096` × 4 input modes + NaN/Inf edge cases).
- **SHA-256:** `dd4d31a7d8d94dbf73945f6e9736e93f03cf5ad3bcba96e5be92e304ac2a5724`
- **Direct FFI parity (`rattle_base` vs unmodified upstream `ndarray`):** `128/128` bit-exact (`0 ULP`) for `f64`, `128/128` bit-exact (`0 ULP`) for `f32`.

## 4. Proved Rattle Crates & Verification (`rattle_opt/`)

- **Crates (`#![total]`, `proved = True`, 0 axioms, 0 `dsp_core` duplicates):**
  - `//base:ndarray_base` (`dot_f64_base`, `dot_f32_base`, plus rational equivalence theorem `unrolled_dot_eq_seq_q` to `dsp_core.dot_seq_q`).
  - `//opt:ndarray_opt` (`dot_f64_opt`, `dot4_f64_opt`, `dot_f32_opt`, plus Regime C theorems `dot_f64_opt_eq_seq_q` via `dsp_core.dot_4way_eq_seq_q`, `dot4_fma64_near`, `dot4_fma64_canon_near`, and `hsum4_f64_near` via `Near`/`Estimate`).
  - `//:ndarray_bridge` + `//:libndarray_rattle.so` (`130 KiB`).
- **Bazel test verdict:** `bazel test --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...` — **3/3 PASSED**.
- **Codegen audit (`objdump -d build/libndarray_rattle.so`):** `10` `vfmadd*pd` instructions, `6` `vfmadd*ps` instructions, `0` `ud2` traps in any kernel (only 2 `ud2` instructions exist in the entire `.so`, inside Rattle's unreachable runtime `_overflow` and `_panic` stubs).
- **Rattle planted-bug checks:**
  1. `base/src/lib.rt`: corrupted `dot_f64_base` lane index `xs[i + 7] -> xs[i + 6]` — **CAUGHT** (rejected by proof checker).
  2. `opt/src/lib.rt`: corrupted `dot_f64_opt` SIMD offset `load_f64x4(xs, i + 12) -> load_f64x4(xs, i + 8)` — **CAUGHT** (rejected by proof checker).

## 5. Optimization Triage & Native Backport (`perf/unrolled-dot-avx2`)

- **Bucket A (backported to `src/numeric_util.rs`):**
  - Runtime-dispatched AVX2+FMA 4-way `__m256d` (`dot_f64_avx2_fma`, `len >= 48`) and 4-way `__m256` (`dot_f32_avx2_fma`, `len >= 32`) accumulation with 1-vector remainder loops, matching horizontal tree reduction, and scalar FMA tail, guarded by `#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]` and `TypeId::of::<A>()`.
  - Unchanged 8-way scalar fallback for `no_std`, non-x86, non-AVX2/FMA CPUs, short vectors (`len < 48` for `f64`, `len < 32` for `f32`), and non-`f32`/`f64` scalar types.
- **Bucket B (Rattle-only, not backported):**
  - Machine-checked `#![total]` slice-bounds and arithmetic proofs (`base`, `opt`, `bridge`).
- **Native planted-bug checks (`cargo test -p ndarray --release --lib numeric_util`):**
  1. Drop `acc3` in `dot_f64_avx2_fma` (`_mm256_add_pd(acc2, acc3)` -> `acc2`) — **CAUGHT (RED)** (`unrolled_dot_f64_lengths_and_positions`).
  2. Drop 4-lane remainder MAC in `dot_f64_avx2_fma` — **CAUGHT (RED)** (`unrolled_dot_f64_lengths_and_positions`).
  3. Skip scalar FMA tail in `dot_f64_avx2_fma` — **CAUGHT (RED)** (`unrolled_dot_f64_lengths_and_positions`).
  4. Drop `acc3` in `dot_f32_avx2_fma` (`_mm256_add_ps(acc2, acc3)` -> `acc2`) — **CAUGHT (RED)** (`unrolled_dot_f32_lengths_and_positions`).
  5. Drop 8-lane remainder MAC in `dot_f32_avx2_fma` — **CAUGHT (RED)** (`unrolled_dot_f32_lengths_and_positions`).
  6. Skip scalar FMA tail in `dot_f32_avx2_fma` — **CAUGHT (RED)** (`unrolled_dot_f32_lengths_and_positions`).

## 6. Two-Reference Accuracy Audit (vs Unmodified Upstream & Exact `ℚ`)

Evaluated across all 128 `f64` and 128 `f32` golden cases (`n ∈ {0..4096}`, modes 0–3):

- **`f64` (128 cases):**
  - Compatibility vs unmodified upstream: `110/128` bit-exact, `18/128` differ.
  - Accuracy vs exact `ℚ` (`fractions.Fraction`): among the 18 changed outputs, `7` moved closer to exact `ℚ`, `11` moved farther, `0` tied.
  - Max `|upstream - ℚ|`: `1.766511e-09` (`n=4096`, mode 3); Max `|native - ℚ|`: `3.695270e-10` (**4.78× lower worst-case error**).
  - Worst compatibility diff: `abs = 1.396984e-09` (`6 ULP`), at `n=4096`, mode 3 (`upstream = -1942874.208447108`, `native = -1942874.2084471094`, `ℚ = -1942874.20844711`).
- **`f32` (128 cases):**
  - Compatibility vs unmodified upstream: `93/128` bit-exact, `35/128` differ.
  - Accuracy vs exact `ℚ`: among the 35 changed outputs, `25` moved closer to exact `ℚ`, `10` moved farther, `0` tied.
  - Max `|upstream - ℚ|`: `1.002914e+03` (`n=4096`, mode 1 high-cancellation); Max `|native - ℚ|`: `2.691406e+01` (**37.3× lower worst-case error**).
  - Worst compatibility diff: `abs = 976.0` (`31232 ULP`), at `n=4096`, mode 1 (`upstream = 313696.0`, `native = 312720.0`, `ℚ = 312693.0859375`).
- **Direct FFI parity (`native-backport` vs `rattle_opt`):** `PASS test_ffi`, max relative diff `2.893e-16` (`f64`) / `1.906e-7` (`f32`), bit-exact on all 32 exact dyadic cases for both `f64` and `f32`.

## 7. Pinned CPU-0 Multi-Arm Benchmark Results

**Setup:** Linux `x86_64`, AMD Ryzen 9 7900X3D, `rustc 1.100.1 --release` (default `std`, `blas` OFF, baseline `-C target-cpu=x86-64`), `taskset -c 0`, interleaved 4-arm median over 25 rounds after 3 warm-up rounds.

### 1D `Array1::dot` (`f64`, median ns/call)

| `n` | `upstream-shipped` | `native-backport` | Speedup vs shipped | `rattle-base` (FFI) | `rattle-opt` (FFI) | Backport vs `rattle-opt` |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.59 ns | 4.20 ns | 0.86× | 11.53 ns | 10.88 ns | 259% |
| 32 | 5.46 ns | 6.10 ns | 0.90× | 13.29 ns | 11.89 ns | 195% |
| 64 | 8.81 ns | 6.44 ns | **1.37×** | 14.76 ns | 12.81 ns | 199% |
| 256 | 29.02 ns | 19.60 ns | **1.48×** | 31.33 ns | 27.19 ns | 139% |
| 1024 | 109.60 ns | 78.76 ns | **1.39×** | 96.08 ns | 82.40 ns | 105% |
| 4096 | 480.49 ns | 436.96 ns | **1.10×** | 450.53 ns | 449.67 ns | 103% |
| 16384 | 1891.49 ns | 1721.92 ns | **1.10×** | 1739.48 ns | 1740.90 ns | 101% |

### 1D `Array1::dot` (`f32`, median ns/call)

| `n` | `upstream-shipped` | `native-backport` | Speedup vs shipped | `rattle-base` (FFI) | `rattle-opt` (FFI) | Backport vs `rattle-opt` |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.31 ns | 3.66 ns | 0.90× | 10.37 ns | 10.08 ns | 275% |
| 32 | 4.16 ns | 4.33 ns | 0.96× | 11.26 ns | 10.46 ns | 242% |
| 64 | 5.90 ns | 5.19 ns | **1.14×** | 12.59 ns | 11.37 ns | 219% |
| 256 | 19.53 ns | 11.16 ns | **1.75×** | 23.11 ns | 16.99 ns | 152% |
| 1024 | 75.32 ns | 38.31 ns | **1.97×** | 77.10 ns | 42.77 ns | 112% |
| 4096 | 311.84 ns | 159.54 ns | **1.95×** | 313.22 ns | 167.63 ns | 105% |
| 16384 | 1268.83 ns | 863.03 ns | **1.47×** | 1262.38 ns | 858.43 ns | 99% |

### 2D×1D `general_mat_vec_mul` (default non-BLAS, median µs/call)

| Shape | `f64` upstream | `f64` native | `f64` speedup | `f32` upstream | `f32` native | `f32` speedup |
|---|---:|---:|---:|---:|---:|---:|
| 64×64 | 0.586 µs | 0.485 µs | **1.21×** | 0.376 µs | 0.320 µs | **1.18×** |
| 256×256 | 8.082 µs | 6.761 µs | **1.20×** | 4.879 µs | 3.391 µs | **1.44×** |
| 512×512 | 32.614 µs | 27.236 µs | **1.20×** | 19.456 µs | 12.800 µs | **1.52×** |

**Notes on small sizes & bandwidth:**
- For `n = 16, 32` (`f64`) and `n = 16, 32` (`f32`), the branch check adds `0.17–0.64 ns` (`0.86×–0.96×`). All sizes `n >= 64` and all GEMV sizes win cleanly.
- At `n = 4096, 16384` for `f64`, the working set (64–256 KiB) shifts from L1 compute-bound to L2/L3 load bandwidth on Zen 4 (which also has 3×128-bit load pipes for baseline SSE2 vs 2×256-bit for AVX2), explaining the `1.10×` ceiling for large `f64` vs `1.47×–1.97×` for `f32`.

## 8. Complete Cost & Multi-Target Verification Matrix

- **Linked code size (`size` on minimal `Array1::dot` binary, `--release`):**
  - Before (`upstream/master`): `.text = 315,084 B`, `.data = 12,200 B`, `.bss = 2,346 B`, `dec = 329,630 B`
  - After (`perf/unrolled-dot-avx2`): `.text = 317,936 B` (`+2,852 B`, `+0.91%`), `.data = 12,232 B`, `.bss = 3,592 B`, `dec = 333,760 B`
- **New undefined runtime helpers (`nm -u` diff):** `0` (empty diff).
- **Stack frame (`objdump -d`):** `0 B` stack allocation in `dot_f64_avx2_fma` and `dot_f32_avx2_fma` (all 4 accumulators and 4 loads stay in `ymm0..ymm7`).
- **Maintenance cost:** `+290 / -3` lines in 1 file (`src/numeric_util.rs`, of which ~105 lines are unit tests); `0` new Cargo features or dependencies.
- **Verification matrix:**
  - `x86_64-unknown-linux-gnu` (`std`, `blas` OFF, `--release`): **run** (all workspace tests pass, 87 lib + 34 numeric + 19 oper + 200+ integration).
  - `x86_64-unknown-linux-gnu` (`--no-default-features`, `no_std`): **run** (73/73 lib tests pass).
  - `thumbv7em-none-eabi` (`--no-default-features --features portable-atomic-critical-section`): **compiled only** (pass).
  - `wasm32-unknown-unknown` (`--no-default-features`): **compiled only** (pass).
  - `aarch64-unknown-linux-musl` (default `std`): **compiled only** (pass).
  - `blas` feature (`cblas_sdot`/`cblas_ddot`): **not tested** locally (code path bypassed for `len >= 32` when `blas` is enabled).
  - Real ARM / macOS hardware: **not tested** (x86-only `#[cfg]` leaves ARM/macOS on the unchanged scalar loop).
