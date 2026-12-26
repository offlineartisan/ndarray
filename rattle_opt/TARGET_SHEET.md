# Target Sheet — `rust-ndarray/ndarray` (`unrolled_dot`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/rust-ndarray/ndarray`
- **Fork URL:** `https://github.com/offlineartisan/ndarray`
- **Pinned upstream base commit:** `53df84ade302c5d4d49b91aa6e4a18d252d26cc2` (`upstream/master`)
- **PR base branch:** `master`
- **Root license:** `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`)
- **Per-file license headers of touched files:** `src/numeric_util.rs` — Apache-2.0 or MIT (lines 1–7); `copyleft_flag = false`. No copyleft dependencies or optional GPL flags.
- **AI policy:** None present (`AI_POLICY.md` and `CONTRIBUTING.md` absent). Standard rattlecage AI disclosure will still be included in any PR body.
- **Issue-first requirement:** None.
- **Formatter & pinned style:** `rustfmt.toml` (`edition = "2018"`, `max_width = 120`, `brace_style = "AlwaysNextLine"`, `control_brace_style = "AlwaysSameLine"`, `where_single_line = true`, `unstable_features = true`). CI checks `cargo fmt --all --check` on nightly.
- **Compiler warning & lint gates:** `RUSTFLAGS="-D warnings"`, `cargo clippy -F "approx,serde,rayon"`, `#![warn(missing_docs)]` in `src/lib.rs`, `clippy.toml` sets `single-char-binding-names-threshold = 1000`.
- **MSRV / Rust edition:** `edition = "2021"`, `rust-version = "1.87"`.
- **Coding conventions (from `src/numeric_util.rs` and `src/linalg/impl_linalg.rs`):**
  - `no_std` crate with `#[cfg(not(feature = "std"))] extern crate core as std;` and `#[cfg(feature = "std")] extern crate std;` in `src/lib.rs`.
  - Runtime type dispatch uses `std::any::TypeId::of::<A>() == std::any::TypeId::of::<T>()` (see `same_type` in `src/linalg/impl_linalg.rs:776`).
  - Braces on next line for functions/items (`brace_style = "AlwaysNextLine"`), same line for `if`/`while`/`for` (`control_brace_style = "AlwaysSameLine"`).
- **Work in flight (recent & open PRs touching `numeric_util` / `linalg`):**
  - Open `#1602`: "implement dot for higher-dimensional arrays with Ix2" — touches `src/linalg/impl_linalg.rs`.
  - Recent merged `#1605` (`53df84a`): "Enable AVX-512 in matrixmultiply" — touches `Cargo.toml`.
  - **Conflict avoidance:** Keeping all native edits strictly inside `src/numeric_util.rs` (plus unit tests in `src/numeric_util.rs`) has **zero overlap** with open PRs touching `src/linalg/impl_linalg.rs`.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend (`1D dot` & `gemv`) | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Default crate (`default = ["std"]`, `blas` OFF) | `numeric_util::unrolled_dot` (AVX2+FMA runtime dispatch on x86/x86_64, scalar 8-way fallback elsewhere) | `rustc 1.100.1` / `x86_64-unknown-linux-gnu` | Rust does not contract `*` + `+` into FMA automatically; explicit `vfmadd231p{d,s}` only in AVX2+FMA kernel | Normal OS thread stack (~8 MiB); kernel uses registers only (< 256 B) | Native (`run`) |
| `no_std` (`--no-default-features`) | `numeric_util::unrolled_dot` scalar path (no `std::is_x86_feature_detected!`) | `rustc 1.100.1` / `x86_64-unknown-linux-gnu`, `thumbv7em-none-eabi`, `wasm32-unknown-unknown` | No contraction (scalar `*` + `+`) | Embedded / WASM small stack; scalar registers only | Native `x86_64` (`run`); `thumbv7em-none-eabi` & `wasm32-unknown-unknown` (`compiled only`) |
| `--features blas` | `cblas_sdot`/`cblas_ddot` for `len >= 32`, `cblas_sgemv`/`cblas_dgemv` for 2D×1D; falls back to `unrolled_dot` for `len < 32` or non-BLAS-compatible layouts | `rustc 1.100.1` + system CBLAS | External BLAS library | Normal OS thread stack | `blas-mock-tests` (`run` if available) / `compiled only` |
| `aarch64-unknown-linux-musl` | Scalar fallback path (no x86 `cfg`) | `rustc 1.100.1` cross-target | No contraction | Normal OS thread stack | Cross-compile (`compiled only`) |

## 3. Configuration Options

| Option / Cargo Feature | Default | Effect on Output | Effect on Speed / Memory | Upstream Tests Building It |
|---|---|---|---|---|
| `std` | **ON** (`default = ["std"]`) | Enables `std::is_x86_feature_detected!` runtime dispatch for AVX2+FMA `f32`/`f64` dot (Regime C: FMA + 4-way reassociation within rounding bound) | 2×–4× faster contiguous `f32`/`f64` dot and non-BLAS `gemv` on AVX2+FMA x86/x86_64; ~0 extra RAM | `cargo test --release`, CI `tests` |
| `--no-default-features` (`no_std`) | OFF | Scalar 8-way unrolled fallback only (identical to upstream scalar order) | Baseline scalar speed, zero `std` dependency | CI `nostd` (`thumbv6m-none-eabi`), `all-tests.sh` |
| `blas` | **OFF** | Routes `f32`/`f64` `dot` (`len >= 32`) and `gemv` to CBLAS | Uses external BLAS for large `f32`/`f64`; small `len < 32` still hits `unrolled_dot` | CI `blas-msrv`, `blas-mock-tests` |
| `approx`, `serde`, `rayon` | OFF | Unrelated to `unrolled_dot` | None on `unrolled_dot` | CI `tests`, `clippy` |

**Default configuration (headline benchmark & primary test gate):** `cargo build --release` / `cargo test --release` (`std` ON, `blas` OFF).

## 4. Shipped-Build Impact Truth Table

| Function / Caller | Default Build (`std`, `blas` OFF) | `no_std` Build | `blas` ON Build |
|---|---|---|---|
| `numeric_util::unrolled_dot::<f64>` / `::<f32>` | **Executes optimized AVX2+FMA path** on AVX2+FMA x86/x86_64 (`len >= 16` for `f64`, `len >= 32` for `f32`); scalar fallback otherwise | Executes scalar path | Executes for `len < 32` or non-BLAS-compatible slices; bypassed by `cblas_ddot`/`cblas_sdot` for `len >= 32` |
| `ArrayRef1::dot` (contiguous slices) | **Executes `unrolled_dot`** (`src/linalg/impl_linalg.rs:81`) | Executes scalar `unrolled_dot` | Bypassed for `len >= 32` |
| `general_mat_vec_mul` / `ArrayRef2::dot(&ArrayRef1)` (row-major C-order) | **Executes `unrolled_dot` per row** (`impl_linalg.rs:735,739` -> `row.dot(x)`) | Executes scalar `unrolled_dot` per row | Bypassed by `cblas_dgemv`/`cblas_sgemv` |
| `ArrayRef2::dot(&ArrayRef2)` (GEMM) | **Bypassed** (uses `matrixmultiply`) | Bypassed (`matrixmultiply`) | Bypassed (`cblas_dgemm`) |
| `unrolled_dot::<i32>`, `::<Complex<f64>>`, etc. | Executes unchanged generic scalar path (zero overhead after monomorphization via `TypeId::of`) | Unchanged generic scalar path | Unchanged generic scalar path |

## 5. Numerical & Cross-Backend API Contract

- **Precision regime:** **Regime C** (Algebraic equivalence over `ℚ` + `IsFinite` + explicit forward rounding error bound via `Near`/`Estimate`).
- **Two references:**
  1. **Compatibility reference (frozen upstream oracle):** Unmodified `upstream/master` (`53df84a`) `unrolled_dot` (8-way scalar unrolled `p0..p7` with non-FMA `*` + `+`, reduced as `(((p0+p4)+(p1+p5))+(p2+p6))+(p3+p7)` + tail).
  2. **Independent accuracy reference:** Exact rational inner product `∑_{i=0}^{n-1} Q(x_i) * Q(y_i)` computed in Python `fractions.Fraction` directly from the IEEE-754 bit patterns of `xs` and `ys`.
- **Contract for FMA + 4-way SIMD reassociation:**
  - Exact rational equivalence: `dot_4way_eq_seq_q` proves the 4-way striped sum equals `dot_seq_q` over `ℚ`.
  - Forward rounding error: `Near` / `Estimate` proves finite inputs within range yield a finite output with forward error bounded by `ulp * S` (fewer roundings per MAC than unfused multiply-then-add: 1 rounding per FMA vs 2 roundings per `mul + add`).
  - Edge cases: `len == 0` returns `0.0`; `NaN` / `±Inf` propagate naturally through IEEE-754 FMA/add lanes; mismatched slice lengths follow `cmp::min(xs.len(), ys.len())` (with `debug_assert_eq!`).
  - Note: Because FMA fuses `a * b + c` to a single rounding and SIMD accumulates 4 `f64x4` (16 lanes) or 4 `f32x8` (32 lanes) stripes instead of 8 scalar stripes, outputs may differ from unmodified upstream by a few ULP on non-exact inputs (typically closer to exact `ℚ` due to single-rounding FMA).

## 6. Stack Frame Budget

- Baseline `unrolled_dot`: uses only register-resident accumulators (`< 128 B` stack frame).
- Optimized AVX2+FMA kernel: uses 4 `ymm` accumulator registers + 4 `ymm` load temporaries (`< 256 B` stack frame, zero heap allocation, zero stack arrays).
- Hard threshold: `<= 4 KB` frame growth.

## 7. Role of Rattle on Each Target

- **x86-64 Linux (this host):** Proved Rattle crates (`rattle_opt/base/`, `rattle_opt/opt/`, `0` axioms, `#![total]`, `proved = True`) consuming `@rattle_dsp_proofs//dsp_core` + `libndarray_rattle.so` direct FFI parity and performance reference.
- **Native Rust backport (`perf/unrolled-dot-avx2`):** Zero-Rattle, idiomatic Rust in `src/numeric_util.rs` using `core::arch::{x86, x86_64}` AVX2+FMA intrinsics behind `#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]` runtime feature detection, with the exact scalar fallback for `no_std` and non-AVX2 targets. Rattle proofs cover `rattle_opt/` kernels only, never the native Rust patch.
