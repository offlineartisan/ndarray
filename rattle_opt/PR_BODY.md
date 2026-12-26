> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

On AVX2+FMA x86/x86_64 CPUs in the default non-BLAS build, contiguous `f32` `Array1::dot` runs up to 1.97x faster and `f64` runs up to 1.48x faster. Row-major `general_mat_vec_mul` runs 1.18x to 1.52x faster.

## What users get

Measurements used the default build (`std` enabled, `blas` off) with `rustc 1.100.1 --release` and baseline `-C target-cpu=x86-64`. Runs were on Linux x86_64 (AMD Ryzen 9 7900X3D), pinned to CPU 0 (`taskset -c 0`), taking the interleaved median over 25 rounds after 3 warm-up rounds.

### Contiguous 1D `Array1::dot` (median ns/call)

| Length `n` | `f64` before | `f64` after | `f64` ratio | `f32` before | `f32` after | `f32` ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 3.59 ns | 4.20 ns | 0.86x | 3.31 ns | 3.66 ns | 0.90x |
| 32 | 5.46 ns | 6.10 ns | 0.90x | 4.16 ns | 4.33 ns | 0.96x |
| 64 | 8.81 ns | 6.44 ns | 1.37x | 5.90 ns | 5.19 ns | 1.14x |
| 256 | 29.02 ns | 19.60 ns | 1.48x | 19.53 ns | 11.16 ns | 1.75x |
| 1024 | 109.60 ns | 78.76 ns | 1.39x | 75.32 ns | 38.31 ns | 1.97x |
| 4096 | 480.49 ns | 436.96 ns | 1.10x | 311.84 ns | 159.54 ns | 1.95x |
| 16384 | 1891.49 ns | 1721.92 ns | 1.10x | 1268.83 ns | 863.03 ns | 1.47x |

### Row-major `general_mat_vec_mul` (default non-BLAS, median us/call)

| Matrix shape | `f64` before | `f64` after | `f64` ratio | `f32` before | `f32` after | `f32` ratio |
|---|---:|---:|---:|---:|---:|---:|
| 64x64 | 0.586 us | 0.485 us | 1.21x | 0.376 us | 0.320 us | 1.18x |
| 256x256 | 8.082 us | 6.761 us | 1.20x | 4.879 us | 3.391 us | 1.44x |
| 512x512 | 32.614 us | 27.236 us | 1.20x | 19.456 us | 12.800 us | 1.52x |

Short vectors (`n <= 32`) add 0.17 to 0.64 ns for the length check before the scalar loop. Large `f64` vectors (`n >= 4096`, 64 to 256 KiB) hit L2/L3 load bandwidth on this CPU and settle around 1.10x.

Who sees no change:
- `--no-default-features` (`no_std`) builds, non-x86 targets (ARM, WASM), and x86 CPUs without AVX2+FMA stay on the scalar loop.
- `--features blas` builds already dispatch `f32` and `f64` `dot` (`len >= 32`) and `gemv` to CBLAS.
- Non-float types (`i32`, `Complex<f64>`) fold the `TypeId::of` check away at monomorphization and stay on the scalar loop.
- 2D matrix-matrix multiplication (`Array2::dot(&Array2)`) calls `matrixmultiply`, not `unrolled_dot`.

Cost on a minimal linked `--release` binary calling `Array1::dot` for `f64` and `f32`:
- Linked `.text`: 315,084 B to 317,936 B (+2,852 B, +0.91%).
- New undefined runtime helpers (`nm -u` diff): 0.
- Stack frame in `dot_f64_avx2_fma` and `dot_f32_avx2_fma`: 0 B (`ymm0`-`ymm7` registers only, checked via `objdump -d`).
- Code footprint: +290 / -3 lines in `src/numeric_util.rs` (including 105 lines of unit tests). No new dependencies or Cargo features.

## What changed

- `src/numeric_util.rs`:
  - Added `dot_f64_avx2_fma` (`len >= 48`): 4-way `__m256d` FMA loop, 4-lane vector remainder, horizontal tree sum, and scalar FMA tail.
  - Added `dot_f32_avx2_fma` (`len >= 32`): 4-way `__m256` FMA loop, 8-lane vector remainder, horizontal tree sum, and scalar FMA tail.
  - Guarded dispatch with `#[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]`, `TypeId::of::<A>()`, and `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`.
  - Kept the existing 8-way unrolled scalar loop intact for all fallback cases.
  - Added unit tests covering lengths `0..=75` and `127..257`, single-impulse checks at every index, cancellation inputs, `NaN`/`Inf` propagation, and `i32` dispatch.
  - Callers reaching `unrolled_dot`: `ArrayRef<A, Ix1>::dot_generic` (`src/linalg/impl_linalg.rs`), serving contiguous `Array1::dot` and non-BLAS `general_mat_vec_mul`.

## Testing

Commands rerun on the final commit:
- `cargo +nightly fmt --all --check` (pass)
- `RUSTFLAGS="-D warnings" cargo clippy -F "approx,serde,rayon"` (pass, zero warnings in `ndarray`)
- `RUSTFLAGS="-D warnings" cargo test --no-default-features` (pass, 73/73 `ndarray` unit tests)
- `RUSTFLAGS="-D warnings" cargo test --release` (pass, 87 lib tests, 34 `numeric` tests, 19 `oper` tests, and workspace tests)
- `cargo check -p ndarray --no-default-features --target thumbv7em-none-eabi --features portable-atomic-critical-section` (pass)
- `cargo check -p ndarray --no-default-features --target wasm32-unknown-unknown` (pass)
- `cargo check -p ndarray --target aarch64-unknown-linux-musl` (pass)

Target coverage:
- `x86_64-unknown-linux-gnu` default (`std`, `blas` off): run
- `x86_64-unknown-linux-gnu` `no_std` (`--no-default-features`): run
- `thumbv7em-none-eabi` (`no_std`), `wasm32-unknown-unknown` (`no_std`), `aarch64-unknown-linux-musl` (`std`): compiled only
- `--features blas` and real ARM/macOS hardware: not tested

Numerical behavior:
AVX2+FMA fuses `x * y + acc` to one rounding and sums 16 (`f64`) or 32 (`f32`) lanes per step instead of 8 scalar stripes. Results can differ from the prior scalar loop by a few ULPs on non-exact inputs. We checked 128 deterministic vectors per type (`n` from 0 to 4096 across uniform, cancellation, exact dyadic, and wide-range inputs) against both the prior scalar loop and exact rational (`fractions.Fraction`) arithmetic:
- `f64`: 110/128 outputs bit-exact, 18/128 differed (7 closer to exact rational, 11 farther). Max error vs exact rational fell from `1.77e-9` to `3.70e-10`. Largest difference vs prior code: `1.40e-9` (`6 ULP`) at `n = 4096` (before `-1942874.208447108`, after `-1942874.2084471094`, exact `-1942874.20844711`).
- `f32`: 93/128 outputs bit-exact, 35/128 differed (25 closer to exact rational, 10 farther). Max error vs exact rational fell from `1002.91` to `26.91`. Largest difference vs prior code: `976.0` on a high-cancellation `n = 4096` vector (before `313696.0`, after `312720.0`, exact `312693.0859375`).

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

Separate x86-64 Rattle reference kernels (`dot_f64_base`, `dot_f32_base`, `dot_f64_opt`, `dot4_f64_opt`, `dot_f32_opt`) were proved with 0 axioms. The proofs cover lane-wise IEEE-754 FMA execution for the 4-way `f64x4`/`f32x8` loops and tails, rational equivalence to the sequential dot product, and forward rounding-error bounds for the fused 4-element dot product and 4-lane tree reduction. They are checked locally with `bazel test --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...` on an unpublished local branch (not pushed to GitHub).
