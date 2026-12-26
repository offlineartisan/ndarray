#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RATTLE_OPT="$REPO_ROOT/rattle_opt"
RATTLE_DSP="${RATTLE_DSP:-${RATTLE_DSP:-$HOME/rattle}}"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

echo "==> 1. Rattle proof tests (dsp_core, base, opt) & bridge build"
(
    cd "$RATTLE_OPT"
    bazel test --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --nocache_test_results --disk_cache="$CACHE" \
        @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...
    bazel build --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --disk_cache="$CACHE" //:ndarray_bridge //:libndarray_rattle.so
    mkdir -p build
    cp -f bazel-bin/libndarray_rattle.so build/libndarray_rattle.so
)

echo "==> 2. Zero-axiom and zero-duplicate audit"
if grep -rnE "axiom|postulate|unproved|proved\s*=\s*False" \
    "$RATTLE_OPT/base" "$RATTLE_OPT/opt" "$RATTLE_OPT/src" "$RATTLE_OPT/proofs" "$RATTLE_OPT/BUILD.bazel"; then
    echo "FAIL: found forbidden axiom/unproved/proved=False"
    exit 1
fi
echo "OK: 0 axioms / unproved / proved=False"

if python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT" | grep -q "DUPLICATE OF dsp_core"; then
    echo "FAIL: duplicate of dsp_core found"
    exit 1
fi
echo "OK: 0 duplicates of dsp_core"

echo "==> 3. Codegen audit on libndarray_rattle.so"
objdump -d "$RATTLE_OPT/build/libndarray_rattle.so" > "$RATTLE_OPT/build/libndarray_rattle.asm"
FMA_PD=$(grep -c 'vfmadd.*pd' "$RATTLE_OPT/build/libndarray_rattle.asm" || true)
FMA_PS=$(grep -c 'vfmadd.*ps' "$RATTLE_OPT/build/libndarray_rattle.asm" || true)
echo "vfmadd*pd=$FMA_PD vfmadd*ps=$FMA_PS"
test "$FMA_PD" -gt 0
test "$FMA_PS" -gt 0

echo "==> 4. Direct Rust FFI parity check"
CARGO_TARGET_DIR="$RATTLE_OPT/build/cargo_target" \
    cargo build --release --features ffi --bin test_ffi --bin oracle --manifest-path "$RATTLE_OPT/harness/Cargo.toml"
"$RATTLE_OPT/build/cargo_target/release/test_ffi"

echo "==> 5. Native Rust crate checks (fmt, clippy, no_std, release tests)"
(
    cd "$REPO_ROOT"
    cargo +nightly fmt --all --check
    RUSTFLAGS="-D warnings" cargo clippy -F "approx,serde,rayon"
    RUSTFLAGS="-D warnings" cargo test -p ndarray --no-default-features --lib
    RUSTFLAGS="-D warnings" cargo test -p ndarray --release --lib --test oper --test numeric
)

echo "==> 6. Shutdown Bazel server"
(cd "$RATTLE_OPT" && bazel shutdown)

echo "ALL CHECKS PASSED"
