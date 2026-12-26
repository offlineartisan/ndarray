#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RATTLE_OPT="$REPO_ROOT/rattle_opt"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

echo "==> Building libndarray_rattle.so"
(
    cd "$RATTLE_OPT"
    bazel build --disk_cache="$CACHE" //:ndarray_bridge //:libndarray_rattle.so
    mkdir -p build
    cp -f bazel-bin/libndarray_rattle.so build/libndarray_rattle.so
)

echo "==> Building FFI benchmark harness (default std, blas OFF)"
CARGO_TARGET_DIR="$RATTLE_OPT/build/cargo_target" \
    cargo build --release --features ffi --bin bench_dot --manifest-path "$RATTLE_OPT/harness/Cargo.toml"

echo "==> Running pinned CPU-0 benchmark (taskset -c 0, 25 rounds)"
taskset -c 0 "$RATTLE_OPT/build/cargo_target/release/bench_dot"
