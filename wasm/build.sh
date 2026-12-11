#!/usr/bin/env sh
# Build the wasm module and embed it as base64 in ../rose_wasm.js, so index.html also runs from file://
# (browsers refuse to fetch() a local .wasm file).
set -e
cd "$(dirname "$0")"
if command -v cargo >/dev/null 2>&1; then CARGO=cargo; else CARGO="nix shell nixpkgs#rustup -c rustup run stable cargo"; fi
$CARGO build --release --target wasm32-unknown-unknown
WASM=target/wasm32-unknown-unknown/release/rose_ascii.wasm
{
  printf '// Built by wasm/build.sh from wasm/src/lib.rs. Do not edit.\nconst ROSE_WASM = "'
  base64 -w0 "$WASM"
  printf '";\n'
} > ../rose_wasm.js
echo "wasm: $(wc -c < "$WASM") bytes -> rose_wasm.js"
