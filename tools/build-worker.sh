#!/usr/bin/env bash
# What wrangler.toml deploys: the levels, and cheet's simulation as wasm.
set -euo pipefail
cd "$(dirname "$0")/.."
for place in innsbruck; do
  cargo run --release -p flight-server -- --place "$place" --export worker/assets/levels
done
# From cheet's folder, for the wasm flags in its .cargo/config.toml.
cd ../cheet
cargo build -p cheet-wasm --target wasm32-unknown-unknown --release
wasm-bindgen target/wasm32-unknown-unknown/release/cheet_wasm.wasm --target web --out-dir game/worker/pkg
