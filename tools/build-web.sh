#!/usr/bin/env bash
# The game as a page, in dist/: any web server can hand it out. Browsers only
# have WebGPU on https:// and localhost.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --locked -p flight-app --target wasm32-unknown-unknown
rm -rf dist
mkdir dist
wasm-bindgen target/wasm32-unknown-unknown/release/flight-app.wasm --target web --no-typescript --out-dir dist
cp web/* dist/
# The assets in git, which leaves out what each machine downloads or makes.
git ls-files assets | grep -v '\.md$' | rsync -a --files-from=- ./ dist/
# Each with its size, for the page to say how far it is.
(cd dist && find assets -type f | sort | while read -r file; do echo "$(($(wc -c < "$file"))) $file"; done) > dist/files.txt
