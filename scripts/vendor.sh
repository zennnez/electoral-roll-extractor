#!/usr/bin/env bash
# Copies pinned libs into docs/vendor so the site is fully self-hosted (offline-capable, no CDN).
# Usage: scripts/vendor.sh   (run from repo root; needs npm)
set -euo pipefail
cd "$(dirname "$0")/.."
V=docs/vendor; T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
(cd "$T" && npm init -y >/dev/null && npm i --silent \
  pdfjs-dist@4.10.38 tesseract.js@5.1.1 tesseract.js-core@5.1.1 \
  @techstark/opencv-js@4.10.0-release.1 @tesseract.js-data/eng@1.0.0)
N="$T/node_modules"
rm -rf "$V"; mkdir -p "$V"/{pdfjs,opencv,tesseract,tesseract-core,lang}
cp "$N/pdfjs-dist/build/pdf.min.mjs" "$N/pdfjs-dist/build/pdf.worker.min.mjs" "$V/pdfjs/"
cp "$N/@techstark/opencv-js/dist/opencv.js" "$V/opencv/"
cp "$N/tesseract.js/dist/tesseract.min.js" "$N/tesseract.js/dist/worker.min.js" "$V/tesseract/"
cp "$N"/tesseract.js-core/tesseract-core*.wasm.js "$N"/tesseract.js-core/tesseract-core*.wasm "$V/tesseract-core/"
cp "$N/@tesseract.js-data/eng/4.0.0_best_int/eng.traineddata.gz" "$V/lang/"
du -sh "$V"
