#!/usr/bin/env bash
set -e
OUT=../pcb-vercel
mkdir -p "$OUT/public" "$OUT/weights"
cp main.py detector.py requirements.txt "$OUT/"
cp weights/best.onnx "$OUT/weights/"
cp frontend/index.html frontend/style.css frontend/script.js frontend/board.webp frontend/pcb-black.jpg "$OUT/public/"
cp deploy/vercel.json deploy/.python-version "$OUT/"
cd "$OUT" && npx vercel --prod