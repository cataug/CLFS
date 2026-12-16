#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-$HERE}"

mkdir -p "$DEST"
shopt -s nullglob

for f in "$HERE"/_archives/*.tar.gz; do
    echo "[RESTORE] $f"
    tar -xzf "$f" -C "$DEST"
done

for f in "$HERE"/_archives/*.tar.gz.part-0000; do
    base="${f%.part-0000}"
    echo "[RESTORE] $base"
    cat "$base".part-* | tar -xzf - -C "$DEST"
done

echo "[OK] Experimental results restored"
