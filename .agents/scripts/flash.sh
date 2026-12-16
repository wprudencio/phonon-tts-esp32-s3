#!/usr/bin/env bash
# Build-artifact flasher for the Phonon ESP32-S3 TTS firmware.
# Usage:
#   .agents/scripts/flash.sh PORT                    # app-only update
#   .agents/scripts/flash.sh PORT --model model.q8.gguf   # full flash incl. model
#   .agents/scripts/flash.sh PORT --baud 921600 [--full]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$ROOT/phonon_idf/build"
BAUD=921600
PORT=""
MODEL=""
FULL=0
SKIP_CHECK=0

usage() {
  cat <<'USAGE'
Usage: flash.sh PORT [options]
  --model PATH        flash bootloader + partition table + app + model at 0x300000
  --full              flash bootloader + partition table + app (model untouched)
  --baud BAUD         esptool baud (default 921600)
  --skip-model-check  allow model sizes other than 11505152
  -h, --help          this help

Without --model/--full, only the app is flashed at 0x10000 (fast iteration).
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?--model needs a path}"; shift 2 ;;
    --full) FULL=1; shift ;;
    --baud) BAUD="${2:?--baud needs a value}"; shift 2 ;;
    --skip-model-check) SKIP_CHECK=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) if [[ -z "$PORT" ]]; then PORT="$1"; shift; else echo "unexpected arg: $1" >&2; exit 2; fi ;;
  esac
done
[[ -n "$PORT" ]] || { usage >&2; exit 2; }

for f in "$BUILD/bootloader/bootloader.bin" "$BUILD/partition_table/partition-table.bin" "$BUILD/phonon_idf.bin"; do
  [[ -f "$f" ]] || { echo "missing $f — run: source ~/esp/esp-idf/export.sh && (cd $ROOT/phonon_idf && idf.py build)" >&2; exit 1; }
done
if [[ -f "$ROOT/phonon_esp32/partitions.bin" ]] && ! cmp -s "$BUILD/partition_table/partition-table.bin" "$ROOT/phonon_esp32/partitions.bin"; then
  echo "warning: build/partition_table/partition-table.bin differs from phonon_esp32/partitions.bin" >&2
fi

ESPTool="esptool"
command -v "$ESPTool" >/dev/null 2>&1 || ESPTool="python3 -m esptool"

if [[ -n "$MODEL" ]]; then
  [[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
  sz=$(wc -c < "$MODEL" | tr -d ' ')
  magic=$(head -c 4 "$MODEL" || true)
  if [[ "$SKIP_CHECK" -eq 0 ]] && { [[ "$sz" != "11505152" ]] || [[ "$magic" != "GGUF" ]]; }; then
    echo "model check failed: size=$sz (expected 11505152), magic=$magic (expected GGUF)." >&2
    echo "If upstream intentionally changed, update kModelSize and pass --skip-model-check." >&2
    exit 1
  fi
  echo "Flashing bootloader + partition table + app + model to $PORT at $BAUD baud..."
  "$ESPTool" --chip esp32s3 --port "$PORT" --baud "$BAUD" write_flash \
    0x0 "$BUILD/bootloader/bootloader.bin" \
    0x8000 "$BUILD/partition_table/partition-table.bin" \
    0x10000 "$BUILD/phonon_idf.bin" \
    0x300000 "$MODEL"
elif [[ "$FULL" -eq 1 ]]; then
  echo "Flashing bootloader + partition table + app to $PORT at $BAUD baud (model untouched)..."
  "$ESPTool" --chip esp32s3 --port "$PORT" --baud "$BAUD" write_flash \
    0x0 "$BUILD/bootloader/bootloader.bin" \
    0x8000 "$BUILD/partition_table/partition-table.bin" \
    0x10000 "$BUILD/phonon_idf.bin"
else
  echo "Flashing app to $PORT at $BAUD baud (model untouched)..."
  "$ESPTool" --chip esp32s3 --port "$PORT" --baud "$BAUD" write_flash 0x10000 "$BUILD/phonon_idf.bin"
fi
