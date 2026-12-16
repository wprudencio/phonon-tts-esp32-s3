#!/usr/bin/env python3
"""Extract PCM audio from the ESP32-S3 'pcm' flash partition into a WAV file.

Partition layout (phonon_idf/partitions.csv): pcm at 0xf00000, size 0x100000.
Stored format: uint32 magic 0x50434D31, uint32 num_samples, then int16_le mono 24kHz.
Usage:
  extract_pcm.py --port /dev/cu.usbmodemXXXX --out out.wav
  extract_pcm.py --bin pcm.bin --out out.wav
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
import wave

PCM_OFFSET = 0xF00000
PCM_READ_LEN = 0x41000  # enough for header + max 131072 samples (256 KiB buffer)
MAGIC = 0x50434D31
SAMPLE_RATE = 24000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="serial port; reads flash via esptool")
    src.add_argument("--bin", help="already-dumped PCM partition binary")
    ap.add_argument("--out", required=True, help="output WAV path")
    ap.add_argument("--offset", type=lambda s: int(s, 0), default=PCM_OFFSET)
    ap.add_argument("--length", type=lambda s: int(s, 0), default=PCM_READ_LEN)
    ap.add_argument("--baud", default="921600")
    args = ap.parse_args()

    tmp = None
    try:
        if args.bin:
            binpath = args.bin
        else:
            tmp = tempfile.NamedTemporaryFile(prefix="phonon_pcm_", suffix=".bin", delete=False)
            tmp.close()
            binpath = tmp.name
            esptool = "esptool"
            try:
                subprocess.run([esptool, "version"], capture_output=True, check=True)
            except Exception:
                esptool = sys.executable
            cmd = [
                esptool,
            ]
            if esptool == sys.executable:
                cmd += ["-m", "esptool"]
            cmd += [
                "--chip", "esp32s3", "--port", args.port, "--baud", args.baud,
                "read_flash", hex(args.offset), hex(args.length), binpath,
            ]
            print("Reading pcm partition:", " ".join(cmd), file=sys.stderr)
            subprocess.run(cmd, check=True)

        b = open(binpath, "rb").read()
        if len(b) < 8:
            print("error: PCM dump too short", file=sys.stderr)
            return 1
        magic, n = struct.unpack_from("<II", b, 0)
        if magic != MAGIC:
            print(f"error: bad magic 0x{magic:08x} (expected 0x{MAGIC:08x}); "
                  "is the pcm partition flashed/occupied?", file=sys.stderr)
            return 1
        if n == 0:
            print("error: 0 samples stored (run firmware first)", file=sys.stderr)
            return 1
        if 8 + n * 2 > len(b):
            print(f"error: header says {n} samples ({8 + n * 2} bytes) but read {len(b)} bytes; "
                  "increase --length", file=sys.stderr)
            return 1
        pcm = b[8:8 + n * 2]
        with wave.open(args.out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm)
        print(f"wrote {args.out}: {n} samples, {n / SAMPLE_RATE:.2f} s, 24000 Hz mono s16le")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"error: esptool failed ({e})", file=sys.stderr)
        return 1
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
