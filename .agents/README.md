# Agent Guide — Phonon 4.5M TTS on ESP32-S3

This directory is the working handbook for coding agents touching this repo.
It covers setup, the gated model download, host builds, ESP-IDF builds, flashing,
serial monitoring, PCM extraction, verification, and known hardware traps.

## TL;DR — fresh machine to working device

```sh
# 1. Clone repo
git clone https://github.com/wprudencio/phonon-tts-esp32-s3.git
cd phonon-tts-esp32-s3

# 2. Install / export ESP-IDF v5.5.6 (one time per machine)
#    If ~/esp/esp-idf already exists, just source export.sh.
source ~/esp/esp-idf/export.sh
idf.py --version          # expect ESP-IDF v5.5.6

# 3. Download the gated model (see "Model download" for auth + license)
#    Accept CC BY-NC 4.0 at https://huggingface.co/gradium/phonon-4.5m-en-9voices
#    then:
hf download gradium/phonon-4.5m-en-9voices model.q8.gguf --local-dir .

# 4. Verify the model file (keep it out of git — .gitignore already excludes *.gguf)
python3 - <<'PY'
import os
p = 'model.q8.gguf'
data = open(p, 'rb').read(4)
print('size', os.path.getsize(p), 'magic', data)
assert data == b'GGUF'
assert os.path.getsize(p) == 11505152, 'update kModelSize if the GGUF changed'
PY

# 5. Build firmware (uses phonon_idf/partitions.csv via sdkconfig.defaults)
cd phonon_idf
rm -f sdkconfig                 # regenerate from sdkconfig.defaults if unsure
idf.py set-target esp32s3
idf.py build

# 6. Find the board and flash everything (fresh board)
ls /dev/cu.usbmodem* /dev/tty.usbmodem* /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
PORT=/dev/cu.usbmodemXXXX
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash \
  0x0 build/bootloader/bootloader.bin \
  0x8000 build/partition_table/partition-table.bin \
  0x10000 build/phonon_idf.bin \
  0x300000 ../model.q8.gguf

# 7. Monitor at 115200 (console baud; flash baud is 921600)
idf.py -p "$PORT" monitor     # exit with Ctrl+]
```

For later code-only iterations, flash the app only (model stays in flash):

```sh
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash 0x10000 phonon_idf/build/phonon_idf.bin
```

Or use the helper script from the repo root:

```sh
cd ..                                           # back to repo root
.agents/scripts/flash.sh "$PORT"                # app only (model already flashed)
.agents/scripts/flash.sh "$PORT" --model model.q8.gguf   # full fresh-board flash
```

## Repo map

| Path | What it is |
|---|---|
| `engine/phonon_engine.h` | Single-header C++ inference engine: GGUF parser, tokenizer, Flow LM (q8 transformers + flow net), Mimi decoder. Works on host and ESP32-S3. |
| `engine/host_long.cpp` | Host CLI: text file → WAV, sentence chunking. Good quick regression check. |
| `engine/host_full.cpp` | Host CLI: text + max_frames → WAV (no chunking). |
| `engine/host_main.cpp` | Host CLI: Flow-LM-only latent dump / timing (model, tokenizer, text, temperature args). |
| `phonon_idf/` | Recommended ESP-IDF app (v5.5.6, ESP32-S3). |
| `phonon_idf/main/main.cpp` | Device app: maps model from flash `model` partition, runs one hardcoded phrase `kText`, streams frame timings to serial, writes PCM to `pcm` partition. |
| `phonon_idf/partitions.csv` | Partition layout (also drives `idf.py` build). |
| `phonon_idf/sdkconfig.defaults` | Required firmware config: 16 MB flash, QIO 80 MHz, octal PSRAM 40 MHz, 240 MHz CPU, 64-byte data-cache line, custom partition table. |
| `phonon_esp32/` | Arduino bring-up sketch + prebuilt `partitions.bin` (matches `phonon_idf/partitions.csv`). |
| `tokenizer.bin` | Unigram tokenizer blob (55,287 bytes) used by host binaries and source for `tokenizer_data.h`. |
| `phonon_idf/main/tokenizer_data.h`, `phonon_esp32/tokenizer_data.h` | Embedded tokenizer arrays used by firmware. Keep both in sync if tokenizer ever changes. |
| `esp32_*.wav` | On-device preview recordings (24 kHz mono s16le). Durations: 2.08 / 1.84 / 1.84 / 1.76 / 1.68 s. |
| `README.md` | User-facing docs, timings, and embedded preview players. |

## Hardware requirements

- ESP32-S3 with **16 MB flash** and **8 MB octal PSRAM** (e.g. ESP32-S3-WROOM-1-N16R8).
  The firmware maps the model from flash and uses all 8 MB PSRAM for KV caches and
  activation buffers.
- USB-UART connection. On macOS the CH343 bridge usually appears as
  `/dev/cu.usbmodem*`; on Linux check `/dev/ttyUSB*` or `/dev/ttyACM*`.
- No SD card, display, or audio I2S output is required for the current app — it
  prints frame timings over UART and stores PCM in the `pcm` flash partition.

## Software prerequisites

- ESP-IDF **v5.5.6** with the `esp32s3` target installed
  (existing install on this machine: `~/esp/esp-idf`; export with
  `source ~/esp/esp-idf/export.sh`).
- `esptool` v5.x (bundled with ESP-IDF Python env, or `python3 -m esptool`).
- Host C++ toolchain: `g++` with C++17, `-lm`.
- Python 3 + `pyserial` for scripted serial capture (optional).
- Hugging Face CLI (`pip install -U "huggingface_hub[cli]"`) for the gated model.
- On a fresh machine, install IDF toolchains once:

```sh
mkdir -p ~/esp && cd ~/esp
git clone -b v5.5.6 --recursive https://github.com/espressif/esp-idf.git
cd esp-idf
./install.sh esp32s3
source export.sh
```

## Model download (gated, license CC BY-NC 4.0)

The weights are **NOT** in git (`.gitignore` excludes `*.gguf`, `model/`, `models/`).
Do not commit or redistribute them.

1. Open https://huggingface.co/gradium/phonon-4.5m-en-9voices while logged in and
   accept the **CC BY-NC 4.0** access conditions.
2. Authenticate the CLI (token needs read access):

```sh
hf auth login                 # or: huggingface-cli login
hf auth whoami
```

3. Download the q8 GGUF to the repo root (or any path; examples below assume `./model.q8.gguf`):

```sh
cd phonon-tts-esp32-s3
hf download gradium/phonon-4.5m-en-9voices model.q8.gguf --local-dir .
# fallback if the filename/path changes upstream:
# hf download gradium/phonon-4.5m-en-9voices --include "*.gguf" --local-dir .
```

4. Verify file integrity and size:

```sh
python3 - <<'PY'
import hashlib, os
p = 'model.q8.gguf'
data = open(p, 'rb').read()
print('bytes:', len(data), 'magic:', data[:4])
print('sha256:', hashlib.sha256(data).hexdigest())
assert data[:4] == b'GGUF'
assert len(data) == 11505152
PY
```

Known good artifact (Dec 2026): 11,505,152 bytes (`0xaf8e00`), GGUF magic, sha256
`655374cc3af17bd2f1e1e49960ae68900ed7dc146114ca2674ca84b1f6ee505c`.
Upstream could republish; the engine is architecture-fixed to this 4.5M GGUF tensor
schema. Other Phonon sizes (6.8M/31M/40M) will NOT work without code changes.
If the file size differs, update `kModelSize` in BOTH `phonon_idf/main/main.cpp`
and `phonon_esp32/phonon_esp32.ino` and keep it ≤ 12 MB (`model` partition size).

If download returns 401/403: license not accepted for that HF account, token lacks
read scope, or you are logged into the wrong account. Fix auth; do not search for
unofficial mirrors.

## Host engine (fast smoke test, no hardware)

The host binaries compile the same `engine/phonon_engine.h` with the scalar
fallbacks (parallel worker/asm/PIE paths are ESP-only guarded).

> Note: `host_long.cpp` and `host_full.cpp` currently contain hardcoded absolute
> paths from the original author's machine:
> `/Users/weslei/Downloads/model.q8.gguf` and
> `/Users/weslei/lixo/test-audio-ai/tokenizer.bin`.
> On another machine either edit those two path constants or place/symlink the
> files there. `host_main` takes paths as arguments.

```sh
cd engine
g++ -O2 -std=c++17 host_long.cpp -o host_long -lm
printf 'Lunch is on me today!' > /tmp/text.txt   # IMPORTANT: no trailing newline
./host_long /tmp/text.txt /tmp/host_long.wav 24
# Expected: segments=1 chunks=1 tokens=8 words=5 frames=21 audio=1.68s
# Output host_long.wav: 24 kHz mono s16le, 40320 samples.

# Flow-only diagnostic (args: model, tokenizer, text, temperature_milli):
g++ -O2 -std=c++17 host_main.cpp -o host_main -lm
./host_main "$HOME/Downloads/model.q8.gguf" ../tokenizer.bin "Hello from Phonon." 0

# Sanitizer check for engine edits:
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
  host_long.cpp -o /tmp/host_long_asan -lm
/tmp/host_long_asan /tmp/text.txt /tmp/asan.wav 24
```

Trailing newlines in the text file are tokenized as an extra `▁` token and change
the output; avoid them when comparing against device output.

## Firmware build (ESP-IDF)

```sh
source ~/esp/esp-idf/export.sh
cd phonon_idf
rm -f sdkconfig          # only needed if config looks stale / after changing defaults
idf.py set-target esp32s3
idf.py build
```

What the build must have (check `phonon_idf/sdkconfig`):

```
CONFIG_ESPTOOLPY_FLASHSIZE_16MB=y
CONFIG_ESPTOOLPY_FLASHMODE_QIO=y          # runtime uses QIO 80 MHz
CONFIG_ESPTOOLPY_FLASHFREQ_80M=y
CONFIG_SPIRAM=y
CONFIG_SPIRAM_MODE_OCT=y
CONFIG_SPIRAM_SPEED_40M=y                 # MUST stay 40 MHz on this board
CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y
CONFIG_PARTITION_TABLE_CUSTOM=y
CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions.csv"
CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y      # ~15-21% faster weight streaming
```

- `phonon_idf/partitions.csv` defines the custom layout and MUST be used; a default
  ESP-IDF build without it produces only `factory` and breaks `model`/`pcm`.
- Generated `build/partition_table/partition-table.bin` should be byte-identical to
  `phonon_esp32/partitions.bin`:

```sh
cmp build/partition_table/partition-table.bin ../phonon_esp32/partitions.bin
```

- Partition layout (`phonon_idf/partitions.csv`):

| Name | Type/SubType | Offset | Size | Purpose |
|---|---|---|---:|---|
| `nvs` | data / nvs | `0x9000` | `0x6000` | NVS |
| `phy_init` | data / phy | `0xf000` | `0x1000` | PHY init |
| `factory` | app / factory | `0x10000` | `0x2f0000` | firmware app |
| `model` | data / `0x40` | `0x300000` | `0xc00000` (12 MB) | `model.q8.gguf` |
| `pcm` | data / `0x41` | `0xf00000` | `0x100000` (1 MB) | generated PCM + header |

- The app bin is ~310 KB; full build is quick after first toolchain build.
- Do NOT enable `CONFIG_SPIRAM_SPEED_80M` (known unstable/corrupts memory here) or
  120 MHz flash (IDF rejects it with this PSRAM setup). Do not bump cache sizes to
  64 KB D-cache / 32 KB I-cache without freeing SRAM: the internal SRAM arena needs
  the heap and `mimi init fail` occurs.

## Flashing

```sh
# chip sanity + port
esptool --chip esp32s3 --port "$PORT" chip_id

# fresh board / model install (bootloader + partition table + app + model)
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash \
  0x0 phonon_idf/build/bootloader/bootloader.bin \
  0x8000 phonon_idf/build/partition_table/partition-table.bin \
  0x10000 phonon_idf/build/phonon_idf.bin \
  0x300000 model.q8.gguf

# app-only update (keep pre-flashed model)
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash \
  0x10000 phonon_idf/build/phonon_idf.bin
```

Equivalent when already inside `phonon_idf/build`:

```sh
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash @flash_args
# then flash model separately if needed:
esptool --chip esp32s3 --port "$PORT" --baud 921600 write_flash 0x300000 ../../model.q8.gguf
```

`flash.sh` wraps all of this with checks:

```sh
.agents/scripts/flash.sh "$PORT"                              # app-only
.agents/scripts/flash.sh "$PORT" --model model.q8.gguf        # full flash
.agents/scripts/flash.sh --help
```

Common failures:
- `model partition not found` → partition table at `0x8000` is the default IDF one;
  flash `build/partition_table/partition-table.bin` (or
  `phonon_esp32/partitions.bin`). Never flash a default partition table.
- `gguf fail` → model not at `0x300000`, wrong model file, or size mismatch with
  `kModelSize` (11505152).
- `mmap failed` → wrong offset/length, or model size > 12 MB.
- Port busy / permission denied → close monitor/serial terminal; macOS uses
  `/dev/cu.*` (not `/dev/tty.*`, which blocks waiting for DCD).

## Running, serial logs, and timing

Console is UART0 at **115200 baud** (set in generated `sdkconfig`; `idf.py monitor`
picks it automatically). Esptool uses 921600 baud for flashing — that is separate.
The board logs and streams frame timings while it generates; the app sleeps 500 ms
at boot, loads/maps model, prefills, then loops frames (yielding 1 tick/frame to
feed the watchdog).

Expected healthy log:

```
[phonon-idf] start, psram free=8189 KB, cpu=240 MHz
tokens(8): 2633 697 884 677 689 704 976 1367
flow ok psram free=6237 KB cond ...
mimi ok psram free=4053 KB
prefill ~425 ms, t_out=[...]
text="Lunch is on me today!" words=5 frames_after_eos=1
PCM_START
frame 0 flow_ms=57 mimi_ms=604 eos=-10.327
...
frame 20 flow_ms=187 mimi_ms=771 eos=6.823
PCM_DONE samples=40320
PCM_STORED samples=40320 part=0xf00000 errs=0,0,0
done
```

- Optimized timing (ESP32-S3, 240 MHz, dual core): ~0.6–0.9 s/frame, full 21-frame
  phrase **~19–24 s** from `PCM_START` (older firmware was ~163–210 s).
- No `task_wdt` log spam and no `Guru Meditation` should appear. The app calls
  `vTaskDelay(1)` once per frame to feed the watchdog; keep it.
- `idf.py -p "$PORT" monitor` resets the board; exit monitor with `Ctrl+]`.
  Scripted serial capture (avoids monitor expectations):

```python
import serial, time
s = serial.Serial('/dev/cu.usbmodemXXXX', 115200, timeout=0.2)
s.dtr = False; s.rts = True; time.sleep(0.15); s.rts = False
buf = b''; t0 = time.time()
while time.time() - t0 < 45:
    d = s.read(8192)
    if d:
        buf += d
        if b'done' in buf:
            break
print(buf.decode(errors='replace'))
```

## Extracting generated audio (PCM partition → WAV)

The app stores PCM at flash offset `0xf00000` (`pcm` partition):

```
offset 0: uint32_t magic = 0x50434D31  (little-endian bytes: 31 4D 43 50)
offset 4: uint32_t num_samples
offset 8: int16_t  pcm[num_samples]    (little-endian, 24 kHz, mono)
```

Capacity: `main.cpp` buffers up to **131072 samples = 5.46 s** (`pcm_store` is
256 KiB); longer phrases truncate stored PCM though serial frame logging continues.

Use the helper (works from `--port` or an already-dumped `--bin`):

```sh
python3 .agents/scripts/extract_pcm.py --port "$PORT" --out /tmp/out.wav
python3 .agents/scripts/extract_pcm.py --bin /tmp/pcm.bin --out /tmp/out.wav
```

Or manually:

```sh
esptool --port "$PORT" read_flash 0xf00000 0x41000 /tmp/pcm.bin
python3 - <<'PY'
import struct, wave
b = open('/tmp/pcm.bin', 'rb').read()
magic, n = struct.unpack_from('<II', b, 0)
assert magic == 0x50434D31, hex(magic)
pcm = b[8:8 + n * 2]
assert len(pcm) == n * 2
with wave.open('/tmp/out.wav', 'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    w.writeframes(pcm)
print('samples', n, 'duration_s', n / 24000)
PY
```

Preview WAVs in the repo root and expected sample counts (24 kHz mono s16le):

| Phrase | WAV | Samples | Duration |
|---|---|---:|---:|
| I finished the work! Go ahead! | `esp32_i_finished_the_work_go_ahead.wav` | 49920 | 2.08 s |
| The coffee is ready! | `esp32_the_coffee_is_ready.wav` | 44160 | 1.84 s |
| Oops, wrong button! | `esp32_oops_wrong_button.wav` | 44160 | 1.84 s |
| The cat is plotting again! | `esp32_the_cat_is_plotting_again.wav` | 42240 | 1.76 s |
| Lunch is on me today! | `esp32_lunch_is_on_me_today.wav` | 40320 | 1.68 s |

## Changing the spoken phrase / regenerating examples

`phonon_idf/main/main.cpp` has one hardcoded phrase:

```cpp
static const char* kText = "Lunch is on me today!";
```

To test or regenerate a sample:
1. Edit `kText` (ASCII + normal punctuation; no newline needed).
2. Rebuild and flash app only (`idf.py build` then `flash.sh "$PORT"` or esptool app at `0x10000`).
3. Capture serial output and time from `PCM_START` to `done` (`frame` lines give flow/mimi ms).
4. Extract WAV with `extract_pcm.py`; verify expected sample count and 24 kHz mono header.
5. When updating README previews/timings, keep the table in README and the player media in sync; regenerate WAVs only from the current firmware and note any timing change. Preview players in README are GitHub attachment URLs (raw `<audio>` is stripped by GitHub); to replace one, upload the new clip through the GitHub markdown editor and update the URL line(s).

Host `host_long.cpp` splits text into sentences by `.`, `!`, `?` and chunks by
`max_chunk` tokens (default arg `24`). Device `main.cpp` runs an interactive serial
loop: send text lines at 115200 baud (or use `tools/tts_tui.py`), and it normalizes,
chunks into <=16-token pieces, synthesizes, and plays through the MAX98357A I2S
amplifier with GPIO4 volume pot control.

## Verification checklist for any code change

1. **Host build + ASan**: compile `host_long.cpp` (and other host CLIs), run the
   Lunch phrase; check 21 frames / 40320 samples / 1.68 s when engine rounding is
   unchanged. To compare against the existing device reference WAV, expect exact
   bytes for bit-exact changes; math-approximation changes should be checked for
   SNR/duration and frame count.
2. **Clean IDF build**: `rm -f sdkconfig && idf.py build` succeeds; generated
   `sdkconfig` has 64-byte data-cache line, 40 MHz octal PSRAM, custom partitions;
   `cmp build/partition_table/partition-table.bin ../phonon_esp32/partitions.bin`.
3. **Device smoke test** (if board is connected): flash app, capture serial, ensure
   `PCM_STORED ... errs=0,0,0`, `done`, no `Guru Meditation`, no `task_wdt`.
4. **Extract WAV**: header magic okay, sample count matches `frame` count × 1920,
   duration matches, file is 24 kHz mono s16le.
5. **Regression**: run the phrases above; typical expected speed ~19–24 s/phrase
   (Lunch ~19 s, I-finished ~24 s). If performance changes noticeably, update
   README timings/preview clips and mention measured numbers.
6. **No weight leakage**: `git status` must not show `model.q8.gguf` /
   `*.gguf`; they are gitignored and must stay out of commits/releases.

## Hardware/config traps (avoid these)

- **PSRAM 40 MHz only** — 80 MHz octal PSRAM is unstable on this board and corrupts
  memory silently. Keep `CONFIG_SPIRAM_SPEED_40M=y`.
- **Flash 80 MHz QIO** — 120 MHz flash cannot be combined with this PSRAM config
  (IDF build assert `FLASH and PSRAM Mode configuration are not supported`).
- **64-byte data cache line** is enabled for streaming performance; keep
  `CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y`. 32 KB I-cache / 64 KB D-cache starve
  internal SRAM and cause `mimi init fail` unless the arena is shrunk.
- **Custom partition table** — `idf.py build` must use `phonon_idf/partitions.csv`;
  flashing a stock IDF partition table removes `model`/`pcm` and yields
  `model partition not found`. The first time this repo was flashed without a custom
  partition table, the model partition disappeared and had to be re-flashed.
- **Model size / schema** — engine is fixed to 4.5M q8 GGUF, expected size
  11,505,152 bytes; `kModelSize` is duplicated in `phonon_idf/main/main.cpp` and
  `phonon_esp32/phonon_esp32.ino`. Model partition is 12 MB.
- **Dual-core worker** — `phonon_engine.h` starts one worker task pinned to the
  other core at `FlowModel/MimiModel::init`, blocked on task notifications between
  jobs; range splits write disjoint rows/blocks and preserve per-element summation
  order. If adding a parallel region, never call `run_parallel_range` from inside a
  worker callback (no nested parallel regions), and keep shared writes disjoint.
- **Task watchdog** — `main.cpp` calls `vTaskDelay(1)` once per frame; removing it
  can starve IDLE0 and trigger `task_wdt` logs during long generations.
- **Host path constants** — mentioned above; don't assume host binaries find the
  model/tokenizer automatically.
- **Tokenizer** — `tokenizer.bin` and firmware `tokenizer_data.h` are kept in sync;
  don't regenerate one without the other if tokenizer changes. Host and device
  tokenization of the same phrase should produce the same 8 token ids for Lunch.

## Troubleshooting quick table

| Symptom | Likely cause / fix |
|---|---|
| HF download 401/403/gated | Accept license on HF model page for logged-in account; `hf auth login`; token read scope |
| `model partition not found` | Wrong partition table at 0x8000; flash `build/partition_table/partition-table.bin` |
| `gguf fail` | Model missing/wrong file at 0x300000 or `kModelSize` mismatch |
| `mmap failed` | Wrong model length/offset or file > partition size |
| `mimi init fail` | Internal SRAM heap too small (stale cache config / extra large allocations) |
| `flow init fail` | Model tensor schema mismatch or missing model data |
| `Guru Meditation` / crash | Wrong model/cache config; flash fresh bootloader+partition+app; check serial port/baud |
| `task_wdt` spam | `vTaskDelay(1)` missing in frame loop or worker not blocking |
| Port busy / no port | Close `idf.py monitor`/serial monitors; use `/dev/cu.usbmodem*` on macOS |
| WAV shorter than expected | `pcm_store` cap is 131072 samples (5.46 s); longer phrases truncate stored PCM |
| `idf.py build` config assert | Don't enable 120 MHz flash with octal PSRAM; keep configs from `sdkconfig.defaults` |
| Device slower than ~1 s/frame | Stale sdkconfig without 64B cache lines, wrong CPU freq, or missing PSRAM 40 MHz setting |

## Agent working rules for this repo

- Work on a feature branch, commit incrementally, open PRs into `main`; do not
  commit directly to `main` unless the user explicitly asks to merge.
- Never print or commit HF tokens or model weights (`*.gguf` is gitignored).
- If a device is connected, build + flash + verify on-device; don't declare success
  from compilation alone. Capture logs and extract PCM to verify.
- Prefer minimal targeted changes to `engine/phonon_engine.h`; preserve scalar host
  fallbacks (`#ifdef ESP_PLATFORM` guards) and check host output + ASan after edits.
- When changing optimizations, keep accumulation order (bit-exact device output) if
  possible; verify against existing preview WAVs or compare SNR/duration if math
  approximations change.
- Update README timings/previews if user-visible performance/output changes, and
  mention exact measured numbers from the connected board.
