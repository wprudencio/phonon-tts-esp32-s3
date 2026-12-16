# 🎙️ Phonon 4.5M TTS on ESP32-S3

A C++ port of [Phonon 4.5M](https://huggingface.co/gradium/phonon-4.5m-en-9voices) text-to-speech running offline on an ESP32-S3.

> ⚠️ **Model weights are NOT included** — `gradium/phonon-4.5m-en-9voices` is gated and licensed **CC BY-NC 4.0**. Download it yourself from Hugging Face and flash it to the `model` partition (`0x300000`). Do not redistribute the weights.

## ✨ What works

- 📦 Custom C++ inference engine: GGUF loader, tokenizer, Flow-LM transformer (q8), flow head, Mimi decoder
- 🔌 ESP-IDF app (`phonon_idf/`) + Arduino sketch (`phonon_esp32/`)
- 💾 Model mapped straight from a 12 MB flash partition; PCM written to a 1 MB `pcm` partition
- 🧠 8 MB octal PSRAM must run at **40 MHz** on this board — 80 MHz was unstable and corrupted memory
- ⚡ Optimized two-core engine: register-blocked/hand-scheduled kernels, fast table-based GELU/RoPE/softmax math, parallel projections/attention/convolutions (~7× faster)

## 🎧 Preview

All clips are 24 kHz mono 16-bit and were generated on-device with the optimized ESP32-S3 engine. GitHub starts embedded videos muted — unmute with the speaker icon. Prefer local playback? The original WAVs are in the repo root:

```sh
afplay esp32_i_finished_the_work_go_ahead.wav
```

|  |  |  |
|:---:|:---:|:---:|
| https://github.com/user-attachments/assets/47f35c78-dddb-4a55-8062-5399e2bab552 | https://github.com/user-attachments/assets/f2f317f1-0465-43d9-a68c-00e0ea5522d5 | https://github.com/user-attachments/assets/9d39c9ed-cc66-4ae7-8eee-57ad7ab487a2 |
| https://github.com/user-attachments/assets/a3399dcf-c707-4af0-90b8-ac22bfb5e587 | https://github.com/user-attachments/assets/f5668986-a5f7-4d82-8f94-3289205979d5 |  |

> 🚀 **Performance (optimized engine):** generation now takes **~14–17 s per phrase** on the ESP32-S3 (measured on-device: 14.0 s for “Lunch is on me today!” / 21 frames / 1.68 s audio; 14.8 s for “The cat is plotting again!” / 22 frames), down from ~163–210 s in the initial port — about **12× faster** (~0.12× real time, ~0.45–0.70 s per 80 ms frame). Player clips were generated on-device with the optimized engine.

## 🚀 Quick start

```sh
# Host engine (C++), generates a WAV from text
cd engine
g++ -O2 -std=c++17 host_long.cpp -o host_long -lm
./host_long /tmp/normalized.txt out.wav 24

# ESP32-S3 firmware (ESP-IDF)
cd phonon_idf
idf.py set-target esp32s3 && idf.py build
esptool --port /dev/tty.usbmodem* --baud 921600 write_flash \
  0x8000 ../phonon_esp32/partitions.bin \
  0x10000 build/phonon_idf.bin \
  0x300000 model.q8.gguf
```

⚡ The optimized ESP32-S3 engine runs at roughly **0.12× real time** (~0.45–0.70 s per 80 ms frame): still an offline/demo port rather than a live voice assistant, but ~12× faster than the initial port.

## 🔊 Speaker output (MAX98357A I2S)

The ESP-IDF app plays each generated phrase through an external **MAX98357A** I2S amplifier after synthesis:

| MAX98357A | ESP32-S3 |
|---|---|
| BCLK | GPIO7 |
| LRC (WS) | GPIO6 |
| DIN | GPIO5 |
| VIN | 5V |
| GND | GND |

Audio is 24 kHz mono 16-bit, sent as stereo I2S with the same sample on left and right so any `SD_MODE` channel setting works. The `SD_MODE` pin can stay at its default; no MCLK is required. Pin assignments are constants at the top of `phonon_idf/main/main.cpp` if you wire to different GPIOs.

### Volume pot (HW-233)

| HW-233 | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | GND |
| OUT (wiper) | GPIO4 (ADC1_CH3) |

The wiper sets playback volume (0–60% max, smoothed/ramped to avoid zipper noise) and is read live during playback. Playback also applies a **180 Hz one-pole bass cut** and a **soft peak limiter** (60% ceiling), ported from `esp32-radio-max98357a`, to keep the small amp/speaker clean and avoid clipping or cone excursion. Pin/channel constants and DSP settings are at the top of `phonon_idf/main/main.cpp`.

> Tip for cleanest sound on MAX98357A: tie **GAIN → VIN** (3 dB) if you can; floating is 9 dB, and GND is 15 dB (loudest/noisiest). Keep the 5 V supply stiff (a 470 µF capacitor across VIN/GND helps at high volume).

## 💬 Interactive TUI (type & send messages)

The ESP-IDF app now runs interactively: after boot it prints `[ready]` and waits for text lines on the USB serial console (115200 baud). Each message is normalized, split into chunks up to 16 tokens, synthesized, and played through the MAX98357A.

Use the terminal UI client (requires `pyserial`: `pip install pyserial`):

```sh
python3 tools/tts_tui.py                 # auto-detects ESP32 serial port
# or specify explicitly:
python3 tools/tts_tui.py /dev/cu.usbmodem5AE80117911 --baud 115200
```

TUI controls:
- **Enter** — send the typed message
- **Ctrl+U** — clear input
- **PgUp / PgDn** — scroll log (Home / End jump)
- **Ctrl+C** — quit

The log/status area shows synthesis progress, volume pot readings, and playback status.

## 📁 Layout

- `engine/` — portable C++ engine + host CLIs
- `phonon_idf/` — ESP-IDF app (recommended; interactive serial + I2S speaker)
- `tools/tts_tui.py` — terminal UI client for typing and sending messages
- `phonon_esp32/` — Arduino bring-up + custom partition table
- `*.wav` — captured previews / host references
- `.agents/` — agent setup → download → build → flash guide, PCM extraction script, and hardware notes
