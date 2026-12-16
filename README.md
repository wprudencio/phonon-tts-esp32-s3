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

### ▶️ I finished the work! Go ahead!
**2.08 s audio · generated in ~24 s on ESP32-S3**

https://github.com/user-attachments/assets/114c43e5-58a1-44ff-827a-4317ecae1b14

### ▶️ The coffee is ready!
**1.84 s audio · generated in ~21 s on ESP32-S3**

https://github.com/user-attachments/assets/6a866092-0164-4008-a419-afd80cf6ca21

### ▶️ Oops, wrong button!
**1.84 s audio · generated in ~21 s on ESP32-S3**

https://github.com/user-attachments/assets/8aee0c17-2f86-467b-806d-599513492026

### ▶️ The cat is plotting again!
**1.76 s audio · generated in ~21 s on ESP32-S3**

https://github.com/user-attachments/assets/ef0d23f8-30f3-4767-818d-3305a18b17fa

### ▶️ Lunch is on me today!
**1.68 s audio · generated in ~19 s on ESP32-S3**

https://github.com/user-attachments/assets/54e348b8-e30b-4ab8-ae76-72ab196eaf5a

> 🚀 **Performance (optimized engine):** generation now takes **~19–24 s per phrase** on the ESP32-S3 (e.g. “Lunch is on me today!”: 19.3 s for 21 frames / 1.68 s audio), down from ~163–210 s in the initial port — about **8.5× faster** (~0.09× real time, ~0.66–1.0 s per 80 ms frame). Player clips were generated on-device with the optimized engine.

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

⚡ The optimized ESP32-S3 engine runs at roughly **0.09× real time** (~0.66–1.0 s per 80 ms frame): still an offline/demo port rather than a live voice assistant, but ~8.5× faster than the initial port.

## 📁 Layout

- `engine/` — portable C++ engine + host CLIs
- `phonon_idf/` — ESP-IDF app (recommended)
- `phonon_esp32/` — Arduino bring-up + custom partition table
- `*.wav` — captured previews / host references
