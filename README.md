# 🎙️ Phonon 4.5M TTS on ESP32-S3

A C++ port of [Phonon 4.5M](https://huggingface.co/gradium/phonon-4.5m-en-9voices) text-to-speech running offline on an ESP32-S3.

> ⚠️ **Model weights are NOT included** — `gradium/phonon-4.5m-en-9voices` is gated and licensed **CC BY-NC 4.0**. Download it yourself from Hugging Face and flash it to the `model` partition (`0x300000`). Do not redistribute the weights.

## ✨ What works

- 📦 Custom C++ inference engine: GGUF loader, tokenizer, Flow-LM transformer (q8), flow head, Mimi decoder
- 🔌 ESP-IDF app (`phonon_idf/`) + Arduino sketch (`phonon_esp32/`)
- 💾 Model mapped straight from a 12 MB flash partition; PCM written to a 1 MB `pcm` partition
- 🧠 8 MB octal PSRAM must run at **40 MHz** on this board — 80 MHz was unstable and corrupted memory

## 🎧 Preview

All WAVs are 24 kHz mono 16-bit — click ▶️ or play locally:

```sh
afplay esp32_i_finished_the_work_go_ahead.wav
```

| 🗣️ Text | ▶️ Play | ⏱️ Audio | 🔌 On ESP32-S3 |
|---|---|---:|---:|
| Hello from Phonon. | [▶️ Play](esp32_output.wav) | 1.12 s | ~106 s |
| I finished the work | [▶️ Play](esp32_i_finished_the_work.wav) | 1.76 s | ~171 s |
| I finished the work! Go ahead! | [▶️ Play](esp32_i_finished_the_work_go_ahead.wav) | 2.08 s | ~210 s |
| Full blog-post text (228 words) | [▶️ Play](long_text_output.wav) | 91.76 s | est. 1.5–2.5 h 🐌 |

💻 Host C++ engine generated the 91.76 s long text in ~85 s. Gradium's Rust reference runtime (`long_text_reference.wav`) did it in ~10.5 s.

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

⚡ ESP32-S3 runs this at roughly **0.01× real time** (~6–9 s per 80 ms frame), so it is an offline/demo port rather than a live voice assistant.

## 📁 Layout

- `engine/` — portable C++ engine + host CLIs
- `phonon_idf/` — ESP-IDF app (recommended)
- `phonon_esp32/` — Arduino bring-up + custom partition table
- `*.wav` — captured previews / host references
