#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <ctype.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "driver/i2s_std.h"
#include "esp_adc/adc_oneshot.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "../../engine/phonon_engine.h"
#include "tokenizer_data.h"
using namespace phonon;

#if PHONON_DEBUG
namespace phonon {
void phonon_trace(const char* fmt, ...) {
  char b[256]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof(b), fmt, ap); va_end(ap);
  printf("%s\n", b);
}
}
#endif

static constexpr uint32_t kModelSize = 11505152;
static constexpr int kMaxFrames = 0; // unused, frame budget from tokens

// MAX98357A I2S speaker wiring (BCLK / LRC / DIN)
static constexpr gpio_num_t kI2sBclkGpio = GPIO_NUM_7;
static constexpr gpio_num_t kI2sLrcGpio  = GPIO_NUM_6;
static constexpr gpio_num_t kI2sDinGpio  = GPIO_NUM_5;
static i2s_chan_handle_t s_i2s_tx = nullptr;

// HW-233 potentiometer wiper on GPIO4 (ADC1 channel 3) controls playback volume.
static constexpr adc_unit_t kVolumeAdcUnit = ADC_UNIT_1;
static constexpr adc_channel_t kVolumeAdcChannel = ADC_CHANNEL_3;
static adc_oneshot_unit_handle_t s_volume_adc = nullptr;
static bool s_volume_adc_tried = false;

static esp_err_t volume_init(void) {
  if (s_volume_adc) return ESP_OK;
  if (s_volume_adc_tried) return ESP_ERR_INVALID_STATE;
  s_volume_adc_tried = true;
  adc_oneshot_unit_init_cfg_t unit_cfg = {};
  unit_cfg.unit_id = kVolumeAdcUnit;
  esp_err_t err = adc_oneshot_new_unit(&unit_cfg, &s_volume_adc);
  if (err != ESP_OK) return err;
  adc_oneshot_chan_cfg_t chan_cfg = {};
  chan_cfg.atten = ADC_ATTEN_DB_12;
  chan_cfg.bitwidth = ADC_BITWIDTH_DEFAULT;
  err = adc_oneshot_config_channel(s_volume_adc, kVolumeAdcChannel, &chan_cfg);
  if (err != ESP_OK) {
    adc_oneshot_del_unit(s_volume_adc);
    s_volume_adc = nullptr;
  }
  return err;
}

// Returns perceptual gain 0..1 from the averaged wiper ADC value.
static float volume_read_gain(int* raw_out) {
  if (raw_out) *raw_out = 0;
  if (!s_volume_adc) return 1.0f;
  int sum = 0, cnt = 0;
  for (int i = 0; i < 4; i++) {
    int raw = 0;
    if (adc_oneshot_read(s_volume_adc, kVolumeAdcChannel, &raw) == ESP_OK) {
      sum += raw;
      cnt++;
    }
  }
  if (!cnt) return 1.0f;
  int avg = sum / cnt;
  if (raw_out) *raw_out = avg;
  float x = (float)avg / 4095.0f;
  if (x < 0.01f) x = 0.0f;
  if (x > 0.99f) x = 1.0f;
  return x * x;
}

static esp_err_t speaker_init(void) {
  if (s_i2s_tx) return ESP_OK;
  i2s_chan_config_t chan_cfg = {};
  chan_cfg.id = I2S_NUM_0;
  chan_cfg.role = I2S_ROLE_MASTER;
  chan_cfg.dma_desc_num = 6;
  chan_cfg.dma_frame_num = 240;
  chan_cfg.auto_clear_after_cb = true;
  esp_err_t err = i2s_new_channel(&chan_cfg, &s_i2s_tx, nullptr);
  if (err != ESP_OK) return err;

  i2s_std_config_t std_cfg = {};
  std_cfg.clk_cfg.sample_rate_hz = SAMPLE_RATE;
  std_cfg.clk_cfg.clk_src = I2S_CLK_SRC_DEFAULT;
  std_cfg.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;
  std_cfg.clk_cfg.bclk_div = 8;
  std_cfg.slot_cfg.data_bit_width = I2S_DATA_BIT_WIDTH_16BIT;
  std_cfg.slot_cfg.slot_bit_width = I2S_SLOT_BIT_WIDTH_AUTO;
  std_cfg.slot_cfg.slot_mode = I2S_SLOT_MODE_STEREO;
  std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;
  std_cfg.slot_cfg.ws_width = 16;
  std_cfg.slot_cfg.ws_pol = false;
  std_cfg.slot_cfg.bit_shift = true;
  std_cfg.slot_cfg.left_align = true;
  std_cfg.slot_cfg.big_endian = false;
  std_cfg.slot_cfg.bit_order_lsb = false;
  std_cfg.gpio_cfg.mclk = I2S_GPIO_UNUSED;
  std_cfg.gpio_cfg.bclk = kI2sBclkGpio;
  std_cfg.gpio_cfg.ws = kI2sLrcGpio;
  std_cfg.gpio_cfg.dout = kI2sDinGpio;
  std_cfg.gpio_cfg.din = I2S_GPIO_UNUSED;
  std_cfg.gpio_cfg.invert_flags.mclk_inv = false;
  std_cfg.gpio_cfg.invert_flags.bclk_inv = false;
  std_cfg.gpio_cfg.invert_flags.ws_inv = false;

  err = i2s_channel_init_std_mode(s_i2s_tx, &std_cfg);
  if (err != ESP_OK) {
    i2s_del_channel(s_i2s_tx);
    s_i2s_tx = nullptr;
  }
  return err;
}

// Play 24 kHz mono int16 PCM through MAX98357A; each sample is duplicated on
// left and right slots so either channel selection / mixed mode works.
static void speaker_play(const int16_t* pcm, int samples) {
  printf("[audio] starting I2S playback: %d samples (%.2f s), BCLK=GPIO%d LRC=GPIO%d DIN=GPIO%d\n",
         samples, (float)samples / (float)SAMPLE_RATE,
         (int)kI2sBclkGpio, (int)kI2sLrcGpio, (int)kI2sDinGpio);
  fflush(stdout);
  esp_err_t err = speaker_init();
  if (err != ESP_OK) {
    printf("[audio] I2S init failed: %s\n", esp_err_to_name(err));
    return;
  }
  err = i2s_channel_enable(s_i2s_tx);
  if (err != ESP_OK) {
    printf("[audio] I2S enable failed: %s\n", esp_err_to_name(err));
    i2s_del_channel(s_i2s_tx);
    s_i2s_tx = nullptr;
    return;
  }
  esp_err_t verr = volume_init();
  if (verr != ESP_OK) {
    printf("[audio] volume ADC init failed: %s (using full volume)\n", esp_err_to_name(verr));
  }
  int pot_raw = 0;
  float gain = volume_read_gain(&pot_raw);
  printf("[audio] volume pot GPIO4 raw=%d gain=%.2f\n", pot_raw, gain);

  static int16_t stereo_buf[256 * 2];
  int64_t t0 = esp_timer_get_time();
  int off = 0;
  int chunk_idx = 0;
  bool ok = true;
  while (off < samples) {
    if ((chunk_idx & 31) == 0 && chunk_idx > 0) {
      float target = volume_read_gain(nullptr);
      gain += (target - gain) * 0.5f;
    }
    int32_t gain_q15 = (int32_t)(gain * 32768.0f + 0.5f);
    int n = samples - off;
    if (n > 256) n = 256;
    for (int i = 0; i < n; i++) {
      int32_t v = ((int32_t)pcm[off + i] * gain_q15) >> 15;
      if (v > 32767) v = 32767;
      if (v < -32768) v = -32768;
      int16_t s = (int16_t)v;
      stereo_buf[2 * i] = s;
      stereo_buf[2 * i + 1] = s;
    }
    size_t to_write = (size_t)n * 4;
    size_t sent = 0;
    while (sent < to_write) {
      size_t w = 0;
      esp_err_t we = i2s_channel_write(s_i2s_tx, (const uint8_t*)stereo_buf + sent,
                                       to_write - sent, &w, 1000);
      if (we != ESP_OK || w == 0) {
        printf("[audio] I2S write failed: %s at byte %u\n", esp_err_to_name(we), (unsigned)sent);
        ok = false;
        break;
      }
      sent += w;
    }
    if (!ok) break;
    off += n;
    chunk_idx++;
  }
  if (ok) {
    // Flush pending DMA buffers with silence so the tail is not truncated.
    memset(stereo_buf, 0, sizeof(stereo_buf));
    for (int k = 0; k < 8; k++) {
      size_t w = 0;
      if (i2s_channel_write(s_i2s_tx, stereo_buf, sizeof(stereo_buf), &w, 1000) != ESP_OK)
        break;
    }
  }
  i2s_channel_disable(s_i2s_tx);
  i2s_del_channel(s_i2s_tx);
  s_i2s_tx = nullptr;
  printf("[audio] playback %s in %lld ms\n", ok ? "done" : "failed",
         (long long)((esp_timer_get_time() - t0) / 1000));
  fflush(stdout);
}


struct SynthChunk {
  int32_t tokens[32];
  int nt;
  int words;
};

static bool is_word_char_ascii(char c) {
  return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') ||
         (c >= 'a' && c <= 'z') || c == '\'';
}

// UART VFS may return partial chunks; accumulate until newline/CR arrives.
static int read_serial_line(char* dst, int cap) {
  int n = 0;
  while (n < cap - 1) {
    char* p = dst + n;
    if (!fgets(p, cap - n, stdin)) {
      vTaskDelay(1);
      continue;
    }
    int l = (int)strlen(p);
    if (l <= 0) {
      vTaskDelay(1);
      continue;
    }
    n += l;
    if (dst[n - 1] == '\n' || dst[n - 1] == '\r') break;
  }
  dst[cap - 1] = 0;
  while (n > 0 && (dst[n - 1] == '\n' || dst[n - 1] == '\r')) dst[--n] = 0;
  return n;
}

// Keep only characters the Unigram tokenizer handles cleanly; map punctuation
// that would trigger byte fallback to commas/spaces.
static int normalize_text(const char* src, char* dst, int cap) {
  int n = 0;
  bool last_space = true;
  for (const unsigned char* p = (const unsigned char*)src; *p && n < cap - 1; p++) {
    unsigned char c = *p;
    if (c == '\r' || c == '\n') break;
    if (c >= 128) continue;
    char out = (char)c;
    if (c == '\t' || c == '(' || c == ')' || c == '[' || c == ']' ||
        c == '{' || c == '}' || c == '"')
      out = ' ';
    else if (c == ':' || c == ';')
      out = ',';
    else if (c == '/')
      out = ' ';
    else if (!(isalnum(c) || c == ' ' || c == '.' || c == ',' || c == '!' ||
               c == '?' || c == '\'' || c == '-'))
      out = ' ';
    if (out == ' ') {
      if (last_space) continue;
      last_space = true;
    } else {
      last_space = false;
    }
    dst[n++] = out;
  }
  while (n > 0 && (dst[n - 1] == ' ' || dst[n - 1] == ',')) n--;
  dst[n] = 0;
  return n;
}

static int build_chunks(const char* text, Tokenizer& tok, SynthChunk* chunks, int max_chunks) {
  const int max_tokens = 16; // keeps one chunk comfortably inside the PSRAM PCM buffer
  int nchunks = 0;
  SynthChunk cur;
  memset(&cur, 0, sizeof(cur));
  auto flush = [&]() {
    if (cur.nt > 0) {
      if (nchunks < max_chunks) chunks[nchunks++] = cur;
      memset(&cur, 0, sizeof(cur));
    }
  };
  const char* p = text;
  while (*p && nchunks < max_chunks) {
    const char* seg_start = p;
    const char* seg_end = p;
    while (*seg_end) {
      char c = *seg_end;
      if (c == '.' || c == '!' || c == '?') {
        const char* j = seg_end + 1;
        while (*j == '"' || *j == '\'' || *j == ')' || *j == ']') j++;
        if (*j == 0 || *j == ' ' || *j == '\n') {
          seg_end = j;
          break;
        }
      }
      seg_end++;
    }
    if (*seg_end == 0) seg_end = p + strlen(p);
    int slen = (int)(seg_end - seg_start);
    if (slen <= 0) { p = seg_end; continue; }
    if (slen > 300) slen = 300;
    char seg[320];
    memcpy(seg, seg_start, slen);
    seg[slen] = 0;
    int ws = 0;
    bool inw = false;
    for (int i = 0; i < slen; i++) {
      if (is_word_char_ascii(seg[i])) {
        if (!inw) { ws++; inw = true; }
      } else {
        inw = false;
      }
    }
    int32_t ids[256];
    int nids = tok.encode(seg, ids, 256);
    if (nids <= 0) { p = seg_end; continue; }
    if (nids > max_tokens) {
      flush();
      int off = 0;
      while (off < nids && nchunks < max_chunks) {
        int take = nids - off;
        if (take > max_tokens) take = max_tokens;
        SynthChunk ck;
        memset(&ck, 0, sizeof(ck));
        ck.nt = take;
        for (int k = 0; k < take; k++) ck.tokens[k] = ids[off + k];
        ck.words = (int)(ws * (double)take / (double)nids);
        if (ck.words < 1) ck.words = 1;
        chunks[nchunks++] = ck;
        off += take;
      }
    } else {
      if (cur.nt > 0 && cur.nt + nids > max_tokens) flush();
      for (int k = 0; k < nids; k++) cur.tokens[cur.nt++] = ids[k];
      cur.words += ws;
    }
    p = seg_end;
  }
  if (cur.nt > 0 && nchunks < max_chunks) chunks[nchunks++] = cur;
  return nchunks;
}

static void synth_and_play_chunk(SynthChunk& ck, FlowModel* fm, MimiModel* mm,
                                 int chunk_no, int chunk_total, uint64_t* rng) {
  fm->pos = 0;
  memset(fm->kv, 0, (size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
  mm->reset();
  float t_out[D], latent[LDIM], eos = 0.f;
  memset(latent, 0, sizeof(latent));
  int64_t tp = esp_timer_get_time();
  if (!fm->prefill(ck.tokens, ck.nt, t_out)) {
    printf("[error] prefill failed (nt=%d pos=%d)\n", ck.nt, fm->pos);
    fflush(stdout);
    return;
  }
  printf("[synth] chunk %d/%d tokens=%d words=%d prefill=%lld ms\n",
         chunk_no, chunk_total, ck.nt, ck.words,
         (long long)((esp_timer_get_time() - tp) / 1000));
  fflush(stdout);
  int max_samples = 131072;
  int16_t* pcm_store = (int16_t*)heap_caps_malloc(256 * 1024, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!pcm_store) {
    printf("[error] pcm buffer alloc failed (psram free=%u KB)\n",
           (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    fflush(stdout);
    return;
  }
  int frame_budget = (int)ceilf(((float)ck.nt / 3.f + 2.f) * 12.5f);
  int frames_after_eos = (ck.words <= 4) ? 3 : 1;
  int max_frames = max_samples / FRAME_SAMPLES;
  if (frame_budget > max_frames) frame_budget = max_frames;
  int countdown = -1;
  int emitted = 0;
  int stored = 0;
  int64_t chunk_t0 = esp_timer_get_time();
  for (int f = 0; f < frame_budget; f++) {
    int64_t tf = esp_timer_get_time();
    float lat[LDIM];
    fm->step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, 0.f, rng);
    memcpy(latent, lat, sizeof(latent));
    int64_t tm = esp_timer_get_time();
    float frame[FRAME_SAMPLES];
    mm->decode_frame(latent, fm->emb_mean, fm->emb_std, frame);
    int64_t td = esp_timer_get_time();
    printf("frame %d flow_ms=%lld mimi_ms=%lld eos=%.3f\n",
           f, (long long)((tm - tf) / 1000), (long long)((td - tm) / 1000), eos);
    fflush(stdout);
    for (int i = 0; i < FRAME_SAMPLES; i++) {
      float v = frame[i];
      int gi = emitted * FRAME_SAMPLES + i;
      if (gi < 480) {
        float tt = (float)gi / 480.f;
        v *= 0.5f - 0.5f * cosf(3.14159265f * tt);
      }
      if (v > 1.f) v = 1.f;
      if (v < -1.f) v = -1.f;
      pcm_store[stored + i] = (int16_t)(v * 32767.f);
    }
    stored += FRAME_SAMPLES;
    emitted++;
    bool is_eos = eos > 4.0f;
    bool stop;
    if (is_eos && countdown < 0) countdown = frames_after_eos;
    if (countdown < 0) stop = false;
    else if (countdown == 0) stop = true;
    else { countdown--; stop = false; }
    if (stop) break;
    vTaskDelay(1);
  }
  printf("[synth] chunk %d done frames=%d samples=%d audio=%.2fs elapsed=%lld ms\n",
         chunk_no, emitted, stored, (float)stored / (float)SAMPLE_RATE,
         (long long)((esp_timer_get_time() - chunk_t0) / 1000));
  fflush(stdout);
  if (stored > 0) {
    speaker_play(pcm_store, stored);
    fflush(stdout);
  }
  heap_caps_free(pcm_store);
}

extern "C" void app_main(void) {
  vTaskDelay(pdMS_TO_TICKS(500));
  printf("[phonon-idf] start, psram free=%u KB, cpu=%d MHz\n",
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
         CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
  esp_partition_subtype_t sub = (esp_partition_subtype_t)0x40;
  const esp_partition_t* part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, sub, "model");
  if (!part) { printf("model partition not found\n"); return; }
  const void* map = nullptr;
  esp_partition_mmap_handle_t mh;
  esp_err_t err = esp_partition_mmap(part, 0, kModelSize, ESP_PARTITION_MMAP_DATA, &map, &mh);
  if (err != ESP_OK || !map) { printf("mmap failed %d\n", (int)err); return; }
  Gguf g;
  if (!gguf_parse(g, (const uint8_t*)map, kModelSize)) { printf("gguf fail\n"); return; }
  static Tokenizer tok;
  if (!tok.load(kTokenizerData, kTokenizerDataSize)) { printf("tok fail\n"); return; }
  FlowModel* fm = (FlowModel*)PHONON_MALLOC(sizeof(FlowModel));
  MimiModel* mm = (MimiModel*)PHONON_MALLOC(sizeof(MimiModel));
  if (!fm || !mm) { printf("model struct alloc fail\n"); return; }
  new (fm) FlowModel(); new (mm) MimiModel();
  if (!fm->init(&g, 0)) { printf("flow init fail\n"); return; }
  printf("flow ok psram free=%u KB cond %.5f %.5f %.5f\n",
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
         fm->cond[0], fm->cond[1], fm->cond[2]);
  if (!mm->init(&g)) { printf("mimi init fail\n"); return; }
  printf("mimi ok psram free=%u KB\n",
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
  esp_err_t verr = volume_init();
  if (verr != ESP_OK) {
    printf("[audio] volume ADC init failed: %s\n", esp_err_to_name(verr));
  } else {
    printf("[audio] volume pot GPIO4 (ADC1_CH3) ready\n");
  }
  printf("[ready] Phonon TTS interactive mode. Send a text line.\n");
  fflush(stdout);
  uint64_t rng = 12345;
  char line[512];
  while (1) {
    if (read_serial_line(line, sizeof(line)) <= 0) {
      printf("[ready]\n");
      fflush(stdout);
      continue;
    }
    char norm[300];
    int nn = normalize_text(line, norm, sizeof(norm));
    if (nn <= 0) {
      printf("[ready]\n");
      fflush(stdout);
      continue;
    }
    printf("[rx] %s\n", norm);
    fflush(stdout);
    SynthChunk chunks[32];
    int nchunks = build_chunks(norm, tok, chunks, 32);
    if (nchunks <= 0) {
      printf("[error] could not tokenize text\n[ready]\n");
      fflush(stdout);
      continue;
    }
    printf("[msg] %d chunk%s\n", nchunks, nchunks == 1 ? "" : "s");
    fflush(stdout);
    for (int c = 0; c < nchunks; c++) {
      synth_and_play_chunk(chunks[c], fm, mm, c + 1, nchunks, &rng);
    }
    printf("[ready] Phonon TTS interactive mode.\n");
    fflush(stdout);
  }
}
