#include <stdio.h>
#include <string.h>
#include <stdarg.h>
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

extern "C" void app_main(void) {
  vTaskDelay(pdMS_TO_TICKS(500));
  printf("[phonon-idf] start, psram free=%u KB, cpu=%d MHz\n",
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024), CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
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
  int32_t toks[64];
  static const char* kText = "Lunch is on me today!";
  int nt = tok.encode(kText, toks, 64);
  printf("tokens(%d):", nt); for (int i=0;i<nt;i++) printf(" %d", (int)toks[i]); printf("\n");
  FlowModel* fm = (FlowModel*)PHONON_MALLOC(sizeof(FlowModel));
  MimiModel* mm = (MimiModel*)PHONON_MALLOC(sizeof(MimiModel));
  new (fm) FlowModel(); new (mm) MimiModel();
  if (!fm->init(&g, 0)) { printf("flow init fail\n"); return; }
  printf("flow ok psram free=%u KB cond %.5f %.5f %.5f\n",
         (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024), fm->cond[0], fm->cond[1], fm->cond[2]);
  if (!mm->init(&g)) { printf("mimi init fail\n"); return; }
  printf("mimi ok psram free=%u KB\n", (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024));
  float t_out[D], latent[LDIM], eos=0;
  int64_t t0 = esp_timer_get_time();
  if (!fm->prefill(toks, nt, t_out)) { printf("prefill fail\n"); return; }
  printf("prefill %lld ms, t_out=[%.5f %.5f %.5f %.5f]\n",
         (long long)((esp_timer_get_time()-t0)/1000), t_out[0], t_out[1], t_out[2], t_out[3]);
  uint64_t rng = 12345;
  int frame_budget = (int)ceilf(((float)nt / 3.f + 2.f) * 12.5f);
  int words = 0; bool inw = false;
  for (const char* p = kText; *p; p++) {
    char c = *p;
    bool wc = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '\'';
    if (wc) { if (!inw) { words++; inw = true; } } else inw = false;
  }
  int frames_after_eos = (words <= 4) ? 3 : 1;
  printf("text=\"%s\" words=%d frames_after_eos=%d\n", kText, words, frames_after_eos);
  int countdown = -1;
  static int16_t* pcm_store = (int16_t*)heap_caps_malloc(256 * 1024, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!pcm_store) { printf("pcm_store alloc fail\n"); return; }
  printf("PCM_START\n");
  fflush(stdout);
  int emitted = 0;
  int stored = 0;
  for (int f = 0; f < frame_budget; f++) {
    int64_t tf = esp_timer_get_time();
    float lat[LDIM];
    fm->step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, 0.f, &rng);
    memcpy(latent, lat, sizeof(latent));
    int64_t tm = esp_timer_get_time();
    float frame[FRAME_SAMPLES];
    mm->decode_frame(latent, fm->emb_mean, fm->emb_std, frame);
    int64_t td = esp_timer_get_time();
    printf("frame %d flow_ms=%lld mimi_ms=%lld eos=%.3f\n",
           f, (long long)((tm-tf)/1000), (long long)((td-tm)/1000), eos);
    static int16_t pcm16[FRAME_SAMPLES];
    for (int i = 0; i < FRAME_SAMPLES; i++) {
      float v = frame[i];
      int gi = emitted * FRAME_SAMPLES + i;
      if (gi < 480) { float tt = (float)gi / 480.f; v *= 0.5f - 0.5f * cosf(3.14159265f * tt); }
      if (v > 1.f) v = 1.f;
      if (v < -1.f) v = -1.f;
      pcm16[i] = (int16_t)(v * 32767.f);
    }
    if (stored + FRAME_SAMPLES <= 131072) {
      memcpy(pcm_store + stored, pcm16, FRAME_SAMPLES * 2);
      stored += FRAME_SAMPLES;
    }
    emitted++;
    bool is_eos = eos > 4.0f;
    bool stop;
    if (is_eos && countdown < 0) countdown = frames_after_eos;
    if (countdown < 0) stop = false;
    else if (countdown == 0) stop = true;
    else { countdown--; stop = false; }
    if (stop) break;
    vTaskDelay(1); // yield to IDLE0 so the task watchdog is fed
  }
  printf("PCM_DONE samples=%d\n", stored);
  fflush(stdout);
  {
    const esp_partition_t* pp = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x41, "pcm");
    if (pp) {
      uint32_t hdr[2] = {0x50434D31u, (uint32_t)stored};
      size_t total = 8 + (size_t)stored * 2;
      size_t erase_len = (total + 4095) & ~(size_t)4095;
      esp_err_t e1 = esp_partition_erase_range(pp, 0, erase_len);
      esp_err_t e2 = esp_partition_write(pp, 0, hdr, 8);
      esp_err_t e3 = esp_partition_write(pp, 8, pcm_store, (size_t)stored * 2);
      printf("PCM_STORED samples=%d part=0x%lx errs=%d,%d,%d\n", stored, (unsigned long)pp->address, (int)e1, (int)e2, (int)e3);
    } else {
      printf("pcm partition not found\n");
    }
  }
  if (stored > 0) speaker_play(pcm_store, stored);
  printf("done\n");
}
