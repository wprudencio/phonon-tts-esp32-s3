#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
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
  printf("done\n");
}
