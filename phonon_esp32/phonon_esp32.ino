#include <Arduino.h>
#include <esp_partition.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#define PHONON_DEBUG 1
#include "../engine/phonon_engine.h"
#include <stdarg.h>
#include "tokenizer_data.h"

using namespace phonon;
namespace phonon {
void phonon_trace(const char* fmt, ...) {
  char b[256]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof(b), fmt, ap); va_end(ap);
  Serial.println(b);
}
}

static constexpr uint32_t kModelSize = 11505152;
static constexpr int kMaxFrames = 0; // prefill-only debug run

static void tts_task(void* arg) {
  (void)arg;
  Serial.begin(921600);
  delay(200);
  delay(1200);
  Serial.println("\n[phonon] task start");
  Serial.printf("[phonon] psram free before: %u KB\n", (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024));
  {
    static uint8_t* pb = nullptr;
    pb = (uint8_t*)heap_caps_malloc(1024*1024, MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    int errs = 0;
    for (int rep = 0; rep < 20; rep++) {
      uint32_t x = 123456789u + rep;
      for (int i = 0; i < 1024*1024; i++) { x = x * 1664525u + 1013904223u; pb[i] = (uint8_t)(x >> 24); }
      x = 123456789u + rep;
      for (int i = 0; i < 1024*1024; i++) { x = x * 1664525u + 1013904223u; uint8_t v = (uint8_t)(x >> 24); if (pb[i] != v) { errs++; if (errs < 4) Serial.printf("psram mismatch at %d rep %d got %u want %u\n", i, rep, pb[i], v); } }
    }
    Serial.printf("psram_test errs=%d\n", errs);
    heap_caps_free(pb);
    double s = 0; for (int k = 0; k < 1000; k++) { float a = (k % 7) * 0.1f; s += sinf(a) * cosf(a) + erff(a) * 0.01f; }
    Serial.printf("math_test %.7f\n", (float)s);
  }
  esp_partition_subtype_t sub = (esp_partition_subtype_t)0x40;
  const esp_partition_t* part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, sub, "model");
  if (!part) { Serial.println("[phonon] model partition not found"); vTaskDelete(NULL); return; }
  Serial.printf("[phonon] model part off=0x%lx size=%lu\n", (unsigned long)part->address, (unsigned long)part->size);
  const void* map = nullptr;
  esp_partition_mmap_handle_t mh;
  esp_err_t err = esp_partition_mmap(part, 0, kModelSize, ESP_PARTITION_MMAP_DATA, &map, &mh);
  if (err != ESP_OK || !map) { Serial.printf("[phonon] mmap failed %d\n", (int)err); vTaskDelete(NULL); return; }
  const uint8_t* mb = (const uint8_t*)map;
  Serial.printf("[phonon] gguf magic %.4s\n", (const char*)mb);
  Gguf g;
  if (!gguf_parse(g, mb, kModelSize)) { Serial.println("[phonon] gguf parse failed"); vTaskDelete(NULL); return; }
  Serial.printf("[phonon] tensors=%d data_off=%llu\n", g.nt, (unsigned long long)g.data_off);
  Tokenizer tok;
  if (!tok.load(kTokenizerData, kTokenizerDataSize)) { Serial.println("[phonon] tokenizer failed"); vTaskDelete(NULL); return; }
  const char* text = "Hello from Phonon.";
  int32_t toks[64];
  int nt = tok.encode(text, toks, 64);
  Serial.printf("[phonon] tokens(%d):", nt);
  for (int i = 0; i < nt; i++) Serial.printf(" %d", (int)toks[i]);
  Serial.println();
  {
    const Tensor* tw = gguf_t(g, "flow_lm.transformer.layers.0.self_attn.in_proj.weight");
    uint32_t h = 2166136261u;
    const uint8_t* wp = tw ? tw->data : nullptr;
    if (wp) for (size_t i = 0; i < 208896; i++) { h ^= wp[i]; h *= 16777619u; }
    Serial.printf("[phonon] weight hash=%08x ptr=%p\n", h, (const void*)wp);
    static float tx[D]; for (int i = 0; i < D; i++) tx[i] = (float)(i % 7) * 0.01f;
    static float ty[3 * D];
    if (wp) { linear_q8(ty, wp, tx, D, 3 * D); Serial.printf("[phonon] linear_q8 test: %.5f %.5f %.5f\n", ty[0], ty[1], ty[2]); }
  }
  {
    const Tensor* tw = gguf_t(g, "flow_lm.transformer.layers.0.self_attn.in_proj.weight");
    const uint8_t* wp = tw ? tw->data : nullptr;
    static float tx2[D]; for (int i = 0; i < D; i++) tx2[i] = (float)(i % 7) * 0.01f;
    static float ty2[3 * D];
    for (int rep = 0; rep < 4; rep++) { linear_q8(ty2, wp, tx2, D, 3 * D); Serial.printf("q8rep %d: %.5f %.5f %.5f\n", rep, ty2[0], ty2[1], ty2[2]); }
  }
  int64_t t0 = esp_timer_get_time();
  FlowModel* fm = (FlowModel*)PHONON_MALLOC(sizeof(FlowModel));
  MimiModel* mm = (MimiModel*)PHONON_MALLOC(sizeof(MimiModel));
  if (!fm || !mm) { Serial.println("[phonon] model struct alloc failed"); vTaskDelete(NULL); return; }
  new (fm) FlowModel();
  new (mm) MimiModel();
  if (!fm->init(&g, 0)) { Serial.println("[phonon] flow init failed"); vTaskDelete(NULL); return; }
  Serial.printf("DBG tokens %d %d %d ...\n", (int)toks[0], (int)toks[1], (int)toks[nt-1]);
  Serial.printf("DBG bos_emb %.5f %.5f %.5f\n", bf16_at(fm->bos_emb), bf16_at(fm->bos_emb+2), bf16_at(fm->bos_emb+4));
  Serial.printf("DBG in_lin %.5f %.5f %.5f\n", bf16_at(fm->in_lin), bf16_at(fm->in_lin+2), bf16_at(fm->in_lin+4));
  Serial.printf("DBG cond %.5f %.5f %.5f\n", fm->cond[0], fm->cond[1], fm->cond[2]);
  Serial.printf("DBG temb %.6f %.6f %.6f %.6f\n", fm->t_emb[0][0], fm->t_emb[0][1], fm->t_emb[0][2], fm->t_emb[0][3]);
  { float te[256]; fm->token_embed(toks[0], te); Serial.printf("DBG tok0 %.5f %.5f %.5f\n", te[0], te[1], te[2]); }
  {
    float save[D]; memcpy(save, fm->cond, sizeof(save));
    memset(fm->cond, 0, sizeof(fm->cond));
    fm->add_lut_condition(fm->ns_emb, fm->ns_proj, 1, 16);
    Serial.printf("DBG ns %.5f %.5f %.5f\n", fm->cond[0], fm->cond[1], fm->cond[2]);
    memset(fm->cond, 0, sizeof(fm->cond));
    { float se[128]; for (int i=0;i<64;i++){se[i]=1.f;se[64+i]=0.f;} float out[D];
      linear_bf16(out, fm->dd_proj, nullptr, se, 128, D);
      Serial.printf("DBG dd %.5f %.5f %.5f\n", out[0], out[1], out[2]); }
    memset(fm->cond, 0, sizeof(fm->cond));
    fm->add_lut_condition(fm->vn_emb, fm->vn_proj, 0, 128);
    Serial.printf("DBG vn %.5f %.5f %.5f\n", fm->cond[0], fm->cond[1], fm->cond[2]);
    memcpy(fm->cond, save, sizeof(save));
    Serial.printf("DBG vnw %.5f %.5f ddw %.5f %.5f\n", bf16_at(fm->vn_proj), bf16_at(fm->vn_proj+2), bf16_at(fm->dd_proj), bf16_at(fm->dd_proj+2));
  }
  Serial.printf("[phonon] flow ok, psram free=%u KB\n", (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024));
  if (!mm->init(&g)) { Serial.println("[phonon] mimi init failed"); vTaskDelete(NULL); return; }
  Serial.printf("[phonon] mimi ok, psram free=%u KB, init %lld ms\n",
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024),
                (long long)((esp_timer_get_time()-t0)/1000));
  float t_out[D], latent[LDIM], eos=0;
  memset(fm->scratch, 0, fm->scratch_floats * sizeof(float));
  memset(fm->kv, 0, (size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
  fm->pos = 0;
  t0 = esp_timer_get_time();
  if (!fm->prefill(toks, nt, t_out)) { Serial.println("[phonon] prefill failed"); vTaskDelete(NULL); return; }
  Serial.printf("[phonon] prefill %lld ms, t_out=[%.5f %.5f %.5f %.5f]\n", (long long)((esp_timer_get_time()-t0)/1000), t_out[0], t_out[1], t_out[2], t_out[3]);
  Serial.printf("[phonon] stack high water after prefill: %u\n", (unsigned)uxTaskGetStackHighWaterMark(NULL));
  Serial.printf("[phonon] fm=%p scratch=%p kv=%p cond=%p\n", (void*)fm, (void*)fm->scratch, (void*)fm->kv, (void*)fm->cond);
  fm->pos = 0;
  memset(fm->scratch, 0, fm->scratch_floats * sizeof(float));
  memset(fm->kv, 0, (size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
  float t_out2[D];
  fm->prefill(toks, nt, t_out2);
  Serial.printf("[phonon] prefill2 t_out=[%.5f %.5f %.5f %.5f]\n", t_out2[0], t_out2[1], t_out2[2], t_out2[3]);
  Serial.println("PCM_START");
  Serial.flush();
  uint64_t rng = 12345;
  for (int f = 0; f < kMaxFrames; f++) {
    int64_t tf = esp_timer_get_time();
    float lat[LDIM];
    fm->step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, 0.f, &rng);
    memcpy(latent, lat, sizeof(latent));
    int64_t tm = esp_timer_get_time();
    float frame[FRAME_SAMPLES];
    mm->decode_frame(latent, fm->emb_mean, fm->emb_std, frame);
    int64_t td = esp_timer_get_time();
    static int16_t pcm16[FRAME_SAMPLES];
    for (int i = 0; i < FRAME_SAMPLES; i++) {
      float v = frame[i];
      int gi = f * FRAME_SAMPLES + i;
      if (gi < 480) {
        float tt = (float)gi / 480.f;
        v *= 0.5f - 0.5f * cosf(3.14159265f * tt);
      }
      if (v > 1.f) v = 1.f;
      if (v < -1.f) v = -1.f;
      pcm16[i] = (int16_t)(v * 32767.f);
    }
    Serial.printf("DBG frame=%d latent=[%.4f %.4f %.4f %.4f %.4f %.4f] eos=%.3f pcm=[%.4f %.4f %.4f]\n",
                  f, lat[0], lat[1], lat[2], lat[3], lat[4], lat[5], eos, frame[0], frame[1], frame[2]);
    Serial.printf("FRAME %d %d flow_ms=%lld mimi_ms=%lld eos_milli=%d\n",
                  f, FRAME_SAMPLES, (long long)((tm-tf)/1000), (long long)((td-tm)/1000), (int)(eos*1000));
    Serial.flush();
    Serial.write((const uint8_t*)pcm16, FRAME_SAMPLES * 2);
    Serial.flush();
    vTaskDelay(1); // yield to IDLE1 so the task watchdog is fed
  }
  Serial.println("\nPCM_DONE");
  Serial.flush();
  Serial.printf("[phonon] psram free after: %u KB\n", (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)/1024));
  vTaskDelete(NULL);
}

void setup() {
  Serial.begin(115200);
  delay(500);
  xTaskCreatePinnedToCore(tts_task, "tts", 65536, NULL, 1, NULL, 1);
}
void loop() { delay(1000); }
