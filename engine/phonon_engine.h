// Phonon 4.5M (gradium/phonon-4.5m-en-9voices) inference engine, fixed architecture.
// Designed to run both on a host (for validation) and on ESP32-S3 with the GGUF mapped from flash.
#pragma once
#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef ESP_PLATFORM
#include <esp_heap_caps.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#define PHONON_MALLOC(n) heap_caps_malloc((n), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
#define PHONON_MALLOC_INTERNAL(n) heap_caps_malloc((n), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define PHONON_FREE(p) heap_caps_free(p)
#else
#define PHONON_MALLOC(n) malloc(n)
#define PHONON_MALLOC_INTERNAL(n) malloc(n)
#define PHONON_FREE(p) free(p)
#endif

namespace phonon {
#ifdef PHONON_PROFILE
#ifdef ESP_PLATFORM
#include <esp_timer.h>
#endif
static int64_t g_prof_t0 = 0;
static inline void prof_mark(const char* name) {
  int64_t now = esp_timer_get_time();
  printf("[prof] %-16s %.1f ms\n", name, (now - g_prof_t0) / 1000.0);
  g_prof_t0 = now;
}
#else
#define prof_mark(x) ((void)0)
#endif

#ifdef PHONON_DEBUG
extern void phonon_trace(const char* fmt, ...);
#define PTR(...) phonon_trace(__VA_ARGS__)
#else
#define PTR(...) ((void)0)
#endif

// ---------------------------------------------------------------------------
// Two-core parallel helper: a persistent worker task pinned to the other core
// runs the second half of a [begin,end) range while the caller runs the first.
// ---------------------------------------------------------------------------
typedef void (*ParRangeFn)(void* ctx, int begin, int end);

#ifdef ESP_PLATFORM
static volatile uint32_t g_par_seq = 0;
static volatile uint32_t g_par_done = 0;
static ParRangeFn g_par_fn = nullptr;
static void* g_par_ctx = nullptr;
static int g_par_b0 = 0, g_par_b1 = 0;
static TaskHandle_t g_par_task = nullptr;
static bool g_par_started = false;
static bool g_par_ok = false;

static void phonon_par_worker(void*) {
  for (;;) {
    // Sleep (blocked on notification) while idle so the idle task runs and
    // the task watchdog stays happy.
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    __sync_synchronize();
    ParRangeFn fn = g_par_fn;
    void* ctx = g_par_ctx;
    int b0 = g_par_b0, b1 = g_par_b1;
    uint32_t s = g_par_seq;
    __sync_synchronize();
    fn(ctx, b0, b1);
    __sync_synchronize();
    g_par_done = s;
  }
}

static void parallel_start() {
  if (g_par_started) return;
  g_par_started = true;
  int other = 1 - (int)xPortGetCoreID();
  BaseType_t ok = xTaskCreatePinnedToCore(phonon_par_worker, "phonon_par", 8192,
                                          nullptr, 1, &g_par_task, other);
  g_par_ok = (ok == pdPASS);
  if (!g_par_ok) printf("[phonon] worker task create failed, single-core fallback\n");
}

static inline void run_parallel_range(int begin, int end, ParRangeFn fn, void* ctx) {
  if (!g_par_ok || end - begin < 2) { fn(ctx, begin, end); return; }
  int mid = begin + (end - begin) / 2;
  g_par_fn = fn; g_par_ctx = ctx;
  g_par_b0 = mid; g_par_b1 = end;
  __sync_synchronize();
  uint32_t s = g_par_seq + 1;
  g_par_seq = s;
  __sync_synchronize();
  xTaskNotifyGive(g_par_task);
  fn(ctx, begin, mid);
  while (g_par_done != s) { __asm__ __volatile__("nop"); }
  __sync_synchronize();
}
#else
static inline void parallel_start() {}
static inline void run_parallel_range(int begin, int end, ParRangeFn fn, void* ctx) {
  fn(ctx, begin, end);
}
#endif

// ---------------------------------------------------------------------------
// Model constants (inferred from tensor shapes + phonon-31m config family)
// ---------------------------------------------------------------------------
static constexpr int D = 256;          // flow LM d_model
static constexpr int NL = 6;           // flow LM layers
static constexpr int HEADS = 4;        // flow LM heads
static constexpr int HD = 64;          // head dim
static constexpr int FF = 480;         // flow LM ffn width
static constexpr int LDIM = 32;        // latent dim
static constexpr int MAX_SEQ = 256;    // flow LM KV cache positions

static constexpr int FLOW_DIM = 192;
static constexpr int FLOW_DEPTH = 4;
static constexpr int FLOW_STEPS = 1;

static constexpr int MIMI_D = 128;
static constexpr int MIMI_NL = 12;
static constexpr int MIMI_HEADS = 2;
static constexpr int MIMI_HD = 64;
static constexpr int MIMI_FF = 384;
static constexpr int MIMI_CTX = 250;
static constexpr int MIMI_CAP = 272;
static constexpr int UPSAMPLE = 16;
static constexpr int FRAME_SAMPLES = 1920;
static constexpr int SAMPLE_RATE = 24000;

static constexpr int VOCAB = 4001;
static constexpr int TOK_DIM = 64;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
static inline float f32_from_bits(uint32_t u) {
#ifdef ESP_PLATFORM
  float f;
  __asm__ __volatile__("wfr %0, %1" : "=f"(f) : "r"(u));
  return f;
#else
  float f; memcpy(&f, &u, 4); return f;
#endif
}
static inline uint32_t f32_to_bits(float f) {
#ifdef ESP_PLATFORM
  uint32_t u;
  __asm__ __volatile__("rfr %0, %1" : "=r"(u) : "f"(f));
  return u;
#else
  uint32_t u; memcpy(&u, &f, 4); return u;
#endif
}

// Fast path for normal fp16 values (exponent 1..30); exact original handling
// for zero/subnormal/Inf/NaN in the slow path.
static inline float f16_slow(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) u = sign;
    else {
      float f = ldexpf((float)mant, -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112) << 23) | (mant << 13);
  }
  return f32_from_bits(u);
}

static inline float f16_to_f32(uint16_t h) {
  uint32_t e = h & 0x7c00u;
  if (__builtin_expect(e != 0 && e != 0x7c00u, 1)) {
    uint32_t u = (((uint32_t)(h & 0x8000u)) << 16) |
                 ((((uint32_t)(h & 0x7fffu)) << 13) + (112u << 23));
    return f32_from_bits(u);
  }
  return f16_slow(h);
}

static inline uint16_t f32_to_f16(float f) {
  uint32_t u = f32_to_bits(f);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = (int32_t)((u >> 23) & 0xff) - 127 + 15;
  uint32_t mant = u & 0x7fffffu;
  if (__builtin_expect(exp > 0 && exp < 31, 1))
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200 : 0));
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant |= 0x800000u;
    uint32_t shift = 14 - exp;
    return (uint16_t)(sign | (mant >> shift));
  }
  return (uint16_t)(sign | 0x7c00u);
}

static inline float bf16_val(uint16_t u) {
  uint32_t v = ((uint32_t)u) << 16;
  float f; memcpy(&f, &v, 4); return f;
}
static inline float bf16_u16(uint16_t u) {
#ifdef ESP_PLATFORM
  uint32_t v = ((uint32_t)u) << 16;
  float f;
  __asm__ __volatile__("wfr %0, %1" : "=f"(f) : "r"(v));
  return f;
#else
  return bf16_val(u);
#endif
}

static inline int32_t round_s32(float v) {
#ifdef ESP_PLATFORM
  int32_t i;
  __asm__("round.s %0, %1, 0" : "=r"(i) : "f"(v));
  return i;
#else
  return (int32_t)(v + (v >= 0.f ? 0.5f : -0.5f));
#endif
}

// In-place bf16-bits -> int16 quantization of a row with 4-way unrolling;
// 4 independent chains hide FPU latency, and round.s keeps nearest rounding.
static inline void quant_row_s16_round(int16_t* row, int n, float scale) {
  int p = 0;
#ifdef ESP_PLATFORM
  for (; p + 4 <= n; p += 4) {
    uint32_t b0 = (uint32_t)(uint16_t)row[p] << 16;
    uint32_t b1 = (uint32_t)(uint16_t)row[p + 1] << 16;
    uint32_t b2 = (uint32_t)(uint16_t)row[p + 2] << 16;
    uint32_t b3 = (uint32_t)(uint16_t)row[p + 3] << 16;
    float f0, f1, f2, f3;
    __asm__("wfr %0, %1" : "=f"(f0) : "r"(b0));
    __asm__("wfr %0, %1" : "=f"(f1) : "r"(b1));
    __asm__("wfr %0, %1" : "=f"(f2) : "r"(b2));
    __asm__("wfr %0, %1" : "=f"(f3) : "r"(b3));
    float s0 = f0 * scale, s1 = f1 * scale, s2 = f2 * scale, s3 = f3 * scale;
    row[p] = (int16_t)round_s32(s0);
    row[p + 1] = (int16_t)round_s32(s1);
    row[p + 2] = (int16_t)round_s32(s2);
    row[p + 3] = (int16_t)round_s32(s3);
  }
#endif
  for (; p < n; p++) {
    float fv = bf16_u16((uint16_t)row[p]) * scale;
    row[p] = (int16_t)round_s32(fv);
  }
}
static inline float bf16_at(const uint8_t* p) {
#ifdef ESP_PLATFORM
  // GGUF tensor data is 32-byte aligned and rows are bf16, so p is 2-byte
  // aligned. Load the half directly and move it into an FP register (wfr).
  // Exact same value as bf16_val(), 3 instructions instead of byte loads+stack.
  uint32_t v;
  __asm__ __volatile__("l16ui %0, %1, 0" : "=r"(v) : "r"(p));
  v <<= 16;
  float f;
  __asm__ __volatile__("wfr %0, %1" : "=f"(f) : "r"(v));
  return f;
#else
  uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
  return bf16_val(u);
#endif
}
static inline void bf16_to_vec(float* dst, const uint8_t* src, int n) {
  for (int i = 0; i < n; i++) dst[i] = bf16_at(src + 2 * i);
}

// ---------------------------------------------------------------------------
// Fast float math (the IDF libm expf/erff/cosf cost 130-240 cycles per call,
// which dominated ELU, softmax, GELU and RoPE). Accurate to a few ulp.
// ---------------------------------------------------------------------------
static inline float fast_expf(float x) {
  if (x > 88.3762626647949f) return 3.40282347e38f;
  if (x < -87.3365447505531f) return 0.f;
  float z = x * 1.4426950408889634f;
  int n = (int)(z + (z >= 0.f ? 0.5f : -0.5f));
  // r = x - n*ln(2), using a split ln(2) for accuracy
  float nf = (float)n;
  float r = x - nf * 0.693145751953125f;
  r = r - nf * 1.4286068202862268e-06f;
  // e^r on |r| <= ln(2)/2 (degree 7 Taylor, error < 1e-8)
  float p = 1.0f / 5040.0f;
  p = 1.0f / 720.0f + r * p;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 0.5f + r * p;
  p = 1.0f + r * p;
  p = 1.0f + r * p;
  return p * f32_from_bits((uint32_t)(n + 127) << 23);
}

// For x <= 0 (ELU and Mimi softmax): no positive-range branch, degree-5
// Taylor on |r| <= ln(2)/2 (rel err < 3e-6).
static inline float fast_expf_neg(float x) {
  if (x < -87.3f) return 0.f;
  float z = x * 1.4426950408889634f;
  int n = (int)(z - 0.5f);
  float nf = (float)n;
  float r = x - nf * 0.693145751953125f;
  r = r - nf * 1.4286068202862268e-06f;
  float p = 1.f / 120.f;
  p = 1.f / 24.f + r * p;
  p = 1.f / 6.f + r * p;
  p = 0.5f + r * p;
  p = 1.f + r * p;
  p = 1.f + r * p;
  return p * f32_from_bits((uint32_t)(n + 127) << 23);
}

static const float kErfCoeff[128][4] = {
{0.f,0.0352618508f,-6.72253719e-09f,-1.14683817e-05f},
{0.0352503732f,0.0352274291f,-3.44252476e-05f,-1.14012782e-05f},
{0.0704319775f,0.0351243764f,-6.86422645e-05f,-1.12677253e-05f},
{0.105476446f,0.0349532887f,-0.000102458303f,-1.10690216e-05f},
{0.140316203f,0.0347151645f,-0.000135677779f,-1.08070935e-05f},
{0.174884886f,0.0344113894f,-0.000168110913f,-1.04844685e-05f},
{0.209117681f,0.0340437144f,-0.000199575486f,-1.01042424e-05f},
{0.242951706f,0.033614248f,-0.000229898622f,-9.67003416e-06f},
{0.276326388f,0.0331254415f,-0.00025891827f,-9.18594287e-06f},
{0.309183717f,0.0325800478f,-0.00028648469f,-8.65648872e-06f},
{0.341468632f,0.0319811068f,-0.000312461751f,-8.08655659e-06f},
{0.373129189f,0.0313319266f,-0.000336727942f,-7.4813338e-06f},
{0.404116899f,0.0306360256f,-0.000359177357f,-6.84624138e-06f},
{0.434386909f,0.029897131f,-0.000379720383f,-6.18687e-06f},
{0.463898122f,0.0291191302f,-0.000398284115f,-5.50890763e-06f},
{0.492613465f,0.0283060353f,-0.00041481285f,-4.8180741e-06f},
{0.520499885f,0.0274619553f,-0.000429267966f,-4.12005329e-06f},
{0.547528446f,0.0265910588f,-0.000441627897f,-3.42042836e-06f},
{0.57367444f,0.0256975424f,-0.00045188787f,-2.72462125e-06f},
{0.598917365f,0.0247855932f,-0.00046005944f,-2.0378352e-06f},
{0.623240888f,0.0238593612f,-0.000466169673f,-1.36500216e-06f},
{0.646632731f,0.0229229257f,-0.000470260537f,-7.1073697e-07f},
{0.669084668f,0.0219802726f,-0.000472387765f,-7.92954893e-08f},
{0.690592468f,0.0210352596f,-0.000472619955f,5.25459029e-07f},
{0.711155653f,0.0200915951f,-0.00047103723f,1.10008398e-06f},
{0.730777264f,0.019152822f,-0.000467730075f,1.64157836e-06f},
{0.749464035f,0.0182222854f,-0.000462797994f,2.14739634e-06f},
{0.767225683f,0.0173031315f,-0.000456348062f,2.61545551e-06f},
{0.784075081f,0.0163982827f,-0.000448493694f,3.0441372e-06f},
{0.800027907f,0.0155104278f,-0.000439353083f,3.43228089e-06f},
{0.815102398f,0.0146420179f,-0.000429047941f,3.77917331e-06f},
{0.829319179f,0.0137952603f,-0.000417702133f,4.08453207e-06f},
{0.842700779f,0.012972109f,-0.000405440282f,4.34848471e-06f},
{0.855271816f,0.0121742738f,-0.000392386719f,4.57154192e-06f},
{0.867058277f,0.0114032151f,-0.000378664205f,4.75457e-06f},
{0.87808758f,0.010660151f,-0.00036439285f,4.89875765e-06f},
{0.888388216f,0.0099460613f,-0.000349689275f,5.00558326e-06f},
{0.897989631f,0.00926169939f,-0.000334665587f,5.07677669e-06f},
{0.906921744f,0.00860759895f,-0.000319428742f,5.11428607e-06f},
{0.915215015f,0.00798408408f,-0.000304079789f,5.1202378e-06f},
{0.92290014f,0.00739128515f,-0.000288713461f,5.09690017e-06f},
{0.930007815f,0.00682914909f,-0.000273417594f,5.04664877e-06f},
{0.936568558f,0.00629745377f,-0.000258273009f,4.97193105e-06f},
{0.942612708f,0.00579582341f,-0.000243353075f,4.87523266e-06f},
{0.948170066f,0.00532374298f,-0.000228723729f,4.75904699e-06f},
{0.953269839f,0.00488057267f,-0.000214443426f,4.6258474e-06f},
{0.957940578f,0.00446556322f,-0.000200563212f,4.47805905e-06f},
{0.962210059f,0.00407787086f,-0.000187126818f,4.31803892e-06f},
{0.966105163f,0.00371657149f,-0.000174170927f,4.14805163e-06f},
{0.969651699f,0.00338067394f,-0.000161725417f,3.97025542e-06f},
{0.972874641f,0.00306913373f,-0.000149813684f,3.78668528e-06f},
{0.975797713f,0.00278086634f,-0.000138453048f,3.59924343e-06f},
{0.978443742f,0.00251475815f,-0.000127655061f,3.40968836e-06f},
{0.980834246f,0.00226967712f,-0.00011742604f,3.2196308e-06f},
{0.982989728f,0.00204448379f,-0.000107767475f,3.03052889e-06f},
{0.984929442f,0.00183804054f,-9.86764644e-05f,2.84368775e-06f},
{0.986671686f,0.00164921861f,-9.01461899e-05f,2.66025904e-06f},
{0.988233387f,0.00147690705f,-8.21663853e-05f,2.48124547e-06f},
{0.98963064f,0.00132001797f,-7.47237791e-05f,2.30750402e-06f},
{0.990878224f,0.0011774929f,-6.78025317e-05f,2.13975204e-06f},
{0.99199003f,0.00104830717f,-6.1384635e-05f,1.97857389e-06f},
{0.99297893f,0.000931473565f,-5.54503604e-05f,1.82443e-06f},
{0.993856788f,0.000826046162f,-4.99785747e-05f,1.6776645e-06f},
{0.994634569f,0.000731121982f,-4.49471227e-05f,1.53851477e-06f},
{0.995322287f,0.000645843276f,-4.0333136e-05f,1.40712109e-06f},
{0.995929182f,0.000569398399f,-3.61133352e-05f,1.28353611e-06f},
{0.996463776f,0.000501022325f,-3.22642773e-05f,1.16773504e-06f},
{0.996933699f,0.000439996977f,-2.87625971e-05f,1.05962454e-06f},
{0.997345984f,0.000385650637f,-2.55852137e-05f,9.59052386e-07f},
{0.997707009f,0.000337357371f,-2.27095006e-05f,8.65816389e-07f},
{0.998022497f,0.000294535828f,-2.01134426e-05f,7.79672462e-07f},
{0.998297691f,0.000256647967f,-1.77757593e-05f,7.00343037e-07f},
{0.998537302f,0.000223197465f,-1.56759997e-05f,6.27524059e-07f},
{0.998745441f,0.000193728047f,-1.37946317e-05f,5.6089192e-07f},
{0.998925924f,0.000167821461f,-1.21130915e-05f,5.00109309e-07f},
{0.999082148f,0.000145095604f,-1.06138295e-05f,4.44831073e-07f},
{0.999217033f,0.000125202438f,-9.28033296e-06f,3.9470865e-07f},
{0.999333382f,0.000107825894f,-8.09713401e-06f,3.49394554e-07f},
{0.999433458f,9.26798093e-05f,-7.04980948e-06f,3.08545992e-07f},
{0.999519408f,7.95058295e-05f,-6.12496478e-06f,2.71827815e-07f},
{0.999593019f,6.80713856e-05f,-5.31021078e-06f,2.3891522e-07f},
{0.999656022f,5.8167705e-05f,-4.59413332e-06f,2.09495681e-07f},
{0.999709845f,4.96079265e-05f,-3.96625592e-06f,1.83270586e-07f},
{0.999755681f,4.22252269e-05f,-3.41699911e-06f,1.59956485e-07f},
{0.999794602f,3.58710968e-05f,-2.93763264e-06f,1.39285859e-07f},
{0.999827683f,3.04136902e-05f,-2.5202296e-06f,1.21007616e-07f},
{0.999855697f,2.57362535e-05f,-2.15761588e-06f,1.04887384e-07f},
{0.99987942f,2.17356846e-05f,-1.84332112e-06f,9.07073954e-08f},
{0.999899387f,1.83211632e-05f,-1.5715276e-06f,7.8266325e-08f},
{0.999916196f,1.54129084e-05f,-1.33702179e-06f,6.73788847e-08f},
{0.999930322f,1.29410009e-05f,-1.13514579e-06f,5.78752442e-08f},
{0.999942183f,1.08443355e-05f,-9.61751311e-07f,4.9600434e-08f},
{0.999952137f,9.06963396e-06f,-8.13154315e-07f,4.24135926e-08f},
{0.999960423f,7.57056614e-06f,-6.86093699e-07f,3.61871848e-08f},
{0.999967337f,6.30694012e-06f,-5.77690457e-07f,3.08061665e-08f},
{0.999973118f,5.24397774e-06f,-4.85410681e-07f,2.61671644e-08f},
{0.999977887f,4.35165794e-06f,-4.07030484e-07f,2.2177602e-08f},
{0.99998188f,3.60412969e-06f,-3.40603378e-07f,1.8754875e-08f},
{0.999985158f,2.97918768e-06f,-2.84430627e-07f,1.58255222e-08f},
{0.999987841f,2.45780302e-06f,-2.37033689e-07f,1.33244313e-08f},
{0.999990106f,2.02370893e-06f,-1.97129225e-07f,1.11940848e-08f},
{0.999991953f,1.66303266e-06f,-1.6360633e-07f,9.38382794e-09f},
{0.999993443f,1.36397148e-06f,-1.35505886e-07f,7.84919951e-09f},
{0.999994695f,1.11650729e-06f,-1.12002063e-07f,6.55128796e-09f},
{0.999995708f,9.1215702e-07f,-9.23856405e-08f,5.45614887e-09f},
{0.999996543f,7.43754185e-07f,-7.60491474e-08f,4.53425431e-09f},
{0.999997199f,6.05258663e-07f,-6.24735748e-08f,3.75999853e-09f},
{0.999997735f,4.91591493e-07f,-5.12166665e-08f,3.1112406e-09f},
{0.999998212f,3.98491892e-07f,-4.19024921e-08f,2.5688891e-09f},
{0.999998569f,3.22393589e-07f,-3.42123343e-08f,2.11653206e-09f},
{0.999998808f,2.60318501e-07f,-2.78766503e-08f,1.74009829e-09f},
{0.999999046f,2.09785512e-07f,-2.2668047e-08f,1.42755818e-09f},
{0.999999285f,1.68732086e-07f,-1.83951752e-08f,1.16865528e-09f},
{0.999999404f,1.35447706e-07f,-1.48974078e-08f,9.54670787e-10f},
{0.999999523f,1.085169e-07f,-1.20402355e-08f,7.78209053e-10f},
{0.999999642f,8.67710526e-08f,-9.7113011e-09f,6.33018638e-10f},
{0.999999702f,6.92475055e-08f,-7.81697285e-09f,5.13824983e-10f},
{0.999999762f,5.51550379e-08f,-6.27941299e-09f,4.16192747e-10f},
{0.999999821f,4.38447927e-08f,-5.03407049e-09f,3.36398992e-10f},
{0.999999881f,3.47858453e-08f,-4.02754097e-09f,2.71330153e-10f},
{0.999999881f,2.75447558e-08f,-3.21574434e-09f,2.18386573e-10f},
{0.99999994f,2.17684271e-08f,-2.56238475e-09f,1.75403247e-10f},
{0.99999994f,1.71698673e-08f,-2.03764872e-09f,1.40584641e-10f},
{0.99999994f,1.35163232e-08f,-1.61709823e-09f,1.124408e-10f},
{0.99999994f,1.06194493e-08f,-1.28075617e-09f,8.97427618e-11f},
{0.99999994f,8.32716562e-09f,-1.01232456e-09f,7.14766718e-11f},
{1.f,6.51694654e-09f,-7.98540623e-10f,5.68096611e-11f},
{1.f,5.09029396e-09f,-6.28634866e-10f,4.50579955e-11f}
};

// Division-free erf: cubic Hermite table on [0,4] (128 intervals, max abs
// error ~7e-8), clamped to 1 outside. Uses no software float division.
static inline float fast_erff(float x) {
  uint32_t xb = f32_to_bits(x);
  float ax = f32_from_bits(xb & 0x7fffffffu);
  float s = ax * 32.f;
  int idx = (int)s;
  idx = idx > 127 ? 127 : idx;
  float t = s - (float)idx;
  t = t > 1.f ? 1.f : t;
  const float* c = kErfCoeff[idx];
  float r = c[0] + t * (c[1] + t * (c[2] + t * c[3]));
  uint32_t rb = f32_to_bits(r) | (xb & 0x80000000u);
  return f32_from_bits(rb);
}

static inline void fast_sincosf(float x, float* sin_out, float* cos_out) {
  const float INV_PIO2 = 0.6366197723675814f;
  // 12-bit split of pi/2: q*hi and q*lo1 are exact in float for |q| < 512
  const float PIO2_HI = 1.5703125f;
  const float PIO2_LO1 = 0.0004837512969970703f;
  const float PIO2_LO2 = 7.549790126404332e-08f;
  float z = x * INV_PIO2;
  int q = (int)(z + (z >= 0.f ? 0.5f : -0.5f));
  float qf = (float)q;
  float r = x - qf * PIO2_HI;
  r = r - qf * PIO2_LO1;
  r = r - qf * PIO2_LO2;
  float r2 = r * r;
  float sp = -1.9515295891e-4f;
  sp = 8.3321608736e-3f + r2 * sp;
  sp = -1.6666654611e-1f + r2 * sp;
  float s = r + r * r2 * sp;
  float cp = 2.443315711809948e-5f;
  cp = -1.388731625493765e-3f + r2 * cp;
  cp = 4.166664568298827e-2f + r2 * cp;
  cp = -0.5f + r2 * cp;
  float c = 1.f + r2 * cp;
  switch (q & 3) {
    case 0: *sin_out = s; *cos_out = c; break;
    case 1: *sin_out = c; *cos_out = -s; break;
    case 2: *sin_out = -s; *cos_out = -c; break;
    default: *sin_out = -c; *cos_out = s; break;
  }
}

// ---------------------------------------------------------------------------
// GGUF parsing (read-only, mmapped)
// ---------------------------------------------------------------------------
struct Tensor {
  const uint8_t* data;   // pointer to tensor data
  uint32_t type;         // 8 = q8_0, 30 = bf16
  uint32_t ndims;
  uint64_t dims[4];      // GGUF order: dims[0] is innermost/fastest
};

struct Gguf {
  const uint8_t* base = nullptr;
  size_t size = 0;
  uint64_t data_off = 0;
  int nt = 0;
  Tensor* tensors = nullptr;
  const char** names = nullptr;
  uint32_t* name_lens = nullptr;
};

static inline uint16_t rd16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t rd64(const uint8_t* p) {
  return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32);
}

// Skip a GGUF metadata value of the given type.
static bool gguf_skip_val(const uint8_t* b, size_t sz, size_t& p, uint32_t t) {
  auto need = [&](size_t n) { if (p + n > sz) return false; return true; };
  switch (t) {
    case 0: case 1: case 7: return need(1) && ((p += 1), true);
    case 2: case 3: return need(2) && ((p += 2), true);
    case 4: case 5: case 6: return need(4) && ((p += 4), true);
    case 10: case 11: case 12: return need(8) && ((p += 8), true);
    case 8: { if (!need(8)) return false; uint64_t l = rd64(b + p); p += 8; if (l > sz - p) return false; p += (size_t)l; return true; }
    case 9: {
      if (!need(12)) return false; uint32_t et = rd32(b + p); uint64_t n = rd64(b + p + 4); p += 12;
      for (uint64_t i = 0; i < n; i++) if (!gguf_skip_val(b, sz, p, et)) return false;
      return true;
    }
    default: return false;
  }
}

static bool gguf_parse(Gguf& g, const uint8_t* data, size_t size, int max_tensors = 320) {
  if (size < 24 || memcmp(data, "GGUF", 4) != 0) return false;
  uint32_t ver = rd32(data + 4);
  if (ver != 3) return false;
  g.base = data; g.size = size;
  uint64_t nt = rd64(data + 8);
  uint64_t nkv = rd64(data + 16);
  size_t p = 24;
  // metadata
  for (uint64_t i = 0; i < nkv; i++) {
    if (p + 8 > size) return false;
    uint64_t kl = rd64(data + p); p += 8;
    if (kl > size - p) return false; p += (size_t)kl;
    if (p + 4 > size) return false; uint32_t t = rd32(data + p); p += 4;
    if (!gguf_skip_val(data, size, p, t)) return false;
  }
  if (nt > (uint64_t)max_tensors) return false;
  g.nt = (int)nt;
  g.tensors = (Tensor*)PHONON_MALLOC(sizeof(Tensor) * g.nt);
  g.names = (const char**)PHONON_MALLOC(sizeof(const char*) * g.nt);
  g.name_lens = (uint32_t*)PHONON_MALLOC(sizeof(uint32_t) * g.nt);
  if (!g.tensors || !g.names || !g.name_lens) return false;
  // first pass: read names/dims/type/offset
  uint64_t* offsets = (uint64_t*)PHONON_MALLOC(sizeof(uint64_t) * g.nt);
  if (!offsets) return false;
  for (int i = 0; i < g.nt; i++) {
    if (p + 8 > size) { PHONON_FREE(offsets); return false; }
    uint64_t nl = rd64(data + p); p += 8;
    if (nl > size - p) { PHONON_FREE(offsets); return false; }
    g.names[i] = (const char*)(data + p); g.name_lens[i] = (uint32_t)nl; p += (size_t)nl;
    if (p + 4 > size) { PHONON_FREE(offsets); return false; }
    uint32_t nd = rd32(data + p); p += 4;
    if (nd > 4) { PHONON_FREE(offsets); return false; }
    g.tensors[i].ndims = nd;
    for (uint32_t d = 0; d < nd; d++) { g.tensors[i].dims[d] = rd64(data + p); p += 8; }
    if (p + 12 > size) { PHONON_FREE(offsets); return false; }
    g.tensors[i].type = rd32(data + p); p += 4;
    offsets[i] = rd64(data + p); p += 8;
  }
  g.data_off = (p + 31) & ~(size_t)31;
  for (int i = 0; i < g.nt; i++) {
    uint64_t o = g.data_off + offsets[i];
    if (o > size) { PHONON_FREE(offsets); return false; }
    g.tensors[i].data = data + o;
  }
  PHONON_FREE(offsets);
  return true;
}

static void gguf_free(Gguf& g) {
  if (g.tensors) PHONON_FREE(g.tensors);
  if (g.names) PHONON_FREE(g.names);
  if (g.name_lens) PHONON_FREE(g.name_lens);
  g = Gguf();
}

static int gguf_find(const Gguf& g, const char* name) {
  size_t nl = strlen(name);
  for (int i = 0; i < g.nt; i++) {
    if (g.name_lens[i] == nl && memcmp(g.names[i], name, nl) == 0) return i;
  }
  return -1;
}
static const Tensor* gguf_t(const Gguf& g, const char* name) {
  int i = gguf_find(g, name);
  return i < 0 ? nullptr : &g.tensors[i];
}

// ---------------------------------------------------------------------------
// basic kernels
// ---------------------------------------------------------------------------
struct LinBf16Ctx { float* y; const uint8_t* w; const uint8_t* bias; const float* x; int in; };

static void linear_bf16_range(void* p, int o_begin, int o_end) {
  LinBf16Ctx* c = (LinBf16Ctx*)p;
  float* y = c->y;
  const uint8_t* w = c->w;
  const uint8_t* bias = c->bias;
  const float* x = c->x;
  int in = c->in;
  // Four output rows at a time so four independent FMA chains hide the
  // ~10 cycle madd.s latency of the ESP32-S3 FPU. Summation order per output
  // is unchanged (i ascending, bias added last), so results are bit-identical.
  int o = o_begin;
  for (; o + 4 <= o_end; o += 4) {
    const uint8_t* r0 = w + (size_t)(o + 0) * in * 2;
    const uint8_t* r1 = w + (size_t)(o + 1) * in * 2;
    const uint8_t* r2 = w + (size_t)(o + 2) * in * 2;
    const uint8_t* r3 = w + (size_t)(o + 3) * in * 2;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = 0; i < in; i++) {
      float xv = x[i];
      a0 += bf16_at(r0 + 2 * i) * xv;
      a1 += bf16_at(r1 + 2 * i) * xv;
      a2 += bf16_at(r2 + 2 * i) * xv;
      a3 += bf16_at(r3 + 2 * i) * xv;
    }
    if (bias) {
      a0 += bf16_at(bias + 2 * (o + 0));
      a1 += bf16_at(bias + 2 * (o + 1));
      a2 += bf16_at(bias + 2 * (o + 2));
      a3 += bf16_at(bias + 2 * (o + 3));
    }
    y[o + 0] = a0; y[o + 1] = a1; y[o + 2] = a2; y[o + 3] = a3;
  }
  for (; o < o_end; o++) {
    const uint8_t* row = w + (size_t)o * in * 2;
    float acc = 0.f;
    for (int i = 0; i < in; i++) acc += bf16_at(row + 2 * i) * x[i];
    if (bias) acc += bf16_at(bias + 2 * o);
    y[o] = acc;
  }
}

static void linear_bf16(float* y, const uint8_t* w, const uint8_t* bias,
                        const float* x, int in, int out) {
  LinBf16Ctx c{y, w, bias, x, in};
  run_parallel_range(0, out, linear_bf16_range, &c);
}

// q8_0: blocks of 34 bytes (f16 scale + 32 int8), row length in must be multiple of 32.
static void linear_q8_scalar_row(float* y, const uint8_t* row, const float* x, int nb) {
  float acc = 0.f;
  for (int b = 0; b < nb; b++) {
    const uint8_t* blk = row + b * 34;
    float d = f16_to_f32(rd16(blk));
    const int8_t* q = (const int8_t*)(blk + 2);
    const float* xb = x + b * 32;
    float dot = 0.f;
    for (int j = 0; j < 32; j++) dot += (float)q[j] * xb[j];
    acc += d * dot;
  }
  *y = acc;
}

struct LinQ8Ctx { float* y; const uint8_t* w; const float* x; int in, out; };

static void linear_q8_range(void* p, int o_begin, int o_end) {
  LinQ8Ctx* c = (LinQ8Ctx*)p;
  float* y = c->y;
  const uint8_t* w = c->w;
  const float* x = c->x;
  int nb = c->in / 32;
  int o = o_begin;
  // 4 output rows in parallel: 4 dot chains + 4 accumulator chains hide FPU latency.
  for (; o + 4 <= o_end; o += 4) {
    const uint8_t* r0 = w + (size_t)(o + 0) * nb * 34;
    const uint8_t* r1 = w + (size_t)(o + 1) * nb * 34;
    const uint8_t* r2 = w + (size_t)(o + 2) * nb * 34;
    const uint8_t* r3 = w + (size_t)(o + 3) * nb * 34;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int b = 0; b < nb; b++) {
      const uint8_t* b0 = r0 + b * 34;
      const uint8_t* b1 = r1 + b * 34;
      const uint8_t* b2 = r2 + b * 34;
      const uint8_t* b3 = r3 + b * 34;
      float d0 = f16_to_f32(rd16(b0));
      float d1 = f16_to_f32(rd16(b1));
      float d2 = f16_to_f32(rd16(b2));
      float d3 = f16_to_f32(rd16(b3));
      const int8_t* q0 = (const int8_t*)(b0 + 2);
      const int8_t* q1 = (const int8_t*)(b1 + 2);
      const int8_t* q2 = (const int8_t*)(b2 + 2);
      const int8_t* q3 = (const int8_t*)(b3 + 2);
      const float* xb = x + b * 32;
      float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;
      for (int j = 0; j < 32; j++) {
        float xv = xb[j];
        dot0 += (float)q0[j] * xv;
        dot1 += (float)q1[j] * xv;
        dot2 += (float)q2[j] * xv;
        dot3 += (float)q3[j] * xv;
      }
      acc0 += d0 * dot0;
      acc1 += d1 * dot1;
      acc2 += d2 * dot2;
      acc3 += d3 * dot3;
    }
    y[o + 0] = acc0; y[o + 1] = acc1; y[o + 2] = acc2; y[o + 3] = acc3;
  }
  for (; o < o_end; o++) {
    const uint8_t* row = w + (size_t)o * nb * 34;
    linear_q8_scalar_row(y + o, row, x, nb);
  }
}

static void linear_q8(float* y, const uint8_t* w, const float* x, int in, int out) {
  LinQ8Ctx c{y, w, x, in, out};
  run_parallel_range(0, out, linear_q8_range, &c);
}

struct LinQ8BatchCtx { float* y; const uint8_t* w; const float* x; int in, out, T; };

static void linear_q8_batch_range(void* p, int o_begin, int o_end) {
  LinQ8BatchCtx* c = (LinQ8BatchCtx*)p;
  float* y = c->y;
  const uint8_t* w = c->w;
  const float* x = c->x;
  int in = c->in, out = c->out, T = c->T;
  int nb = in / 32;
  for (int o = o_begin; o < o_end; o++) {
    const uint8_t* row = w + (size_t)o * nb * 34;
    int t0 = 0;
    for (; t0 + 4 <= T; t0 += 4) {
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
      for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + b * 34;
        float d = f16_to_f32(rd16(blk));
        const int8_t* q = (const int8_t*)(blk + 2);
        const float* x0 = x + (t0 + 0) * in + b * 32;
        const float* x1 = x + (t0 + 1) * in + b * 32;
        const float* x2 = x + (t0 + 2) * in + b * 32;
        const float* x3 = x + (t0 + 3) * in + b * 32;
        float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;
        for (int j = 0; j < 32; j++) {
          float qv = (float)q[j];
          dot0 += qv * x0[j];
          dot1 += qv * x1[j];
          dot2 += qv * x2[j];
          dot3 += qv * x3[j];
        }
        acc0 += d * dot0; acc1 += d * dot1; acc2 += d * dot2; acc3 += d * dot3;
      }
      y[(t0 + 0) * out + o] = acc0;
      y[(t0 + 1) * out + o] = acc1;
      y[(t0 + 2) * out + o] = acc2;
      y[(t0 + 3) * out + o] = acc3;
    }
    for (; t0 < T; t0++) {
      float acc = 0.f;
      for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + b * 34;
        float d = f16_to_f32(rd16(blk));
        const int8_t* q = (const int8_t*)(blk + 2);
        const float* xb = x + t0 * in + b * 32;
        float dot = 0.f;
        for (int j = 0; j < 32; j++) dot += (float)q[j] * xb[j];
        acc += d * dot;
      }
      y[t0 * out + o] = acc;
    }
  }
}

// Batched q8 linear: x [T][in] -> y [T][out]. Weight rows are streamed once
// (subsequent token tiles hit them in L1). Same per-element accumulation order.
static void linear_q8_batch(float* y, const uint8_t* w, const float* x, int in, int out, int T) {
  if (T <= 1) { linear_q8(y, w, x, in, out); return; }
  LinQ8BatchCtx c{y, w, x, in, out, T};
  run_parallel_range(0, out, linear_q8_batch_range, &c);
}

// Batched BF16 linear: x [T][in] -> y [T][out]. Reads each weight once for all T tokens
// (critical on ESP32 where weights stream from flash).
static void linear_bf16_batch(float* y, const uint8_t* w, const uint8_t* bias,
                              const float* x, int in, int out, int T) {
  for (int o = 0; o < out; o++) {
    const uint8_t* row = w + (size_t)o * in * 2;
    float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
    float acc[32];
    for (int t = 0; t < T; t++) acc[t] = bv;
    for (int i = 0; i < in; i++) {
      float wv = bf16_at(row + 2 * i);
      for (int t = 0; t < T; t++) acc[t] += wv * x[t * in + i];
    }
    for (int t = 0; t < T; t++) y[t * out + o] = acc[t];
  }
}

// Specialized batch-16 BF16 linear, time-major input: x [in][16] -> y [16][out].
// Two 8-accumulator passes per output row keep all accumulators in FP registers
// (the old 16-accumulator version spilled them to the stack); the weight row is
// small enough to hit cache on the second pass. Accumulation order is unchanged.
static inline int16_t quantize_s16(float v, float scale) {
#ifdef ESP_PLATFORM
  return (int16_t)round_s32(v * scale);
#else
  float s = v * scale;
  int32_t i = (int32_t)(s + (s >= 0.f ? 0.5f : -0.5f));
  if (i > 32767) i = 32767;
  if (i < -32767) i = -32767;
  return (int16_t)i;
#endif
}

#ifdef ESP_PLATFORM
// ACCX accumulates the 8 lane products of two int16 vectors into one 40-bit
// scalar; two hardware conversions from the low/high halves avoid libgcc's
// slow 64-bit float conversion.
static inline float pie_dot_s16_f(const int16_t* wp, const int16_t* ap, int n) {
  uint32_t lo = 0, hi = 0;
  int cnt = n >> 3;
  __asm__ __volatile__(
    "ee.zero.accx\n"
    "loop %2, 1f\n"
    "ee.vld.128.ip q0, %0, 16\n"
    "ee.vld.128.ip q1, %1, 16\n"
    "ee.vmulas.s16.accx q0, q1\n"
    "1:\n"
    "rur.accx_0 %3\n"
    "rur.accx_1 %4\n"
    : "+r"(wp), "+r"(ap), "+r"(cnt), "=r"(lo), "=r"(hi)
    : : "memory");
  int32_t hs = (int32_t)(int8_t)(hi & 0xffu);
  return (float)lo + (float)hs * 4294967296.0f;
}
// Two segmented dots accumulated into one ACCX result (halves drain/convert overhead).
static inline float pie_dot2_s16_f(const int16_t* w1, const int16_t* a1,
                                   const int16_t* w2, const int16_t* a2, int n) {
  uint32_t lo = 0, hi = 0;
  int cnt = n >> 3;
  __asm__ __volatile__(
    "ee.zero.accx\n"
    "loop %4, 1f\n"
    "ee.vld.128.ip q0, %0, 16\n"
    "ee.vld.128.ip q1, %1, 16\n"
    "ee.vmulas.s16.accx q0, q1\n"
    "1:\n"
    "loop %4, 2f\n"
    "ee.vld.128.ip q2, %2, 16\n"
    "ee.vld.128.ip q3, %3, 16\n"
    "ee.vmulas.s16.accx q2, q3\n"
    "2:\n"
    "rur.accx_0 %5\n"
    "rur.accx_1 %6\n"
    : "+r"(w1), "+r"(a1), "+r"(w2), "+r"(a2), "+r"(cnt), "=r"(lo), "=r"(hi)
    : : "memory");
  int32_t hs = (int32_t)(int8_t)(hi & 0xffu);
  return (float)lo + (float)hs * 4294967296.0f;
}
#endif

struct Lin16TmCtx { float* y; const uint8_t* w; const uint8_t* bias; const float* x; int in, out; };

#ifdef ESP_PLATFORM
// Hand-scheduled 8-token BF16 matvec row slice: 8 accumulators in f8-f15,
// weight in f0, x values loaded 4 at a time into f1-f4 to hide lsi latency.
// Accumulation order is identical to the C version (i ascending, bias=0).
static inline void lin16_half_asm(float* y, const uint8_t* row, const float* x,
                                  int in, int out, int t0) {
  const uint8_t* rp = row;
  const float* xp = x + t0;
  float* yp = y + t0 * out;
  int cnt = in;
  int ystride = out * 4;
  __asm__ __volatile__(
    "movi a8, 0\n"
    "wfr f8, a8\n"
    "mov.s f9, f8\n"
    "mov.s f10, f8\n"
    "mov.s f11, f8\n"
    "mov.s f12, f8\n"
    "mov.s f13, f8\n"
    "mov.s f14, f8\n"
    "mov.s f15, f8\n"
    "srli %3, %3, 4\n"
    "2:\n"
    "movi a10, 16\n"
    "loop a10, 1f\n"
    "l16ui a8, %0, 0\n"
    "lsi f1, %1, 0\n"
    "lsi f2, %1, 4\n"
    "lsi f3, %1, 8\n"
    "lsi f4, %1, 12\n"
    "slli a8, a8, 16\n"
    "wfr f0, a8\n"
    "lsi f5, %1, 16\n"
    "lsi f6, %1, 20\n"
    "lsi f7, %1, 24\n"
    "madd.s f8, f1, f0\n"
    "madd.s f9, f2, f0\n"
    "lsi f1, %1, 28\n"
    "madd.s f10, f3, f0\n"
    "madd.s f11, f4, f0\n"
    "madd.s f12, f5, f0\n"
    "madd.s f13, f6, f0\n"
    "madd.s f14, f7, f0\n"
    "madd.s f15, f1, f0\n"
    "addi %0, %0, 2\n"
    "addi %1, %1, 64\n"
    "1:\n"
    "addi %3, %3, -1\n"
    "bnez %3, 2b\n"
    "ssi f8, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f9, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f10, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f11, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f12, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f13, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f14, %2, 0\n"
    "add %2, %2, %4\n"
    "ssi f15, %2, 0\n"
    : "+r"(rp), "+r"(xp), "+r"(yp), "+r"(cnt), "+r"(ystride)
    :
    : "a8", "a10", "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7",
      "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "memory"
  );
}
#endif

static void linear_bf16_batch16_tm_range(void* p, int o_begin, int o_end) {
  Lin16TmCtx* c = (Lin16TmCtx*)p;
  float* y = c->y;
  const uint8_t* w = c->w;
  const uint8_t* bias = c->bias;
  const float* x = c->x;
  int in = c->in, out = c->out;
  for (int o = o_begin; o < o_end; o++) {
    const uint8_t* row = w + (size_t)o * in * 2;
#ifdef ESP_PLATFORM
    if (!bias && (in & 15) == 0) {
      lin16_half_asm(y + o, row, x, in, out, 0);
      lin16_half_asm(y + o, row, x, in, out, 8);
      continue;
    }
#endif
    float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
    for (int half = 0; half < 2; half++) {
      int t0 = half * 8;
      float a0=bv,a1=bv,a2=bv,a3=bv,a4=bv,a5=bv,a6=bv,a7=bv;
      for (int i = 0; i < in; i++) {
        float wv = bf16_at(row + 2 * i);
        const float* xi = x + i * 16 + t0;
        a0 += wv * xi[0]; a1 += wv * xi[1]; a2 += wv * xi[2]; a3 += wv * xi[3];
        a4 += wv * xi[4]; a5 += wv * xi[5]; a6 += wv * xi[6]; a7 += wv * xi[7];
      }
      y[(t0 + 0) * out + o] = a0;
      y[(t0 + 1) * out + o] = a1;
      y[(t0 + 2) * out + o] = a2;
      y[(t0 + 3) * out + o] = a3;
      y[(t0 + 4) * out + o] = a4;
      y[(t0 + 5) * out + o] = a5;
      y[(t0 + 6) * out + o] = a6;
      y[(t0 + 7) * out + o] = a7;
    }
  }
}

static void linear_bf16_batch16_tm(float* y, const uint8_t* w, const uint8_t* bias,
                                   const float* x, int in, int out) {
  Lin16TmCtx c{y, w, bias, x, in, out};
  run_parallel_range(0, out, linear_bf16_batch16_tm_range, &c);
}

// Specialized batch-16 BF16 linear, row-major input: x [16][in] -> y [16][out].
static void linear_bf16_batch16(float* y, const uint8_t* w, const uint8_t* bias,
                                const float* x, int in, int out) {
  for (int o = 0; o < out; o++) {
    const uint8_t* row = w + (size_t)o * in * 2;
    float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
    for (int half = 0; half < 2; half++) {
      int t0 = half * 8;
      float a0=bv,a1=bv,a2=bv,a3=bv,a4=bv,a5=bv,a6=bv,a7=bv;
      for (int i = 0; i < in; i++) {
        float wv = bf16_at(row + 2 * i);
        const float* xi = x + t0 * in + i;
        a0 += wv * xi[0*in]; a1 += wv * xi[1*in]; a2 += wv * xi[2*in]; a3 += wv * xi[3*in];
        a4 += wv * xi[4*in]; a5 += wv * xi[5*in]; a6 += wv * xi[6*in]; a7 += wv * xi[7*in];
      }
      y[(t0 + 0) * out + o] = a0;
      y[(t0 + 1) * out + o] = a1;
      y[(t0 + 2) * out + o] = a2;
      y[(t0 + 3) * out + o] = a3;
      y[(t0 + 4) * out + o] = a4;
      y[(t0 + 5) * out + o] = a5;
      y[(t0 + 6) * out + o] = a6;
      y[(t0 + 7) * out + o] = a7;
    }
  }
}

static void layernorm(float* y, const float* x, const uint8_t* w, const uint8_t* b,
                      int n, float eps) {
  float mean = 0.f;
  for (int i = 0; i < n; i++) mean += x[i];
  mean /= (float)n;
  float var = 0.f;
  for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
  float inv = 1.f / sqrtf(var / (float)n + eps);
  for (int i = 0; i < n; i++) {
    float g = w ? bf16_at(w + 2 * i) : 1.f;
    float bb = b ? bf16_at(b + 2 * i) : 0.f;
    y[i] = (x[i] - mean) * inv * g + bb;
  }
}

// Same as layernorm, but writes row t of a time-major [n][T] buffer: y[i*T + t].
static void layernorm_t(float* y, int T, int t, const float* x, const uint8_t* w, const uint8_t* b,
                        int n, float eps) {
  float mean = 0.f;
  for (int i = 0; i < n; i++) mean += x[i];
  mean /= (float)n;
  float var = 0.f;
  for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
  float inv = 1.f / sqrtf(var / (float)n + eps);
  for (int i = 0; i < n; i++) {
    float g = w ? bf16_at(w + 2 * i) : 1.f;
    float bb = b ? bf16_at(b + 2 * i) : 0.f;
    y[i * T + t] = (x[i] - mean) * inv * g + bb;
  }
}

static inline float gelu_erf(float x) {
  return 0.5f * x * (1.f + fast_erff(x * 0.7071067811865475f));
}
static inline float silu_f(float x) { return x / (1.f + fast_expf(-x)); }

struct GeluJob { float* x; };
static void gelu_range_fn(void* p, int b, int e) {
  float* x = ((GeluJob*)p)->x;
  for (int i = b; i < e; i++) x[i] = gelu_erf(x[i]);
}
static void gelu_inplace_parallel(float* x, int n) {
  GeluJob j{x};
  run_parallel_range(0, n, gelu_range_fn, &j);
}

static void vec_add(float* dst, const float* a, const float* b, int n) {
  for (int i = 0; i < n; i++) dst[i] = a[i] + b[i];
}

static inline float dot_f32(const float* a, const float* b, int n) {
  float s = 0.f;
  for (int i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

static inline void softmax_inplace(float* a, int n) {
  float m = a[0];
  for (int i = 1; i < n; i++) if (a[i] > m) m = a[i];
  float s = 0.f;
  for (int i = 0; i < n; i++) { a[i] = fast_expf(a[i] - m); s += a[i]; }
  float inv = 1.f / s;
  for (int i = 0; i < n; i++) a[i] *= inv;
}

static inline void softmax_inplace_neg(float* a, int n) {
  float m = a[0];
  for (int i = 1; i < n; i++) if (a[i] > m) m = a[i];
  float s = 0.f;
  for (int i = 0; i < n; i++) { a[i] = fast_expf_neg(a[i] - m); s += a[i]; }
  float inv = 1.f / s;
  for (int i = 0; i < n; i++) a[i] *= inv;
}

// ---------------------------------------------------------------------------
// Tokenizer (Unigram, pieces loaded from tokenizer.bin)
// ---------------------------------------------------------------------------
struct TokEntry { uint32_t off; uint16_t len; float score; };
struct Tokenizer {
  const uint8_t* blob = nullptr;
  uint32_t n = 0, maxlen = 0;
  TokEntry* entries = nullptr;
  uint8_t* strings = nullptr;
  // open addressing hash
  int hcap = 0;
  int32_t* htab = nullptr; // index into entries or -1
  int byte_tok[256];

  static uint32_t hash_bytes(const uint8_t* s, int len) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < len; i++) { h ^= s[i]; h *= 16777619u; }
    return h;
  }
  bool load(const uint8_t* data, size_t size) {
    if (size < 12) return false;
    blob = data;
    n = rd32(data); uint32_t pad = rd32(data + 4); (void)pad;
    size_t p = 8;
    entries = (TokEntry*)PHONON_MALLOC(sizeof(TokEntry) * n);
    // strings arena: upper bound size
    strings = (uint8_t*)PHONON_MALLOC(size);
    if (!entries || !strings) return false;
    size_t sp = 0; maxlen = 0;
    for (uint32_t i = 0; i < n; i++) {
      if (p + 4 > size) return false;
      uint32_t l = rd32(data + p); p += 4;
      if (l > size - p || p + l + 4 > size) return false;
      entries[i].off = (uint32_t)sp; entries[i].len = (uint16_t)l;
      memcpy(strings + sp, data + p, l); sp += l; p += l;
      float sc; memcpy(&sc, data + p, 4); p += 4;
      entries[i].score = sc;
      if (l > maxlen) maxlen = l;
    }
    hcap = 1; while (hcap < (int)n * 2) hcap <<= 1;
    htab = (int32_t*)PHONON_MALLOC(sizeof(int32_t) * hcap);
    if (!htab) return false;
    for (int i = 0; i < hcap; i++) htab[i] = -1;
    for (uint32_t i = 0; i < n; i++) {
      int len = entries[i].len;
      const uint8_t* s = strings + entries[i].off;
      // skip byte fallback tokens and special control tokens for normal encoding
      if (len >= 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x') continue;
      uint32_t h = hash_bytes(s, len) & (hcap - 1);
      while (htab[h] != -1) h = (h + 1) & (hcap - 1);
      htab[h] = (int32_t)i;
    }
    for (int b = 0; b < 256; b++) {
      byte_tok[b] = 0;
      char nm[8]; snprintf(nm, sizeof(nm), "<0x%02X>", b);
      for (uint32_t i = 0; i < n; i++) {
        if (entries[i].len == 6 && memcmp(strings + entries[i].off, nm, 6) == 0) { byte_tok[b] = (int)i; break; }
      }
    }
    return true;
  }
  void free_all() {
    if (entries) { PHONON_FREE(entries); entries = nullptr; }
    if (strings) { PHONON_FREE(strings); strings = nullptr; }
    if (htab) { PHONON_FREE(htab); htab = nullptr; }
  }
  int lookup(const uint8_t* s, int len) const {
    uint32_t h = hash_bytes(s, len) & (hcap - 1);
    while (htab[h] != -1) {
      int idx = htab[h];
      if (entries[idx].len == len && memcmp(strings + entries[idx].off, s, len) == 0) return idx;
      h = (h + 1) & (hcap - 1);
    }
    return -1;
  }
  // Returns number of ids written, or -1.
  int encode(const char* text, int32_t* out, int max_out) const {
    // Minimal normalization: collapse whitespace, replace spaces with U+2581 (▁ = E2 96 81).
    uint8_t buf[1024];
    int bl = 0;
    const uint8_t* t = (const uint8_t*)text;
    int tl = (int)strlen(text);
    // skip leading spaces
    int i = 0;
    while (i < tl && (t[i] == ' ' || t[i] == '\n' || t[i] == '\t')) i++;
    buf[bl++] = 0xE2; buf[bl++] = 0x96; buf[bl++] = 0x81; // prepend ▁
    bool last_space = true;
    for (; i < tl && bl < (int)sizeof(buf) - 4; i++) {
      uint8_t c = t[i];
      if (c == ' ' || c == '\n' || c == '\t') {
        if (last_space) continue;
        buf[bl++] = 0xE2; buf[bl++] = 0x96; buf[bl++] = 0x81;
        last_space = true;
      } else {
        buf[bl++] = c; last_space = false;
      }
    }
    while (bl > 3 && buf[bl-1] == 0x81 && buf[bl-2] == 0x96 && buf[bl-3] == 0xE2) bl -= 3;
    // Viterbi over bytes
    float* dp = (float*)PHONON_MALLOC(sizeof(float) * (bl + 1));
    int* prev = (int*)PHONON_MALLOC(sizeof(int) * (bl + 1));
    int* tokid = (int*)PHONON_MALLOC(sizeof(int) * (bl + 1));
    if (!dp || !prev || !tokid) { if (dp) PHONON_FREE(dp); if (prev) PHONON_FREE(prev); if (tokid) PHONON_FREE(tokid); return -1; }
    for (int k = 0; k <= bl; k++) { dp[k] = -1e30f; prev[k] = -1; tokid[k] = -1; }
    dp[0] = 0.f;
    for (int s = 0; s < bl; s++) {
      if (dp[s] <= -1e29f) continue;
      int maxl = bl - s; if (maxl > (int)maxlen) maxl = maxlen;
      for (int l = 1; l <= maxl; l++) {
        int idx = lookup(buf + s, l);
        if (idx >= 0) {
          float sc = dp[s] + entries[idx].score;
          if (sc > dp[s + l]) { dp[s + l] = sc; prev[s + l] = s; tokid[s + l] = idx; }
        }
      }
      // byte fallback single byte TODO: only if no segmentation possible
    }
    // If no path, fall back to byte tokens.
    int count = 0;
    if (dp[bl] <= -1e29f) {
      for (int k = 0; k < bl && count < max_out; k++) out[count++] = byte_tok[buf[k]];
      PHONON_FREE(dp); PHONON_FREE(prev); PHONON_FREE(tokid);
      return count;
    }
    int pos = bl;
    int tmp[512]; int nt = 0;
    while (pos > 0) { tmp[nt++] = tokid[pos]; pos = prev[pos]; }
    for (int k = nt - 1; k >= 0 && count < max_out; k--) out[count++] = tmp[k];
    PHONON_FREE(dp); PHONON_FREE(prev); PHONON_FREE(tokid);
    return count;
  }
};

// ---------------------------------------------------------------------------
// Flow LM (conditioners + streaming transformer + flow net)
// ---------------------------------------------------------------------------
struct FlowModel {
  Gguf* g = nullptr;
  // tensor pointers resolved at init
  const uint8_t *tok_emb, *tok_proj, *tok_pad;
  const uint8_t *ns_emb, *ns_proj;
  const uint8_t *dd_proj;
  const uint8_t *vn_emb, *vn_proj;

  const uint8_t *bos_emb, *emb_mean, *emb_std;
  const uint8_t *in_lin;
  const uint8_t *out_norm_w, *out_norm_b;
  const uint8_t *out_eos_w, *out_eos_b;

  // transformer layers
  struct Layer {
    const uint8_t *norm1_w, *norm1_b, *norm2_w, *norm2_b;
    const uint8_t *in_proj, *out_proj, *lin1, *lin2;
  } layers[NL];

  // flow net
  struct TimeEmb {
    const uint8_t *freqs, *w1, *b1, *w2, *b2, *alpha;
  } time_emb[2];
  const uint8_t *flow_cond_w, *flow_cond_b;
  const uint8_t *flow_in_w, *flow_in_b;
  struct ResBlock {
    const uint8_t *in_ln_w, *in_ln_b;
    const uint8_t *mlp0_w, *mlp0_b, *mlp2_w, *mlp2_b;
    const uint8_t *ada_w, *ada_b;
  } blocks[FLOW_DEPTH];
  const uint8_t *final_ada_w, *final_ada_b;
  const uint8_t *final_lin_w, *final_lin_b;

  // runtime
  uint16_t* kv = nullptr; // [NL][2][MAX_SEQ][D] fp16
  int pos = 0;
  float cond[D];
  float t_emb[FLOW_STEPS][FLOW_DIM];
  float* scratch = nullptr; // generic scratch
  float* scratch2 = nullptr;
  float* out_norm_scratch = nullptr;

  // scratch layout sizes
  size_t scratch_floats = 0;

  bool resolve() {
    Gguf& q = *g;
    auto T = [&](const char* nm, const uint8_t** dst) -> bool {
      const Tensor* t = gguf_t(q, nm);
      if (!t) { printf("[phonon] missing tensor %s\n", nm); return false; }
      *dst = t->data; return true;
    };
    bool ok = true;
    ok &= T("flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight", &tok_emb);
    ok &= T("flow_lm.condition_provider.conditioners.transcript_in_segment.output_proj.weight", &tok_proj);
    ok &= T("flow_lm.condition_provider.conditioners.transcript_in_segment.learnt_padding", &tok_pad);
    ok &= T("flow_lm.condition_provider.conditioners.num_speakers.embed.weight", &ns_emb);
    ok &= T("flow_lm.condition_provider.conditioners.num_speakers.output_proj.weight", &ns_proj);
    ok &= T("flow_lm.condition_provider.conditioners.duration_delta.output_proj.weight", &dd_proj);
    ok &= T("flow_lm.condition_provider.conditioners.voice_name.embed.weight", &vn_emb);
    ok &= T("flow_lm.condition_provider.conditioners.voice_name.output_proj.weight", &vn_proj);
    ok &= T("flow_lm.bos_emb", &bos_emb);
    ok &= T("flow_lm.emb_mean", &emb_mean);
    ok &= T("flow_lm.emb_std", &emb_std);
    ok &= T("flow_lm.input_linear.weight", &in_lin);
    ok &= T("flow_lm.out_norm.weight", &out_norm_w);
    ok &= T("flow_lm.out_norm.bias", &out_norm_b);
    ok &= T("flow_lm.out_eos.weight", &out_eos_w);
    ok &= T("flow_lm.out_eos.bias", &out_eos_b);
    for (int i = 0; i < NL && ok; i++) {
      char nm[160];
      auto L = [&](const char* suffix, const uint8_t** dst) {
        snprintf(nm, sizeof(nm), "flow_lm.transformer.layers.%d.%s", i, suffix);
        return T(nm, dst);
      };
      ok &= L("norm1.weight", &layers[i].norm1_w);
      ok &= L("norm1.bias", &layers[i].norm1_b);
      ok &= L("norm2.weight", &layers[i].norm2_w);
      ok &= L("norm2.bias", &layers[i].norm2_b);
      ok &= L("self_attn.in_proj.weight", &layers[i].in_proj);
      ok &= L("self_attn.out_proj.weight", &layers[i].out_proj);
      ok &= L("linear1.weight", &layers[i].lin1);
      ok &= L("linear2.weight", &layers[i].lin2);
    }
    for (int i = 0; i < 2 && ok; i++) {
      char nm[160];
      auto L = [&](const char* suffix, const uint8_t** dst) {
        snprintf(nm, sizeof(nm), "flow_lm.flow_net.time_embed.%d.%s", i, suffix);
        return T(nm, dst);
      };
      ok &= L("freqs", &time_emb[i].freqs);
      ok &= L("mlp.0.weight", &time_emb[i].w1);
      ok &= L("mlp.0.bias", &time_emb[i].b1);
      ok &= L("mlp.2.weight", &time_emb[i].w2);
      ok &= L("mlp.2.bias", &time_emb[i].b2);
      ok &= L("mlp.3.alpha", &time_emb[i].alpha);
    }
    ok &= T("flow_lm.flow_net.cond_embed.weight", &flow_cond_w);
    ok &= T("flow_lm.flow_net.cond_embed.bias", &flow_cond_b);
    ok &= T("flow_lm.flow_net.input_proj.weight", &flow_in_w);
    ok &= T("flow_lm.flow_net.input_proj.bias", &flow_in_b);
    for (int i = 0; i < FLOW_DEPTH && ok; i++) {
      char nm[160];
      auto L = [&](const char* suffix, const uint8_t** dst) {
        snprintf(nm, sizeof(nm), "flow_lm.flow_net.res_blocks.%d.%s", i, suffix);
        return T(nm, dst);
      };
      ok &= L("in_ln.weight", &blocks[i].in_ln_w);
      ok &= L("in_ln.bias", &blocks[i].in_ln_b);
      ok &= L("mlp.0.weight", &blocks[i].mlp0_w);
      ok &= L("mlp.0.bias", &blocks[i].mlp0_b);
      ok &= L("mlp.2.weight", &blocks[i].mlp2_w);
      ok &= L("mlp.2.bias", &blocks[i].mlp2_b);
      ok &= L("adaLN_modulation.1.weight", &blocks[i].ada_w);
      ok &= L("adaLN_modulation.1.bias", &blocks[i].ada_b);
    }
    ok &= T("flow_lm.flow_net.final_layer.adaLN_modulation.1.weight", &final_ada_w);
    ok &= T("flow_lm.flow_net.final_layer.adaLN_modulation.1.bias", &final_ada_b);
    ok &= T("flow_lm.flow_net.final_layer.linear.weight", &final_lin_w);
    ok &= T("flow_lm.flow_net.final_layer.linear.bias", &final_lin_b);
    return ok;
  }

  bool init(Gguf* gguf, int voice_id) {
    g = gguf;
    if (!resolve()) return false;
    parallel_start();
    // allocate KV
    kv = (uint16_t*)PHONON_MALLOC((size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
    if (!kv) return false;
    memset(kv, 0, (size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
    // scratch: max batch 32: norm/att alias 32*D, qkv 32*3D, ffh 32*FF, scores MAX_SEQ, misc
    scratch_floats = 32 * D + 32 * (3 * D) + 32 * FF + MAX_SEQ + 2048;
    scratch = (float*)PHONON_MALLOC(sizeof(float) * scratch_floats);
    if (!scratch) return false;
    out_norm_scratch = (float*)PHONON_MALLOC(sizeof(float) * D);
    if (!out_norm_scratch) return false;
    // condition vector
    memset(cond, 0, sizeof(cond));
    // num_speakers = "1" -> id 1 (possible_values ["0","1","2"])
    add_lut_condition(ns_emb, ns_proj, 1, 16);
    // duration_delta = 0.0 -> sin embedding: cos(0)=1 for first 64, sin(0)=0 for last 64
    {
      float se[128];
      for (int i = 0; i < 64; i++) { se[i] = 1.f; se[64 + i] = 0.f; }
      float out[D];
      linear_bf16(out, dd_proj, nullptr, se, 128, D);
      vec_add(cond, cond, out, D);
    }
    // voice_name -> id
    add_lut_condition(vn_emb, vn_proj, voice_id, 128);
    // preset time embeddings for LSD steps (s=i/steps, t=(i+1)/steps)
    for (int s = 0; s < FLOW_STEPS; s++) {
      float ts = (float)s / (float)FLOW_STEPS;
      float tt = (float)(s + 1) / (float)FLOW_STEPS;
      float e0[FLOW_DIM], e1[FLOW_DIM];
      time_embed(time_emb[0], ts, e0);
      time_embed(time_emb[1], tt, e1);
      for (int i = 0; i < FLOW_DIM; i++) t_emb[s][i] = 0.5f * (e0[i] + e1[i]);
    }
    pos = 0;
    return true;
  }

  void release() {
    if (kv) { PHONON_FREE(kv); kv = nullptr; }
    if (scratch) { PHONON_FREE(scratch); scratch = nullptr; }
    if (out_norm_scratch) { PHONON_FREE(out_norm_scratch); out_norm_scratch = nullptr; }
  }

  void add_lut_condition(const uint8_t* emb, const uint8_t* proj, int id, int dim) {
    float row[256];
    bf16_to_vec(row, emb + (size_t)id * dim * 2, dim);
    float out[D];
    linear_bf16(out, proj, nullptr, row, dim, D);
    vec_add(cond, cond, out, D);
  }

  void time_embed(const TimeEmb& te, float tval, float* out) {
    float freqs[128];
    bf16_to_vec(freqs, te.freqs, 128);
    float emb[256];
    for (int i = 0; i < 128; i++) {
      float a = tval * freqs[i];
      emb[i] = cosf(a);
      emb[128 + i] = sinf(a);
    }
    float h[FLOW_DIM], h2[FLOW_DIM];
    linear_bf16(h, te.w1, te.b1, emb, 256, FLOW_DIM);
    for (int i = 0; i < FLOW_DIM; i++) h[i] = silu_f(h[i]);
    linear_bf16(h2, te.w2, te.b2, h, FLOW_DIM, FLOW_DIM);
    // rms norm (uncentred), eps 1e-5, scale by alpha
    float ms = 0.f;
    for (int i = 0; i < FLOW_DIM; i++) ms += h2[i] * h2[i];
    ms /= (float)FLOW_DIM;
    float inv = 1.f / sqrtf(ms + 1e-5f);
    for (int i = 0; i < FLOW_DIM; i++) out[i] = h2[i] * inv * bf16_at(te.alpha + 2 * i);
  }

  void token_embed(int32_t id, float* out) {
    float row[TOK_DIM];
    if (id < 0 || id >= VOCAB - 1) id = 0;
    bf16_to_vec(row, tok_emb + (size_t)id * TOK_DIM * 2, TOK_DIM);
    linear_bf16(out, tok_proj, nullptr, row, TOK_DIM, D);
  }

  // One flow net evaluation: c = t_out (D), x = current latent (LDIM) -> dir (LDIM)
  void flow_forward(const float* c_in, const float* t_emb_step, const float* x_in, float* dir) {
    float x[FLOW_DIM], c[FLOW_DIM], y[FLOW_DIM], yact[FLOW_DIM];
    linear_bf16(x, flow_in_w, flow_in_b, x_in, LDIM, FLOW_DIM);
    linear_bf16(c, flow_cond_w, flow_cond_b, c_in, D, FLOW_DIM);
    for (int i = 0; i < FLOW_DIM; i++) y[i] = c[i] + t_emb_step[i];
    for (int i = 0; i < FLOW_DIM; i++) yact[i] = silu_f(y[i]);
    for (int b = 0; b < FLOW_DEPTH; b++) {
      const ResBlock& rb = blocks[b];
      float ada[3 * FLOW_DIM];
      linear_bf16(ada, rb.ada_w, rb.ada_b, yact, FLOW_DIM, 3 * FLOW_DIM);
      float ln[FLOW_DIM], h[FLOW_DIM], h2[FLOW_DIM];
      layernorm(ln, x, rb.in_ln_w, rb.in_ln_b, FLOW_DIM, 1e-6f);
      for (int i = 0; i < FLOW_DIM; i++)
        h[i] = ln[i] * (1.f + ada[FLOW_DIM + i]) + ada[i];
      linear_bf16(h2, rb.mlp0_w, rb.mlp0_b, h, FLOW_DIM, FLOW_DIM);
      for (int i = 0; i < FLOW_DIM; i++) h2[i] = silu_f(h2[i]);
      linear_bf16(h, rb.mlp2_w, rb.mlp2_b, h2, FLOW_DIM, FLOW_DIM);
      for (int i = 0; i < FLOW_DIM; i++) x[i] += ada[2 * FLOW_DIM + i] * h[i];
    }
    float ada[2 * FLOW_DIM];
    linear_bf16(ada, final_ada_w, final_ada_b, yact, FLOW_DIM, 2 * FLOW_DIM);
    // final layer norm with weight=1, bias=0, eps 1e-6, modulated
    float mean = 0.f;
    for (int i = 0; i < FLOW_DIM; i++) mean += x[i];
    mean /= (float)FLOW_DIM;
    float var = 0.f;
    for (int i = 0; i < FLOW_DIM; i++) { float d = x[i] - mean; var += d * d; }
    float inv = 1.f / sqrtf(var / (float)FLOW_DIM + 1e-6f);
    float xn[FLOW_DIM];
    for (int i = 0; i < FLOW_DIM; i++) {
      float ln = (x[i] - mean) * inv;
      xn[i] = ln * (1.f + ada[FLOW_DIM + i]) + ada[i];
    }
    linear_bf16(dir, final_lin_w, final_lin_b, xn, FLOW_DIM, LDIM);
  }

  // Transformer forward for T rows at [base_pos..base_pos+T-1]; x is [T][D] in/out (modified).
  void transformer_forward(float* xin, int T) {
    const int base_pos = pos;
    float* x = xin;                                     // in-place residual stream [T][D]
    float* norm = scratch;                              // 32*D (also attention output buffer)
    float* qkv = norm + 32 * D;                         // 32*3D
    float* ffh = qkv + 32 * (3 * D);                    // 32*FF (also out_proj temp)
    float* att = norm;                                  // aliases norm: attention output, then FFN norm
    float* scores = ffh + 32 * FF;                      // MAX_SEQ
    // inv freqs for RoPE (head dim 64, max period 10000), computed once
    static float invf[HD / 2];
    static bool invf_init = false;
    if (!invf_init) {
      for (int i = 0; i < HD / 2; i++) invf[i] = 1.f / powf(10000.f, (float)i / (float)(HD / 2));
      invf_init = true;
    }
    const float inv_sqrt_d = 1.f / sqrtf((float)HD);
    uint16_t* K = kv; // layout [layer][2][MAX_SEQ][D]
    for (int l = 0; l < NL; l++) {
      Layer& ly = layers[l];
      // norm1
      for (int t = 0; t < T; t++) layernorm(norm + t * D, x + t * D, ly.norm1_w, ly.norm1_b, D, 1e-5f);
      // qkv = norm @ in_proj^T (q8)
      linear_q8_batch(qkv, ly.in_proj, norm, D, 3 * D, T);
      // apply RoPE to q,k and write k,v into cache
      uint16_t* kcache = K + ((size_t)l * 2 + 0) * MAX_SEQ * D;
      uint16_t* vcache = K + ((size_t)l * 2 + 1) * MAX_SEQ * D;
      for (int t = 0; t < T; t++) {
        int p = base_pos + t;
        float cs[HD / 2], sn[HD / 2];
        for (int i = 0; i < HD / 2; i++) {
          float a = (float)p * invf[i];
          fast_sincosf(a, &sn[i], &cs[i]);
        }
        float* row = qkv + t * (3 * D);
        for (int h = 0; h < HEADS; h++) {
          float* q = row + h * HD;
          float* kk = row + D + h * HD;
          for (int i = 0; i < HD / 2; i++) {
            float c = cs[i], s = sn[i];
            float q0 = q[2*i], q1 = q[2*i+1];
            q[2*i] = q0 * c - q1 * s; q[2*i+1] = q0 * s + q1 * c;
            float k0 = kk[2*i], k1 = kk[2*i+1];
            kk[2*i] = k0 * c - k1 * s; kk[2*i+1] = k0 * s + k1 * c;
          }
          uint16_t* kdst = kcache + (size_t)p * D + h * HD;
          uint16_t* vdst = vcache + (size_t)p * D + h * HD;
          for (int i = 0; i < HD; i++) {
            kdst[i] = f32_to_f16(kk[i]);
            vdst[i] = f32_to_f16(row[2 * D + h * HD + i]);
          }
        }
      }
      // attention per query/head
      for (int t = 0; t < T; t++) {
        const float* row = qkv + t * (3 * D);
        int last_key = base_pos + t;
        for (int h = 0; h < HEADS; h++) {
          const float* q = row + h * HD;
          int nk = last_key + 1;
          for (int kpos = 0; kpos < nk; kpos++) {
            const uint16_t* kd = kcache + (size_t)kpos * D + h * HD;
            float s = 0.f;
            for (int i = 0; i < HD; i++) s += q[i] * f16_to_f32(kd[i]);
            scores[kpos] = s * inv_sqrt_d;
          }
          softmax_inplace(scores, nk);
          float* acc = att + t * D + h * HD;
          for (int i = 0; i < HD; i++) acc[i] = 0.f;
          for (int kpos = 0; kpos < nk; kpos++) {
            float w = scores[kpos];
            const uint16_t* vd = vcache + (size_t)kpos * D + h * HD;
            for (int i = 0; i < HD; i++) acc[i] += w * f16_to_f32(vd[i]);
          }
        }
      }
      // out_proj, batched over T (write into ffh; att/norm are aliased)
      linear_q8_batch(ffh, ly.out_proj, att, D, D, T);
      for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i++) x[t * D + i] += ffh[t * D + i];
      PTR("layer %d att last %.5f %.5f %.5f", l, x[(T-1)*D], x[(T-1)*D+1], x[(T-1)*D+2]);
      // ffn
      for (int t = 0; t < T; t++) layernorm(norm + t * D, x + t * D, ly.norm2_w, ly.norm2_b, D, 1e-5f);
      linear_q8_batch(ffh, ly.lin1, norm, D, FF, T);
      gelu_inplace_parallel(ffh, T * FF);
      linear_q8_batch(norm, ly.lin2, ffh, FF, D, T);
      for (int t = 0; t < T; t++)
        for (int i = 0; i < D; i++) x[t * D + i] += norm[t * D + i];
      PTR("layer %d ff last %.5f %.5f %.5f", l, x[(T-1)*D], x[(T-1)*D+1], x[(T-1)*D+2]);
    }
    pos = base_pos + T;
  }

  void out_norm_eos(const float* x, float* out, float* eos_logit) {
    layernorm(out, x, out_norm_w, out_norm_b, D, 1e-5f);
    float e = bf16_at(out_eos_b);
    for (int i = 0; i < D; i++) e += bf16_at(out_eos_w + 2 * i) * out[i];
    if (eos_logit) *eos_logit = e;
  }

  // Prefill text tokens plus BOS; stores pending t_out.
  bool prefill(const int32_t* tokens, int nt, float* t_out) {
    if (nt <= 0 || nt + 1 > 32 || pos + nt + 1 > MAX_SEQ) return false;
    // tex = scratch start? use separate stack/heap buffer for T*D; T up to 64 -> 64KB too big stack; use malloc or scratch before transformer uses it (transformer overwrites scratch). We can build input in a temp PSRAM buffer.
    float* inp = (float*)PHONON_MALLOC(sizeof(float) * (nt + 1) * D);
    if (!inp) return false;
    for (int i = 0; i < nt; i++) token_embed(tokens[i], inp + i * D);
    // BOS at last row: input_linear(bos_emb) + cond
    float bos[LDIM], bl[D];
    bf16_to_vec(bos, bos_emb, LDIM);
    linear_bf16(bl, in_lin, nullptr, bos, LDIM, D);
    for (int i = 0; i < D; i++) inp[nt * D + i] = bl[i] + cond[i];
    PTR("prefill input row0 %.5f %.5f %.5f, bos row %.5f %.5f %.5f, cond %.5f %.5f %.5f",
        inp[0], inp[1], inp[2], inp[nt * D], inp[nt * D + 1], inp[nt * D + 2], cond[0], cond[1], cond[2]);
    transformer_forward(inp, nt + 1);
    out_norm_eos(inp + nt * D, t_out, nullptr);
    PTR("prefill out %.5f %.5f %.5f %.5f", t_out[0], t_out[1], t_out[2], t_out[3]);
    PHONON_FREE(inp);
    return true;
  }

  // One frame: given previous latent (or null for first frame already prefilled), produce next latent.
  // If first==true, use the prefilled pending t_out; else run transformer step on prev latent.
  void step(const float* prev_latent, const float* pending_t_out, float* out_t, float* latent_out,
            float* eos_logit, float temp, uint64_t* rng_state) {
    float xin[D];
    if (pending_t_out) {
      memcpy(out_t, pending_t_out, sizeof(float) * D);
      float e = bf16_at(out_eos_b);
      for (int i = 0; i < D; i++) e += bf16_at(out_eos_w + 2 * i) * out_t[i];
      if (eos_logit) *eos_logit = e;
    } else {
      float il[D];
      linear_bf16(il, in_lin, nullptr, prev_latent, LDIM, D);
      for (int i = 0; i < D; i++) xin[i] = il[i] + cond[i];
      transformer_forward(xin, 1);
      out_norm_eos(xin, out_t, eos_logit);
    }
    // sample noise z ~ N(0, sqrt(temp)); temp==0 => 0
    float cur[LDIM], noise[LDIM];
    for (int i = 0; i < LDIM; i++) {
      float z = 0.f;
      if (temp > 0.f) {
        // Box-Muller using xorshift64*
        auto nextu = [&]() -> float {
          uint64_t x = *rng_state; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *rng_state = x;
          return (float)((x * 2685821657736338717ULL) >> 11) * (1.0f / 9007199254740992.0f);
        };
        float u1 = nextu(); if (u1 < 1e-7f) u1 = 1e-7f;
        float u2 = nextu();
        z = sqrtf(-2.f * logf(u1)) * cosf(6.28318530718f * u2) * sqrtf(temp);
      }
      noise[i] = z; cur[i] = z;
    }
    for (int s = 0; s < FLOW_STEPS; s++) {
      float dir[LDIM];
      flow_forward(out_t, t_emb[s], cur, dir);
      for (int i = 0; i < LDIM; i++) cur[i] += dir[i] / (float)FLOW_STEPS;
    }
    memcpy(latent_out, cur, sizeof(float) * LDIM);
  }
};


// ---------------------------------------------------------------------------
// Mimi decoder (SEANet + 12-layer transformer + depthwise upsample + quantizer proj)
// ---------------------------------------------------------------------------
struct MimiModel {
  Gguf* g = nullptr;
  const uint8_t *qproj, *up_w;
  const uint8_t *tr_in;
  struct TLayer {
    const uint8_t *n1w, *n1b, *n2w, *n2b;
    const uint8_t *inp, *outp, *l1, *l2, *ls1, *ls2;
  } tl[MIMI_NL];
  const uint8_t *c0_w, *c0_b;
  const uint8_t *ct0_w, *ct0_b;
  const uint8_t *r1a_w, *r1a_b, *r1b_w, *r1b_b;
  const uint8_t *ct1_w, *ct1_b;
  const uint8_t *r2a_w, *r2a_b, *r2b_w, *r2b_b;
  const uint8_t *ct2_w, *ct2_b;
  const uint8_t *r3a_w, *r3a_b, *r3b_w, *r3b_b;
  const uint8_t *cf_w, *cf_b;

  uint16_t* kv = nullptr; // [NL][2][CAP][D]
  int abs_off = 0;
  float invf[32];

  // streaming states
  float* prev_init; float* prev_res1a; float* prev_res2a; float* prev_res3a; float* prev_final;
  float* part_up; float* part_c1; float* part_c2; float* part_c3;

  // scratch (internal SRAM arena; transformer scratch and conv scratch share it
  // because the two stages never run at the same time)
  static constexpr int KT_STRIDE = 268;      // >= MIMI_CTX + 16 - 1 = 265
  static constexpr int TR_BASE_FLOATS = 16 * MIMI_D + 384 * 16 + 16 * 3 * MIMI_D + 16 * MIMI_FF; // 20480
  static constexpr int KV_BUF_FLOATS = KT_STRIDE * MIMI_HD; // 17152
  static constexpr int UP_FLOATS = 512 * 16; // 8192 (overlays kvf: up is consumed before attention)
  static constexpr int CONV_FLOATS = 2 * 24576 + 2 * 2304 + 2 * 512; // 54784
#ifdef ESP_PLATFORM
  // The on-device conv kernels use internal int16 panels/windows and the old
  // scalar window buffers fit at the arena start, so 48,512 floats cover every
  // device phase (conv1d PIE buffers end at 48,512; transformer at 37,632).
  static constexpr int ARENA_FLOATS = 48512;
#else
  static constexpr int ARENA_FLOATS = CONV_FLOATS > (TR_BASE_FLOATS + KV_BUF_FLOATS)
                                    ? CONV_FLOATS : (TR_BASE_FLOATS + KV_BUF_FLOATS);
#endif
  float* arena;
  float* tr_x; float* tr_norm_t; float* tr_qkv; float* tr_ff;
  float* kvf; // per-head union window: K transposed [HD][KT_STRIDE] then reused for V [len][HD]
  float* up;
#ifdef ESP_PLATFORM
  // Prequantized int16 transformer projection weights + per-output-row inv scales.
  int16_t* qw = nullptr;
  float* qw_inv = nullptr;
  struct QProj { const int16_t* w; const float* inv; int in, out; };
  QProj qp[MIMI_NL][4];
  int16_t* aq_tr = nullptr; // internal SRAM quantized activations [16][in]
  float aq_tr_inv[16];
#endif
  float* P; float* Q; float* R;
  float* wb; // internal SRAM weight block buffer (24576 floats)
  float* xw; // internal SRAM conv input window
  float* wf; // internal SRAM unpacked conv weight row (512 floats)

  bool resolve() {
    Gguf& q = *g;
    auto T = [&](const char* nm, const uint8_t** dst) -> bool {
      const Tensor* t = gguf_t(q, nm);
      if (!t) { printf("[phonon] missing tensor %s\n", nm); return false; }
      *dst = t->data; return true;
    };
    bool ok = true;
    ok &= T("mimi.quantizer.output_proj.weight", &qproj);
    ok &= T("mimi.upsample.convtr.convtr.weight", &up_w);
    ok &= T("mimi.decoder_transformer.input_proj.weight", &tr_in);
    for (int i = 0; i < MIMI_NL && ok; i++) {
      char nm[180];
      auto L = [&](const char* suffix, const uint8_t** dst) {
        snprintf(nm, sizeof(nm), "mimi.decoder_transformer.transformer.layers.%d.%s", i, suffix);
        return T(nm, dst);
      };
      ok &= L("norm1.weight", &tl[i].n1w);
      ok &= L("norm1.bias", &tl[i].n1b);
      ok &= L("norm2.weight", &tl[i].n2w);
      ok &= L("norm2.bias", &tl[i].n2b);
      ok &= L("self_attn.in_proj.weight", &tl[i].inp);
      ok &= L("self_attn.out_proj.weight", &tl[i].outp);
      ok &= L("linear1.weight", &tl[i].l1);
      ok &= L("linear2.weight", &tl[i].l2);
      ok &= L("layer_scale_1.scale", &tl[i].ls1);
      ok &= L("layer_scale_2.scale", &tl[i].ls2);
    }
    ok &= T("mimi.decoder.model.0.conv.weight", &c0_w);
    ok &= T("mimi.decoder.model.0.conv.bias", &c0_b);
    ok &= T("mimi.decoder.model.2.convtr.weight", &ct0_w);
    ok &= T("mimi.decoder.model.2.convtr.bias", &ct0_b);
    ok &= T("mimi.decoder.model.3.block.1.conv.weight", &r1a_w);
    ok &= T("mimi.decoder.model.3.block.1.conv.bias", &r1a_b);
    ok &= T("mimi.decoder.model.3.block.3.conv.weight", &r1b_w);
    ok &= T("mimi.decoder.model.3.block.3.conv.bias", &r1b_b);
    ok &= T("mimi.decoder.model.5.convtr.weight", &ct1_w);
    ok &= T("mimi.decoder.model.5.convtr.bias", &ct1_b);
    ok &= T("mimi.decoder.model.6.block.1.conv.weight", &r2a_w);
    ok &= T("mimi.decoder.model.6.block.1.conv.bias", &r2a_b);
    ok &= T("mimi.decoder.model.6.block.3.conv.weight", &r2b_w);
    ok &= T("mimi.decoder.model.6.block.3.conv.bias", &r2b_b);
    ok &= T("mimi.decoder.model.8.convtr.weight", &ct2_w);
    ok &= T("mimi.decoder.model.8.convtr.bias", &ct2_b);
    ok &= T("mimi.decoder.model.9.block.1.conv.weight", &r3a_w);
    ok &= T("mimi.decoder.model.9.block.1.conv.bias", &r3a_b);
    ok &= T("mimi.decoder.model.9.block.3.conv.weight", &r3b_w);
    ok &= T("mimi.decoder.model.9.block.3.conv.bias", &r3b_b);
    ok &= T("mimi.decoder.model.11.conv.weight", &cf_w);
    ok &= T("mimi.decoder.model.11.conv.bias", &cf_b);
    return ok;
  }

  static float* alloc_f(size_t n) {
    float* p = (float*)PHONON_MALLOC(sizeof(float) * n);
    if (p) memset(p, 0, sizeof(float) * n);
    return p;
  }

  bool init(Gguf* gguf) {
    g = gguf;
    if (!resolve()) return false;
    parallel_start();
    kv = (uint16_t*)PHONON_MALLOC((size_t)MIMI_NL * 2 * MIMI_CAP * MIMI_D * sizeof(uint16_t));
    if (!kv) return false;
    prev_init = alloc_f(128 * 2);
    prev_res1a = alloc_f(128 * 2);
    prev_res2a = alloc_f(64 * 2);
    prev_res3a = alloc_f(32 * 2);
    prev_final = alloc_f(32 * 2);
    part_up = alloc_f(512 * 16);
    part_c1 = alloc_f(128 * 6);
    part_c2 = alloc_f(64 * 5);
    part_c3 = alloc_f(32 * 4);
#ifdef ESP_PLATFORM
    arena = (float*)heap_caps_aligned_alloc(16, sizeof(float) * ARENA_FLOATS,
                                            MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    arena = (float*)PHONON_MALLOC_INTERNAL(sizeof(float) * ARENA_FLOATS);
#endif
    if (arena) memset(arena, 0, sizeof(float) * ARENA_FLOATS);
    // transformer scratch overlay
    float* a = arena;
    tr_x      = a; a += 16 * MIMI_D;            // 2048
    tr_norm_t = a; a += 384 * 16;               // 6144 (first 2048 also used as tr_att_t)
    tr_qkv    = a; a += 16 * 3 * MIMI_D;        // 6144
    tr_ff     = a; a += 16 * MIMI_FF;           // 6144 (also attention score scratch)
    kvf       = a; a += KV_BUF_FLOATS;          // 17152
    up        = kvf;                             // upsample output shares kvf (consumed before attention)
    // conv scratch overlay (same memory as transformer scratch, used after it)
#ifdef ESP_PLATFORM
    // PIE conv paths use panels at the arena start; scalar conv1d windows and
    // depthwise weight scratch overlay the start (never live simultaneously).
    wb = arena;
    xw = arena;
    wf = arena + 2 * 2304;
#else
    wb = arena;                                  // 2 x 24576 weight unpack buffers
    xw = arena + 2 * 24576;                      // 2 x 2304 input windows (TB=32 for inC<=64, else 16)
    wf = arena + 2 * 24576 + 2 * 2304;           // 2 x 512 unpacked weight rows
#endif
    P = alloc_f(61440);   // max: convtr3 output 32 x 1920
    Q = alloc_f(30720);   // max: res2b / convtr2 output 64 x 480
    R = alloc_f(30720);   // max: res3a output 16 x 1920
    if (!prev_init || !prev_res1a || !prev_res2a || !prev_res3a || !prev_final ||
        !part_up || !part_c1 || !part_c2 || !part_c3 ||
        !arena || !P || !Q || !R) return false;
#ifdef ESP_PLATFORM
    {
      const size_t layer_elems = 384 * 128 + 128 * 128 + 384 * 128 + 128 * 384; // 163840
      const size_t layer_rows = 384 + 128 + 384 + 128; // 1024
      qw = (int16_t*)heap_caps_aligned_alloc(16, (size_t)MIMI_NL * layer_elems * sizeof(int16_t),
                                             MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      qw_inv = (float*)PHONON_MALLOC((size_t)MIMI_NL * layer_rows * sizeof(float));
      aq_tr = (int16_t*)heap_caps_aligned_alloc(16, 16 * 512 * sizeof(int16_t),
                                                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      if (!qw || !qw_inv || !aq_tr) return false;
      size_t eoff = 0, roff = 0;
      for (int l = 0; l < MIMI_NL; l++) {
        TLayer& ly = tl[l];
        const uint8_t* srcs[4] = {ly.inp, ly.outp, ly.l1, ly.l2};
        int ins[4] = {128, 128, 128, 384};
        int outs[4] = {384, 128, 384, 128};
        for (int k = 0; k < 4; k++) {
          qp[l][k].w = qw + eoff;
          qp[l][k].inv = qw_inv + roff;
          qp[l][k].in = ins[k];
          qp[l][k].out = outs[k];
          eoff += (size_t)ins[k] * outs[k];
          roff += (size_t)outs[k];
        }
      }
      // quantize all matrices using both cores (worker already started)
      for (int l = 0; l < MIMI_NL; l++) {
        const uint8_t* srcs[4] = {tl[l].inp, tl[l].outp, tl[l].l1, tl[l].l2};
        for (int k = 0; k < 4; k++) {
          struct QCtx { const uint8_t* src; int16_t* dst; float* inv; int in, out; };
          QCtx qc{srcs[k], (int16_t*)qp[l][k].w, (float*)qp[l][k].inv, qp[l][k].in, qp[l][k].out};
          static void (*qfn)(void*, int, int) = [](void* p, int o0, int o1) {
            QCtx* c = (QCtx*)p;
            for (int o = o0; o < o1; o++) {
              const uint8_t* row = c->src + (size_t)o * c->in * 2;
              uint16_t mbits = 0;
              for (int i = 0; i < c->in; i++) {
                uint16_t h = (uint16_t)(row[2 * i] | (row[2 * i + 1] << 8));
                uint16_t a = h & 0x7fffu;
                if (a > mbits) mbits = a;
              }
              float mx = bf16_u16(mbits);
              float scale = mx > 0.f ? 32767.f / mx : 0.f;
              c->inv[o] = mx * (1.f / 32767.f);
              int16_t* dst = c->dst + (size_t)o * c->in;
              for (int i = 0; i < c->in; i++) dst[i] = quantize_s16(bf16_at(row + 2 * i), scale);
            }
          };
          run_parallel_range(0, qc.out, qfn, &qc);
        }
      }
    }
#endif
    for (int i = 0; i < 32; i++) invf[i] = 1.f / powf(10000.f, (float)i / 32.f);
    reset();
    return true;
  }

  void release() {
    auto fr = [&](float* p) { if (p) PHONON_FREE(p); };
    if (kv) { PHONON_FREE(kv); kv = nullptr; }
    fr(prev_init); fr(prev_res1a); fr(prev_res2a); fr(prev_res3a); fr(prev_final);
    fr(part_up); fr(part_c1); fr(part_c2); fr(part_c3);
    fr(arena); arena = nullptr;
    up = nullptr;
    fr(P); fr(Q); fr(R);
#ifdef ESP_PLATFORM
    if (qw) { PHONON_FREE(qw); qw = nullptr; }
    if (qw_inv) { PHONON_FREE(qw_inv); qw_inv = nullptr; }
    if (aq_tr) { PHONON_FREE(aq_tr); aq_tr = nullptr; }
#endif
  }

  void reset() {
    abs_off = 0;
    auto z = [&](float* p, size_t n) { memset(p, 0, sizeof(float) * n); };
    z(prev_init, 128 * 2); z(prev_res1a, 128 * 2); z(prev_res2a, 64 * 2);
    z(prev_res3a, 32 * 2); z(prev_final, 32 * 2);
    z(part_up, 512 * 16); z(part_c1, 128 * 6); z(part_c2, 64 * 5); z(part_c3, 32 * 4);
  }

  struct EluJob { float* x; };
  static void elu_range_fn(void* p, int b, int e) {
    float* x = ((EluJob*)p)->x;
    for (int i = b; i < e; i++) x[i] = x[i] > 0.f ? x[i] : (fast_expf_neg(x[i]) - 1.f);
  }
  static void elu_inplace(float* x, int n) {
    EluJob j{x};
    run_parallel_range(0, n, elu_range_fn, &j);
  }
  static void elu_to(float* dst, const float* src, int n) {
    for (int i = 0; i < n; i++) dst[i] = src[i] > 0.f ? src[i] : (fast_expf_neg(src[i]) - 1.f);
  }

  // Conv1d with BF16 weights, stride 1, causal streaming (zero padding), optional add-to-y
  // and optional ELU on the input (state stores post-ELU values). Time is processed in
  // blocks of 16 with the input window and output block in internal SRAM, so inner loops
  // never touch PSRAM.
  struct Conv1dJob {
    const float* x; int inC, T, outC, K;
    const uint8_t* W; const uint8_t* bias;
    float* prev; float* y; bool add, elu_in;
    int mid; int bs;
    float* xw[2]; float* wf[2];
#ifdef ESP_PLATFORM
    bool pie;
    int16_t* panel[2]; float* winv[2]; int16_t* xq[2];
#endif
  };

#ifdef ESP_PLATFORM
  // Preload & quantize all output rows into internal int16 panel [o][kk][i]
  // once per thread; shared by every time block of this layer.
  static void conv1d_prepare_panel(Conv1dJob* j, int tid) {
    const int inC = j->inC, outC = j->outC, K = j->K;
    const int rowlen = inC * K;
    int16_t* panel = j->panel[tid];
    float* winv = j->winv[tid];
    for (int o = 0; o < outC; o++) {
      const uint8_t* rowp = j->W + (size_t)o * rowlen * 2;
      int16_t* dst = panel + (size_t)o * rowlen;
      // W row is [i][kk]; panel row is [kk][i] to match adjacent time slices of xq.
      for (int i = 0; i < inC; i++) {
        for (int kk = 0; kk < K; kk++) {
          uint32_t raw;
          __asm__ __volatile__("l16ui %0, %1, 0" : "=r"(raw) : "r"(rowp + 2 * (i * K + kk)));
          dst[kk * inC + i] = (int16_t)raw;
        }
      }
      uint16_t mbits = 0;
      for (int p = 0; p < rowlen; p++) {
        uint16_t a = ((uint16_t)dst[p]) & 0x7fffu;
        if (a > mbits) mbits = a;
      }
      float mx = bf16_u16(mbits);
      float scale = mx > 0.f ? 32767.f / mx : 0.f;
      winv[o] = mx * (1.f / 32767.f);
      quant_row_s16_round(dst, rowlen, scale);
    }
  }
#endif

  static void conv1d_do_block(Conv1dJob* j, int t0, int tb, int tid, int o_begin, int o_end) {
    const int inC = j->inC, T = j->T, K = j->K, outC = j->outC;
    const bool add = j->add, elu_in = j->elu_in;
    const float* x = j->x;
    const uint8_t* W = j->W;
    const uint8_t* bias = j->bias;
    const float* prev = j->prev;
    float* y = j->y;
    const int P = K - 1;
    const int wlen = tb + P;
    float* xw = j->xw[tid];
    float* wf = j->wf[tid];
    // build input window [inC][wlen]: positions t0-P .. t0+tb-1
    for (int i = 0; i < inC; i++) {
      float* dst = xw + i * wlen;
      const float* src = x + i * T;
      for (int jj = 0; jj < wlen; jj++) {
        int idx = t0 - P + jj;
        float v;
        if (idx < 0) v = (P > 0 && prev) ? prev[i * P + (P + idx)] : 0.f;
        else v = src[idx];
        if (elu_in) v = v > 0.f ? v : (fast_expf_neg(v) - 1.f);
        dst[jj] = v;
      }
    }
#ifdef ESP_PLATFORM
    if (j->pie) {
      float mx = 0.f;
      const int wn = inC * wlen;
      for (int p = 0; p < wn; p++) {
        float a = xw[p] >= 0.f ? xw[p] : -xw[p];
        if (a > mx) mx = a;
      }
      float scale = mx > 0.f ? 32767.f / mx : 0.f;
      float xstep = mx * (1.f / 32767.f);
      int16_t* xq = j->xq[tid];
      for (int jj = 0; jj < wlen; jj++) {
        int16_t* qr = xq + jj * inC;
        for (int i = 0; i < inC; i++)
          qr[i] = quantize_s16(xw[i * wlen + jj], scale);
      }
      const int rowlen = K * inC;
      for (int o = 0; o < outC; o++) {
        float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
        const int16_t* wr = j->panel[tid] + (size_t)o * rowlen;
        float mul = j->winv[tid][o] * xstep;
        float* yrow = y + o * T + t0;
        for (int tt = 0; tt < tb; tt++) {
          float d = pie_dot_s16_f(wr, xq + tt * inC, rowlen);
          yrow[tt] = bv + (add ? yrow[tt] : 0.f) + d * mul;
        }
      }
      return;
    }
#endif
    for (int o = o_begin; o < o_end; o++) {
      float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
      for (int i = 0; i < inC; i++) {
        const uint8_t* wrow = W + ((size_t)o * inC + i) * K * 2;
        for (int kk = 0; kk < K; kk++) wf[i * K + kk] = bf16_at(wrow + 2 * kk);
      }
      float* yrow = y + o * T + t0;
      int tt = 0;
      if (K == 1) {
        for (; tt + 8 <= tb; tt += 8) {
          float a0 = bv + (add ? yrow[tt + 0] : 0.f);
          float a1 = bv + (add ? yrow[tt + 1] : 0.f);
          float a2 = bv + (add ? yrow[tt + 2] : 0.f);
          float a3 = bv + (add ? yrow[tt + 3] : 0.f);
          float a4 = bv + (add ? yrow[tt + 4] : 0.f);
          float a5 = bv + (add ? yrow[tt + 5] : 0.f);
          float a6 = bv + (add ? yrow[tt + 6] : 0.f);
          float a7 = bv + (add ? yrow[tt + 7] : 0.f);
          for (int i = 0; i < inC; i++) {
            float wv = wf[i];
            const float* xr = xw + i * wlen + tt;
            a0 += xr[0] * wv; a1 += xr[1] * wv; a2 += xr[2] * wv; a3 += xr[3] * wv;
            a4 += xr[4] * wv; a5 += xr[5] * wv; a6 += xr[6] * wv; a7 += xr[7] * wv;
          }
          yrow[tt + 0] = a0; yrow[tt + 1] = a1; yrow[tt + 2] = a2; yrow[tt + 3] = a3;
          yrow[tt + 4] = a4; yrow[tt + 5] = a5; yrow[tt + 6] = a6; yrow[tt + 7] = a7;
        }
      } else if (K == 3) {
        for (; tt + 8 <= tb; tt += 8) {
          float a0 = bv + (add ? yrow[tt + 0] : 0.f);
          float a1 = bv + (add ? yrow[tt + 1] : 0.f);
          float a2 = bv + (add ? yrow[tt + 2] : 0.f);
          float a3 = bv + (add ? yrow[tt + 3] : 0.f);
          float a4 = bv + (add ? yrow[tt + 4] : 0.f);
          float a5 = bv + (add ? yrow[tt + 5] : 0.f);
          float a6 = bv + (add ? yrow[tt + 6] : 0.f);
          float a7 = bv + (add ? yrow[tt + 7] : 0.f);
          for (int i = 0; i < inC; i++) {
            const float* xr = xw + i * wlen + tt;
            const float* wr = wf + i * 3;
            float w0 = wr[0], w1 = wr[1], w2 = wr[2];
            a0 += xr[0] * w0; a1 += xr[1] * w0; a2 += xr[2] * w0; a3 += xr[3] * w0;
            a4 += xr[4] * w0; a5 += xr[5] * w0; a6 += xr[6] * w0; a7 += xr[7] * w0;
            a0 += xr[1] * w1; a1 += xr[2] * w1; a2 += xr[3] * w1; a3 += xr[4] * w1;
            a4 += xr[5] * w1; a5 += xr[6] * w1; a6 += xr[7] * w1; a7 += xr[8] * w1;
            a0 += xr[2] * w2; a1 += xr[3] * w2; a2 += xr[4] * w2; a3 += xr[5] * w2;
            a4 += xr[6] * w2; a5 += xr[7] * w2; a6 += xr[8] * w2; a7 += xr[9] * w2;
          }
          yrow[tt + 0] = a0; yrow[tt + 1] = a1; yrow[tt + 2] = a2; yrow[tt + 3] = a3;
          yrow[tt + 4] = a4; yrow[tt + 5] = a5; yrow[tt + 6] = a6; yrow[tt + 7] = a7;
        }
      }
      for (; tt < tb; tt++) {
        float acc = bv + (add ? yrow[tt] : 0.f);
        for (int i = 0; i < inC; i++) {
          const float* xr = xw + i * wlen + tt;
          const float* wr = wf + i * K;
          for (int kk = 0; kk < K; kk++) acc += xr[kk] * wr[kk];
        }
        yrow[tt] = acc;
      }
    }
  }
  static void conv1d_blocks_range(void* p, int b0, int b1) {
    Conv1dJob* j = (Conv1dJob*)p;
    int tid = (b0 >= j->mid) ? 1 : 0;
#ifdef ESP_PLATFORM
    if (j->pie) conv1d_prepare_panel(j, tid);
#endif
    for (int b = b0; b < b1; b++) {
      int t0 = b * j->bs;
      int tb = j->T - t0; if (tb > j->bs) tb = j->bs;
      conv1d_do_block(j, t0, tb, tid, 0, j->outC);
    }
  }
  static void conv1d_o_range(void* p, int o0, int o1) {
    Conv1dJob* j = (Conv1dJob*)p;
    int tid = (o0 >= j->mid) ? 1 : 0;
    conv1d_do_block(j, 0, j->T, tid, o0, o1);
  }

  void conv1d_stream(const float* x, int inC, int T, int outC, int K,
                     const uint8_t* W, const uint8_t* bias, float* prev,
                     float* y, bool add, bool elu_in = false) {
    Conv1dJob j;
    j.x = x; j.inC = inC; j.T = T; j.outC = outC; j.K = K;
    j.W = W; j.bias = bias; j.prev = prev; j.y = y;
    j.add = add; j.elu_in = elu_in;
    j.xw[0] = xw; j.xw[1] = xw + 2304;
    j.wf[0] = wf; j.wf[1] = wf + 512;
    j.bs = (inC <= 64 && K <= 3) ? 32 : 16;
    int nb = (T + j.bs - 1) / j.bs;
#ifdef ESP_PLATFORM
    j.pie = false;
    if ((inC & 7) == 0 &&
        (long long)outC * inC * K <= 24576 && outC >= 8 && outC <= 256 &&
        K * inC >= 32) {
      // Pick the smallest even block count whose time blocks fit the
      // 7808-float per-thread window/xq buffers (balanced across both cores).
      int best_bs = 0, best_nb = 0;
      for (int pass = 0; pass < 2 && !best_bs; pass++) {
        for (int nbt = 2; nbt <= 64; nbt++) {
          if ((pass == 0) != ((nbt & 1) == 0)) continue;
          if (T < nbt) break;
          int bs = (T + nbt - 1) / nbt;
          if (bs <= 0) continue;
          if ((long long)(bs + K - 1) * inC > 7808) continue;
          int nb_eff = (T + bs - 1) / bs;
          if (nb_eff < 2) continue;
          best_bs = bs; best_nb = nb_eff;
          break;
        }
      }
      if (best_bs) {
        j.pie = true;
        j.bs = best_bs;
        nb = best_nb;
        j.panel[0] = (int16_t*)arena;
        j.panel[1] = (int16_t*)(arena + 12288);
        j.xw[0] = arena + 24576;
        j.xw[1] = arena + 32384;
        j.xq[0] = (int16_t*)(arena + 40192);
        j.xq[1] = (int16_t*)(arena + 44096);
        j.winv[0] = arena + 48000;
        j.winv[1] = arena + 48256;
      }
    }
    if (!j.pie && T >= 32) {
      // Larger balanced time blocks for scalar conv1d layers too.
      int best_bs = 0, best_nb = 0;
      for (int pass = 0; pass < 2 && !best_bs; pass++) {
        for (int nbt = 2; nbt <= 64; nbt++) {
          if ((pass == 0) != ((nbt & 1) == 0)) continue;
          if (T < nbt) break;
          int bs = (T + nbt - 1) / nbt;
          if (bs <= 0) continue;
          if ((long long)(bs + K - 1) * inC > 7808) continue;
          int nb_eff = (T + bs - 1) / bs;
          if (nb_eff < 2) continue;
          best_bs = bs; best_nb = nb_eff;
          break;
        }
      }
      if (best_bs) {
        j.bs = best_bs;
        nb = best_nb;
        j.xw[0] = arena + 24576;
        j.xw[1] = arena + 32384;
      }
    }
#endif
    if (nb <= 1) {
      // single block: split output channels; window build is cheap here
      j.mid = outC / 2;
      run_parallel_range(0, outC, conv1d_o_range, &j);
    } else {
      // split time blocks (no duplicated ELU/window work)
      j.mid = nb / 2;
      run_parallel_range(0, nb, conv1d_blocks_range, &j);
    }
    const int P = K - 1;
    if (P > 0 && prev) {
      for (int i = 0; i < inC; i++) {
        for (int jj = 0; jj < P; jj++) {
          float v = x[i * T + (T - P) + jj];
          if (elu_in) v = v > 0.f ? v : (fast_expf_neg(v) - 1.f);
          prev[i * P + jj] = v;
        }
      }
    }
  }

  // ConvTranspose1d, BF16 weights, stride = K/2 streaming with partial overlap buffer.
  // x is [inC][T], y is [outC][T*stride] (bias included).
  // Output channels are processed in blocks; each block's weights are unpacked into
  // internal SRAM in [i][kk][o_in_block] layout so the inner loop avoids flash cache
  // thrashing and reads x once per output position per block.
#ifdef ESP_PLATFORM
  // Hand-scheduled 8-output convtr inner loop: 8 accumulators in f8-f15,
  // weight loads grouped 4 at a time to hide lsi latency.
  static inline void convtr_dot8_asm(float* acc, const float* xp, const float* wp,
                                     int cnt, int xstride, int wstep) {
    __asm__ __volatile__(
      "lsi f8, %3, 0\n"
      "lsi f9, %3, 4\n"
      "lsi f10, %3, 8\n"
      "lsi f11, %3, 12\n"
      "lsi f12, %3, 16\n"
      "lsi f13, %3, 20\n"
      "lsi f14, %3, 24\n"
      "lsi f15, %3, 28\n"
      "loop %2, 1f\n"
      "lsi f0, %0, 0\n"
      "lsi f1, %1, 0\n"
      "lsi f2, %1, 4\n"
      "lsi f3, %1, 8\n"
      "lsi f4, %1, 12\n"
      "madd.s f8, f0, f1\n"
      "madd.s f9, f0, f2\n"
      "madd.s f10, f0, f3\n"
      "madd.s f11, f0, f4\n"
      "lsi f1, %1, 16\n"
      "lsi f2, %1, 20\n"
      "lsi f3, %1, 24\n"
      "lsi f4, %1, 28\n"
      "madd.s f12, f0, f1\n"
      "madd.s f13, f0, f2\n"
      "madd.s f14, f0, f3\n"
      "madd.s f15, f0, f4\n"
      "add %0, %0, %4\n"
      "add %1, %1, %5\n"
      "1:\n"
      "ssi f8, %3, 0\n"
      "ssi f9, %3, 4\n"
      "ssi f10, %3, 8\n"
      "ssi f11, %3, 12\n"
      "ssi f12, %3, 16\n"
      "ssi f13, %3, 20\n"
      "ssi f14, %3, 24\n"
      "ssi f15, %3, 28\n"
      : "+r"(xp), "+r"(wp), "+r"(cnt)
      : "r"(acc), "r"(xstride), "r"(wstep)
      : "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7",
        "f8", "f9", "f10", "f11", "f12", "f13", "f14", "f15", "memory"
    );
  }
#endif

  struct ConvtrJob {
    const float* x; int inC, T, outC, K, stride, pt, outLen, bsz, nblocks, mid;
    const uint8_t* W; const uint8_t* bias;
    float* partial; float* y;
    float* wb[2];
#ifdef ESP_PLATFORM
    int16_t* xq; float* xinv; int16_t* wpanel[2];
#endif
  };

#ifdef ESP_PLATFORM
  struct QuantXJob {
    const float* x; int inC, T; int16_t* xq; float* xinv;
    int pass; float inv_scale, step;
  };
  static void quant_x_range(void* p, int t0, int t1) {
    QuantXJob* c = (QuantXJob*)p;
    const int inC = c->inC, T = c->T;
    if (c->pass == 0) {
      for (int t = t0; t < t1; t++) {
        float mx = 0.f;
        for (int i = 0; i < inC; i++) {
          float v = c->x[i * T + t];
          float a = v >= 0.f ? v : -v;
          if (a > mx) mx = a;
        }
        c->xinv[t] = mx;
      }
    } else {
      const float scale = c->inv_scale, step = c->step;
      for (int t = t0; t < t1; t++) {
        c->xinv[t] = step;
        int16_t* dst = c->xq + (size_t)t * inC;
        for (int i = 0; i < inC; i++)
          dst[i] = quantize_s16(c->x[i * T + t], scale);
      }
    }
  }
#endif

  static void convtr_do_block(ConvtrJob* j, int ob, int nb, int tid) {
    const int inC = j->inC, T = j->T, outC = j->outC, K = j->K;
    const int stride = j->stride, pt = j->pt, outLen = j->outLen;
    const float* x = j->x;
    const uint8_t* W = j->W;
    const uint8_t* bias = j->bias;
    float* partial = j->partial;
    float* y = j->y;
    float* wb = j->wb[tid];
    if (nb == 8) {
#ifdef ESP_PLATFORM
      if (j->xq) {
        int16_t* panel = j->wpanel[tid];
        // Read this block's bf16 weights from flash once into internal SRAM as
        // raw bf16 in PIE dot layout [j][kk][i].
        for (int i = 0; i < inC; i++) {
          const uint8_t* wi = W + ((size_t)i * outC + ob) * K * 2;
          for (int jj = 0; jj < 8; jj++) {
            const uint8_t* wj = wi + (size_t)jj * K * 2;
            for (int kk = 0; kk < K; kk++) {
#ifdef ESP_PLATFORM
              uint32_t raw;
              __asm__ __volatile__("l16ui %0, %1, 0" : "=r"(raw) : "r"(wj + 2 * kk));
#else
              uint32_t raw = (uint32_t)wj[2 * kk] | ((uint32_t)wj[2 * kk + 1] << 8);
#endif
              panel[(jj * K + kk) * inC + i] = (int16_t)raw;
            }
          }
        }
        // Quantize each output row in place and compute its out scale.
        float w_inv[8];
        const int rowlen = K * inC;
        for (int jj = 0; jj < 8; jj++) {
          int16_t* row = panel + jj * rowlen;
          uint16_t mbits = 0;
          for (int p = 0; p < rowlen; p++) {
            uint16_t a = ((uint16_t)row[p]) & 0x7fffu;
            if (a > mbits) mbits = a;
          }
          float mx = bf16_u16(mbits);
          float scale = mx > 0.f ? 32767.f / mx : 0.f;
          w_inv[jj] = mx * (1.f / 32767.f);
          quant_row_s16_round(row, rowlen, scale);
        }
        float b[8];
        for (int jj = 0; jj < 8; jj++)
          b[jj] = bias ? bf16_at(bias + 2 * (ob + jj)) : 0.f;
        for (int r = 0; r < outLen + pt; r++) {
          int tmin = (r - (K - 1) + stride - 1) / stride; if (tmin < 0) tmin = 0;
          int tmax = r / stride; if (tmax > T - 1) tmax = T - 1;
          float acc[8];
          if (r < outLen) {
            if (r < pt) {
              for (int jj = 0; jj < 8; jj++) acc[jj] = b[jj] + partial[(ob + jj) * pt + r];
            } else {
              for (int jj = 0; jj < 8; jj++) acc[jj] = b[jj];
            }
          } else {
            for (int jj = 0; jj < 8; jj++) acc[jj] = 0.f;
          }
          if (tmax > tmin) {
            int kk0 = r - tmin * stride;
            int kk1 = r - (tmin + 1) * stride;
            const int16_t* xp0 = j->xq + (size_t)tmin * inC;
            const int16_t* xp1 = j->xq + (size_t)(tmin + 1) * inC;
            float xstep = j->xinv[tmin];
            for (int jj = 0; jj < 8; jj++) {
              const int16_t* w0 = panel + (jj * K + kk0) * inC;
              const int16_t* w1 = panel + (jj * K + kk1) * inC;
              float d = pie_dot2_s16_f(w0, xp0, w1, xp1, inC);
              acc[jj] += d * (w_inv[jj] * xstep);
            }
          } else {
            int kk = r - tmin * stride;
            const int16_t* xp = j->xq + (size_t)tmin * inC;
            float xstep = j->xinv[tmin];
            for (int jj = 0; jj < 8; jj++) {
              float d = pie_dot_s16_f(panel + (jj * K + kk) * inC, xp, inC);
              acc[jj] += d * (w_inv[jj] * xstep);
            }
          }
          if (r < outLen) {
            for (int jj = 0; jj < 8; jj++) y[(ob + jj) * outLen + r] = acc[jj];
          } else {
            int pr = r - outLen;
            for (int jj = 0; jj < 8; jj++) partial[(ob + jj) * pt + pr] = acc[jj];
          }
        }
        return;
      }
#endif
      for (int i = 0; i < inC; i++) {
        const uint8_t* wi = W + ((size_t)i * outC + ob) * K * 2;
        for (int jj = 0; jj < 8; jj++) {
          const uint8_t* wj = wi + (size_t)jj * K * 2;
          for (int kk = 0; kk < K; kk++)
            wb[(i * K + kk) * 8 + jj] = bf16_at(wj + 2 * kk);
        }
      }
      float b0 = bias ? bf16_at(bias + 2 * (ob + 0)) : 0.f;
      float b1 = bias ? bf16_at(bias + 2 * (ob + 1)) : 0.f;
      float b2 = bias ? bf16_at(bias + 2 * (ob + 2)) : 0.f;
      float b3 = bias ? bf16_at(bias + 2 * (ob + 3)) : 0.f;
      float b4 = bias ? bf16_at(bias + 2 * (ob + 4)) : 0.f;
      float b5 = bias ? bf16_at(bias + 2 * (ob + 5)) : 0.f;
      float b6 = bias ? bf16_at(bias + 2 * (ob + 6)) : 0.f;
      float b7 = bias ? bf16_at(bias + 2 * (ob + 7)) : 0.f;
      for (int r = 0; r < outLen + pt; r++) {
        int tmin = (r - (K - 1) + stride - 1) / stride; if (tmin < 0) tmin = 0;
        int tmax = r / stride; if (tmax > T - 1) tmax = T - 1;
        float acc[8];
        if (r < outLen) {
          if (r < pt) {
            acc[0] = b0 + partial[(ob + 0) * pt + r];
            acc[1] = b1 + partial[(ob + 1) * pt + r];
            acc[2] = b2 + partial[(ob + 2) * pt + r];
            acc[3] = b3 + partial[(ob + 3) * pt + r];
            acc[4] = b4 + partial[(ob + 4) * pt + r];
            acc[5] = b5 + partial[(ob + 5) * pt + r];
            acc[6] = b6 + partial[(ob + 6) * pt + r];
            acc[7] = b7 + partial[(ob + 7) * pt + r];
          } else {
            acc[0] = b0 + 0.f; acc[1] = b1 + 0.f; acc[2] = b2 + 0.f; acc[3] = b3 + 0.f;
            acc[4] = b4 + 0.f; acc[5] = b5 + 0.f; acc[6] = b6 + 0.f; acc[7] = b7 + 0.f;
          }
        } else {
          acc[0] = acc[1] = acc[2] = acc[3] = acc[4] = acc[5] = acc[6] = acc[7] = 0.f;
        }
        for (int t = tmin; t <= tmax; t++) {
          int kk = r - t * stride;
          const float* w = wb + kk * 8;
          const float* xp = x + t;
#ifdef ESP_PLATFORM
          convtr_dot8_asm(acc, xp, w, inC, T * 4, K * 8 * 4);
#else
          for (int i = 0; i < inC; i++) {
            float xv = xp[i * T];
            acc[0] += xv * w[0]; acc[1] += xv * w[1]; acc[2] += xv * w[2]; acc[3] += xv * w[3];
            acc[4] += xv * w[4]; acc[5] += xv * w[5]; acc[6] += xv * w[6]; acc[7] += xv * w[7];
            w += K * 8;
          }
#endif
        }
        if (r < outLen) {
          y[(ob + 0) * outLen + r] = acc[0]; y[(ob + 1) * outLen + r] = acc[1];
          y[(ob + 2) * outLen + r] = acc[2]; y[(ob + 3) * outLen + r] = acc[3];
          y[(ob + 4) * outLen + r] = acc[4]; y[(ob + 5) * outLen + r] = acc[5];
          y[(ob + 6) * outLen + r] = acc[6]; y[(ob + 7) * outLen + r] = acc[7];
        } else {
          int pr = r - outLen;
          partial[(ob + 0) * pt + pr] = acc[0]; partial[(ob + 1) * pt + pr] = acc[1];
          partial[(ob + 2) * pt + pr] = acc[2]; partial[(ob + 3) * pt + pr] = acc[3];
          partial[(ob + 4) * pt + pr] = acc[4]; partial[(ob + 5) * pt + pr] = acc[5];
          partial[(ob + 6) * pt + pr] = acc[6]; partial[(ob + 7) * pt + pr] = acc[7];
        }
      }
    } else if (nb == 4) {
      for (int i = 0; i < inC; i++) {
        const uint8_t* wi = W + ((size_t)i * outC + ob) * K * 2;
        for (int jj = 0; jj < 4; jj++) {
          const uint8_t* wj = wi + (size_t)jj * K * 2;
          for (int kk = 0; kk < K; kk++)
            wb[(i * K + kk) * 4 + jj] = bf16_at(wj + 2 * kk);
        }
      }
      float b0 = bias ? bf16_at(bias + 2 * (ob + 0)) : 0.f;
      float b1 = bias ? bf16_at(bias + 2 * (ob + 1)) : 0.f;
      float b2 = bias ? bf16_at(bias + 2 * (ob + 2)) : 0.f;
      float b3 = bias ? bf16_at(bias + 2 * (ob + 3)) : 0.f;
      for (int r = 0; r < outLen + pt; r++) {
        int tmin = (r - (K - 1) + stride - 1) / stride; if (tmin < 0) tmin = 0;
        int tmax = r / stride; if (tmax > T - 1) tmax = T - 1;
        float a0, a1, a2, a3;
        if (r < outLen) {
          if (r < pt) {
            a0 = b0 + partial[(ob + 0) * pt + r];
            a1 = b1 + partial[(ob + 1) * pt + r];
            a2 = b2 + partial[(ob + 2) * pt + r];
            a3 = b3 + partial[(ob + 3) * pt + r];
          } else {
            a0 = b0 + 0.f; a1 = b1 + 0.f; a2 = b2 + 0.f; a3 = b3 + 0.f;
          }
        } else {
          a0 = a1 = a2 = a3 = 0.f;
        }
        for (int t = tmin; t <= tmax; t++) {
          int kk = r - t * stride;
          const float* w = wb + kk * 4;
          const float* xp = x + t;
          for (int i = 0; i < inC; i++) {
            float xv = xp[i * T];
            a0 += xv * w[0]; a1 += xv * w[1]; a2 += xv * w[2]; a3 += xv * w[3];
            w += K * 4;
          }
        }
        if (r < outLen) {
          y[(ob + 0) * outLen + r] = a0; y[(ob + 1) * outLen + r] = a1;
          y[(ob + 2) * outLen + r] = a2; y[(ob + 3) * outLen + r] = a3;
        } else {
          int pr = r - outLen;
          partial[(ob + 0) * pt + pr] = a0; partial[(ob + 1) * pt + pr] = a1;
          partial[(ob + 2) * pt + pr] = a2; partial[(ob + 3) * pt + pr] = a3;
        }
      }
    } else {
      for (int i = 0; i < inC; i++) {
        const uint8_t* wi = W + ((size_t)i * outC + ob) * K * 2;
        for (int jj = 0; jj < nb; jj++) {
          const uint8_t* wj = wi + (size_t)jj * K * 2;
          for (int kk = 0; kk < K; kk++)
            wb[(i * K + kk) * nb + jj] = bf16_at(wj + 2 * kk);
        }
      }
      for (int r = 0; r < outLen + pt; r++) {
        int tmin = (r - (K - 1) + stride - 1) / stride; if (tmin < 0) tmin = 0;
        int tmax = r / stride; if (tmax > T - 1) tmax = T - 1;
        float acc[8];
        for (int jj = 0; jj < nb; jj++) {
          int o = ob + jj;
          acc[jj] = (r < outLen) ? ((bias ? bf16_at(bias + 2 * o) : 0.f) + (r < pt ? partial[o * pt + r] : 0.f)) : 0.f;
        }
        for (int t = tmin; t <= tmax; t++) {
          int kk = r - t * stride;
          for (int i = 0; i < inC; i++) {
            float xv = x[i * T + t];
            const float* w = wb + (i * K + kk) * nb;
            for (int jj = 0; jj < nb; jj++) acc[jj] += xv * w[jj];
          }
        }
        if (r < outLen) {
          for (int jj = 0; jj < nb; jj++) y[(ob + jj) * outLen + r] = acc[jj];
        } else {
          for (int jj = 0; jj < nb; jj++) partial[(ob + jj) * pt + (r - outLen)] = acc[jj];
        }
      }
    }
  }
  static void convtr_range(void* p, int b0, int b1) {
    ConvtrJob* j = (ConvtrJob*)p;
    int tid = (b0 >= j->mid) ? 1 : 0;
    for (int b = b0; b < b1; b++) {
      int ob = b * j->bsz;
      int nb = j->outC - ob; if (nb > j->bsz) nb = j->bsz;
      convtr_do_block(j, ob, nb, tid);
    }
  }

  void convtr_stream(const float* x, int inC, int T, int outC, int K, int stride, int groups,
                     const uint8_t* W, const uint8_t* bias, float* partial, float* y) {
    const int pt = K - stride;
    const int outLen = T * stride;
    if (groups == inC) {
      // depthwise: outC == inC, out_per_group == 1
      if (T == 1) {
        for (int o = 0; o < outC; o++) {
          float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
          const uint8_t* wrow = W + (size_t)o * K * 2;
          for (int kk = 0; kk < K; kk++) wf[kk] = bf16_at(wrow + 2 * kk);
          float xv = x[o];
          for (int r = 0; r < outLen; r++) {
            float acc = 0.f;
            acc += xv * wf[r];
            y[o * outLen + r] = acc + bv + (r < pt ? partial[o * pt + r] : 0.f);
          }
          for (int r = outLen; r < outLen + pt; r++) {
            float acc = 0.f;
            acc += xv * wf[r];
            partial[o * pt + (r - outLen)] = acc;
          }
        }
        return;
      }
      for (int o = 0; o < outC; o++) {
        float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
        const uint8_t* wrow = W + (size_t)o * K * 2;
        for (int kk = 0; kk < K; kk++) wf[kk] = bf16_at(wrow + 2 * kk);
        for (int r = 0; r < outLen + pt; r++) {
          int tmin = (r - (K - 1) + stride - 1) / stride; if (tmin < 0) tmin = 0;
          int tmax = r / stride; if (tmax > T - 1) tmax = T - 1;
          float acc = 0.f;
          for (int t = tmin; t <= tmax; t++) {
            int kk = r - t * stride;
            acc += x[o * T + t] * wf[kk];
          }
          if (r < outLen) y[o * outLen + r] = acc + bv + (r < pt ? partial[o * pt + r] : 0.f);
          else partial[o * pt + (r - outLen)] = acc;
        }
      }
      return;
    }
    // groups == 1: split output-channel blocks across both cores. Each thread
    // has its own 12288-float weight unpack buffer (halves of wb).
    int bsz = 8;
    if ((long long)inC * K * bsz > 24576) bsz = 4;
    if ((long long)inC * K * bsz > 24576) bsz = 1;
    if (bsz > outC) bsz = outC;
    int nblocks = (outC + bsz - 1) / bsz;
    ConvtrJob j;
    j.x = x; j.inC = inC; j.T = T; j.outC = outC; j.K = K;
    j.stride = stride; j.pt = pt; j.outLen = outLen;
    j.bsz = bsz; j.nblocks = nblocks;
    j.W = W; j.bias = bias; j.partial = partial; j.y = y;
    j.wb[0] = wb; j.wb[1] = wb + 24576;
#ifdef ESP_PLATFORM
    j.xq = nullptr; j.xinv = nullptr;
    if ((inC & 7) == 0 && (long long)inC * K * 8 <= 24576) {
      // int16 activation [T][inC] and per-t scale in the arena tail (after the
      // two 48 KiB weight panels).
      j.xq = (int16_t*)(arena + 24576);
      j.xinv = (float*)(arena + 24576 + 15360);
      j.wpanel[0] = (int16_t*)arena;
      j.wpanel[1] = (int16_t*)(arena + 12288);
      QuantXJob qx{x, inC, T, j.xq, j.xinv, 0, 0.f, 0.f};
      run_parallel_range(0, T, quant_x_range, &qx);
      float gmax = 0.f;
      for (int t = 0; t < T; t++) if (j.xinv[t] > gmax) gmax = j.xinv[t];
      qx.pass = 1;
      qx.inv_scale = gmax > 0.f ? 32767.f / gmax : 0.f;
      qx.step = gmax * (1.f / 32767.f);
      run_parallel_range(0, T, quant_x_range, &qx);
    }
#endif
    j.mid = nblocks / 2;
    run_parallel_range(0, nblocks, convtr_range, &j);
  }

  // k1 linear conv adding into y (residual); input already ELU'd.
  void conv1x1_add(const float* x, int inC, int T, int outC,
                   const uint8_t* W, const uint8_t* bias, float* y) {
    for (int o = 0; o < outC; o++) {
      float bv = bias ? bf16_at(bias + 2 * o) : 0.f;
      for (int t = 0; t < T; t++) {
        float acc = bv;
        for (int i = 0; i < inC; i++) {
          acc += x[i * T + t] * bf16_at(W + ((size_t)o * inC + i) * 2);
        }
        y[o * T + t] += acc;
      }
    }
  }

#ifdef ESP_PLATFORM
  // Convert 64 fp16 values to fp32 with a branchless normal-value bit formula
  // (subnormals flush to signed zero; no inf/NaN occur in KV cache).
  static inline void f16x64_to_f32_asm(const uint16_t* src, float* dst, int dst_stride) {
    const uint16_t* sp = src;
    float* dp = dst;
    int cnt = MIMI_HD;
    uint32_t h = 0, s = 0, m = 0, e = 0, t = 0, bits = 0;
    const uint32_t coff = 0x38000000u;
    const uint32_t zero = 0;
    __asm__ __volatile__(
      "loop %2, 1f\n"
      "l16ui %3, %0, 0\n"
      "extui %4, %3, 15, 1\n"
      "slli %4, %4, 31\n"
      "extui %5, %3, 0, 15\n"
      "slli %5, %5, 13\n"
      "add %5, %5, %10\n"
      "extui %6, %3, 10, 5\n"
      "sub %7, %11, %6\n"
      "srai %7, %7, 31\n"
      "and %5, %5, %7\n"
      "or %8, %5, %4\n"
      "wfr f0, %8\n"
      "ssi f0, %1, 0\n"
      "add %1, %1, %9\n"
      "addi %0, %0, 2\n"
      "1:\n"
      : "+r"(sp), "+r"(dp), "+r"(cnt),
        "=&r"(h), "=&r"(s), "=&r"(m), "=&r"(e), "=&r"(t), "=&r"(bits)
      : "r"(dst_stride), "r"(coff), "r"(zero)
      : "f0", "memory");
  }
#endif

  struct AttnKvCtx {
    const uint16_t* src; // head base of kc or vc: [slot][MIMI_HD] contiguous
    float* dst;
    int kmin;
    bool transpose; // true: K [dim][key], false: V [key][dim]
  };
  static void attn_kv_range(void* p, int k0, int k1) {
    AttnKvCtx* c = (AttnKvCtx*)p;
    for (int k = k0; k < k1; k++) {
      int kpos = c->kmin + k;
      int slot = kpos % MIMI_CAP;
      const uint16_t* src = c->src + (size_t)slot * MIMI_HD;
#ifdef ESP_PLATFORM
      if (c->transpose) {
        f16x64_to_f32_asm(src, c->dst + k, KT_STRIDE * 4);
      } else {
        f16x64_to_f32_asm(src, c->dst + k * MIMI_HD, 4);
      }
#else
      if (c->transpose) {
        for (int i = 0; i < MIMI_HD; i++)
          c->dst[i * KT_STRIDE + k] = f16_to_f32(src[i]);
      } else {
        float* vr = c->dst + k * MIMI_HD;
        for (int i = 0; i < MIMI_HD; i++) vr[i] = f16_to_f32(src[i]);
      }
#endif
    }
  }
  struct AttnScoreCtx {
    const float* kvf;
    const float* qkv;
    float* S;
    int base, kmin, qoff;
    float inv_sqrt_d;
  };
  static void attn_score_range(void* p, int t0, int t1) {
    AttnScoreCtx* c = (AttnScoreCtx*)p;
    for (int t = t0; t < t1; t++) {
      int qpos = c->base + t;
      int kstart = qpos - (MIMI_CTX - 1);
      if (kstart < 0) kstart = 0;
      int nk = qpos - kstart + 1;
      const float* q = c->qkv + t * (3 * MIMI_D) + c->qoff;
      int koff = kstart - c->kmin;
      float* srow = c->S + t * 256;
      int j = 0;
      for (; j + 8 <= nk; j += 8) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        const float* kp = c->kvf + koff + j;
        for (int i = 0; i < MIMI_HD; i++) {
          float qv = q[i];
          const float* kr = kp + i * KT_STRIDE;
          a0 += qv * kr[0]; a1 += qv * kr[1]; a2 += qv * kr[2]; a3 += qv * kr[3];
          a4 += qv * kr[4]; a5 += qv * kr[5]; a6 += qv * kr[6]; a7 += qv * kr[7];
        }
        float inv = c->inv_sqrt_d;
        srow[j+0] = a0 * inv; srow[j+1] = a1 * inv;
        srow[j+2] = a2 * inv; srow[j+3] = a3 * inv;
        srow[j+4] = a4 * inv; srow[j+5] = a5 * inv;
        srow[j+6] = a6 * inv; srow[j+7] = a7 * inv;
      }
      for (; j < nk; j++) {
        float s = 0.f;
        const float* kr = c->kvf + koff + j;
        for (int i = 0; i < MIMI_HD; i++) s += q[i] * kr[i * KT_STRIDE];
        srow[j] = s * c->inv_sqrt_d;
      }
      softmax_inplace_neg(srow, nk);
    }
  }
  struct AttnVCtx {
    const float* kvf;
    const float* S;
    float* att_t;
    int base, kmin, head;
  };
  static void attn_v_range(void* p, int tile0, int tile1) {
    AttnVCtx* c = (AttnVCtx*)p;
    const int T = 16;
    for (int tile = tile0; tile < tile1; tile++) {
      int i0 = tile * 8;
      for (int t = 0; t < T; t++) {
        int qpos = c->base + t;
        int kstart = qpos - (MIMI_CTX - 1);
        if (kstart < 0) kstart = 0;
        int nk = qpos - kstart + 1;
        int koff = kstart - c->kmin;
        const float* srow = c->S + t * 256;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        const float* vp = c->kvf + koff * MIMI_HD + i0;
        for (int j = 0; j < nk; j++) {
          float w = srow[j];
          a0 += w * vp[0]; a1 += w * vp[1]; a2 += w * vp[2]; a3 += w * vp[3];
          a4 += w * vp[4]; a5 += w * vp[5]; a6 += w * vp[6]; a7 += w * vp[7];
          vp += MIMI_HD;
        }
        int rowbase = c->head * MIMI_HD + i0;
        c->att_t[(rowbase + 0) * T + t] = a0;
        c->att_t[(rowbase + 1) * T + t] = a1;
        c->att_t[(rowbase + 2) * T + t] = a2;
        c->att_t[(rowbase + 3) * T + t] = a3;
        c->att_t[(rowbase + 4) * T + t] = a4;
        c->att_t[(rowbase + 5) * T + t] = a5;
        c->att_t[(rowbase + 6) * T + t] = a6;
        c->att_t[(rowbase + 7) * T + t] = a7;
      }
    }
  }

  struct GeluTmJob { const float* src; float* dst; };
  static void gelu_tm_range(void* p, int i_begin, int i_end) {
    GeluTmJob* j = (GeluTmJob*)p;
    const int T = 16;
    for (int i = i_begin; i < i_end; i++) {
      for (int t = 0; t < T; t += 4) {
        float x0 = j->src[(t + 0) * MIMI_FF + i];
        float x1 = j->src[(t + 1) * MIMI_FF + i];
        float x2 = j->src[(t + 2) * MIMI_FF + i];
        float x3 = j->src[(t + 3) * MIMI_FF + i];
        j->dst[i * T + t + 0] = gelu_erf(x0);
        j->dst[i * T + t + 1] = gelu_erf(x1);
        j->dst[i * T + t + 2] = gelu_erf(x2);
        j->dst[i * T + t + 3] = gelu_erf(x3);
      }
    }
  }

  struct NormTJob { float* y; const float* x; const uint8_t* w; const uint8_t* b; };
  static void norm_t_range(void* p, int t_begin, int t_end) {
    NormTJob* j = (NormTJob*)p;
    for (int t = t_begin; t < t_end; t++)
      layernorm_t(j->y, 16, t, j->x + t * MIMI_D, j->w, j->b, MIMI_D, 1e-5f);
  }
  void norm_rows_parallel(const float* x, const uint8_t* w, const uint8_t* b) {
    NormTJob j{tr_norm_t, x, w, b};
    run_parallel_range(0, 16, norm_t_range, &j);
  }

#ifdef ESP_PLATFORM
  struct QActCtx { const float* x; int in; int16_t* aq; float* inv; };
  static void quant_act_range(void* p, int t0, int t1) {
    QActCtx* c = (QActCtx*)p;
    for (int t = t0; t < t1; t++) {
      float mx = 0.f;
      for (int i = 0; i < c->in; i++) {
        float v = c->x[(size_t)i * 16 + t];
        float a = v >= 0.f ? v : -v;
        if (a > mx) mx = a;
      }
      float scale = mx > 0.f ? 32767.f / mx : 0.f;
      c->inv[t] = mx * (1.f / 32767.f);
      int16_t* dst = c->aq + (size_t)t * c->in;
      for (int i = 0; i < c->in; i++)
        dst[i] = quantize_s16(c->x[(size_t)i * 16 + t], scale);
    }
  }
  struct QLinCtx {
    float* y; const int16_t* wq; const float* winv;
    const int16_t* aq; const float* aq_inv; int in, out;
  };
  static void linear_q16_range(void* p, int o0, int o1) {
    QLinCtx* c = (QLinCtx*)p;
    for (int o = o0; o < o1; o++) {
      const int16_t* wr = c->wq + (size_t)o * c->in;
      float wi = c->winv[o];
      for (int t = 0; t < 16; t++) {
        float d = pie_dot_s16_f(wr, c->aq + (size_t)t * c->in, c->in);
        c->y[t * c->out + o] = d * (wi * c->aq_inv[t]);
      }
    }
  }
  void linear_q16_batch16_tm(float* y, const QProj& qp, const float* x) {
    QActCtx qa{x, qp.in, aq_tr, aq_tr_inv};
    run_parallel_range(0, 16, quant_act_range, &qa);
    QLinCtx ql{y, qp.w, qp.inv, aq_tr, aq_tr_inv, qp.in, qp.out};
    run_parallel_range(0, qp.out, linear_q16_range, &ql);
  }
#endif

  void transformer_forward(float* x) { // x [16][MIMI_D], in/out
    const int T = 16;
    const int base = abs_off;
    const float inv_sqrt_d = 1.f / sqrtf((float)MIMI_HD);
    uint16_t* Kbase = kv;
    // RoPE angles depend only on position: compute once for all 12 layers.
    float rope_cs[16 * (MIMI_HD / 2)], rope_sn[16 * (MIMI_HD / 2)];
    for (int t = 0; t < T; t++) {
      int p = base + t;
      for (int i = 0; i < MIMI_HD / 2; i++)
        fast_sincosf((float)p * invf[i], &rope_sn[t * (MIMI_HD / 2) + i],
                     &rope_cs[t * (MIMI_HD / 2) + i]);
    }
    for (int l = 0; l < MIMI_NL; l++) {
      TLayer& ly = tl[l];
      // norm1 -> time-major [128][16] for the batched projection
      norm_rows_parallel(x, ly.n1w, ly.n1b);
#ifdef ESP_PLATFORM
      linear_q16_batch16_tm(tr_qkv, qp[l][0], tr_norm_t);
#else
      linear_bf16_batch16_tm(tr_qkv, ly.inp, nullptr, tr_norm_t, MIMI_D, 3 * MIMI_D);
#endif
      uint16_t* kc = Kbase + ((size_t)l * 2 + 0) * MIMI_CAP * MIMI_D;
      uint16_t* vc = Kbase + ((size_t)l * 2 + 1) * MIMI_CAP * MIMI_D;
      for (int t = 0; t < T; t++) {
        int p = base + t;
        const float* cs = rope_cs + t * (MIMI_HD / 2);
        const float* sn = rope_sn + t * (MIMI_HD / 2);
        float* row = tr_qkv + t * (3 * MIMI_D);
        for (int h = 0; h < MIMI_HEADS; h++) {
          float* q = row + h * MIMI_HD;
          float* kk = row + MIMI_D + h * MIMI_HD;
          for (int i = 0; i < MIMI_HD / 2; i++) {
            float c = cs[i], s = sn[i];
            float q0 = q[2*i], q1 = q[2*i+1];
            q[2*i] = q0 * c - q1 * s; q[2*i+1] = q0 * s + q1 * c;
            float k0 = kk[2*i], k1 = kk[2*i+1];
            kk[2*i] = k0 * c - k1 * s; kk[2*i+1] = k0 * s + k1 * c;
          }
          int slot = p % MIMI_CAP;
          uint16_t* kd = kc + ((size_t)h * MIMI_CAP + slot) * MIMI_HD;
          uint16_t* vd = vc + ((size_t)h * MIMI_CAP + slot) * MIMI_HD;
          for (int i = 0; i < MIMI_HD; i++) {
            kd[i] = f32_to_f16(kk[i]);
            vd[i] = f32_to_f16(row[2 * MIMI_D + h * MIMI_HD + i]);
          }
        }
      }
      // Attention: convert K/V for the active window once into internal SRAM,
      // compute scores for all 16 queries against 8 keys at a time, exact softmax,
      // then block the weighted V sum over 8 output dims.
      int kmin = base > (MIMI_CTX - 1) ? base - (MIMI_CTX - 1) : 0;
      int kmax = base + T - 1;
      int ulen = kmax - kmin + 1; // <= MIMI_CTX + T - 1 = 265
      for (int h = 0; h < MIMI_HEADS; h++) {
        float* S = tr_ff; // [16][256] scratch, free until the FFN
        // Pass 1: load keys into kvf as K^T [dim][key]
        AttnKvCtx kctx{kc + (size_t)h * MIMI_CAP * MIMI_HD, kvf, kmin, true};
        run_parallel_range(0, ulen, attn_kv_range, &kctx);
        AttnScoreCtx sctx{kvf, tr_qkv, S, base, kmin, h * MIMI_HD, inv_sqrt_d};
        run_parallel_range(0, T, attn_score_range, &sctx);
        // Pass 2: overwrite kvf with values [key][dim]
        AttnKvCtx vkctx{vc + (size_t)h * MIMI_CAP * MIMI_HD, kvf, kmin, false};
        run_parallel_range(0, ulen, attn_kv_range, &vkctx);
        AttnVCtx vctx{kvf, S, tr_norm_t, base, kmin, h};
        run_parallel_range(0, MIMI_HD / 8, attn_v_range, &vctx);
      }
      // attention output projection (input time-major [128][16] in tr_norm_t, output in tr_ff)
#ifdef ESP_PLATFORM
      linear_q16_batch16_tm(tr_ff, qp[l][1], tr_norm_t);
#else
      linear_bf16_batch16_tm(tr_ff, ly.outp, nullptr, tr_norm_t, MIMI_D, MIMI_D);
#endif
      for (int t = 0; t < T; t++)
        for (int i = 0; i < MIMI_D; i++)
          x[t * MIMI_D + i] += tr_ff[t * MIMI_D + i] * bf16_at(ly.ls1 + 2 * i);
      norm_rows_parallel(x, ly.n2w, ly.n2b);
#ifdef ESP_PLATFORM
      linear_q16_batch16_tm(tr_ff, qp[l][2], tr_norm_t);
#else
      linear_bf16_batch16_tm(tr_ff, ly.l1, nullptr, tr_norm_t, MIMI_D, MIMI_FF);
#endif
      { GeluTmJob gj{tr_ff, tr_norm_t}; run_parallel_range(0, MIMI_FF, gelu_tm_range, &gj); }
#ifdef ESP_PLATFORM
      linear_q16_batch16_tm(tr_ff, qp[l][3], tr_norm_t);
#else
      linear_bf16_batch16_tm(tr_ff, ly.l2, nullptr, tr_norm_t, MIMI_FF, MIMI_D);
#endif
      for (int t = 0; t < T; t++)
        for (int i = 0; i < MIMI_D; i++)
          x[t * MIMI_D + i] += tr_ff[t * MIMI_D + i] * bf16_at(ly.ls2 + 2 * i);
    }
    abs_off = base + T;
  }

  // latent[32] -> pcm[1920] floats (clipped to [-1,1] not applied here)
  void decode_frame(const float* latent, const uint8_t* emb_mean, const uint8_t* emb_std, float* pcm) {
    float den[LDIM];
    for (int i = 0; i < LDIM; i++)
      den[i] = latent[i] * bf16_at(emb_std + 2 * i) + bf16_at(emb_mean + 2 * i);
    prof_mark("start");
    // quantizer: [512] from 32
    float qout[512];
    for (int o = 0; o < 512; o++) {
      const uint8_t* wrow = qproj + (size_t)o * LDIM * 2;
      float acc = 0.f;
      for (int i = 0; i < LDIM; i++) acc += den[i] * bf16_at(wrow + 2 * i);
      qout[o] = acc;
    }
    prof_mark("quantizer");
    // depthwise upsample: 512 ch, T=1 -> len 16
    convtr_stream(qout, 512, 1, 512, 32, 16, 512, up_w, nullptr, part_up, up);
    prof_mark("upsample");
    // input_proj 512 -> 128 for T=16 (weights read once per output)
    linear_bf16_batch16_tm(tr_x, tr_in, nullptr, up, 512, MIMI_D);
    prof_mark("input_proj");
    transformer_forward(tr_x);
    prof_mark("transformer");
    // transpose back to channel-major [128][16] in P
    for (int c = 0; c < MIMI_D; c++)
      for (int t = 0; t < 16; t++) P[c * 16 + t] = tr_x[t * MIMI_D + c];
    // SEANet decoder
    conv1d_stream(P, 128, 16, 256, 3, c0_w, c0_b, prev_init, Q, false);
    prof_mark("init_conv");
    elu_inplace(Q, 256 * 16);
    convtr_stream(Q, 256, 16, 128, 12, 6, 1, ct0_w, ct0_b, part_c1, P);
    prof_mark("convtr1");
    // resblock 1: ch128 len96
    conv1d_stream(P, 128, 96, 64, 3, r1a_w, r1a_b, prev_res1a, R, false, true);
    prof_mark("res1_conv1");
    elu_inplace(R, 64 * 96);
    conv1d_stream(R, 64, 96, 128, 1, r1b_w, r1b_b, nullptr, P, true);
    prof_mark("res1_conv2");
    elu_inplace(P, 128 * 96);
    convtr_stream(P, 128, 96, 64, 10, 5, 1, ct1_w, ct1_b, part_c2, Q);
    prof_mark("convtr2");
    // resblock 2: ch64 len480
    conv1d_stream(Q, 64, 480, 32, 3, r2a_w, r2a_b, prev_res2a, R, false, true);
    prof_mark("res2_conv1");
    elu_inplace(R, 32 * 480);
    conv1d_stream(R, 32, 480, 64, 1, r2b_w, r2b_b, nullptr, Q, true);
    prof_mark("res2_conv2");
    elu_inplace(Q, 64 * 480);
    convtr_stream(Q, 64, 480, 32, 8, 4, 1, ct2_w, ct2_b, part_c3, P);
    prof_mark("convtr3");
    // resblock 3: ch32 len1920
    conv1d_stream(P, 32, 1920, 16, 3, r3a_w, r3a_b, prev_res3a, R, false, true);
    prof_mark("res3_conv1");
    elu_inplace(R, 16 * 1920);
    conv1d_stream(R, 16, 1920, 32, 1, r3b_w, r3b_b, nullptr, P, true);
    prof_mark("res3_conv2");
    elu_inplace(P, 32 * 1920);
    conv1d_stream(P, 32, 1920, 1, 3, cf_w, cf_b, prev_final, pcm, false);
    prof_mark("final_conv");
  }
};

} // namespace phonon
