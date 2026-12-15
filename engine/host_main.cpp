#include "phonon_engine.h"
#include <chrono>
using namespace phonon;
static uint8_t* read_file(const char* p, size_t* n) {
  FILE* f = fopen(p, "rb"); if (!f) return nullptr;
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t* b = (uint8_t*)malloc(sz); if (fread(b, 1, sz, f) != (size_t)sz) { fclose(f); free(b); return nullptr; }
  fclose(f); *n = sz; return b;
}
int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "/Users/weslei/Downloads/model.q8.gguf";
  const char* tokpath = argc > 2 ? argv[2] : "/Users/weslei/lixo/test-audio-ai/tokenizer.bin";
  const char* text = argc > 3 ? argv[3] : "Hello from Phonon.";
  int temp_milli = argc > 4 ? atoi(argv[4]) : 0;
  size_t msz, tsz;
  uint8_t* mb = read_file(model, &msz); uint8_t* tb = read_file(tokpath, &tsz);
  if (!mb || !tb) { printf("read fail\n"); return 1; }
  Gguf g;
  if (!gguf_parse(g, mb, msz)) { printf("gguf parse fail\n"); return 1; }
  Tokenizer tok;
  if (!tok.load(tb, tsz)) { printf("tok load fail\n"); return 1; }
  int32_t toks[128];
  int nt = tok.encode(text, toks, 128);
  printf("tokens(%d):", nt); for (int i = 0; i < nt; i++) printf(" %d", toks[i]); printf("\n");
  FlowModel fm;
  auto t0 = std::chrono::steady_clock::now();
  if (!fm.init(&g, 0)) { printf("flow init fail\n"); return 1; }
  auto t1 = std::chrono::steady_clock::now();
  printf("flow init: %.1f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
  float t_out[D], latent[LDIM], eos = 0;
  if (!fm.prefill(toks, nt, t_out)) { printf("prefill fail\n"); return 1; }
  uint64_t rng = 12345;
  float temp = temp_milli / 1000.f;
  int frames = 12;
  for (int f = 0; f < frames; f++) {
    float lat[LDIM];
    fm.step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, temp, &rng);
    memcpy(latent, lat, sizeof(latent));
    printf("frame %d eos=%.3f latent:", f, eos);
    for (int i = 0; i < 6; i++) printf(" %.4f", latent[i]);
    printf("\n");
  }
  auto t2 = std::chrono::steady_clock::now();
  printf("flow %d frames: %.1f ms\n", frames, std::chrono::duration<double, std::milli>(t2 - t1).count());
  return 0;
}
