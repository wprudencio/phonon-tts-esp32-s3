#include "phonon_engine.h"
#include <chrono>
#include <vector>
using namespace phonon;
static uint8_t* read_file(const char* p, size_t* n) {
  FILE* f = fopen(p, "rb"); if (!f) return nullptr;
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t* b = (uint8_t*)malloc(sz); if (fread(b, 1, sz, f) != (size_t)sz) { fclose(f); free(b); return nullptr; }
  fclose(f); *n = sz; return b;
}
static void write_wav(const char* path, const int16_t* s, size_t n) {
  FILE* f = fopen(path, "wb");
  uint32_t data = n * 2, riff = 36 + data, sr = 24000, br = sr * 2;
  uint16_t fmt = 1, ch = 1, ba = 2, bits = 16;
  uint32_t fmtlen = 16;
  fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
  fwrite(&fmtlen, 4, 1, f); fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f);
  fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f); fwrite(s, 2, n, f); fclose(f);
}
int main(int argc, char** argv) {
  const char* model = "/Users/weslei/Downloads/model.q8.gguf";
  const char* tokpath = "/Users/weslei/lixo/test-audio-ai/tokenizer.bin";
  const char* text = argc > 1 ? argv[1] : "Hello from Phonon.";
  const char* outpath = argc > 2 ? argv[2] : "/tmp/ours.wav";
  int max_frames = argc > 3 ? atoi(argv[3]) : 23;
  size_t msz, tsz;
  uint8_t* mb = read_file(model, &msz); uint8_t* tb = read_file(tokpath, &tsz);
  Gguf g; if (!gguf_parse(g, mb, msz)) { printf("gguf fail\n"); return 1; }
  Tokenizer tok; if (!tok.load(tb, tsz)) { printf("tok fail\n"); return 1; }
  int32_t toks[128]; int nt = tok.encode(text, toks, 128);
  printf("tokens(%d):", nt); for (int i = 0; i < nt; i++) printf(" %d", toks[i]); printf("\n");
  FlowModel fm; MimiModel mm;
  auto t0 = std::chrono::steady_clock::now();
  if (!fm.init(&g, 0)) { printf("flow fail\n"); return 1; }
  if (!mm.init(&g)) { printf("mimi fail\n"); return 1; }
  auto t1 = std::chrono::steady_clock::now();
  printf("init %.1f ms\n", std::chrono::duration<double,std::milli>(t1-t0).count());
  float t_out[D], latent[LDIM], eos = 0;
  if (!fm.prefill(toks, nt, t_out)) { printf("prefill fail\n"); return 1; }
  std::vector<int16_t> pcm;
  uint64_t rng = 12345;
  const int fade = 480;
  for (int f = 0; f < max_frames; f++) {
    float lat[LDIM];
    fm.step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, 0.f, &rng);
    memcpy(latent, lat, sizeof(latent));
    float frame[FRAME_SAMPLES];
    mm.decode_frame(latent, fm.emb_mean, fm.emb_std, frame);
    for (int i = 0; i < FRAME_SAMPLES; i++) {
      float v = frame[i];
      int gi = f * FRAME_SAMPLES + i;
      if (gi < fade) {
        float tt = (float)gi / (float)fade;
        v *= 0.5f - 0.5f * cosf(3.14159265f * tt);
      }
      if (v > 1.f) v = 1.f; if (v < -1.f) v = -1.f;
      pcm.push_back((int16_t)(v * 32767.f));
    }
    printf("frame %d eos=%.2f\n", f, eos);
  }
  auto t2 = std::chrono::steady_clock::now();
  printf("generated %zu samples (%.2fs) in %.1f ms\n", pcm.size(), pcm.size()/24000.0,
         std::chrono::duration<double,std::milli>(t2-t1).count());
  write_wav(outpath, pcm.data(), pcm.size());
  return 0;
}
