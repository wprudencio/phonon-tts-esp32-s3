#include "phonon_engine.h"
#include <vector>
#include <string>
#include <chrono>
using namespace phonon;
static uint8_t* read_file(const char* p, size_t* n) {
  FILE* f = fopen(p, "rb"); if (!f) return nullptr;
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  uint8_t* b = (uint8_t*)malloc(sz); if (fread(b, 1, sz, f) != (size_t)sz) { fclose(f); free(b); return nullptr; }
  fclose(f); *n = sz; return b;
}
static void write_wav(const char* path, const std::vector<int16_t>& s) {
  FILE* f = fopen(path, "wb");
  uint32_t data = s.size() * 2, riff = 36 + data, sr = 24000, br = sr * 2;
  uint16_t fmt = 1, ch = 1, ba = 2, bits = 16; uint32_t fmtlen = 16;
  fwrite("RIFF", 1, 4, f); fwrite(&riff, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
  fwrite(&fmtlen, 4, 1, f); fwrite(&fmt, 2, 1, f); fwrite(&ch, 2, 1, f);
  fwrite(&sr, 4, 1, f); fwrite(&br, 4, 1, f); fwrite(&ba, 2, 1, f); fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f); fwrite(&data, 4, 1, f); fwrite(s.data(), 2, s.size(), f); fclose(f);
}
static bool is_word_char(char c) { return (c>='0'&&c<='9') || (c>='A'&&c<='Z') || (c>='a'&&c<='z') || ((unsigned char)c>=128) || c=='\'' || c=='_'; }
int main(int argc, char** argv) {
  const char* textpath = argc > 1 ? argv[1] : "/tmp/normalized.txt";
  const char* outpath = argc > 2 ? argv[2] : "/tmp/long_ours.wav";
  int max_chunk = argc > 3 ? atoi(argv[3]) : 24;
  size_t msz, tsz;
  uint8_t* mb = read_file("/Users/weslei/Downloads/model.q8.gguf", &msz);
  uint8_t* tb = read_file("/Users/weslei/lixo/test-audio-ai/tokenizer.bin", &tsz);
  Gguf g; if (!gguf_parse(g, mb, msz)) { printf("gguf fail\n"); return 1; }
  Tokenizer tok; if (!tok.load(tb, tsz)) { printf("tok fail\n"); return 1; }
  FILE* tf = fopen(textpath, "rb"); fseek(tf, 0, SEEK_END); long tsz2 = ftell(tf); fseek(tf, 0, SEEK_SET);
  std::string text(tsz2, '\0'); fread(&text[0], 1, tsz2, tf); fclose(tf);
  FlowModel fm; MimiModel mm;
  if (!fm.init(&g, 0)) { printf("flow fail\n"); return 1; }
  if (!mm.init(&g)) { printf("mimi fail\n"); return 1; }
  // split text into sentence-like segments
  std::vector<std::string> segs;
  {
    size_t start = 0;
    for (size_t i = 0; i < text.size(); i++) {
      char c = text[i];
      if (c == '.' || c == '!' || c == '?') {
        size_t j = i + 1;
        while (j < text.size() && (text[j] == '"' || text[j] == '\'' || text[j] == ')' || text[j] == ']')) j++;
        // only split if followed by whitespace or end
        if (j >= text.size() || text[j] == ' ' || text[j] == '\n' || text[j] == '\r') {
          std::string s = text.substr(start, j - start);
          segs.push_back(s); start = j; i = j - 1;
        }
      }
    }
    if (start < text.size()) segs.push_back(text.substr(start));
  }
  // Build chunks of sentences/tokens <= max_chunk tokens
  struct Chunk { int32_t tokens[64]; int nt; int words; };
  std::vector<Chunk> chunks;
  Chunk cur; cur.nt = 0; cur.words = 0;
  auto flush = [&]() { if (cur.nt > 0) { chunks.push_back(cur); cur.nt = 0; cur.words = 0; } };
  for (size_t si = 0; si < segs.size(); si++) {
    const std::string& seg = segs[si];
    int ws = 0; bool inw = false;
    for (char c : seg) { if (is_word_char(c)) { if (!inw) { ws++; inw = true; } } else inw = false; }
    int32_t ids[512];
    int nids = tok.encode(seg.c_str(), ids, 512);
    if (nids <= 0) continue;
    if (cur.nt > 0 && cur.nt + nids > max_chunk) flush();
    if (nids > max_chunk) {
      int off = 0;
      while (off < nids) {
        int take = nids - off; if (take > max_chunk) take = max_chunk;
        if (cur.nt == 0) { cur.nt = take; for (int k=0;k<take;k++) cur.tokens[k]=ids[off+k]; cur.words = std::max(1, (int)(ws * (double)take / nids)); flush(); }
        off += take;
      }
    } else {
      for (int k = 0; k < nids; k++) cur.tokens[cur.nt++] = ids[k];
      cur.words += ws;
    }
  }
  flush();
  printf("segments=%zu chunks=%zu\n", segs.size(), chunks.size());
  std::vector<int16_t> out;
  uint64_t rng = 12345;
  const int fade = 480;
  auto tstart = std::chrono::steady_clock::now();
  const float eos_threshold = 4.0f;
  int total_frames = 0;
  for (size_t ci = 0; ci < chunks.size(); ci++) {
    Chunk& ck = chunks[ci];
    fm.pos = 0;
    memset(fm.kv, 0, (size_t)NL * 2 * MAX_SEQ * D * sizeof(uint16_t));
    mm.reset();
    float t_out[D], latent[LDIM], eos = 0.f;
    if (!fm.prefill(ck.tokens, ck.nt, t_out)) { printf("prefill fail chunk %zu nt=%d\n", ci, ck.nt); return 1; }
    int frame_budget = (int)ceilf(((float)ck.nt / 3.f + 2.f) * 12.5f);
    int frames_after_eos = ck.words <= 4 ? 3 : 1;
    int countdown = -1;
    int frames = 0;
    size_t chunk_start_samples = out.size();
    for (int f = 0; f < frame_budget; f++) {
      float lat[LDIM];
      fm.step(f == 0 ? nullptr : latent, f == 0 ? t_out : nullptr, t_out, lat, &eos, 0.f, &rng);
      memcpy(latent, lat, sizeof(latent));
      frames++;
      float frame[FRAME_SAMPLES];
      mm.decode_frame(latent, fm.emb_mean, fm.emb_std, frame);
      // fade-in at chunk start
      for (int i = 0; i < FRAME_SAMPLES; i++) {
        float v = frame[i];
        int gi = (int)(out.size() - chunk_start_samples) + i;
        if (gi < fade) { float tt = (float)gi / (float)fade; v *= 0.5f - 0.5f * cosf(3.14159265f * tt); }
        if (v > 1.f) v = 1.f; if (v < -1.f) v = -1.f;
        out.push_back((int16_t)(v * 32767.f));
      }
      bool is_eos = eos > eos_threshold;
      bool stop;
      if (is_eos && countdown < 0) countdown = frames_after_eos;
      if (countdown < 0) stop = false;
      else if (countdown == 0) stop = true;
      else { countdown--; stop = false; }
      if (stop) break;
    }
    total_frames += frames;
    printf("chunk %2zu/%zu tokens=%2d words=%3d frames=%3d audio=%.2fs\n", ci+1, chunks.size(), ck.nt, ck.words, frames, frames * 0.08);
    fflush(stdout);
  }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tstart).count();
  printf("done: %d frames, %.2fs audio, %.2fs elapsed\n", total_frames, out.size()/24000.0, el);
  write_wav(outpath, out);
  return 0;
}
