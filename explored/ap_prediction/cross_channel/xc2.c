/* Offline prototype, not a file format. 384 int16 channels.
   Time difference, then an integer prediction for each channel from its own past differences, neighboring channels and
   the mean of the previous sampling slot, then deltazig's zigzag, byte planes and zstd level 1.
   Channel c is at position k = c mod NK of block b = c / NK, and in slot k / 2. NK = 24 is the order of Neuropixels 1.0
   probes (12 slots of 32 channels), NK = 32 that of Neuropixels 2.0 probes (16 slots of 24 channels).
   prediction = clamp16((sum of weight * feature + 128) >> 8), sums modulo 2^32. Tiles decode independently, and the
   weights are shared by the tiles of a chunk. Backends: AVX2, SSE2 and NEON, which read each other's streams.
   Build one library for each NK: cc -O3 -DNK=24 -fPIC -shared xc2.c libzstd.a -lm */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "zstd.h"
#ifndef NK
#define NK 24
#endif
#define NC 384
#define NB (NC / NK)            /* lanes in use, 16 or 12, of the 16 of a vector */
#define NS (NK / 2)
#define ST 32
#define ROW (NK * ST)
#define MAXT 40
#define BMAX 2000
typedef struct { int n, mean, lag[MAXT], off[MAXT]; } Taps;   /* n counts the slot mean, which is last */
typedef struct { int own, r0, r1, r2, mean; } Cfg;   /* own <= 7, because RING is 8 */
#define RING 8

#if defined(__aarch64__)
#include <arm_neon.h>
typedef int16x8x2_t V;
typedef struct { int32x4_t v[4]; } A;
static inline V LD(const int16_t *p) { return (V){{vld1q_s16(p), vld1q_s16(p + 8)}}; }
static inline void SV(int16_t *p, V v) { vst1q_s16(p, v.val[0]); vst1q_s16(p + 8, v.val[1]); }
static inline V ADD16(V x, V y) { return (V){{vaddq_s16(x.val[0], y.val[0]), vaddq_s16(x.val[1], y.val[1])}}; }
static inline V SUB16(V x, V y) { return (V){{vsubq_s16(x.val[0], y.val[0]), vsubq_s16(x.val[1], y.val[1])}}; }
static inline V AND16(V x, V y) { return (V){{vandq_s16(x.val[0], y.val[0]), vandq_s16(x.val[1], y.val[1])}}; }
static inline V SET16(int v) { int16x8_t q = vdupq_n_s16((int16_t)v); return (V){{q, q}}; }
static inline A AINIT(void) { int32x4_t q = vdupq_n_s32(128); return (A){{q, q, q, q}}; }
static inline A ACC(A s, V a, V b, const int16_t *W) {
  V w = LD(W), u = LD(W + 16);
  for (int i = 0; i < 2; i++) {
    s.v[2*i] = vmlal_s16(vmlal_s16(s.v[2*i], vget_low_s16(a.val[i]), vget_low_s16(w.val[i])), vget_low_s16(b.val[i]), vget_low_s16(u.val[i]));
    s.v[2*i+1] = vmlal_high_s16(vmlal_high_s16(s.v[2*i+1], a.val[i], w.val[i]), b.val[i], u.val[i]);
  }
  return s;
}
static inline V AOUT(A s) {
  return (V){{vqshrn_high_n_s32(vqshrn_n_s32(s.v[0], 8), s.v[1], 8), vqshrn_high_n_s32(vqshrn_n_s32(s.v[2], 8), s.v[3], 8)}};
}
static void WPACK(int16_t *W, V a, V b) { SV(W, a); SV(W + 16, b); }
static inline int32_t HSUM2(V a, V b) { return vaddlvq_s16(a.val[0]) + vaddlvq_s16(a.val[1]) + vaddlvq_s16(b.val[0]) + vaddlvq_s16(b.val[1]); }
static inline V UNZ(const uint8_t *lo, const uint8_t *hi) {
  uint8x16x2_t z8 = vzipq_u8(vld1q_u8(lo), vld1q_u8(hi)); V r;
  for (int i = 0; i < 2; i++) {
    uint16x8_t z = vreinterpretq_u16_u8(z8.val[i]);
    r.val[i] = vreinterpretq_s16_u16(veorq_u16(vshrq_n_u16(z, 1), vreinterpretq_u16_s16(vnegq_s16(vreinterpretq_s16_u16(vandq_u16(z, vdupq_n_u16(1)))))));
  }
  return r;
}
typedef int16x8_t H;
#define HL(p) vld1q_s16(p)
#define HS(p, v) vst1q_s16(p, v)
#define HLO vzip1q_s16
#define HHI vzip2q_s16
#else
#include <immintrin.h>
typedef __m128i H;
#define HL(p) _mm_loadu_si128((const __m128i *)(p))
#define HS(p, v) _mm_storeu_si128((__m128i *)(p), v)
#define HLO _mm_unpacklo_epi16
#define HHI _mm_unpackhi_epi16
static inline int32_t h4(__m128i a) { a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e)); a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xb1)); return _mm_cvtsi128_si32(a); }
#ifdef __AVX2__
typedef __m256i V;
typedef struct { V l, h; } A;
#define LD(p) _mm256_loadu_si256((const __m256i *)(p))
#define SV(p, v) _mm256_storeu_si256((__m256i *)(p), v)
#define ADD16 _mm256_add_epi16
#define SUB16 _mm256_sub_epi16
#define AND16 _mm256_and_si256
#define SET16(v) _mm256_set1_epi16((short)(v))
static inline A AINIT(void) { V q = _mm256_set1_epi32(128); return (A){q, q}; }
static inline A ACC(A s, V a, V b, const int16_t *W) {
  s.l = _mm256_add_epi32(s.l, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), LD(W)));
  s.h = _mm256_add_epi32(s.h, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), LD(W + 16)));
  return s;
}
static inline V AOUT(A s) { return _mm256_packs_epi32(_mm256_srai_epi32(s.l, 8), _mm256_srai_epi32(s.h, 8)); }
static void WPACK(int16_t *W, V a, V b) { SV(W, _mm256_unpacklo_epi16(a, b)); SV(W + 16, _mm256_unpackhi_epi16(a, b)); }
static inline int32_t HSUM2(V a, V b) {
  V one = SET16(1), s = _mm256_add_epi32(_mm256_madd_epi16(a, one), _mm256_madd_epi16(b, one));
  return h4(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)));
}
static inline V UNZ(const uint8_t *lo, const uint8_t *hi) {
  V z = _mm256_or_si256(_mm256_cvtepu8_epi16(HL(lo)), _mm256_slli_epi16(_mm256_cvtepu8_epi16(HL(hi)), 8));
  return _mm256_xor_si256(_mm256_srli_epi16(z, 1), _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_and_si256(z, SET16(1))));
}
#else
typedef struct { __m128i a, b; } V;
typedef struct { V l, h; } A;
#define B2(op, x, y) ((V){op((x).a, (y).a), op((x).b, (y).b)})
static inline V LD(const int16_t *p) { return (V){HL(p), HL(p + 8)}; }
static inline void SV(int16_t *p, V v) { HS(p, v.a); HS(p + 8, v.b); }
static inline V ADD16(V x, V y) { return B2(_mm_add_epi16, x, y); }
static inline V SUB16(V x, V y) { return B2(_mm_sub_epi16, x, y); }
static inline V AND16(V x, V y) { return B2(_mm_and_si128, x, y); }
static inline V SET16(int v) { __m128i q = _mm_set1_epi16((short)v); return (V){q, q}; }
static inline A AINIT(void) { __m128i q = _mm_set1_epi32(128); V v = {q, q}; return (A){v, v}; }
static inline V mad(V x, V y) { return B2(_mm_madd_epi16, x, y); }
static inline V add32(V x, V y) { return B2(_mm_add_epi32, x, y); }
/* l holds lanes 0-3 and 8-11, h lanes 4-7 and 12-15 */
static inline A ACC(A s, V a, V b, const int16_t *W) {
  s.l = add32(s.l, mad(B2(_mm_unpacklo_epi16, a, b), LD(W)));
  s.h = add32(s.h, mad(B2(_mm_unpackhi_epi16, a, b), LD(W + 16)));
  return s;
}
static inline V AOUT(A s) {
  return (V){_mm_packs_epi32(_mm_srai_epi32(s.l.a, 8), _mm_srai_epi32(s.h.a, 8)), _mm_packs_epi32(_mm_srai_epi32(s.l.b, 8), _mm_srai_epi32(s.h.b, 8))};
}
static void WPACK(int16_t *W, V a, V b) { SV(W, B2(_mm_unpacklo_epi16, a, b)); SV(W + 16, B2(_mm_unpackhi_epi16, a, b)); }
static inline int32_t HSUM2(V a, V b) { V o = SET16(1), s = add32(mad(a, o), mad(b, o)); return h4(_mm_add_epi32(s.a, s.b)); }
static inline V UNZ(const uint8_t *lo, const uint8_t *hi) {
  __m128i l = HL(lo), h = HL(hi), o = _mm_set1_epi16(1), n = _mm_setzero_si128();
  __m128i x = _mm_unpacklo_epi8(l, h), y = _mm_unpackhi_epi8(l, h);
  return (V){_mm_xor_si128(_mm_srli_epi16(x, 1), _mm_sub_epi16(n, _mm_and_si128(x, o))),
             _mm_xor_si128(_mm_srli_epi16(y, 1), _mm_sub_epi16(n, _mm_and_si128(y, o)))};
}
#endif
#endif
#define ALIGNED __attribute__((aligned(64)))
static const int16_t MASK[16] ALIGNED = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-(NB>12),-(NB>13),-(NB>14),-(NB>15)};
static void *alloc64(size_t n) { void *p = NULL; return posix_memalign(&p, 64, (n + 127) & ~(size_t)63) ? NULL : p; }

static void add(Taps *t, int lag, int k) {
  int db = 0;
  if (k < 0) { k += NK; db = -1; }
  if (k >= NK) { k -= NK; db = 1; }
  t->lag[t->n] = lag;
  t->off[t->n++] = k * ST + 8 + db;
}
static void make_taps(const Cfg *c, Taps *T) {
  for (int k = 0; k < NK; k++) {
    Taps *t = T + k;
    t->n = 0;
    for (int l = 1; l <= c->own; l++) add(t, l, k);
    for (int o = -c->r0; o <= c->r0; o++) if (((k + o + NK) % NK) / 2 < k / 2) add(t, 0, k + o);
    for (int o = -c->r1; o <= c->r1; o++) if (o) add(t, 1, k + o);
    for (int o = -c->r2; o <= c->r2; o++) if (o) add(t, 2, k + o);
    t->mean = c->mean;
    if (c->mean) { t->lag[t->n] = -1; t->off[t->n++] = 0; }
  }
}
int xc_nweights(const Cfg *c) { Taps T[NK]; make_taps(c, T); int n = 0; for (int k = 0; k < NK; k++) n += T[k].n * NB; return n; }

/* rw[l] is the row of differences l samples back. The sum is always divided by 32, and the weight absorbs the scale. */
static inline int slotmean(int16_t *const *rw, int s) {
  const int16_t *r = (s ? rw[0] + (2 * s - 2) * ST : rw[1] + (NK - 2) * ST) + 8;
  return (HSUM2(LD(r), LD(r + ST)) + 16) >> 5;
}
static inline __attribute__((always_inline)) V predict(const Taps *t, int16_t *const *rw, const int16_t *W, V est) {
  A s = AINIT();
  int j = 0, n = t->n - t->mean;
  for (; j + 1 < n; j += 2, W += 32) s = ACC(s, LD(rw[t->lag[j]] + t->off[j]), LD(rw[t->lag[j + 1]] + t->off[j + 1]), W);
  if (j < n) s = ACC(s, LD(rw[t->lag[j]] + t->off[j]), est, W);
  else if (t->mean) s = ACC(s, est, est, W);
  return AOUT(s);
}
/* w holds NB weights for each tap; the result holds 16 lanes for each, in pairs, as ACC reads them */
static int16_t *lay_out(const Taps *T, const int16_t *w, int *Wo) {
  int16_t *W = alloc64(NK * (MAXT + 2) * 32);
  int o = 0;
  for (int k = 0; k < NK; k++) {
    Wo[k] = o;
    for (int j = 0; j < T[k].n; j += 2, o += 32) {
      int16_t a[16] = {0}, b[16] = {0};
      memcpy(a, w + j * NB, NB * 2);
      if (j + 1 < T[k].n) memcpy(b, w + (j + 1) * NB, NB * 2);
      WPACK(W + o, LD(a), LD(b));
    }
    w += T[k].n * NB;
  }
  return W;
}
static void load_row(int16_t *r, const int16_t *a, const int16_t *b) {
  for (int l = 0; l < NB; l++) for (int k = 0; k < NK; k++) r[k * ST + 8 + l] = (int16_t)(a[l * NK + k] - (b ? b[l * NK + k] : 0));
}

/* Least squares on bursts of 250 rows, one burst of every sub. */
int xc_fit(const int16_t *x, int T, const Cfg *c, int sub, int16_t *w) {
  enum { BR = 250, M = MAXT + 1 };
  Taps tp[NK];
  make_taps(c, tp);
  size_t bytes = (size_t)(BR + 4) * ROW * 2;
  int16_t *D = alloc64(bytes), *E = malloc(BR * NS * 2);
  double *G = calloc((size_t)NK * M * M * 16, 8);
  float *g = malloc(M * M * 64), f[M][16] ALIGNED;
  for (int t0 = 4; t0 + BR <= T; t0 += BR * sub) {
    memset(D, 0, bytes);
    for (int t = 0; t < BR + 4; t++) if (t0 - 4 + t) { const int16_t *a = x + (size_t)(t0 - 4 + t) * NC; load_row(D + (size_t)t * ROW, a, a - NC); }
    for (int t = 0; t < BR; t++) { int16_t *rw[2] = {D + (size_t)(t + 4) * ROW, D + (size_t)(t + 3) * ROW}; for (int s = 0; s < NS; s++) E[t * NS + s] = (int16_t)slotmean(rw, s); }
    for (int k = 0; k < NK; k++) {
      int n = tp[k].n;
      memset(g, 0, M * M * 64);
      for (int t = 0; t < BR; t++) {
        const int16_t *r = D + (size_t)(t + 4) * ROW;
        for (int j = 0; j < n; j++) {
          const int16_t *p = r - tp[k].lag[j] * ROW + tp[k].off[j];
          if (tp[k].lag[j] < 0) for (int i = 0; i < 16; i++) f[j][i] = E[t * NS + k / 2];
          else for (int i = 0; i < 16; i++) f[j][i] = p[i];
        }
        for (int i = 0; i < 16; i++) f[n][i] = r[k * ST + 8 + i];
        for (int a = 0; a <= n; a++) for (int b = 0; b <= a; b++) { float *q = g + (a * M + b) * 16; for (int i = 0; i < 16; i++) q[i] += f[a][i] * f[b][i]; }
      }
      double *Gk = G + (size_t)k * M * M * 16;
      for (int i = 0; i < M * M * 16; i++) Gk[i] += g[i];
    }
  }
  int p = 0;
  for (int k = 0; k < NK; k++) {
    int n = tp[k].n;
    double *Gk = G + (size_t)k * M * M * 16;
    for (int i = 0; i < NB; i++) {
      double L[MAXT][MAXT], y[MAXT], tr = 0;
      for (int a = 0; a < n; a++) tr += Gk[(a * M + a) * 16 + i];
      double ridge = 1e-6 * tr + 1e-3;
      for (int a = 0; a < n; a++) {
        for (int b = 0; b <= a; b++) {
          double v = Gk[(a * M + b) * 16 + i] + (a == b ? ridge : 0);
          for (int m = 0; m < b; m++) v -= L[a][m] * L[b][m];
          L[a][b] = a == b ? sqrt(v > 0 ? v : 1e-9) : v / L[b][b];
        }
        double v = Gk[(n * M + a) * 16 + i];
        for (int m = 0; m < a; m++) v -= L[a][m] * y[m];
        y[a] = v / L[a][a];
      }
      for (int a = n - 1; a >= 0; a--) {
        for (int m = a + 1; m < n; m++) y[a] -= L[m][a] * y[m];
        y[a] /= L[a][a];
        double q = nearbyint(y[a] * 256);
        w[p + a * NB + i] = (int16_t)(q > 32767 ? 32767 : q < -32768 ? -32768 : q);
      }
    }
    p += n * NB;
  }
  free(D); free(E); free(G); free(g);
  return p;
}

static void tile_forward(const int16_t *x, int R, const Taps *T, const int16_t *W, const int *Wo, uint8_t *lo, uint8_t *hi) {
  int16_t ring[RING * ROW] ALIGNED, first[ROW], e[16];
  memset(ring, 0, sizeof ring);
  for (int t = 0; t < R; t++) {
    int16_t *rw[RING];
    for (int l = 0; l < RING; l++) rw[l] = ring + ((t - l) & (RING - 1)) * ROW;
    const int16_t *a = x + (size_t)t * NC;
    if (t == 0) load_row(first, a, NULL); else load_row(rw[0], a, a - NC);
    for (int k = 0; k < NK; k++) {
      if (t == 0) memcpy(e, first + k * ST + 8, 32);
      else SV(e, SUB16(LD(rw[0] + k * ST + 8), predict(T + k, rw, W + Wo[k], SET16(T->mean ? slotmean(rw, k / 2) : 0))));
      for (int i = 0; i < NB; i++) {
        uint16_t u = (uint16_t)e[i], z = (uint16_t)((uint16_t)(u << 1) ^ (uint16_t)-(u >> 15));
        lo[(size_t)t * NC + k * NB + i] = (uint8_t)z;
        hi[(size_t)t * NC + k * NB + i] = (uint8_t)(z >> 8);
      }
    }
  }
}
static inline void to_channels(const int16_t *X, int16_t *out) { /* X[k][16 lanes] to channel order */
  for (int l = 0; l < NB; l += 8) for (int k = 0; k < NK; k += 8) {
    H r[8], s[8];
    for (int i = 0; i < 8; i++) r[i] = HL(X + (k + i) * 16 + l);
    for (int i = 0; i < 4; i++) { s[2*i] = HLO(r[i], r[i+4]); s[2*i+1] = HHI(r[i], r[i+4]); }
    for (int i = 0; i < 4; i++) { r[2*i] = HLO(s[i], s[i+4]); r[2*i+1] = HHI(s[i], s[i+4]); }
    for (int i = 0; i < 4; i++) { s[2*i] = HLO(r[i], r[i+4]); s[2*i+1] = HHI(r[i], r[i+4]); }
    for (int i = 0; i < 8 && l + i < NB; i++) HS(out + (l + i) * NK + k, s[i]);
  }
}
/* lo and hi are readable for 16 bytes after their last value; hi is NULL when the plane is zero */
static void tile_inverse(const uint8_t *lo, const uint8_t *hi, int R, const Taps *T, const int16_t *W, const int *Wo, int16_t *out) {
  int16_t ring[RING * ROW] ALIGNED, X[NK * 16] ALIGNED;
  static const uint8_t zero[NC + 16];
  const V mask = LD(MASK);
  memset(ring, 0, sizeof ring);
  for (int t = 0; t < R; t++) {
    int16_t *rw[RING];
    for (int l = 0; l < RING; l++) rw[l] = ring + ((t - l) & (RING - 1)) * ROW;
    const uint8_t *L = lo + (size_t)t * NC, *Hi = hi ? hi + (size_t)t * NC : zero;
    if (t == 0) for (int k = 0; k < NK; k++) SV(X + k * 16, UNZ(L + k * NB, Hi + k * NB));
    else for (int s = 0; s < NS; s++) {
      V est = SET16(T->mean ? slotmean(rw, s) : 0);
      for (int k = 2 * s; k < 2 * s + 2; k++) {
        V d = AND16(ADD16(UNZ(L + k * NB, Hi + k * NB), predict(T + k, rw, W + Wo[k], est)), mask);
        SV(rw[0] + k * ST + 8, d);
        SV(X + k * 16, ADD16(LD(X + k * 16), d));
      }
    }
    to_channels(X, out + (size_t)t * NC);
  }
}

/* stream: rows (4 bytes), 5 bytes of Cfg, 1 byte NK, 2 weight planes, then for each tile its 2 planes. A plane is a
   4-byte length whose top 2 bits are its coding (0 zstd, 1 zero, 2 stored), and its data. */
static uint8_t *put(uint8_t *o, const uint8_t *p, size_t n, ZSTD_CCtx *cc) {
  size_t i = 0, c;
  uint32_t l;
  while (i < n && !p[i]) i++;
  if (i == n) { l = 1u << 30; c = 0; }
  else {
    c = ZSTD_compressCCtx(cc, o + 4, ZSTD_compressBound(n), p, n, 1);
    l = (uint32_t)c;
    if (ZSTD_isError(c) || c >= n) { memcpy(o + 4, p, n); c = n; l = 2u << 30 | (uint32_t)n; }
  }
  memcpy(o, &l, 4);
  return o + 4 + c;
}
static const uint8_t *get(const uint8_t *p, const uint8_t *end, uint8_t *dst, size_t n, ZSTD_DCtx *dc, int *zero) {
  uint32_t l;
  if (!p || end - p < 4) return NULL;
  memcpy(&l, p, 4);
  p += 4;
  size_t m = l & 0x3fffffff;
  *zero = l >> 30 == 1;
  if ((size_t)(end - p) < m) return NULL;
  if (*zero) memset(dst, 0, n);
  else if (l >> 30 == 2) { if (m != n) return NULL; memcpy(dst, p, n); }
  else if (ZSTD_decompressDCtx(dc, dst, n, p, m) != n) return NULL;
  return p + m;
}
int64_t xc_encode(const int16_t *x, int T, const Cfg *c, int sub, uint8_t *out) {
  Taps tp[NK];
  int Wo[NK], nw = xc_nweights(c);
  make_taps(c, tp);
  int16_t *w = malloc(2 * nw);
  xc_fit(x, T, c, sub, w);
  int16_t *W = lay_out(tp, w, Wo);
  ZSTD_CCtx *cc = ZSTD_createCCtx();
  uint8_t *o = out, *lo = malloc(2 * (size_t)BMAX * NC), *hi = lo + (size_t)BMAX * NC;
  memcpy(o, &T, 4);
  o[4] = c->own; o[5] = c->r0; o[6] = c->r1; o[7] = c->r2; o[8] = c->mean; o[9] = NK;
  o += 10;
  for (int i = 0; i < nw; i++) { lo[i] = (uint8_t)w[i]; hi[i] = (uint8_t)((uint16_t)w[i] >> 8); }
  o = put(o, lo, nw, cc);
  o = put(o, hi, nw, cc);
  int nt = (T + BMAX - 1) / BMAX, B = (T + nt - 1) / nt;
  for (int t0 = 0; t0 < T; t0 += B) {
    int R = T - t0 < B ? T - t0 : B;
    tile_forward(x + (size_t)t0 * NC, R, tp, W, Wo, lo, hi);
    o = put(o, lo, (size_t)R * NC, cc);
    o = put(o, hi, (size_t)R * NC, cc);
  }
  free(lo); free(w); free(W); ZSTD_freeCCtx(cc);
  return o - out;
}
/* Trusted input only: the header's rows and taps are not checked. */
int xc_decode(const uint8_t *in, int64_t n, int16_t *x) {
  static __thread ZSTD_DCtx *dc;
  static __thread uint8_t *lo, *hi;
  if (!dc) { dc = ZSTD_createDCtx(); lo = alloc64((size_t)BMAX * NC + 64); hi = alloc64((size_t)BMAX * NC + 64); }
  const uint8_t *p = in + 10, *end = in + n;
  int T, zero, Wo[NK];
  memcpy(&T, in, 4);
  Cfg c = {in[4], in[5], in[6], in[7], in[8]};
  if (in[9] != NK) return -4;
  Taps tp[NK];
  make_taps(&c, tp);
  int nw = xc_nweights(&c);
  p = get(p, end, lo, nw, dc, &zero);
  p = get(p, end, hi, nw, dc, &zero);
  if (!p) return -1;
  int16_t *w = malloc(2 * nw);
  for (int i = 0; i < nw; i++) w[i] = (int16_t)(lo[i] | hi[i] << 8);
  int16_t *W = lay_out(tp, w, Wo);
  free(w);
  int nt = (T + BMAX - 1) / BMAX, B = (T + nt - 1) / nt;
  for (int t0 = 0; t0 < T && p; t0 += B) {
    int R = T - t0 < B ? T - t0 : B, z0;
    p = get(p, end, lo, (size_t)R * NC, dc, &z0);
    p = get(p, end, hi, (size_t)R * NC, dc, &zero);
    if (p) tile_inverse(lo, zero ? NULL : hi, R, tp, W, Wo, x + (size_t)t0 * NC);
  }
  free(W);
  return p == end ? 0 : -2;
}
