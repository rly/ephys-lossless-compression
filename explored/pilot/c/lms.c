/* Sign-sign LMS stage on each channel's residual stream (channel-major (C, T) int64), integer and causal:
   pred = (w . e[t-1..t-n] + 2^(sh-1)) >> sh; out[t] = e[t] - pred; w_k += mu * sign(out[t]) * sign(e[t-1-k]).
   Weights start at 0 for every chunk. */
#include <stdint.h>
static inline int64_t sgn(int64_t v) { return (v > 0) - (v < 0); }
void lms_forward(const int64_t *e, int64_t *out, int32_t C, int64_t T, int32_t n, int32_t sh, int32_t mu) {
  int64_t w[64];
  for (int32_t c = 0; c < C; ++c) {
    const int64_t *x = e + (int64_t) c * T;
    int64_t *y = out + (int64_t) c * T;
    for (int k = 0; k < n; ++k) w[k] = 0;
    for (int64_t t = 0; t < T; ++t) {
      int64_t acc = 0;
      for (int k = 0; k < n; ++k) if (t - 1 - k >= 0) acc += w[k] * x[t - 1 - k];
      int64_t p = (acc + (1LL << (sh - 1))) >> sh;
      y[t] = x[t] - p;
      int64_t s = sgn(y[t]);
      if (s) for (int k = 0; k < n; ++k) if (t - 1 - k >= 0) w[k] += mu * s * sgn(x[t - 1 - k]);
    }
  }
}
