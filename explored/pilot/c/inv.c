#include <stdint.h>
#include <stddef.h>
/* Undo zigzag + time difference on a channel-major (nch, nt) uint16 chunk and write the time-major (nt, nch)
   int16 result. Channels are processed in groups of 16 so writes to each output row are contiguous and the
   prefix sums of the 16 channels proceed in parallel lanes. */
void inv_delta_zigzag(const uint16_t *src, int16_t *dst, size_t nt, size_t nch) {
    for (size_t c0 = 0; c0 < nch; c0 += 16) {
        size_t w = nch - c0 < 16 ? nch - c0 : 16;
        int16_t acc[16] = {0};
        for (size_t t = 0; t < nt; ++t) {
            for (size_t k = 0; k < w; ++k) {
                uint16_t u = src[(c0 + k) * nt + t];
                acc[k] += (int16_t)((u >> 1) ^ -(u & 1));
                dst[t * nch + c0 + k] = acc[k];
            }
        }
    }
}
/* Plain transpose (nch, nt) -> (nt, nch), the cost pcodec's channel-major path also pays. */
void transpose16(const int16_t *src, int16_t *dst, size_t nt, size_t nch) {
    for (size_t c0 = 0; c0 < nch; c0 += 16)
        for (size_t t = 0; t < nt; ++t)
            for (size_t k = 0; k < 16 && c0 + k < nch; ++k)
                dst[t * nch + c0 + k] = src[(c0 + k) * nt + t];
}
