// Compressed sizes of Sprintz on a uint16 array of nrows x ndims (row-major), compressed in independent blocks of
// block_rows rows: the delta and FIRE (xff) predictors, each alone and followed by Huff0. Huff0 takes at most
// 128 KiB, so longer outputs are coded in consecutive pieces of 127 KiB. Every block is decoded again and compared
// with the input. Prints: delta <bytes> delta_huf <bytes> xff <bytes> xff_huf <bytes>
// Usage: spz_cli <in.bin> <nrows> <ndims> <block_rows>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include "sprintz.h"
#include "zstd/lib/common/huf.h"

static void* zalloc(size_t n) { void* p = aligned_alloc(64, (n + 63) / 64 * 64); memset(p, 0, (n + 63) / 64 * 64); return p; }

// As lzbench_huff0_compress in dblalock/lzbench: a 4-byte original size, then Huff0's output, or the raw bytes
// with an 8-byte header if Huff0 judges them incompressible, or 9 bytes for a constant input.
static size_t huf_size(const char* in, size_t n, char* out, size_t outcap, char* back) {
    size_t ret = HUF_compress(out + 4, outcap - 4, in, n);
    if (HUF_isError(ret)) { fprintf(stderr, "HUF error %s\n", HUF_getErrorName(ret)); exit(3); }
    if (ret == 0 || ret == 9) return n + 8;
    if (ret == 1) return 9;
    size_t d = HUF_decompress(back, n, out + 4, ret);
    if (HUF_isError(d) || memcmp(back, in, n) != 0) { fprintf(stderr, "HUF round trip failed\n"); exit(4); }
    return ret + 4;
}

int main(int argc, char** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s in.bin nrows ndims block_rows\n", argv[0]); return 2; }
    size_t nrows = strtoul(argv[2], 0, 10), ndims = strtoul(argv[3], 0, 10), brows = strtoul(argv[4], 0, 10);
    size_t n = nrows * ndims;
    uint16_t* x = (uint16_t*)zalloc(n * 2);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(x, 2, n, f) != n) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    size_t cap = brows * ndims * 4 + 4096;
    int16_t* comp = (int16_t*)zalloc(cap);
    uint16_t* dec = (uint16_t*)zalloc(cap);
    char* huf = (char*)zalloc(cap);
    char* back = (char*)zalloc(cap);
    size_t tot[4] = {0, 0, 0, 0};
    for (int kind = 0; kind < 2; kind++) {
        for (size_t r0 = 0; r0 < nrows; r0 += brows) {
            size_t rows = nrows - r0 < brows ? nrows - r0 : brows;
            const uint16_t* src = x + r0 * ndims;
            memset(comp, 0, cap);
            int64_t m = kind == 0 ? sprintz_compress_delta_16b(src, rows * ndims, comp, ndims)
                                  : sprintz_compress_xff_16b(src, rows * ndims, comp, ndims);
            if (m <= 0) { fprintf(stderr, "compress failed\n"); return 3; }
            memset(dec, 0, cap);
            int64_t k = kind == 0 ? sprintz_decompress_delta_16b(comp, dec) : sprintz_decompress_xff_16b(comp, dec);
            if ((size_t)k != rows * ndims || memcmp(dec, src, rows * ndims * 2) != 0) {
                fprintf(stderr, "round trip failed: kind %d block at row %zu (%lld of %zu)\n", kind, r0, (long long)k, rows * ndims);
                return 4;
            }
            size_t bytes = (size_t)m * 2;
            tot[2 * kind] += bytes;
            // the + 1 follows lzbench's wrappers (an off-by-one workaround noted there)
            for (size_t o = 0; o < bytes + 1; o += 127 * 1024) {
                size_t len = bytes + 1 - o < 127 * 1024 ? bytes + 1 - o : 127 * 1024;
                tot[2 * kind + 1] += huf_size((const char*)comp + o, len, huf, cap, back);
            }
        }
    }
    printf("delta %zu delta_huf %zu xff %zu xff_huf %zu\n", tot[0], tot[1], tot[2], tot[3]);
    return 0;
}
