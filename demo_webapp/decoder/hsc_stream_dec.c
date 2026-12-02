/*
 * Streaming decoder for the demo: reads an HSC2 Golomb stream (A2 / A3) from stdin as it arrives and writes
 * every decoded image line to stdout as soon as it is complete (nx * nz uint16, little-endian, BIP).
 *
 *   hsc_stream_dec < stream > lines
 *
 * The prediction, quantizer, weight update and Golomb statistics are the verified code of
 * custom_coder/experiments/hsc_v2/hsc.c (included below); only the input differs: bits are read from a
 * growing buffer that is refilled from stdin, and segments are walked in order (each 32-line segment
 * starts at the next byte boundary with its warm-start block) instead of using the index at the end.
 * Writes "HSCDEC nx ny nz D abs" to stderr once the header is read.
 */
#include "../../custom_coder/experiments/hsc_v2/hsc.c"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#define READ _read
#else
#include <unistd.h>
#define READ read
#endif

typedef struct {
    uint8_t *d;
    size_t cap, len;
    uint64_t pos;          /* bit position */
    int eof;
    int underrun;          /* a read wanted bits that never came: the current line is incomplete */
} sr_t;

static int sr_fill(sr_t *r)
{
    if (r->eof) return 0;
    if (r->cap - r->len < (1u << 16)) {
        size_t cap = r->cap ? 2 * r->cap : (1u << 22);
        uint8_t *d = realloc(r->d, cap);
        if (!d) { r->eof = 1; return 0; }
        r->d = d;
        r->cap = cap;
    }
    int n = READ(0, r->d + r->len, (unsigned)(r->cap - r->len < (1u << 20) ? r->cap - r->len : (1u << 20)));
    if (n <= 0) { r->eof = 1; return 0; }
    r->len += (size_t)n;
    return 1;
}

static int sr_need_bytes(sr_t *r, size_t bytes)
{
    while (r->len < bytes)
        if (!sr_fill(r)) return 0;
    return 1;
}

static inline uint64_t sr_get(sr_t *r, int width)
{
    while (r->pos + (uint64_t)width > (uint64_t)r->len * 8)
        if (!sr_fill(r)) { r->underrun = 1; return 0; }
    uint64_t v = 0;
    for (int i = 0; i < width; i++, r->pos++)
        v = (v << 1) | ((r->d[r->pos >> 3] >> (7 - (r->pos & 7))) & 1u);
    return v;
}

int main(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    sr_t r = {0};
    char err[256] = "";
    hsc_params p;
    int nx, ny, nz;
    if (!sr_need_bytes(&r, HEADER_BYTES) || read_header(r.d, r.len, &p, &nx, &ny, &nz, err, sizeof err)) {
        fprintf(stderr, "ERR header: %s\n", err[0] ? err : "stream ended");
        return 1;
    }
    if (p.coder != HSC_GOLOMB || p.noise_c >= 0) {
        fprintf(stderr, "ERR only the Golomb coder with a fixed bound (A2 / A3) is supported\n");
        return 1;
    }
    fprintf(stderr, "HSCDEC %d %d %d %d %d\n", nx, ny, nz, p.D, p.abs_limit);
    fflush(stderr);
    core_t c;
    if (core_init(&c, &p, nx, ny, nz)) { fprintf(stderr, "ERR out of memory\n"); return 1; }
    uint16_t *line = malloc((size_t)nx * nz * sizeof *line);
    if (!line) { fprintf(stderr, "ERR out of memory\n"); return 1; }
    r.pos = (uint64_t)HEADER_BYTES * 8;
    const size_t warm_bytes = p.reset_warm ? (size_t)nz * p.P * 2 + (size_t)nz : 0;

    for (int y = 0; y < ny; y++) {
        if (p.reset_lines && y > 0 && y % p.reset_lines == 0) {
            size_t pos = (size_t)((r.pos + 7) >> 3);          /* the encoder byte-aligns every segment */
            if (!sr_need_bytes(&r, pos + warm_bytes)) break;
            pos = dec_segment_start(&c, pos, r.d, r.len, y);
            r.pos = (uint64_t)pos * 8;
        }
        for (int x = 0; x < nx; x++) {
            const int32_t *ref = ref_for(&c, x, y);
            int64_t t = (int64_t)y * nx + x;
            for (int z = 0; z < nz; z++) {
                const int k = golomb_k(&c, z);
                int uq = 0;
                while (uq < p.u_max && sr_get(&r, 1) == 0 && !r.underrun) uq++;
                uint64_t delta = uq < p.u_max ? (((uint64_t)uq << k) | sr_get(&r, k)) : sr_get(&r, p.D + 1);
                update_stats(&c, z, delta);
                int64_t q = (delta & 1) ? -(int64_t)((delta + 1) >> 1) : (int64_t)(delta >> 1);
                int64_t pred = predict(&c, ref, z);
                int64_t m = max_err(&c, pred);
                int64_t rec = iclip(pred + q * (2 * m + 1), c.smin, c.smax);
                c.cur[z] = (int32_t)rec;
                update_weights(&c, ref, z, t, rec - pred);
                line[(size_t)x * nz + z] = (uint16_t)rec;
            }
            if (x == 0) memcpy(c.first, c.cur, (size_t)nz * sizeof(int32_t));
            int32_t *tmp = c.last; c.last = c.cur; c.cur = tmp;
        }
        if (r.underrun) {                                   /* stream ended inside this line: drop it */
            fprintf(stderr, "END stream ended after %d complete lines\n", y);
            break;
        }
        fwrite(line, sizeof *line, (size_t)nx * nz, stdout);
        fflush(stdout);
    }
    core_free(&c);
    free(line);
    free(r.d);
    return 0;
}
