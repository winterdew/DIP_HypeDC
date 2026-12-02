/* .npy reading/writing and file helpers (copied from ccsds/c/main.c). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ file helpers */
static inline uint8_t *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(n > 0 ? (size_t)n : 1);
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *len = (size_t)n;
    return buf;
}

/* ------------------------------------------------------------------ .npy reader */
typedef struct {
    int nx, ny, nz;
    int is_signed;
    int64_t lo, hi;
    int32_t *cube;   /* (Y, X, Z) = BIP: cube[(y * nx + x) * nz + z] */
} npy_cube;

static inline int npy_read(const char *path, npy_cube *out)
{
    size_t len;
    uint8_t *buf = read_file(path, &len);
    if (!buf) { fprintf(stderr, "cannot read %s\n", path); return -1; }
    if (len < 10 || memcmp(buf, "\x93NUMPY", 6) != 0) { fprintf(stderr, "%s: not a .npy file\n", path); free(buf); return -1; }
    int major = buf[6];
    size_t hlen, hoff;
    if (major == 1) { hlen = buf[8] | (buf[9] << 8); hoff = 10; }
    else { hlen = buf[8] | (buf[9] << 8) | ((size_t)buf[10] << 16) | ((size_t)buf[11] << 24); hoff = 12; }
    char *hdr = malloc(hlen + 1);
    memcpy(hdr, buf + hoff, hlen);
    hdr[hlen] = 0;

    char *d = strstr(hdr, "'descr'");
    char *fo = strstr(hdr, "'fortran_order'");
    char *sh = strstr(hdr, "'shape'");
    if (!d || !fo || !sh) { fprintf(stderr, "%s: bad .npy header\n", path); free(hdr); free(buf); return -1; }
    d = strchr(d + 7, '\'');
    char order = d[1], kind = d[2];
    int size = atoi(d + 3);
    const char *fv = strchr(fo + 15, ':');
    if (fv) { fv++; while (*fv == ' ') fv++; }
    int fortran = fv && strncmp(fv, "True", 4) == 0;
    long dims[3];
    char *q = strchr(sh, '(');
    int nd = 0;
    while (q && nd < 3) {
        q++;
        while (*q == ' ') q++;
        if (*q == ')') break;
        dims[nd++] = strtol(q, &q, 10);
        q = strchr(q, *q == ')' ? ')' : ',');
        if (q && *q == ')') break;
    }
    free(hdr);
    if (nd != 3) { fprintf(stderr, "%s: expected a 3-D array (X, Y, B)\n", path); free(buf); return -1; }
    if ((kind != 'u' && kind != 'i') || (size != 1 && size != 2 && size != 4 && size != 8)) {
        fprintf(stderr, "%s: integer samples required\n", path); free(buf); return -1;
    }
    int big = (order == '>');
    int nx = (int)dims[0], ny = (int)dims[1], nz = (int)dims[2];
    size_t n = (size_t)nx * ny * nz;
    const uint8_t *data = buf + hoff + hlen;
    if (hoff + hlen + n * size > len) { fprintf(stderr, "%s: truncated\n", path); free(buf); return -1; }

    int32_t *cube = malloc(n * sizeof *cube);
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (int x = 0; x < nx; x++)
        for (int y = 0; y < ny; y++)
            for (int z = 0; z < nz; z++) {
                size_t src = fortran ? ((size_t)z * ny + y) * nx + x : ((size_t)x * ny + y) * nz + z;
                const uint8_t *e = data + src * size;
                uint64_t u = 0;
                for (int b = 0; b < size; b++) u |= (uint64_t)e[big ? size - 1 - b : b] << (8 * b);
                int64_t v;
                if (kind == 'i' && size < 8 && (u >> (8 * size - 1)) & 1) v = (int64_t)(u | (~UINT64_C(0) << (8 * size)));
                else v = (int64_t)u;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                if (v < INT32_MIN || v > INT32_MAX) { fprintf(stderr, "%s: sample out of range\n", path); free(cube); free(buf); return -1; }
                cube[((size_t)y * nx + x) * nz + z] = (int32_t)v;
            }
    free(buf);
    out->nx = nx; out->ny = ny; out->nz = nz;
    out->is_signed = kind == 'i';
    out->lo = lo; out->hi = hi;
    out->cube = cube;
    return 0;
}

/* .npy writer: dtype chosen like ccsds123.cpu.decompress (int8/int16 or uint8/uint16) */
static inline int npy_write(const char *path, const int32_t *cube, int nx, int ny, int nz, int is_signed, int D)
{
    int size = D <= 8 ? 1 : 2;
    char descr[8];
    snprintf(descr, sizeof descr, "%c%c%d", size == 1 ? '|' : '<', is_signed ? 'i' : 'u', size);
    char dict[256];
    int dl = snprintf(dict, sizeof dict, "{'descr': '%s', 'fortran_order': False, 'shape': (%d, %d, %d), }",
                      descr, nx, ny, nz);
    int total = 10 + dl + 1;
    int pad = (64 - total % 64) % 64;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint8_t pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
    int hlen = dl + pad + 1;
    pre[8] = (uint8_t)(hlen & 0xff);
    pre[9] = (uint8_t)(hlen >> 8);
    fwrite(pre, 1, 10, f);
    fwrite(dict, 1, (size_t)dl, f);
    for (int i = 0; i < pad; i++) fputc(' ', f);
    fputc('\n', f);
    for (int x = 0; x < nx; x++)
        for (int y = 0; y < ny; y++)
            for (int z = 0; z < nz; z++) {
                int32_t v = cube[((size_t)y * nx + x) * nz + z];
                uint8_t b[2] = {(uint8_t)(v & 0xff), (uint8_t)((v >> 8) & 0xff)};
                fwrite(b, 1, (size_t)size, f);
            }
    fclose(f);
    return 0;
}

