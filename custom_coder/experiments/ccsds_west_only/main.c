/*
 * Command-line front end, same interface as `python -m ccsds123`:
 *
 *   ccsds123 compress   cube.npy cube.c123 [options]
 *   ccsds123 decompress cube.c123 cube_out.npy
 *
 * Input: .npy integer array of shape (X, Y, B) (X = width, Y = height, B = bands), C or Fortran order.
 * Options (defaults as in Python): -D n  --signed 0|1  -P n  --mode full|reduced
 *   --local-sum neighbor|column  -R n  --omega n  --nu-min n  --nu-max n  --t-inc-log2 n
 *   --gamma0 n  --gamma-star n  -K n  --u-max n  --order BI|BSQ  -M n  --out-word n
 *   --user-data n  --abs-err m  --rel-err r      (--abs-err 0 / --rel-err 0 mean "not used", like Python)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ccsds123.h"

/* ------------------------------------------------------------------ file helpers */
static uint8_t *read_file(const char *path, size_t *len)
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

static int npy_read(const char *path, npy_cube *out)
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
static int npy_write(const char *path, const int32_t *cube, int nx, int ny, int nz, int is_signed, int D)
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

/* ------------------------------------------------------------------ main */
static void file_sink(void *user, const uint8_t *data, size_t n) { fwrite(data, 1, n, (FILE *)user); }

static double now_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

static int usage(void)
{
    fprintf(stderr, "usage: ccsds123 compress in.npy out.c123 [options] | decompress in.c123 out.npy\n");
    return 2;
}

int main(int argc, char **argv)
{
    if (argc < 4) return usage();
    char err[256] = "";

    if (strcmp(argv[1], "decompress") == 0) {
        size_t len;
        uint8_t *data = read_file(argv[2], &len);
        if (!data) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
        ccsds_params p;
        int nx, ny, nz;
        int32_t *cube;
        double t0 = now_s();
        int west_only = argc > 4 && !strcmp(argv[4], "--west-only");
        if (ccsds_decode(data, len, &p, &nx, &ny, &nz, &cube, west_only, err, sizeof err)) {
            fprintf(stderr, "decode error: %s\n", err);
            return 1;
        }
        double dt = now_s() - t0;
        free(data);
        if (npy_write(argv[3], cube, nx, ny, nz, p.is_signed, p.D)) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
        printf("c: decoded (%d, %d, %d) in %.2f s\n", nx, ny, nz, dt);
        free(cube);
        return 0;
    }
    if (strcmp(argv[1], "compress") != 0) return usage();

    ccsds_params p;
    ccsds_params_default(&p);
    int signed_opt = -1;
    for (int i = 4; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--west-only")) { p.west_only = 1; continue; }
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "missing value for %s\n", a); return 2; }
        i++;
        if (!strcmp(a, "-D") || !strcmp(a, "--dynamic-range")) p.D = atoi(v);
        else if (!strcmp(a, "--signed")) signed_opt = atoi(v);
        else if (!strcmp(a, "-P")) p.P = atoi(v);
        else if (!strcmp(a, "--mode")) p.reduced = !strcmp(v, "reduced");
        else if (!strcmp(a, "--local-sum")) p.column = !strcmp(v, "column");
        else if (!strcmp(a, "-R")) p.R = atoi(v);
        else if (!strcmp(a, "--omega")) p.omega = atoi(v);
        else if (!strcmp(a, "--nu-min")) p.nu_min = atoi(v);
        else if (!strcmp(a, "--nu-max")) p.nu_max = atoi(v);
        else if (!strcmp(a, "--t-inc-log2")) p.t_inc_log2 = atoi(v);
        else if (!strcmp(a, "--gamma0")) p.gamma0 = atoi(v);
        else if (!strcmp(a, "--gamma-star")) p.gamma_star = atoi(v);
        else if (!strcmp(a, "-K")) p.K = atoi(v);
        else if (!strcmp(a, "--u-max")) p.u_max = atoi(v);
        else if (!strcmp(a, "--order")) p.bsq = !strcmp(v, "BSQ");
        else if (!strcmp(a, "-M")) p.M = atoi(v);
        else if (!strcmp(a, "--out-word")) p.out_word = atoi(v);
        else if (!strcmp(a, "--user-data")) p.user_data = atoi(v);
        else if (!strcmp(a, "--abs-err")) p.abs_limit = atoi(v) > 0 ? atoi(v) : -1;
        else if (!strcmp(a, "--rel-err")) p.rel_limit = atoi(v) > 0 ? atoi(v) : -1;
        else { fprintf(stderr, "unknown option %s\n", a); return 2; }
    }

    npy_cube in;
    if (npy_read(argv[2], &in)) return 1;
    /* derive signedness and D exactly like ccsds123.common.prepare */
    p.is_signed = signed_opt >= 0 ? signed_opt : in.is_signed;
    if (!p.is_signed && in.lo < 0) { fprintf(stderr, "negative samples but signed=False\n"); return 1; }
    if (p.D == 0) {
        p.D = 2;
        if (p.is_signed)
            while (in.lo < -((int64_t)1 << (p.D - 1)) || in.hi > ((int64_t)1 << (p.D - 1)) - 1) p.D++;
        else
            while (in.hi > ((int64_t)1 << p.D) - 1) p.D++;
    }
    if (ccsds_params_resolve(&p, in.nx, in.ny, in.nz, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }

    FILE *f = fopen(argv[3], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    double t0 = now_s();
    ccsds_enc *e = ccsds_enc_create(&p, in.nx, in.ny, in.nz, file_sink, f);
    if (!e) { fprintf(stderr, "out of memory\n"); return 1; }
    int bad = 0;
    if (p.bsq) bad = ccsds_enc_bsq(e, in.cube);
    else
        for (int y = 0; y < in.ny && !bad; y++)
            bad = ccsds_enc_line(e, in.cube + (size_t)y * in.nx * in.nz);
    if (bad) { fprintf(stderr, "samples do not fit in D=%d bits\n", p.D); return 1; }
    uint64_t bytes = ccsds_enc_finish(e);
    double dt = now_s() - t0;
    ccsds_enc_destroy(e);
    fclose(f);

    double n = (double)in.nx * in.ny * in.nz;
    printf("c: (%d, %d, %d) -> %llu bytes, %.3f bits/sample, %.2f s (%.1f M samples/s)\n",
           in.nx, in.ny, in.nz, (unsigned long long)bytes, 8.0 * bytes / n, dt, dt > 0 ? n / dt / 1e6 : 0.0);
    free(in.cube);
    return 0;
}
