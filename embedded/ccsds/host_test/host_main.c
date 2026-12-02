/*
 * Laptop build of the slim CCSDS encoder (main/ccsds_slim.c) for checking it against ccsds/c.
 *
 *   host_slim in.bip nx ny nz D signed out.bin seg_lines [--abs m] [--rel r] [-P n] [--mode full|reduced]
 *                                                        [--local-sum neighbor|column] [--impl 1|2|S<k>]
 * --impl 1: cs_line (default); 2: cs_line2 (two passes per pixel); S<k>: dual-core band split at band k
 *           (core B in a second thread).
 * in.bip: uint16 little-endian BIP (y, x, z).  Output: concatenation of independent CCSDS-123
 * images of seg_lines lines each.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include "../main/ccsds_slim.h"

static void sink(void *user, const uint8_t *d, size_t n) { fwrite(d, 1, n, (FILE *)user); }

static void *consumer(void *arg)
{
    cs_enc *e = arg;
    return (void *)(intptr_t)cs_split_consume(e, NULL, NULL);
}

int main(int argc, char **argv)
{
    if (argc < 9) {
        fprintf(stderr, "usage: host_slim in.bip nx ny nz D signed out.bin seg_lines [options]\n");
        return 2;
    }
    int nx = atoi(argv[2]), ny = atoi(argv[3]), nz = atoi(argv[4]);
    cs_params p;
    cs_params_default(&p);
    p.D = atoi(argv[5]);
    p.is_signed = atoi(argv[6]);
    int seg = atoi(argv[8]);
    const char *impl = "1";
    for (int i = 9; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--abs")) p.abs_limit = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--rel")) p.rel_limit = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-P")) p.P = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--mode")) p.reduced = !strcmp(argv[i + 1], "reduced");
        else if (!strcmp(argv[i], "--local-sum")) p.column = !strcmp(argv[i + 1], "column");
        else if (!strcmp(argv[i], "--impl")) impl = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    FILE *fi = fopen(argv[1], "rb");
    FILE *fo = fopen(argv[7], "wb");
    if (!fi || !fo) { fprintf(stderr, "cannot open files\n"); return 1; }
    uint16_t *line = malloc((size_t)nx * nz * 2);
    cs_enc *e = cs_create(nx, nz, p.P, sink, fo);
    char err[200];
    clock_t t0 = clock();
    uint64_t total = 0;
    const int split = impl[0] == 'S';
    pthread_t th;
    if (split) {
        if (cs_split_begin(e, atoi(impl + 1))) { fprintf(stderr, "split not available\n"); return 1; }
        pthread_create(&th, NULL, consumer, e);
    }
    for (int y0 = 0; y0 < ny; y0 += seg) {
        int n = ny - y0 < seg ? ny - y0 : seg;
        cs_params q = p;
        if (cs_params_resolve(&q, nx, n, nz, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
        if (split) { if (cs_split_image(e, &q, n)) { fprintf(stderr, "split image failed\n"); return 1; } }
        else cs_begin(e, &q, n);
        for (int y = 0; y < n; y++) {
            if (fread(line, 2, (size_t)nx * nz, fi) != (size_t)nx * nz) { fprintf(stderr, "short read\n"); return 1; }
            int bad = split ? cs_split_line(e, line) : impl[0] == '2' ? cs_line2(e, line) : cs_line(e, line);
            if (bad) { fprintf(stderr, "sample out of range\n"); return 1; }
        }
        if (!split) total += cs_end(e);
    }
    if (split) {
        cs_split_end(e);
        void *r;
        pthread_join(th, &r);
        if (r) { fprintf(stderr, "sample out of range (core B)\n"); return 1; }
        fflush(fo);
        total = (uint64_t)ftell(fo);
    }
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("slim: %llu bytes, %.3f bits/sample, %.2f s, state %lu B\n", (unsigned long long)total,
           8.0 * total / ((double)nx * ny * nz), dt, (unsigned long)cs_state_bytes(nx, nz, p.P));
    cs_destroy(e);
    fclose(fi);
    fclose(fo);
    return 0;
}
