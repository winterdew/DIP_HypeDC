/*
 * Laptop build of main/hsc_esp.c for checking it against custom_coder/experiments/hsc_v2 (hsc2.exe).
 *
 *   host_hsc in.bip nx ny nz D signed out.bin variant [--abs m] [--reset N] [--warm 0|1] [-P n]
 *   variant: C (range coder, LOCO-I k), C2 (range coder, length relative to k) or A2 (Golomb, CCSDS k)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include "../main/hsc_esp.h"

static void sink(void *user, const uint8_t *d, size_t n) { fwrite(d, 1, n, (FILE *)user); }

static void *consumer(void *arg) { hsc_dual_consume((hsc_enc *)arg, NULL, NULL); return NULL; }
static void *consumer_split(void *arg) { hsc_split_consume((hsc_enc *)arg, NULL, NULL); return NULL; }

int main(int argc, char **argv)
{
    if (argc < 9) {
        fprintf(stderr, "usage: host_hsc in.bip nx ny nz D signed out.bin C|C2|A2 [options]\n");
        return 2;
    }
    int nx = atoi(argv[2]), ny = atoi(argv[3]), nz = atoi(argv[4]);
    hsc_params p;
    int dual = 0, split_k = 0;
    hsc_params_default(&p);
    p.D = atoi(argv[5]);
    p.is_signed = atoi(argv[6]);
    if (!strcmp(argv[8], "C")) { p.coder = HSC_RANGE; p.k_rule = 0; }
    else if (!strcmp(argv[8], "C2")) { p.coder = HSC_RANGE2; p.k_rule = 0; }
    else if (!strcmp(argv[8], "A2")) { p.coder = HSC_GOLOMB; p.k_rule = 1; }
    else if (!strcmp(argv[8], "A3")) { p.coder = HSC_GOLOMB; p.k_rule = 1; p.impl3 = 1; }
    else if (!strcmp(argv[8], "A3D")) { p.coder = HSC_GOLOMB; p.k_rule = 1; p.impl3 = 1; dual = 1; }
    else if (!strncmp(argv[8], "A3S", 3)) { p.coder = HSC_GOLOMB; p.k_rule = 1; p.impl3 = 1; dual = 2; split_k = atoi(argv[8] + 3); }
    else if (!strncmp(argv[8], "C3S", 3)) { p.coder = HSC_RANGE2; p.k_rule = 0; p.impl3 = 1; dual = 2; split_k = atoi(argv[8] + 3); }
    else if (!strcmp(argv[8], "C3")) { p.coder = HSC_RANGE2; p.k_rule = 0; p.impl3 = 1; }
    else { fprintf(stderr, "variant must be C, C2 or A2\n"); return 2; }
    for (int i = 9; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--abs")) p.abs_limit = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--reset")) p.reset_lines = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--warm")) p.reset_warm = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-P")) p.P = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    FILE *fi = fopen(argv[1], "rb"), *fo = fopen(argv[7], "wb");
    if (!fi || !fo) { fprintf(stderr, "cannot open files\n"); return 1; }
    uint16_t *line = malloc((size_t)nx * nz * 2);
    hsc_enc *e = hsc_create(&p, nx, ny, nz, sink, fo);
    if (!e) { fprintf(stderr, "bad parameters\n"); return 1; }
    clock_t t0 = clock();
    pthread_t th;
    uint16_t *all = NULL;
    if (dual == 1) {
        if (hsc_dual_begin(e)) { fprintf(stderr, "dual pipeline not supported for these parameters\n"); return 1; }
        pthread_create(&th, NULL, consumer, e);
    } else if (dual == 2) {
        /* core B reads input lines after core A has moved on: keep the whole cube in memory */
        all = malloc((size_t)nx * ny * nz * 2);
        if (fread(all, 2, (size_t)nx * ny * nz, fi) != (size_t)nx * ny * nz) { fprintf(stderr, "short read\n"); return 1; }
        if (hsc_split_begin(e, split_k)) { fprintf(stderr, "split pipeline not supported (k = %d)\n", split_k); return 1; }
        pthread_create(&th, NULL, consumer_split, e);
    }
    for (int y = 0; y < ny; y++) {
        int bad;
        if (dual == 2) {
            bad = hsc_split_line(e, all + (size_t)y * nx * nz);
        } else {
            if (fread(line, 2, (size_t)nx * nz, fi) != (size_t)nx * nz) { fprintf(stderr, "short read\n"); return 1; }
            bad = dual ? hsc_dual_line(e, line) : hsc_line(e, line);
        }
        if (bad) { fprintf(stderr, "sample out of range\n"); return 1; }
    }
    if (dual) {
        hsc_dual_end(e);
        pthread_join(th, NULL);
    }
    uint64_t total = hsc_finish(e);
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("hsc_esp: %llu bytes, %.3f bits/sample, %.2f s\n", (unsigned long long)total,
           8.0 * total / ((double)nx * ny * nz), dt);
    hsc_destroy(e);
    fclose(fi);
    fclose(fo);
    return 0;
}
