/* EXPERIMENT copy of ../../main.c with the v2 options: --coder golomb|range|hybrid|range2 --reset N --warm 0|1 --k-rule loco|ccsds --hybrid-k n */
/*
 * hsc compress   cube.npy out.hsc [--coder golomb|range] [--abs-err m | --noise c] [-P n] [--omega n]
 *                                  [--nu-min n] [--nu-max n] [--t-inc-log2 n] [--u-max n] [-D n] [--signed 0|1]
 * hsc decompress in.hsc out.npy
 *
 * Variants:  A = --coder golomb --abs-err m     B = --coder golomb --noise c
 *            C = --coder range  --abs-err m     B+C = --coder range --noise c
 * (no --abs-err / --noise = lossless)
 */
#include <time.h>

#include "hsc.h"
#include "npy_io.h"

static void file_sink(void *user, const uint8_t *data, size_t n) { fwrite(data, 1, n, (FILE *)user); }
static double now_s(void) { return (double)clock() / CLOCKS_PER_SEC; }

int main(int argc, char **argv)
{
    char err[256] = "";
    if (argc < 4) {
        fprintf(stderr, "usage: hsc compress in.npy out.hsc [options] | decompress in.hsc out.npy\n");
        return 2;
    }
    if (!strcmp(argv[1], "decompress")) {
        size_t len;
        uint8_t *data = read_file(argv[2], &len);
        if (!data) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
        hsc_params p;
        int nx, ny, nz;
        int32_t *cube;
        double t0 = now_s();
        int damaged = 0;
        if (hsc_decode(data, len, &p, &nx, &ny, &nz, &cube, &damaged, err, sizeof err)) { fprintf(stderr, "decode error: %s\n", err); return 1; }
        if (damaged) printf("hsc: %d damaged segment(s) skipped\n", damaged);
        double dt = now_s() - t0;
        if (npy_write(argv[3], cube, nx, ny, nz, p.is_signed, p.D)) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
        printf("hsc: decoded (%d, %d, %d) in %.2f s\n", nx, ny, nz, dt);
        free(cube);
        free(data);
        return 0;
    }
    if (strcmp(argv[1], "compress")) return 2;

    hsc_params p;
    hsc_params_default(&p);
    int signed_opt = -1;
    for (int i = 4; i + 1 < argc; i += 2) {
        const char *a = argv[i], *v = argv[i + 1];
        if (!strcmp(a, "--coder"))
            p.coder = !strcmp(v, "range") ? HSC_RANGE : !strcmp(v, "hybrid") ? HSC_HYBRID
                    : !strcmp(v, "range2") ? HSC_RANGE2 : HSC_GOLOMB;
        else if (!strcmp(a, "--reset")) p.reset_lines = atoi(v);
        else if (!strcmp(a, "--warm")) p.reset_warm = atoi(v);
        else if (!strcmp(a, "--k-rule")) p.k_rule = !strcmp(v, "ccsds");
        else if (!strcmp(a, "--hybrid-k")) p.hybrid_k = atoi(v);
        else if (!strcmp(a, "--update-every")) p.update_every = atoi(v);
        else if (!strcmp(a, "--k-line")) p.k_line = atoi(v);
        else if (!strcmp(a, "--abs-err")) p.abs_limit = atoi(v) > 0 ? atoi(v) : -1;
        else if (!strcmp(a, "--noise")) p.noise_c = atoi(v);
        else if (!strcmp(a, "-P")) p.P = atoi(v);
        else if (!strcmp(a, "--omega")) p.omega = atoi(v);
        else if (!strcmp(a, "--nu-min")) p.nu_min = atoi(v);
        else if (!strcmp(a, "--nu-max")) p.nu_max = atoi(v);
        else if (!strcmp(a, "--t-inc-log2")) p.t_inc_log2 = atoi(v);
        else if (!strcmp(a, "--u-max")) p.u_max = atoi(v);
        else if (!strcmp(a, "-D")) p.D = atoi(v);
        else if (!strcmp(a, "--signed")) signed_opt = atoi(v);
        else { fprintf(stderr, "unknown option %s\n", a); return 2; }
    }
    npy_cube in;
    if (npy_read(argv[2], &in)) return 1;
    p.is_signed = signed_opt >= 0 ? signed_opt : in.is_signed;
    if (p.D == 0) {
        p.D = 2;
        if (p.is_signed)
            while (in.lo < -((int64_t)1 << (p.D - 1)) || in.hi > ((int64_t)1 << (p.D - 1)) - 1) p.D++;
        else
            while (in.hi > ((int64_t)1 << p.D) - 1) p.D++;
    }
    if (hsc_params_check(&p, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }

    FILE *f = fopen(argv[3], "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    double t0 = now_s();
    hsc_enc *e = hsc_enc_create(&p, in.nx, in.ny, in.nz, file_sink, f);
    if (!e) { fprintf(stderr, "out of memory\n"); return 1; }
    for (int y = 0; y < in.ny; y++)
        if (hsc_enc_line(e, in.cube + (size_t)y * in.nx * in.nz)) { fprintf(stderr, "sample out of range for D=%d\n", p.D); return 1; }
    uint64_t bytes = hsc_enc_finish(e);
    double dt = now_s() - t0;
    hsc_enc_destroy(e);
    fclose(f);
    double n = (double)in.nx * in.ny * in.nz;
    printf("hsc: (%d, %d, %d) -> %llu bytes, %.3f bits/sample, %.2f s (%.1f M samples/s), state %lu B\n",
           in.nx, in.ny, in.nz, (unsigned long long)bytes, 8.0 * bytes / n, dt, dt > 0 ? n / dt / 1e6 : 0.0,
           (unsigned long)hsc_state_bytes(&p, in.nz));
    free(in.cube);
    return 0;
}
