/*
 * Link test firmware (embedded/link_tests): the HSC benchmark of embedded/custom_coder plus Wi-Fi / USB / UART
 * streaming. Used for results/wifi_test and results/wired_test (tools: embedded/tools/wifi_stream_test.py,
 * wired_stream_test.py). Snapshot of the demo firmware before it was reduced to the USB-only demo (embedded/demo).
 *
 *   wifi <ssid> <password>   join the network (credentials kept in NVS, reused after a reset);
 *                            replies "WIFI ip=<a.b.c.d> port=5000" or "ERR ..."; then "END"
 *   net                      Wi-Fi / client status
 * A TCP server on port 5000 accepts one client (the laptop).  While a client is connected, every
 * run also streams its compressed output to it (in addition to the CRC check), and the SUM output
 * reports the network statistics and the CPU time of every task (Wi-Fi, lwIP, sender, encoder).
 *
 * Benchmark part (unchanged from embedded/custom_coder):
 *
 * Reads a raw BIP cube (uint16 LE, lines of nx*nz samples) from the SD card (SDMMC 1-bit, 40 MHz,
 * FAT32), compresses it with HSC on core 1 with warm segment resets every `seg` lines, and
 * verifies the output by CRC32 per 64 KB block: the laptop computes the same CRCs with hsc2.exe.
 *
 * Paced mode: line y "arrives" at y * 1/22 s, as from HYPSO-1 at 22 fps; the compressor may not
 * start a line before it arrives.  Unpaced: lines are compressed as soon as they are read.
 *
 * Wiring (as sd_bench): CS/DAT3 GPIO10 (driven high), CMD GPIO11, CLK GPIO12, DAT0 GPIO13.
 * Console UART0 at 115200 baud.  Commands (one line):
 *   run <C|C2|A2|C3|A3|A3D1|A3D0> <file>
 *       A3D1: A3 on two cores, pass 1 (prediction) on core 1, pass 2 (entropy coding) on core 0 with the SD reader
 *       A3D0: A3 on two cores, pass 1 on core 0 with the SD reader, pass 2 on core 1
 *       A3S<k>: A3 band-split on two cores: core 1 = pass 1 for bands 0..k-1, core 0 = pass 1 for
 *               bands k..nz-1 + pass 2 + SD reader (e.g. A3S72)
 *       C3S<k>: the same band split for C3 (range coder in pass 2 on core 0)
 *       (A3D* / A3S* output is the same bitstream as A2 / A3; C3S* the same as C2 / C3)
 *   <nx> <ny> <nz> <D> <signed> <seg> <paced 0|1> <abs|-1> <rel (ignored)> <P> <fps>
 *   ls
 *   sec <n>         dump raw sector n (diagnostics)
 * After a run it prints SUM, LINE and CRC records and "END".
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>

#include "driver/gpio.h"
#include "driver/sdmmc_host.h"
#include "driver/uart.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "diskio_impl.h"
#include "ff.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdmmc_cmd.h"

#include "hsc_esp.h"
#include "net.h"
#include "wired.h"
#include "driver/uart_vfs.h"

static int link_usb = 1, link_uart = 0;      /* wired output links used by runs (links command); demo: USB only */
static int demo_mode;                        /* run started by the demo command: statistics + start/end frames */
static int quiet;                            /* no LINE / CRC dump on the UART after the run */
static char demo_capture[24];
static volatile int lines_read, lines_done_n;
static hsc_enc *cur_enc;
static volatile int stats_run;
static volatile int abort_run;              /* set by the UART watcher on "stop" during a demo run */
static volatile int watch_run;
static TaskHandle_t watch_handle;
static TaskHandle_t stats_handle;

#define DEMO_PORT 5000

/* CPU time (FreeRTOS run-time counter, us) of each worker task, recorded just before it exits */
static uint64_t rt_reader_us, rt_compress_us, rt_consume_us;
static uint64_t my_runtime_us(void)
{
    TaskStatus_t st;
    vTaskGetInfo(NULL, &st, pdFALSE, eRunning);
    return st.ulRunTimeCounter;
}

#ifdef HSC_PROFILE
extern uint64_t hsc_prof[3];
#endif

#define PIN_D3  GPIO_NUM_10
#define PIN_CMD GPIO_NUM_11
#define PIN_CLK GPIO_NUM_12
#define PIN_D0  GPIO_NUM_13
#define MOUNT "/sd"
#define NBUF 8                 /* input lines buffered in PSRAM */
#define CRC_BLOCK 65536

static sdmmc_card_t *card;

/* ------------------------------------------------------------------ run state */
typedef struct {
    char variant[8];
    char file[64];
    int nx, ny, nz, D, is_signed, seg, paced, abs_limit, rel_limit, P, fps;
} run_cfg;

typedef struct {
    uint32_t cycles;       /* compute cycles for the line */
    uint32_t done_us;      /* finish time relative to t0 */
    int32_t input_late_us; /* > 0: the line was not yet read from SD when it "arrived" */
    uint32_t bytes;        /* output bytes so far */
} line_rec;

static run_cfg cfg;
static uint16_t *bufs[NBUF];
#ifdef HSC_STAGE
static uint16_t *stage;          /* experiment: copy each line to internal RAM before encoding */
static uint64_t copy_cycles;
#endif
static QueueHandle_t q_full, q_free;
static int64_t t0_us;
static int64_t line_period_us;
static line_rec *recs;
static uint32_t *crcs;
static int ncrc;
static uint32_t cur_crc, cur_fill;
static uint64_t out_total;
static int64_t read_busy_us;
static volatile int reader_err;
static TaskHandle_t main_task;
static int dual_mode;                 /* 0: single core; 1: A3D1; 2: A3D0; 3: A3S<k> */
static int *line_slot;                /* A3S: input buffer of each line, released by core B */
static uint64_t prod_elapsed, cons_elapsed;

static void crc_sink(void *user, const uint8_t *d, size_t n)
{
    out_total += n;
    net_stream_write(d, n);
    wired_stream_write(d, n);
    while (n) {
        size_t take = CRC_BLOCK - cur_fill < n ? CRC_BLOCK - cur_fill : n;
        cur_crc = esp_rom_crc32_le(cur_crc, d, take);
        cur_fill += take; d += take; n -= take;
        if (cur_fill == CRC_BLOCK) { crcs[ncrc++] = cur_crc; cur_crc = 0; cur_fill = 0; }
    }
}

typedef struct { int y; int slot; int64_t ready_us; } msg_t;

static void reader_task(void *arg)
{
    char path[96];
    snprintf(path, sizeof path, MOUNT "/hsi/%s", cfg.file);
    FILE *f = fopen(path, "rb");
    if (!f) { reader_err = 1; xTaskNotifyGive(main_task); vTaskDelete(NULL); return; }
    setvbuf(f, NULL, _IONBF, 0);
    size_t line_bytes = (size_t)cfg.nx * cfg.nz * 2;
    for (int y = 0; y < cfg.ny; y++) {
        int slot;
        while (!abort_run && xQueueReceive(q_free, &slot, pdMS_TO_TICKS(50)) != pdTRUE) { }
        if (abort_run) {                                  /* stop: wake the encoder task and finish */
            msg_t stop = {-1, -1, 0};
            xQueueSend(q_full, &stop, 0);
            break;
        }
        int64_t a = esp_timer_get_time();
        size_t got = fread(bufs[slot], 1, line_bytes, f);
        int64_t b = esp_timer_get_time();
        read_busy_us += b - a;
        if (got != line_bytes) { reader_err = 2; break; }
        msg_t m = {y, slot, b - t0_us};
        xQueueSend(q_full, &m, portMAX_DELAY);
        lines_read = y + 1;
    }
    fclose(f);
    rt_reader_us = my_runtime_us();
    xTaskNotifyGive(main_task);
    vTaskDelete(NULL);
}

static void compress_task(void *arg)
{
    hsc_enc *enc = (hsc_enc *)arg;
    for (int y = 0; y < cfg.ny; y++) {
        msg_t m;
        xQueueReceive(q_full, &m, portMAX_DELAY);
        if (m.y < 0 || abort_run) break;                  /* stopped: end the stream at this line */
        int64_t arrive = cfg.paced ? (int64_t)y * line_period_us : m.ready_us;
        if (cfg.paced) {
            while (esp_timer_get_time() - t0_us < arrive && !abort_run) {
                int64_t wait = arrive - (esp_timer_get_time() - t0_us);
                if (wait > 2000) vTaskDelay(pdMS_TO_TICKS(wait / 1000 - 1 < 20 ? wait / 1000 - 1 : 20));
            }
            if (abort_run) break;
        }
#ifdef HSC_STAGE
        uint32_t s0 = esp_cpu_get_cycle_count();
        memcpy(stage, bufs[m.slot], (size_t)cfg.nx * cfg.nz * 2);
        copy_cycles += esp_cpu_get_cycle_count() - s0;
        const uint16_t *in = stage;
#else
        const uint16_t *in = bufs[m.slot];
#endif
        uint32_t c0 = esp_cpu_get_cycle_count();
        if (dual_mode == 3) line_slot[y] = m.slot;
        int bad = dual_mode == 3 ? hsc_split_line(enc, in) : dual_mode ? hsc_dual_line(enc, in) : hsc_line(enc, in);
        uint32_t c1 = esp_cpu_get_cycle_count();
        if (bad) printf("ERR sample out of range at line %d\n", y);
        recs[y].cycles = c1 - c0;
        prod_elapsed += c1 - c0;
        if (!dual_mode) recs[y].done_us = (uint32_t)(esp_timer_get_time() - t0_us);   /* dual: set by the consumer */
        recs[y].input_late_us = cfg.paced ? (int32_t)(m.ready_us - arrive) : 0;
        if (!dual_mode) recs[y].bytes = (uint32_t)out_total;
        if (dual_mode != 3) xQueueSend(q_free, &m.slot, portMAX_DELAY);   /* A3S: core B releases it */
    }
    if (dual_mode) {                       /* the consumer finishes the stream */
        hsc_dual_end(enc);
        rt_compress_us = my_runtime_us();
        xTaskNotifyGive(main_task);
        vTaskDelete(NULL);
        return;
    }
    hsc_finish(enc);
    if (cur_fill) crcs[ncrc++] = cur_crc;          /* last partial block */
    rt_compress_us = my_runtime_us();
    xTaskNotifyGive(main_task);
    vTaskDelete(NULL);
}

static void line_done(int y, uint64_t bytes, void *user)
{
    recs[y].done_us = (uint32_t)(esp_timer_get_time() - t0_us);
    recs[y].bytes = (uint32_t)bytes;
    lines_done_n = y + 1;
    if (dual_mode == 3) xQueueSend(q_free, &line_slot[y], portMAX_DELAY);   /* core B is done with the line */
}

static void consume_task(void *arg)
{
    hsc_enc *enc = (hsc_enc *)arg;
    const int64_t u0 = esp_timer_get_time();       /* cycle counter would wrap after 17.9 s */
    if (dual_mode == 3) hsc_split_consume(enc, line_done, NULL);
    else hsc_dual_consume(enc, line_done, NULL);
    hsc_finish(enc);
    cons_elapsed = (uint64_t)(esp_timer_get_time() - u0) * CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ;
    rt_consume_us = my_runtime_us();
    if (cur_fill) crcs[ncrc++] = cur_crc;          /* last partial block */
    xTaskNotifyGive(main_task);
    vTaskDelete(NULL);
}

#define MAX_TASKS 40
static TaskStatus_t ts0[MAX_TASKS];
static UBaseType_t nts0;

static void tasks_snapshot(void) { nts0 = uxTaskGetSystemState(ts0, MAX_TASKS, NULL); }

/* CPU time of every task during the run, cycles per sample (tasks created for the run: whole life) */
static void tasks_print(double samples, double cpu_hz)
{
    static TaskStatus_t ts1[MAX_TASKS];
    UBaseType_t n = uxTaskGetSystemState(ts1, MAX_TASKS, NULL);
    printf("SUM tasks");
    for (UBaseType_t i = 0; i < n; i++) {
        uint64_t c = ts1[i].ulRunTimeCounter;
        for (UBaseType_t j = 0; j < nts0; j++)
            if (ts0[j].xHandle == ts1[i].xHandle) { c -= ts0[j].ulRunTimeCounter; break; }
        if (c) printf(" task_%s_cps=%.2f", ts1[i].pcTaskName, c * (cpu_hz / 1e6) / samples);
    }
    printf("\n");
}

/* ------------------------------------------------------------------ live statistics (demo) */
static uint64_t task_us(const TaskStatus_t *a, UBaseType_t n, TaskHandle_t h)
{
    for (UBaseType_t i = 0; i < n; i++)
        if (a[i].xHandle == h) return a[i].ulRunTimeCounter;
    return 0;
}

/* every 0.5 s: progress, real-time status, compression, CPU per core and per task, memory -> USB frame */
static void stats_task(void *arg)
{
    static TaskStatus_t a[MAX_TASKS], b[MAX_TASKS];
    static char msg[1500];
    const double mhz = CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, spl = (double)cfg.nx * cfg.nz;
    UBaseType_t na = uxTaskGetSystemState(a, MAX_TASKS, NULL);
    int64_t ta = esp_timer_get_time();
    uint64_t wp_a = 0, wc_a = 0, out_a = 0, usb_a = 0;
    int done_a = 0, late = 0, checked = 0, max_backlog = 0;
    while (stats_run) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(500));
        const int64_t tb = esp_timer_get_time();
        const UBaseType_t nb = uxTaskGetSystemState(b, MAX_TASKS, NULL);
        const double dt = (double)(tb - ta);                       /* us */
        const int done = lines_done_n;
        for (; checked < done; checked++)
            if ((int64_t)recs[checked].done_us > (int64_t)(checked + 1) * line_period_us) late++;
        int arrived = (int)((tb - t0_us) / line_period_us) + 1;
        if (arrived > cfg.ny) arrived = cfg.ny;
        int backlog = arrived - done;
        if (backlog < 0) backlog = 0;
        if (backlog > max_backlog) max_backlog = backlog;
        const uint64_t out = out_total, usb = wired_bytes_sent();
        const uint64_t wp = hsc_dual_wait_cycles(cur_enc, 0), wc = hsc_dual_wait_cycles(cur_enc, 1);
        const double samples = (done - done_a) * spl;
        int n = snprintf(msg, sizeof msg,
            "t=%.2f lines=%d ny=%d read=%d arrived=%d backlog=%d max_backlog=%d late=%d fps_now=%.2f "
            "bytes=%llu bps=%.4f out_MBps=%.3f usb_bytes=%llu usb_MBps=%.3f usb_ring_kb=%u usb_ring_max_kb=%u",
            (tb - t0_us) / 1e6, done, cfg.ny, lines_read, arrived, backlog, max_backlog, late,
            (done - done_a) / (dt / 1e6), (unsigned long long)out, done ? 8.0 * out / (done * spl) : 0.0,
            (out - out_a) / dt, (unsigned long long)usb, (usb - usb_a) / dt,
            (unsigned)(wired_ring_fill() / 1024), (unsigned)(wired_ring_max() / 1024));
        /* CPU: busy % per core from the idle tasks, % of a core per task, encoder work cycles per sample */
        uint64_t enc_us = 0;
        for (UBaseType_t i = 0; i < nb && n < (int)sizeof msg - 64; i++) {
            const uint64_t d = b[i].ulRunTimeCounter - task_us(a, na, b[i].xHandle);
            const char *nm = b[i].pcTaskName;
            if (!strcmp(nm, "IDLE0") || !strcmp(nm, "IDLE1")) {
                n += snprintf(msg + n, sizeof msg - n, " core%c_busy=%.1f", nm[4], 100.0 * (1.0 - d / dt));
                continue;
            }
            if (!strcmp(nm, "compress") || !strcmp(nm, "consume")) enc_us += d;
            if (d * 1000 >= (uint64_t)dt)                           /* >= 0.1 % of a core */
                n += snprintf(msg + n, sizeof msg - n, " task_%s=%.1f", nm, 100.0 * d / dt);
        }
        /* share of each core spent busy-waiting in the encoder (core 1 = core A / producer, core 0 = core B) */
        n += snprintf(msg + n, sizeof msg - n, " core0_wait=%.1f core1_wait=%.1f",
                      100.0 * (double)(wc - wc_a) / (dt * mhz), 100.0 * (double)(wp - wp_a) / (dt * mhz));
        if (samples > 0) {
            const double work = enc_us * mhz - (double)(wp - wp_a) - (double)(wc - wc_a);   /* minus busy-waiting */
            n += snprintf(msg + n, sizeof msg - n, " enc_cps=%.1f enc_wait_cps=%.1f",
                          work / samples, ((double)(wp - wp_a) + (double)(wc - wc_a)) / samples);
        }
        n += snprintf(msg + n, sizeof msg - n,
            " budget_cps=%.1f int_free=%u int_min=%u int_largest=%u psram_free=%u psram_min=%u",
            2 * mhz * 1e6 / (cfg.fps * spl),
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
            (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
            (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
        wired_send_msg(WIRED_STATS, msg);
        memcpy(a, b, sizeof(TaskStatus_t) * nb);
        na = nb;
        ta = tb;
        wp_a = wp; wc_a = wc; out_a = out; usb_a = usb; done_a = done;
    }
    stats_handle = NULL;
    vTaskDelete(NULL);
}

/* during a demo run app_main is inside do_run(), so this task watches the UART for "stop" */
static void watch_task(void *arg)
{
    char l[16];
    int n = 0;
    while (watch_run) {
        uint8_t c;
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(50)) != 1) continue;
        if (c == '\n' || c == '\r') {
            l[n] = 0;
            if (!strcmp(l, "stop")) abort_run = 1;
            n = 0;
        } else if (n < (int)sizeof l - 1) {
            l[n++] = (char)c;
        }
    }
    watch_handle = NULL;
    vTaskDelete(NULL);
}

static void do_run(void)
{
    size_t line_bytes = (size_t)cfg.nx * cfg.nz * 2;
    size_t int_free0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    for (int i = 0; i < NBUF; i++) bufs[i] = heap_caps_malloc(line_bytes, MALLOC_CAP_SPIRAM);
#ifdef HSC_STAGE
    stage = heap_caps_malloc(line_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    copy_cycles = 0;
    if (!stage) { printf("ERR no internal staging buffer\nEND\n"); return; }
#endif
    recs = heap_caps_calloc(cfg.ny, sizeof(line_rec), MALLOC_CAP_SPIRAM);
    size_t max_blocks = (size_t)cfg.nx * cfg.ny * cfg.nz * 3 / CRC_BLOCK + 16;
    crcs = heap_caps_calloc(max_blocks, sizeof(uint32_t), MALLOC_CAP_SPIRAM);
    hsc_params hp;
    hsc_params_default(&hp);
    hp.D = cfg.D; hp.is_signed = cfg.is_signed; hp.P = cfg.P;
    hp.abs_limit = cfg.abs_limit;
    hp.reset_lines = cfg.seg; hp.reset_warm = 1;
    if (!strcmp(cfg.variant, "C")) { hp.coder = HSC_RANGE; hp.k_rule = 0; }
    else if (!strcmp(cfg.variant, "C2")) { hp.coder = HSC_RANGE2; hp.k_rule = 0; }
    else if (!strcmp(cfg.variant, "C3") || !strncmp(cfg.variant, "C3S", 3)) { hp.coder = HSC_RANGE2; hp.k_rule = 0; hp.impl3 = 1; }
    else if (!strcmp(cfg.variant, "A3") || !strncmp(cfg.variant, "A3D", 3) || !strncmp(cfg.variant, "A3S", 3)) { hp.coder = HSC_GOLOMB; hp.k_rule = 1; hp.impl3 = 1; }
    else { hp.coder = HSC_GOLOMB; hp.k_rule = 1; }                       /* A2 */
    hsc_enc *enc = hsc_create(&hp, cfg.nx, cfg.ny, cfg.nz, crc_sink, NULL);
    dual_mode = !strcmp(cfg.variant, "A3D1") ? 1 : !strcmp(cfg.variant, "A3D0") ? 2 :
                (!strncmp(cfg.variant, "A3S", 3) || !strncmp(cfg.variant, "C3S", 3)) ? 3 : 0;
    prod_elapsed = cons_elapsed = 0;
    line_slot = dual_mode == 3 ? calloc((size_t)cfg.ny, sizeof(int)) : NULL;
    if (enc && dual_mode && (dual_mode == 3 ? hsc_split_begin(enc, atoi(cfg.variant + 3)) : hsc_dual_begin(enc))) {
        printf("ERR dual-core pipeline not available for these parameters\nEND\n");
        hsc_destroy(enc);
        return;
    }
    if (!enc || !recs || !crcs || !bufs[NBUF - 1]) {
        printf("ERR allocation failed (internal free %u, largest %u)\nEND\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        return;
    }
    size_t int_after_alloc = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    q_full = xQueueCreate(NBUF, sizeof(msg_t));
    q_free = xQueueCreate(NBUF, sizeof(int));
    for (int i = 0; i < NBUF; i++) xQueueSend(q_free, &i, 0);
    ncrc = 0; cur_crc = 0; cur_fill = 0; out_total = 0; read_busy_us = 0; reader_err = 0;
    line_period_us = 1000000 / cfg.fps;
    main_task = xTaskGetCurrentTaskHandle();
    heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
#ifdef HSC_PROFILE
    hsc_prof[0] = hsc_prof[1] = hsc_prof[2] = 0;
#endif
    rt_reader_us = rt_compress_us = rt_consume_us = 0;
    lines_read = lines_done_n = 0;
    cur_enc = enc;
    const int net_on = net_stream_begin();
    const int wired_on = wired_stream_begin(link_usb, link_uart);
    tasks_snapshot();
    if (demo_mode && wired_on) {
        char bm[400];
        snprintf(bm, sizeof bm, "capture=%s file=%s nx=%d ny=%d nz=%d D=%d abs=%d fps=%d variant=%s seg=%d P=%d "
                 "int_free=%u int_free_after_alloc=%u psram_free=%u codec_state_bytes=%u",
                 demo_capture, cfg.file, cfg.nx, cfg.ny, cfg.nz, cfg.D, cfg.abs_limit, cfg.fps, cfg.variant, cfg.seg, cfg.P,
                 (unsigned)int_free0, (unsigned)int_after_alloc, (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                 (unsigned)hsc_state_bytes(&hp, cfg.nz));
        wired_send_msg(WIRED_BEGIN, bm);
    }
    t0_us = esp_timer_get_time();
    if (demo_mode && wired_on) {
        stats_run = 1;
        xTaskCreatePinnedToCore(stats_task, "stats", 6144, NULL, 6, &stats_handle, 0);
    }
    const int prod_core = dual_mode == 2 ? 0 : 1;   /* A3S: core A on core 1 */
    /* variant suffix R (e.g. C3S120R): SD reader on core A's core, for consumer-bound pipelines */
    const size_t vlen = strlen(cfg.variant);
    const int reader_core = dual_mode && vlen && cfg.variant[vlen - 1] == 'R' ? prod_core : 0;
    xTaskCreatePinnedToCore(reader_task, "reader", 4096, NULL, 6, NULL, reader_core);
    xTaskCreatePinnedToCore(compress_task, "compress", 8192, enc, 5, NULL, prod_core);
    if (dual_mode) xTaskCreatePinnedToCore(consume_task, "consume", 8192, enc, 5, NULL, 1 - prod_core);
    ulTaskNotifyTake(pdFALSE, portMAX_DELAY);        /* reader done */
    ulTaskNotifyTake(pdFALSE, portMAX_DELAY);        /* compressor (producer) done */
    if (dual_mode) ulTaskNotifyTake(pdFALSE, portMAX_DELAY);   /* consumer done */
    int64_t wall = esp_timer_get_time() - t0_us;
    const int stopped = abort_run;
    if (stopped) cfg.ny = lines_done_n > 0 ? lines_done_n : 1;   /* statistics over the lines that were done */
    if (stats_handle) {                                  /* one last statistics frame, then stop */
        stats_run = 0;
        xTaskNotifyGive(stats_handle);
        while (stats_handle) vTaskDelay(1);
    }
    net_stats_t ns = {0};
    if (net_on) net_stream_end(&ns);
    wired_stats_t ws = {0};
    if (wired_on) wired_stream_end(&ws);

    uint64_t cyc = 0;
    uint32_t cmax = 0;
    int late_lines = 0, input_late = 0, max_backlog = 0;
    for (int y = 0; y < cfg.ny; y++) {
        cyc += recs[y].cycles;
        if (recs[y].cycles > cmax) cmax = recs[y].cycles;
        if (cfg.paced) {
            int64_t deadline = (int64_t)(y + 1) * line_period_us;   /* done before the next line arrives */
            if (recs[y].done_us > deadline) late_lines++;
            if (recs[y].input_late_us > 0) input_late++;
            int backlog = 0;                                           /* lines arrived but not finished */
            while (y + backlog + 1 < cfg.ny && (int64_t)(y + backlog + 1) * line_period_us < recs[y].done_us) backlog++;
            if (backlog > max_backlog) max_backlog = backlog;
        }
    }
    double samples = (double)cfg.nx * cfg.ny * cfg.nz;
    double cpu_hz = CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1e6;
    printf("SUM variant=%s file=%s nx=%d ny=%d nz=%d D=%d seg=%d paced=%d fps=%d abs=%d rel=%d P=%d\n", cfg.variant, cfg.file, cfg.nx, cfg.ny, cfg.nz,
           cfg.D, cfg.seg, cfg.paced, cfg.fps, cfg.abs_limit, cfg.rel_limit, cfg.P);
    printf("SUM bytes=%llu bps=%.4f blocks=%d reader_err=%d\n", (unsigned long long)out_total, 8.0 * out_total / samples, ncrc, reader_err);
#ifdef HSC_STAGE
    printf("SUM copy_cycles_per_sample=%.2f (PSRAM -> internal staging, not included below)\n", copy_cycles / samples);
#endif
    printf("SUM cycles_per_sample=%.2f compute_msps=%.3f max_line_ms=%.3f mean_line_ms=%.3f line_budget_ms=%.3f\n",
           cyc / samples, samples / (cyc / cpu_hz) / 1e6, cmax / cpu_hz * 1e3, cyc / cpu_hz * 1e3 / cfg.ny, line_period_us / 1e3);
    printf("SUM wall_s=%.3f late_lines=%d input_late_lines=%d max_backlog=%d sd_read_MBps=%.3f\n",
           wall / 1e6, late_lines, input_late, max_backlog, (double)line_bytes * cfg.ny / (read_busy_us ? read_busy_us : 1));
    printf("SUM internal_free_before=%u internal_free_after_alloc=%u internal_min_free=%u codec_state_bytes=%u cpu_mhz=%.0f\n",
           (unsigned)int_free0, (unsigned)int_after_alloc, (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)hsc_state_bytes(&hp, cfg.nz), cpu_hz / 1e6);
#ifdef HSC_PROFILE
    printf("SUM prof_predict=%.1f prof_quant_weights=%.1f prof_entropy=%.1f (cycles/sample)\n",
           hsc_prof[0] / samples, hsc_prof[1] / samples, hsc_prof[2] / samples);
#endif
    if (dual_mode) {
        double wp = (double)hsc_dual_wait_cycles(enc, 0), wc = (double)hsc_dual_wait_cycles(enc, 1);
        double pw = (prod_elapsed - wp) / samples, cw = (cons_elapsed - wc) / samples;
        printf("SUM dual=%d producer_core=%d producer_work_cps=%.2f consumer_work_cps=%.2f producer_wait_cps=%.2f "
               "consumer_wait_cps=%.2f effective_cps=%.2f effective_msps=%.3f\n", dual_mode, prod_core, pw, cw,
               wp / samples, wc / samples, cpu_hz * (wall / 1e6) / samples, samples / (wall / 1e6) / 1e6);
    }
    printf("SUM rt_reader_us=%llu rt_compress_us=%llu rt_consume_us=%llu reader_cps=%.2f compress_cps=%.2f consume_cps=%.2f\n",
           (unsigned long long)rt_reader_us, (unsigned long long)rt_compress_us, (unsigned long long)rt_consume_us,
           rt_reader_us * (cpu_hz / 1e6) / samples, rt_compress_us * (cpu_hz / 1e6) / samples,
           rt_consume_us * (cpu_hz / 1e6) / samples);
    printf("SUM net=%d net_bytes_sent=%llu net_lost=%d net_stall_s=%.3f net_max_ring_kb=%u net_drain_s=%.3f "
           "net_sender_cps=%.2f net_MBps=%.3f\n", net_on, (unsigned long long)ns.bytes_sent, ns.client_lost,
           ns.stall_us / 1e6, (unsigned)(ns.max_fill / 1024), ns.drain_us / 1e6,
           ns.sender_cpu_us * (cpu_hz / 1e6) / samples, ns.bytes_sent / ((wall + ns.drain_us) / 1e6) / 1e6);
    printf("SUM wired=%d usb_bytes=%llu uart_bytes=%llu usb_frames=%u uart_frames=%u usb_dead=%d uart_dead=%d "
           "wired_stall_s=%.3f wired_max_ring_kb=%u wired_drain_s=%.3f wired_MBps=%.3f cpu_total_cps=%.2f\n",
           wired_on, (unsigned long long)ws.bytes[0], (unsigned long long)ws.bytes[1], (unsigned)ws.frames[0],
           (unsigned)ws.frames[1], ws.dead[0], ws.dead[1], ws.stall_us / 1e6, (unsigned)(ws.max_fill / 1024),
           ws.drain_us / 1e6, (ws.bytes[0] + ws.bytes[1]) / ((wall + ws.drain_us) / 1e6) / 1e6,
           2 * cpu_hz * ((wall + ns.drain_us + ws.drain_us) / 1e6) / samples);
    tasks_print(samples, cpu_hz);
    if (demo_mode && wired_on) {
        char em[600];
        double wp = (double)hsc_dual_wait_cycles(enc, 0), wc = (double)hsc_dual_wait_cycles(enc, 1);
        snprintf(em, sizeof em, "capture=%s abs=%d fps=%d bytes=%llu bps=%.4f ratio=%.3f wall_s=%.3f capture_s=%.3f "
                 "late_lines=%d max_backlog=%d producer_work_cps=%.2f consumer_work_cps=%.2f reader_err=%d "
                 "stopped=%d lines=%d "
                 "usb_bytes=%llu usb_dead=%d usb_drain_s=%.3f usb_max_ring_kb=%u int_min=%u psram_min=%u",
                 demo_capture, cfg.abs_limit, cfg.fps, (unsigned long long)out_total, 8.0 * out_total / samples,
                 16.0 / (8.0 * out_total / samples), wall / 1e6, (double)cfg.ny / cfg.fps, late_lines, max_backlog,
                 (prod_elapsed - wp) / samples, (cons_elapsed - wc) / samples, reader_err, stopped, cfg.ny,
                 (unsigned long long)(ws.bytes[0] + ws.bytes[1]), ws.dead[0], ws.drain_us / 1e6,
                 (unsigned)(ws.max_fill / 1024), (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
        wired_send_msg(WIRED_END, em);
    }
    if (!quiet) for (int y = 0; y < cfg.ny; y++)
        printf("LINE %d %" PRIu32 " %" PRIu32 " %" PRId32 " %" PRIu32 "\n", y, recs[y].cycles, recs[y].done_us, recs[y].input_late_us, recs[y].bytes);
    if (!quiet) for (int i = 0; i < ncrc; i++) printf("CRC %d %08" PRIx32 "\n", i, crcs[i]);
    printf("END\n");

    hsc_destroy(enc);
    free(line_slot);
    line_slot = NULL;
    for (int i = 0; i < NBUF; i++) free(bufs[i]);
#ifdef HSC_STAGE
    free(stage);
#endif
    free(recs);
    free(crcs);
    vQueueDelete(q_full);
    vQueueDelete(q_free);
}

/* ------------------------------------------------------------------ SD card */
/* FatFs only understands primary MBR partitions, but Windows may put the FAT32 volume in a
 * logical drive inside an extended partition (type 0x05 / 0x0F).  So the partition table is read
 * here and FatFs is given a disk driver that starts at the FAT volume's first sector. */
static uint32_t part_lba, part_sectors;

static DSTATUS dk_init(BYTE pdrv) { return 0; }
static DSTATUS dk_status(BYTE pdrv) { return 0; }
static DRESULT dk_read(BYTE pdrv, BYTE *buf, uint32_t sector, UINT count)
{
    return sdmmc_read_sectors(card, buf, part_lba + sector, count) == ESP_OK ? RES_OK : RES_ERROR;
}
static DRESULT dk_write(BYTE pdrv, const BYTE *buf, uint32_t sector, UINT count)
{
    return sdmmc_write_sectors(card, buf, part_lba + sector, count) == ESP_OK ? RES_OK : RES_ERROR;
}
static DRESULT dk_ioctl(BYTE pdrv, BYTE cmd, void *buf)
{
    switch (cmd) {
    case CTRL_SYNC: return RES_OK;
    case GET_SECTOR_COUNT: *(LBA_t *)buf = part_sectors; return RES_OK;
    case GET_SECTOR_SIZE: *(WORD *)buf = 512; return RES_OK;
    case GET_BLOCK_SIZE: *(DWORD *)buf = 1; return RES_OK;
    default: return RES_PARERR;
    }
}
static const ff_diskio_impl_t dk_impl = {dk_init, dk_status, dk_read, dk_write, dk_ioctl};

static int is_fat_type(uint8_t t) { return t == 0x01 || t == 0x04 || t == 0x06 || t == 0x0B || t == 0x0C || t == 0x0E; }
static int is_ext_type(uint8_t t) { return t == 0x05 || t == 0x0F || t == 0x85; }

static esp_err_t find_fat_volume(void)
{
    static uint8_t s[512] __attribute__((aligned(4)));
    if (sdmmc_read_sectors(card, s, 0, 1) != ESP_OK) return ESP_FAIL;
    if (!memcmp(s + 82, "FAT32", 5) || !memcmp(s + 54, "FAT", 3)) {     /* no partition table */
        part_lba = 0; part_sectors = card->csd.capacity;
        return ESP_OK;
    }
    if (s[510] != 0x55 || s[511] != 0xAA) return ESP_FAIL;
    for (int i = 0; i < 4; i++) {
        const uint8_t *e = s + 446 + 16 * i;
        uint32_t lba = e[8] | (e[9] << 8) | (e[10] << 16) | ((uint32_t)e[11] << 24);
        uint32_t n = e[12] | (e[13] << 8) | (e[14] << 16) | ((uint32_t)e[15] << 24);
        if (is_fat_type(e[4])) { part_lba = lba; part_sectors = n; return ESP_OK; }
        if (is_ext_type(e[4])) {                                        /* first logical drive */
            uint8_t ebr[512] __attribute__((aligned(4)));
            if (sdmmc_read_sectors(card, ebr, lba, 1) != ESP_OK) return ESP_FAIL;
            const uint8_t *l = ebr + 446;
            if (!is_fat_type(l[4])) return ESP_FAIL;
            part_lba = lba + (l[8] | (l[9] << 8) | (l[10] << 16) | ((uint32_t)l[11] << 24));
            part_sectors = l[12] | (l[13] << 8) | (l[14] << 16) | ((uint32_t)l[15] << 24);
            return ESP_OK;
        }
    }
    return ESP_FAIL;
}

static esp_err_t sd_mount(void)
{
    gpio_reset_pin(PIN_D3);
    gpio_set_direction(PIN_D3, GPIO_MODE_OUTPUT);
    gpio_set_level(PIN_D3, 1);
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.max_freq_khz = SDMMC_FREQ_HIGHSPEED;
    host.flags &= ~SDMMC_HOST_FLAG_DDR;
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 1;
    slot.clk = PIN_CLK; slot.cmd = PIN_CMD; slot.d0 = PIN_D0;
    slot.d1 = slot.d2 = slot.d3 = GPIO_NUM_NC;
    slot.d4 = slot.d5 = slot.d6 = slot.d7 = GPIO_NUM_NC;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    static sdmmc_card_t raw;
    esp_err_t err = sdmmc_host_init();
    if (err == ESP_OK) err = sdmmc_host_init_slot(host.slot, &slot);
    if (err == ESP_OK) err = sdmmc_card_init(&host, &raw);
    if (err != ESP_OK) return err;
    card = &raw;
    card->host.unaligned_multi_block_rw_max_chunk_size = 64;            /* 32 KB bounce for PSRAM reads */
    if (find_fat_volume() != ESP_OK) { printf("no FAT volume found in the partition table\n"); return ESP_FAIL; }
    printf("FAT volume at sector %" PRIu32 " (%" PRIu32 " sectors)\n", part_lba, part_sectors);
    BYTE pdrv;
    if (ff_diskio_get_drive(&pdrv) != ESP_OK) return ESP_FAIL;
    ff_diskio_register(pdrv, &dk_impl);
    static char drv[3];
    drv[0] = (char)('0' + pdrv); drv[1] = ':'; drv[2] = 0;
    esp_vfs_fat_conf_t conf = {.base_path = MOUNT, .fat_drive = drv, .max_files = 2};
    FATFS *fs;
    err = esp_vfs_fat_register(&conf, &fs);
    if (err != ESP_OK) return err;
    FRESULT fr = f_mount(fs, drv, 1);
    if (fr != FR_OK) { printf("f_mount failed (%d)\n", (int)fr); return ESP_FAIL; }
    return ESP_OK;
}

static void do_sec(uint32_t n)
{
    static uint8_t buf[512] __attribute__((aligned(4)));
    if (!card) { printf("ERR no card\nEND\n"); return; }
    esp_err_t err = sdmmc_read_sectors(card, buf, n, 1);
    if (err != ESP_OK) { printf("ERR read %s\nEND\n", esp_err_to_name(err)); return; }
    for (int i = 0; i < 512; i += 32) {
        printf("SEC %03x:", i);
        for (int j = 0; j < 32; j++) printf(" %02x", buf[i + j]);
        printf("\n");
    }
    printf("END\n");
}

static void do_ls(void)
{
    DIR *d = opendir(MOUNT "/hsi");
    if (!d) { printf("ERR cannot open " MOUNT "/hsi\nEND\n"); return; }
    struct dirent *e;
    while ((e = readdir(d))) printf("FILE %s\n", e->d_name);
    closedir(d);
    printf("END\n");
}

void app_main(void)
{
    uart_driver_install(UART_NUM_0, 1024, 32768, 0, NULL, 0);   /* TX ring: the UART also carries data frames */
    uart_vfs_dev_use_driver(UART_NUM_0);                         /* printf through the driver: atomic writes */
    printf("\nHSC demo\n");
    printf("CRCTEST %08" PRIx32 "\n", esp_rom_crc32_le(0, (const uint8_t *)"123456789", 9));   /* zlib: cbf43926 */
    esp_err_t err = sd_mount();
    printf("SD mount: %s\n", esp_err_to_name(err));
    if (err == ESP_OK) sdmmc_card_print_info(stdout, card);
    {
        char ip[20];
        (void)ip;                                     /* Wi-Fi only on request (wifi / ap commands) */
        printf("USB CDC: %s\n", wired_init() == 0 ? "ok" : "FAILED");
    }
    printf("internal free %u largest %u, psram free %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    char line[160];
    int len = 0;
    for (;;) {
        printf("READY\n");
        fflush(stdout);
        len = 0;
        for (;;) {
            uint8_t c;
            if (uart_read_bytes(UART_NUM_0, &c, 1, portMAX_DELAY) != 1) continue;
            if (c == '\n' || c == '\r') { if (len) break; else continue; }
            if (len < (int)sizeof line - 1) line[len++] = (char)c;
        }
        line[len] = 0;
        if (!strncmp(line, "ls", 2)) { do_ls(); continue; }
        if (!strncmp(line, "wifi ", 5)) {
            char ssid[33] = {0}, pass[65] = {0}, ip[20];
            if (sscanf(line + 5, "%32s %64s", ssid, pass) < 1) { printf("ERR usage: wifi <ssid> <password>\nEND\n"); continue; }
            if (net_wifi_connect(ssid, pass, ip, sizeof ip, 20000) == 0) {
                net_server_start(DEMO_PORT);
                printf("WIFI ip=%s port=%d\nEND\n", ip, DEMO_PORT);
            } else {
                printf("ERR wifi: no IP address from %s within 20 s\nEND\n", ssid);
            }
            continue;
        }
        if (!strncmp(line, "demo ", 5)) {                 /* demo <capture> <max error | -1> <fps> */
            static const char *caps[][2] = {{"doha", "doha.bip"}, {"palliser", "palliser.bip"},
                                            {"palliserIslands", "palliser.bip"}, {"erie", "erie.bip"},
                                            {"santarem", "santarem.bip"}, {"finnmark", "finnmark.bip"}};
            char cap[24] = {0};
            int m = -1, fps = 12;
            const char *file = NULL;
            if (sscanf(line + 5, "%23s %d %d", cap, &m, &fps) >= 1)
                for (size_t i = 0; i < sizeof caps / sizeof caps[0]; i++)
                    if (!strcmp(cap, caps[i][0])) file = caps[i][1];
            if (!file || m < -1 || m > 1000 || fps < 1 || fps > 30) {
                printf("ERR usage: demo <doha|palliser|erie|santarem|finnmark> <max error, -1 = lossless> <fps>\nEND\n");
                continue;
            }
            run_cfg c = {0};
            strcpy(c.variant, "A3S110");
            strcpy(c.file, file);
            c.nx = 684; c.ny = 956; c.nz = 120; c.D = 16; c.is_signed = 0; c.seg = 32; c.paced = 1;
            c.abs_limit = m; c.rel_limit = -1; c.P = 3; c.fps = fps;
            cfg = c;
            strcpy(demo_capture, cap);
            demo_mode = 1;
            quiet = 1;
            printf("DEMO started %s abs=%d fps=%d\n", cap, m, fps);
            abort_run = 0;
            watch_run = 1;
            /* priority above the encoder tasks: they busy-wait and would never let a lower task read the UART */
            xTaskCreatePinnedToCore(watch_task, "uart_watch", 3072, NULL, 6, &watch_handle, 0);
            do_run();
            watch_run = 0;
            while (watch_handle) vTaskDelay(pdMS_TO_TICKS(10));   /* app_main reads the UART again */
            abort_run = 0;
            demo_mode = 0;
            quiet = 0;
            continue;
        }
        if (!strncmp(line, "baud ", 5)) {                 /* switch UART0 (commands and data) to a new rate */
            const int b = atoi(line + 5);
            printf("BAUD %d\nEND\n", b);
            uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(500));
            uart_set_baudrate(UART_NUM_0, (uint32_t)b);
            continue;
        }
        if (!strncmp(line, "links ", 6)) {                /* links <usb 0|1> <uart 0|1> */
            sscanf(line + 6, "%d %d", &link_usb, &link_uart);
            printf("LINKS usb=%d uart=%d\nEND\n", link_usb, link_uart);
            continue;
        }
        if (!strncmp(line, "wblast ", 7)) {               /* wired send test, encoder idle: wblast <MB> */
            const uint64_t want = (uint64_t)strtoul(line + 7, NULL, 0) << 20;
            static uint8_t pat[4096];
            for (int i = 0; i < 4096; i++) pat[i] = (uint8_t)(i * 7 + 1);
            if (!wired_stream_begin(link_usb, link_uart)) { printf("ERR no wired link\nEND\n"); continue; }
            tasks_snapshot();
            const int64_t t0 = esp_timer_get_time();
            for (uint64_t done = 0; done < want; done += sizeof pat) wired_stream_write(pat, sizeof pat);
            wired_stats_t ws;
            wired_stream_end(&ws);
            const int64_t dt = esp_timer_get_time() - t0;
            const double bytes = (double)(ws.bytes[0] + ws.bytes[1]);
            printf("WBLAST bytes=%.0f s=%.3f MBps=%.3f usb_MBps=%.3f uart_MBps=%.3f usb_dead=%d uart_dead=%d cpu_total_cpb=%.2f\n",
                   bytes, dt / 1e6, bytes / (dt / 1e6) / 1e6, ws.bytes[0] / (dt / 1e6) / 1e6, ws.bytes[1] / (dt / 1e6) / 1e6,
                   ws.dead[0], ws.dead[1], 2 * 240e6 * (dt / 1e6) / (bytes ? bytes : 1));
            tasks_print(bytes ? bytes : 1, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1e6);   /* cycles per byte */
            printf("END\n");
            continue;
        }
        if (!strncmp(line, "ap ", 3)) {                   /* ap <ssid> <password> [channel] */
            char ssid[33] = {0}, pass[65] = {0}, ip[20];
            int ch = 6, bw = 20;
            if (sscanf(line + 3, "%32s %64s %d %d", ssid, pass, &ch, &bw) < 2 || strlen(pass) < 8) {
                printf("ERR usage: ap <ssid> <password, 8+ chars> [channel]\nEND\n");
                continue;
            }
            if (net_ap_start(ssid, pass, ch, bw == 40, ip, sizeof ip) == 0) {
                net_server_start(DEMO_PORT);
                printf("AP ssid=%s ip=%s port=%d channel=%d\nEND\n", ssid, ip, DEMO_PORT, ch);
            } else {
                printf("ERR could not start the access point\nEND\n");
            }
            continue;
        }
        if (!strncmp(line, "blast ", 6)) {                /* raw TCP send test, encoder idle */
            const uint64_t want = (uint64_t)strtoul(line + 6, NULL, 0) << 20;
            if (!net_client_connected()) { printf("ERR no TCP client\nEND\n"); continue; }
            tasks_snapshot();
            const int64_t t0 = esp_timer_get_time();
            const uint64_t sent = net_blast(want);
            const int64_t dt = esp_timer_get_time() - t0;
            printf("BLAST bytes=%llu s=%.3f MBps=%.3f Mbitps=%.2f\n", (unsigned long long)sent, dt / 1e6,
                   sent / (dt / 1e6) / 1e6, 8 * sent / (dt / 1e6) / 1e6);
            tasks_print((double)(sent ? sent : 1), CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 1e6);   /* cycles per byte */
            printf("SUM internal_min_free=%u\nEND\n", (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL));
            continue;
        }
        if (!strcmp(line, "net")) {
            printf("NET client=%d\nEND\n", net_client_connected());
            continue;
        }
        if (!strncmp(line, "sec ", 4)) { do_sec((uint32_t)strtoul(line + 4, NULL, 0)); continue; }
        run_cfg c = {0};
        if (sscanf(line, "run %7s %63s %d %d %d %d %d %d %d %d %d %d %d", c.variant, c.file, &c.nx, &c.ny, &c.nz, &c.D,
                   &c.is_signed, &c.seg, &c.paced, &c.abs_limit, &c.rel_limit, &c.P, &c.fps) == 13 &&
            (!strcmp(c.variant, "C") || !strcmp(c.variant, "C2") || !strcmp(c.variant, "A2") ||
             !strcmp(c.variant, "A3") || !strcmp(c.variant, "C3") || !strcmp(c.variant, "A3D1") ||
             !strcmp(c.variant, "A3D0") ||
             ((!strncmp(c.variant, "A3S", 3) || !strncmp(c.variant, "C3S", 3)) && atoi(c.variant + 3) >= 3))) {
            cfg = c;
            do_run();
        } else {
            printf("ERR unknown command: %s\nEND\n", line);
        }
    }
}
