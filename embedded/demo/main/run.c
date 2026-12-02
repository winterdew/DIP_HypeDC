/*
 * One demo run.  See run.h.
 *
 * Tasks (the two encoder tasks busy-wait for each other, so every helper runs at a higher priority):
 *   reader   core 0, prio 6  reads lines from the SD card into NBUF line buffers in PSRAM
 *   compress core 1, prio 5  core A of the A3 band split: waits until line y "arrives" (y / fps after the start),
 *                            then pass 1 (prediction, quantizer, weights) for bands 0..SPLIT_K-1
 *   consume  core 0, prio 5  core B: pass 1 for bands SPLIT_K..NZ-1 + Golomb coding; frees the line buffers
 *   stats    core 0, prio 6  statistics frame every 0.5 s
 *   watch    core 0, prio 6  reads the UART for "stop"
 * The encoder output goes to usb_link (PSRAM ring -> USB frames).
 */
#include "run.h"

#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "hsc_esp.h"
#include "sd_card.h"
#include "usb_link.h"

#define NX 684                  /* HYPSO-1: pixels per line */
#define NY 956                  /* lines per capture */
#define NZ 120                  /* bands */
#define SEG_LINES 32            /* warm reset every 32 lines */
#define SPLIT_K 110             /* bands 0..109 on core A (balanced, results/esp32_dual) */
#define NBUF 8                  /* input line buffers */
#define MAX_TASKS 40
#define MHZ CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ

typedef struct { int y, slot; } msg_t;   /* y < 0: no more lines */

static struct {
    char capture[24], path[64];
    int abs_limit, fps;
    int64_t period_us, t0_us;
    hsc_enc *enc;
    uint16_t *buf[NBUF];
    int *slot_of_line;          /* buffer of each line, freed by core B when the line is coded */
    uint32_t *done_us;          /* time each line was coded, from t0 */
    QueueHandle_t q_full, q_free;
    TaskHandle_t main_task, stats_task, watch_task;
    volatile int lines_read, lines_done, stop, user_stop, reader_err, stats_on, watch_on;
    uint64_t out_bytes, prod_cycles, cons_cycles;
} S;

static void sink(void *user, const uint8_t *d, size_t n)
{
    S.out_bytes += n;
    usb_link_write(d, n);
}

/* ------------------------------------------------------------------ pipeline */
static void reader_task(void *arg)
{
    FILE *f = fopen(S.path, "rb");
    if (!f) {
        S.reader_err = 1;
        S.stop = 1;
    } else {
        setvbuf(f, NULL, _IONBF, 0);
        for (int y = 0; y < NY && !S.stop; y++) {
            int slot;
            while (!S.stop && xQueueReceive(S.q_free, &slot, pdMS_TO_TICKS(50)) != pdTRUE) { }
            if (S.stop) break;
            if (fread(S.buf[slot], 1, (size_t)NX * NZ * 2, f) != (size_t)NX * NZ * 2) {
                S.reader_err = 2;
                S.stop = 1;
                break;
            }
            const msg_t m = {y, slot};
            xQueueSend(S.q_full, &m, portMAX_DELAY);
            S.lines_read = y + 1;
        }
        fclose(f);
    }
    xTaskNotifyGive(S.main_task);
    vTaskDelete(NULL);
}

static void compress_task(void *arg)
{
    for (int y = 0; y < NY && !S.stop; y++) {
        msg_t m;
        while (!S.stop && xQueueReceive(S.q_full, &m, pdMS_TO_TICKS(50)) != pdTRUE) { }
        if (S.stop || m.y < 0) break;
        const int64_t arrive = (int64_t)y * S.period_us;           /* line y arrives at y / fps */
        int64_t wait;
        while (!S.stop && (wait = arrive - (esp_timer_get_time() - S.t0_us)) > 0)
            if (wait > 2000) vTaskDelay(pdMS_TO_TICKS(wait / 1000 - 1 < 20 ? wait / 1000 - 1 : 20));
        if (S.stop) break;
        S.slot_of_line[y] = m.slot;
        const uint32_t c0 = esp_cpu_get_cycle_count();
        if (hsc_split_line(S.enc, S.buf[m.slot])) printf("ERR sample out of range at line %d\n", y);
        S.prod_cycles += esp_cpu_get_cycle_count() - c0;
    }
    hsc_dual_end(S.enc);                                           /* core B finishes the stream */
    xTaskNotifyGive(S.main_task);
    vTaskDelete(NULL);
}

static void line_done(int y, uint64_t bytes, void *user)          /* core B: line y is coded */
{
    S.done_us[y] = (uint32_t)(esp_timer_get_time() - S.t0_us);
    S.lines_done = y + 1;
    xQueueSend(S.q_free, &S.slot_of_line[y], portMAX_DELAY);
}

static void consume_task(void *arg)
{
    const int64_t t0 = esp_timer_get_time();                       /* (the cycle counter wraps after 17.9 s) */
    hsc_split_consume(S.enc, line_done, NULL);
    hsc_finish(S.enc);
    S.cons_cycles = (uint64_t)(esp_timer_get_time() - t0) * MHZ;
    xTaskNotifyGive(S.main_task);
    vTaskDelete(NULL);
}

/* ------------------------------------------------------------------ stop watcher */
static void watch_task(void *arg)
{
    char l[16];
    int n = 0;
    while (S.watch_on) {
        uint8_t c;
        if (uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(50)) != 1) continue;
        if (c == '\n' || c == '\r') {
            l[n] = 0;
            if (!strcmp(l, "stop")) S.user_stop = S.stop = 1;
            n = 0;
        } else if (n < (int)sizeof l - 1) {
            l[n++] = (char)c;
        }
    }
    S.watch_task = NULL;
    vTaskDelete(NULL);
}

/* ------------------------------------------------------------------ live statistics */
static uint64_t task_us(const TaskStatus_t *a, UBaseType_t n, TaskHandle_t h)
{
    for (UBaseType_t i = 0; i < n; i++)
        if (a[i].xHandle == h) return a[i].ulRunTimeCounter;
    return 0;
}

/* every 0.5 s: progress, real-time status, compression, CPU per core and per task, memory */
static void stats_task(void *arg)
{
    static TaskStatus_t a[MAX_TASKS], b[MAX_TASKS];
    static char msg[1500];
    const double spl = (double)NX * NZ;                            /* samples per line */
    UBaseType_t na = uxTaskGetSystemState(a, MAX_TASKS, NULL);
    int64_t ta = esp_timer_get_time();
    uint64_t wp_a = 0, wc_a = 0, out_a = 0, usb_a = 0;
    int done_a = 0, late = 0, checked = 0, max_backlog = 0;
    while (S.stats_on) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(500));
        const int64_t tb = esp_timer_get_time();
        const UBaseType_t nb = uxTaskGetSystemState(b, MAX_TASKS, NULL);
        const double dt = (double)(tb - ta);                       /* us */
        const int done = S.lines_done;
        for (; checked < done; checked++)                          /* coded after the next line arrived */
            if ((int64_t)S.done_us[checked] > (int64_t)(checked + 1) * S.period_us) late++;
        int arrived = (int)((tb - S.t0_us) / S.period_us) + 1;
        if (arrived > NY) arrived = NY;
        const int backlog = arrived > done ? arrived - done : 0;
        if (backlog > max_backlog) max_backlog = backlog;
        const uint64_t out = S.out_bytes, usb = usb_link_bytes_sent();
        const uint64_t wp = hsc_dual_wait_cycles(S.enc, 0), wc = hsc_dual_wait_cycles(S.enc, 1);
        const double samples = (done - done_a) * spl;
        int n = snprintf(msg, sizeof msg,
            "t=%.2f lines=%d ny=%d read=%d arrived=%d backlog=%d max_backlog=%d late=%d fps_now=%.2f "
            "bytes=%llu bps=%.4f out_MBps=%.3f usb_bytes=%llu usb_MBps=%.3f usb_ring_kb=%u usb_ring_max_kb=%u",
            (tb - S.t0_us) / 1e6, done, NY, S.lines_read, arrived, backlog, max_backlog, late,
            (done - done_a) / (dt / 1e6), (unsigned long long)out, done ? 8.0 * out / (done * spl) : 0.0,
            (out - out_a) / dt, (unsigned long long)usb, (usb - usb_a) / dt,
            (unsigned)(usb_link_ring_fill() / 1024), (unsigned)(usb_link_ring_max() / 1024));
        /* CPU: busy % per core (from the idle tasks), % of a core per task */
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
        /* encoder busy-waiting: core 1 = core A (producer), core 0 = core B (consumer) */
        n += snprintf(msg + n, sizeof msg - n, " core0_wait=%.1f core1_wait=%.1f",
                      100.0 * (double)(wc - wc_a) / (dt * MHZ), 100.0 * (double)(wp - wp_a) / (dt * MHZ));
        if (samples > 0)
            n += snprintf(msg + n, sizeof msg - n, " enc_cps=%.1f enc_wait_cps=%.1f",
                          (enc_us * MHZ - (double)(wp - wp_a) - (double)(wc - wc_a)) / samples,
                          ((double)(wp - wp_a) + (double)(wc - wc_a)) / samples);
        snprintf(msg + n, sizeof msg - n,
                 " budget_cps=%.1f int_free=%u int_min=%u int_largest=%u psram_free=%u psram_min=%u",
                 2 * MHZ * 1e6 / (S.fps * spl),
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                 (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
                 (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
        usb_link_send_msg(USB_STATS, msg);
        memcpy(a, b, sizeof(TaskStatus_t) * nb);
        na = nb;
        ta = tb;
        wp_a = wp; wc_a = wc; out_a = out; usb_a = usb; done_a = done;
    }
    S.stats_task = NULL;
    vTaskDelete(NULL);
}

/* ------------------------------------------------------------------ the run */
static void free_run(void)
{
    hsc_destroy(S.enc);
    for (int i = 0; i < NBUF; i++) free(S.buf[i]);
    free(S.slot_of_line);
    free(S.done_us);
    if (S.q_full) vQueueDelete(S.q_full);
    if (S.q_free) vQueueDelete(S.q_free);
    memset(&S, 0, sizeof S);
}

void run_demo(const char *capture, const char *file, int abs_limit, int fps)
{
    memset(&S, 0, sizeof S);
    snprintf(S.capture, sizeof S.capture, "%s", capture);
    snprintf(S.path, sizeof S.path, SD_MOUNT "/hsi/%s", file);
    S.abs_limit = abs_limit;
    S.fps = fps;
    S.period_us = 1000000 / fps;
    S.main_task = xTaskGetCurrentTaskHandle();
    printf("DEMO started %s abs=%d fps=%d\n", capture, abs_limit, fps);

    const size_t int_free0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    for (int i = 0; i < NBUF; i++) S.buf[i] = heap_caps_malloc((size_t)NX * NZ * 2, MALLOC_CAP_SPIRAM);
    S.slot_of_line = heap_caps_calloc(NY, sizeof(int), MALLOC_CAP_SPIRAM);
    S.done_us = heap_caps_calloc(NY, sizeof(uint32_t), MALLOC_CAP_SPIRAM);
    hsc_params hp;
    hsc_params_default(&hp);
    hp.D = 16;
    hp.is_signed = 0;
    hp.abs_limit = abs_limit;
    hp.reset_lines = SEG_LINES;
    hp.reset_warm = 1;
    hp.coder = HSC_GOLOMB;
    hp.k_rule = 1;                                                 /* CCSDS k rule (A2 / A3 bitstream) */
    hp.impl3 = 1;
    S.enc = hsc_create(&hp, NX, NY, NZ, sink, NULL);
    S.q_full = xQueueCreate(NBUF + 1, sizeof(msg_t));
    S.q_free = xQueueCreate(NBUF, sizeof(int));
    if (!S.enc || hsc_split_begin(S.enc, SPLIT_K) || !S.buf[NBUF - 1] || !S.slot_of_line || !S.done_us ||
        !S.q_full || !S.q_free || !usb_link_begin()) {
        printf("ERR cannot start the run (internal RAM free %u)\nEND\n",
               (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
        free_run();
        return;
    }
    for (int i = 0; i < NBUF; i++) xQueueSend(S.q_free, &i, 0);
    const size_t int_after_alloc = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    char text[600];
    snprintf(text, sizeof text, "capture=%s file=%s nx=%d ny=%d nz=%d D=16 abs=%d fps=%d variant=A3S%d seg=%d P=%d "
             "int_free=%u int_free_after_alloc=%u psram_free=%u codec_state_bytes=%u",
             capture, file, NX, NY, NZ, abs_limit, fps, SPLIT_K, SEG_LINES, hp.P, (unsigned)int_free0,
             (unsigned)int_after_alloc, (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM),
             (unsigned)hsc_state_bytes(&hp, NZ));
    usb_link_send_msg(USB_BEGIN, text);

    S.watch_on = S.stats_on = 1;
    xTaskCreatePinnedToCore(watch_task, "uart_watch", 3072, NULL, 6, &S.watch_task, 0);
    S.t0_us = esp_timer_get_time();
    xTaskCreatePinnedToCore(stats_task, "stats", 6144, NULL, 6, &S.stats_task, 0);
    xTaskCreatePinnedToCore(reader_task, "reader", 4096, NULL, 6, NULL, 0);
    xTaskCreatePinnedToCore(compress_task, "compress", 8192, NULL, 5, NULL, 1);
    xTaskCreatePinnedToCore(consume_task, "consume", 8192, NULL, 5, NULL, 0);
    for (int i = 0; i < 3; i++) ulTaskNotifyTake(pdFALSE, portMAX_DELAY);   /* reader, core A, core B done */
    const int64_t wall = esp_timer_get_time() - S.t0_us;

    S.stats_on = 0;                                                /* one last statistics frame */
    xTaskNotifyGive(S.stats_task);
    while (S.stats_task) vTaskDelay(1);
    S.watch_on = 0;
    while (S.watch_task) vTaskDelay(pdMS_TO_TICKS(10));
    usb_link_stats_t us;
    usb_link_end(&us);

    /* summary over the lines that were coded (all of them unless stopped) */
    const int lines = S.lines_done > 0 ? S.lines_done : 1;
    int late_lines = 0, max_backlog = 0;
    for (int y = 0; y < lines; y++) {
        if ((int64_t)S.done_us[y] > (int64_t)(y + 1) * S.period_us) late_lines++;
        int backlog = 0;                                           /* lines arrived but not yet coded */
        while (y + backlog + 1 < lines && (int64_t)(y + backlog + 1) * S.period_us < S.done_us[y]) backlog++;
        if (backlog > max_backlog) max_backlog = backlog;
    }
    const double samples = (double)NX * NZ * lines, bps = 8.0 * S.out_bytes / samples;
    const double prod_cps = (S.prod_cycles - (double)hsc_dual_wait_cycles(S.enc, 0)) / samples;
    const double cons_cps = (S.cons_cycles - (double)hsc_dual_wait_cycles(S.enc, 1)) / samples;
    snprintf(text, sizeof text, "capture=%s abs=%d fps=%d bytes=%llu bps=%.4f ratio=%.3f wall_s=%.3f capture_s=%.3f "
             "late_lines=%d max_backlog=%d producer_work_cps=%.2f consumer_work_cps=%.2f reader_err=%d stopped=%d "
             "lines=%d usb_bytes=%llu usb_dead=%d usb_drain_s=%.3f usb_max_ring_kb=%u int_min=%u psram_min=%u",
             capture, abs_limit, fps, (unsigned long long)S.out_bytes, bps, 16.0 / bps, wall / 1e6,
             (double)lines / fps, late_lines, max_backlog, prod_cps, cons_cps, S.reader_err, S.user_stop, lines,
             (unsigned long long)us.bytes, us.dead, us.drain_us / 1e6, (unsigned)(us.max_fill / 1024),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
             (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM));
    usb_link_send_msg(USB_END, text);
    printf("SUM %s\nEND\n", text);
    free_run();
}
