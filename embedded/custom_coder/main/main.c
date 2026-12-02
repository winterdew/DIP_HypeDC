/*
 * Static benchmark of the custom line-free compressor (HSC variants C, C2 and A2) on the ESP32-S3.
 * Same harness as embedded/ccsds (SD input, encoder on core 1, CRC32 per 64 KB block, timing).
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
        xQueueReceive(q_free, &slot, portMAX_DELAY);
        int64_t a = esp_timer_get_time();
        size_t got = fread(bufs[slot], 1, line_bytes, f);
        int64_t b = esp_timer_get_time();
        read_busy_us += b - a;
        if (got != line_bytes) { reader_err = 2; break; }
        msg_t m = {y, slot, b - t0_us};
        xQueueSend(q_full, &m, portMAX_DELAY);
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
        int64_t arrive = cfg.paced ? (int64_t)y * line_period_us : m.ready_us;
        if (cfg.paced) {
            while (esp_timer_get_time() - t0_us < arrive) {
                int64_t wait = arrive - (esp_timer_get_time() - t0_us);
                if (wait > 2000) vTaskDelay(pdMS_TO_TICKS(wait / 1000 - 1));
            }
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
    t0_us = esp_timer_get_time();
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
    for (int y = 0; y < cfg.ny; y++)
        printf("LINE %d %" PRIu32 " %" PRIu32 " %" PRId32 " %" PRIu32 "\n", y, recs[y].cycles, recs[y].done_us, recs[y].input_late_us, recs[y].bytes);
    for (int i = 0; i < ncrc; i++) printf("CRC %d %08" PRIx32 "\n", i, crcs[i]);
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
    uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0);
    printf("\nHSC static bench\n");
    printf("CRCTEST %08" PRIx32 "\n", esp_rom_crc32_le(0, (const uint8_t *)"123456789", 9));   /* zlib: cbf43926 */
    esp_err_t err = sd_mount();
    printf("SD mount: %s\n", esp_err_to_name(err));
    if (err == ESP_OK) sdmmc_card_print_info(stdout, card);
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
