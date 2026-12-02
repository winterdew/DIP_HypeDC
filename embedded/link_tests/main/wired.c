/* Native USB + UART output links for the demo.  See wired.h. */
#include "wired.h"

#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "tinyusb.h"
#include "tinyusb_cdc_acm.h"
#include "tinyusb_default_config.h"

#define RING_BYTES (4u << 20)
#define DEAD_US 3000000                  /* a link that cannot send for 3 s is given up */

static uint8_t *ring;
static uint32_t head, tail;              /* monotonic counters, index = counter % RING_BYTES */
static SemaphoreHandle_t mtx;            /* claim + copy of a chunk (two senders) */
static uint32_t next_seq;
static volatile int streaming, flushing;
static int link_on[2];
static volatile int link_dead[2];
static uint64_t link_bytes[2];
static uint32_t link_frames[2];
static uint64_t stall_us;
static size_t max_fill;
static TaskHandle_t sender[2];
static int usb_ok;
static SemaphoreHandle_t usb_mtx;          /* one frame at a time on the USB link */

static inline uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

/* claim the next chunk into buf (after the frame header); returns payload length or 0 */
static size_t claim(uint8_t *buf, uint32_t *seq)
{
    xSemaphoreTake(mtx, portMAX_DELAY);
    const uint32_t t = tail, avail = ld_acq(&head) - t;
    size_t n = 0;
    if (avail >= WIRED_CHUNK || (avail && flushing)) {
        n = avail < WIRED_CHUNK ? avail : WIRED_CHUNK;
        const uint32_t off = t % RING_BYTES;
        const size_t first = n < RING_BYTES - off ? n : RING_BYTES - off;
        memcpy(buf + WIRED_HDR, ring + off, first);
        if (first < n) memcpy(buf + WIRED_HDR + first, ring, n - first);
        *seq = next_seq++;
        st_rel(&tail, t + (uint32_t)n);
    }
    xSemaphoreGive(mtx);
    return n;
}

static int usb_send(const uint8_t *p, size_t n)
{
    const int64_t t0 = esp_timer_get_time();
    size_t off = 0;
    while (off < n) {
        off += tinyusb_cdcacm_write_queue(TINYUSB_CDC_ACM_0, p + off, n - off);
        if (off < n) {
            tinyusb_cdcacm_write_flush(TINYUSB_CDC_ACM_0, pdMS_TO_TICKS(20));
            if (esp_timer_get_time() - t0 > DEAD_US) return -1;
        }
    }
    tinyusb_cdcacm_write_flush(TINYUSB_CDC_ACM_0, 0);
    return 0;
}

static void put_header(uint8_t *b, int type, size_t n, uint32_t seq)
{
    b[0] = 0xA5; b[1] = 0x5A; b[2] = (uint8_t)type;
    b[3] = (uint8_t)n; b[4] = (uint8_t)(n >> 8);
    b[5] = (uint8_t)seq; b[6] = (uint8_t)(seq >> 8); b[7] = (uint8_t)(seq >> 16); b[8] = (uint8_t)(seq >> 24);
}

static void sender_task(void *arg)
{
    const int link = (int)(intptr_t)arg;          /* 0 USB, 1 UART */
    uint8_t *buf = heap_caps_malloc(WIRED_CHUNK + WIRED_HDR, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    for (;;) {
        const int active = streaming && link_on[link] && !link_dead[link];
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(active ? 2 : 100));    /* idle links sleep */
        if (!active) continue;
        uint32_t seq;
        size_t n;
        while ((n = claim(buf, &seq)) > 0) {
            put_header(buf, WIRED_DATA, n, seq);
            int bad = 0;
            if (link == 0) {
                xSemaphoreTake(usb_mtx, portMAX_DELAY);
                bad = usb_send(buf, n + WIRED_HDR);
                xSemaphoreGive(usb_mtx);
            } else {
                uart_write_bytes(UART_NUM_0, buf, n + WIRED_HDR);
            }
            if (bad) {                                /* the chunk is lost: the laptop will report a gap */
                link_dead[link] = 1;
                break;
            }
            link_bytes[link] += n;
            link_frames[link]++;
        }
    }
}

int wired_init(void)
{
    mtx = xSemaphoreCreateMutex();
    usb_mtx = xSemaphoreCreateMutex();
    tinyusb_config_t cfg = TINYUSB_DEFAULT_CONFIG();
    /* default: priority 5 on core 1, where the encoder's core-A task busy-waits at the same priority, so
     * the USB stack only got time slices; above the encoder it runs whenever the USB needs servicing */
    cfg.task = TINYUSB_TASK_CUSTOM(4096, 8, TINYUSB_DEFAULT_TASK_AFFINITY);
    if (tinyusb_driver_install(&cfg) == ESP_OK) {
        tinyusb_config_cdcacm_t acm = {.cdc_port = TINYUSB_CDC_ACM_0};
        usb_ok = tinyusb_cdcacm_init(&acm) == ESP_OK;
    }
    for (int l = 0; l < 2; l++)
        xTaskCreatePinnedToCore(sender_task, l ? "uart_tx" : "usb_tx", 4096, (void *)(intptr_t)l, 7, &sender[l], tskNO_AFFINITY);
    return usb_ok ? 0 : -1;
}

int wired_active(void) { return streaming; }

int wired_stream_begin(int use_usb, int use_uart)
{
    link_on[0] = use_usb && usb_ok;
    link_on[1] = use_uart;
    if (!link_on[0] && !link_on[1]) return 0;
    if (!ring) ring = heap_caps_malloc(RING_BYTES, MALLOC_CAP_SPIRAM);
    if (!ring) return 0;
    head = tail = 0;
    next_seq = 0;
    stall_us = 0;
    max_fill = 0;
    flushing = 0;
    for (int l = 0; l < 2; l++) { link_bytes[l] = 0; link_frames[l] = 0; link_dead[l] = 0; }
    streaming = 1;
    return 1;
}

static void kick(void)
{
    for (int l = 0; l < 2; l++)
        if (link_on[l]) xTaskNotifyGive(sender[l]);
}

void wired_stream_write(const uint8_t *d, size_t n)
{
    if (!streaming) return;
    while (n) {
        const uint32_t h = head, used = h - ld_acq(&tail);
        if (used > max_fill) max_fill = used;
        if (used == RING_BYTES) {
            const int64_t t0 = esp_timer_get_time();
            while (head - ld_acq(&tail) == RING_BYTES && !(link_dead[0] && link_dead[1])) {
                kick();
                vTaskDelay(1);
            }
            stall_us += esp_timer_get_time() - t0;
            if (link_dead[0] && link_dead[1]) return;
            continue;
        }
        const uint32_t off = h % RING_BYTES;
        size_t k = RING_BYTES - used;
        if (k > n) k = n;
        if (k > RING_BYTES - off) k = RING_BYTES - off;
        memcpy(ring + off, d, k);
        st_rel(&head, h + (uint32_t)k);
        d += k;
        n -= k;
    }
    if (head - ld_acq(&tail) >= WIRED_CHUNK) kick();
}

void wired_stream_end(wired_stats_t *st)
{
    const int64_t t0 = esp_timer_get_time();
    flushing = 1;
    /* wait until every byte has been handed to a link (not only claimed from the ring) */
    while (link_bytes[0] + link_bytes[1] < head && !((link_dead[0] || !link_on[0]) && (link_dead[1] || !link_on[1]))) {
        kick();
        vTaskDelay(1);
    }
    if (link_on[1]) uart_wait_tx_done(UART_NUM_0, pdMS_TO_TICKS(1000));
    streaming = 0;
    memset(st, 0, sizeof *st);
    st->drain_us = esp_timer_get_time() - t0;
    for (int l = 0; l < 2; l++) { st->bytes[l] = link_bytes[l]; st->frames[l] = link_frames[l]; st->dead[l] = link_dead[l]; }
    st->stall_us = stall_us;
    st->max_fill = max_fill;
}

int wired_send_msg(int type, const char *text)
{
    static uint8_t buf[WIRED_HDR + 1536];
    static uint32_t seq;
    if (!usb_ok || link_dead[0]) return -1;
    size_t n = strlen(text);
    if (n > 1536) n = 1536;
    xSemaphoreTake(usb_mtx, portMAX_DELAY);
    put_header(buf, type, n, seq++);
    memcpy(buf + WIRED_HDR, text, n);
    int r = usb_send(buf, n + WIRED_HDR);
    xSemaphoreGive(usb_mtx);
    return r;
}

uint64_t wired_bytes_sent(void) { return link_bytes[0] + link_bytes[1]; }
size_t wired_ring_fill(void) { return head - ld_acq(&tail); }
size_t wired_ring_max(void) { return max_fill; }
