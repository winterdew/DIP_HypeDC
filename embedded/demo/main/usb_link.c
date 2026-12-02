/* Native USB output link.  See usb_link.h. */
#include "usb_link.h"

#include <string.h>

#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "tinyusb.h"
#include "tinyusb_cdc_acm.h"
#include "tinyusb_default_config.h"

#define RING_BYTES (4u << 20)                 /* PSRAM: a few seconds of lossless output */
#define HDR 9
#define MSG_MAX 1536
#define DEAD_US 3000000                       /* the host has not read anything for 3 s: give up */

static uint8_t *ring;
static uint32_t head, tail;                   /* monotonic byte counters; ring index = counter % RING_BYTES */
static volatile int streaming, flushing, dead;
static uint64_t sent, stall_us;
static size_t max_fill;
static uint32_t data_seq;
static TaskHandle_t sender;
static SemaphoreHandle_t usb_mtx;             /* one frame at a time (data sender and messages) */
static int usb_ok;

static inline uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

static void put_header(uint8_t *b, int type, size_t n, uint32_t seq)
{
    b[0] = 0xA5; b[1] = 0x5A; b[2] = (uint8_t)type;
    b[3] = (uint8_t)n; b[4] = (uint8_t)(n >> 8);
    b[5] = (uint8_t)seq; b[6] = (uint8_t)(seq >> 8); b[7] = (uint8_t)(seq >> 16); b[8] = (uint8_t)(seq >> 24);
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

static void sender_task(void *arg)
{
    uint8_t *buf = heap_caps_malloc(USB_LINK_CHUNK + HDR, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    for (;;) {
        const int active = streaming && !dead;
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(active ? 2 : 100));
        if (!active) continue;
        for (;;) {
            const uint32_t t = tail, avail = ld_acq(&head) - t;
            if (!(avail >= USB_LINK_CHUNK || (avail && flushing))) break;
            const size_t n = avail < USB_LINK_CHUNK ? avail : USB_LINK_CHUNK;
            const uint32_t off = t % RING_BYTES;
            const size_t first = n < RING_BYTES - off ? n : RING_BYTES - off;
            memcpy(buf + HDR, ring + off, first);
            if (first < n) memcpy(buf + HDR + first, ring, n - first);
            put_header(buf, USB_DATA, n, data_seq++);
            xSemaphoreTake(usb_mtx, portMAX_DELAY);
            const int bad = usb_send(buf, n + HDR);
            xSemaphoreGive(usb_mtx);
            if (bad) {                                    /* nobody reads: drop the stream, never block */
                dead = 1;
                st_rel(&tail, ld_acq(&head));
                break;
            }
            st_rel(&tail, t + (uint32_t)n);
            sent += n;
        }
    }
}

int usb_link_init(void)
{
    usb_mtx = xSemaphoreCreateMutex();
    tinyusb_config_t cfg = TINYUSB_DEFAULT_CONFIG();
    /* by default the USB task runs at priority 5 on core 1, where the encoder's core-A task busy-waits at the
     * same priority, and only gets time slices; above the encoder it runs whenever the USB needs servicing */
    cfg.task = TINYUSB_TASK_CUSTOM(4096, 8, TINYUSB_DEFAULT_TASK_AFFINITY);
    if (tinyusb_driver_install(&cfg) == ESP_OK) {
        tinyusb_config_cdcacm_t acm = {.cdc_port = TINYUSB_CDC_ACM_0};
        usb_ok = tinyusb_cdcacm_init(&acm) == ESP_OK;
    }
    if (usb_ok) xTaskCreatePinnedToCore(sender_task, "usb_tx", 4096, NULL, 7, &sender, tskNO_AFFINITY);
    return usb_ok ? 0 : -1;
}

int usb_link_begin(void)
{
    if (!usb_ok) return 0;
    if (!ring) ring = heap_caps_malloc(RING_BYTES, MALLOC_CAP_SPIRAM);
    if (!ring) return 0;
    head = tail = 0;
    sent = stall_us = 0;
    max_fill = 0;
    data_seq = 0;
    flushing = dead = 0;
    streaming = 1;
    return 1;
}

void usb_link_write(const uint8_t *d, size_t n)
{
    while (n && streaming && !dead) {                     /* dead link: the output is dropped */
        const uint32_t h = head, used = h - ld_acq(&tail);
        if (used > max_fill) max_fill = used;
        if (used == RING_BYTES) {                         /* full: wait for the sender */
            const int64_t t0 = esp_timer_get_time();
            while (head - ld_acq(&tail) == RING_BYTES && !dead) {
                xTaskNotifyGive(sender);
                vTaskDelay(1);
            }
            stall_us += esp_timer_get_time() - t0;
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
    if (streaming && head - ld_acq(&tail) >= USB_LINK_CHUNK) xTaskNotifyGive(sender);
}

void usb_link_end(usb_link_stats_t *st)
{
    const int64_t t0 = esp_timer_get_time();
    flushing = 1;
    while (sent < head && !dead) {                        /* until every byte has been sent */
        xTaskNotifyGive(sender);
        vTaskDelay(1);
    }
    streaming = 0;
    st->bytes = sent;
    st->stall_us = stall_us;
    st->max_fill = max_fill;
    st->drain_us = esp_timer_get_time() - t0;
    st->dead = dead;
}

int usb_link_send_msg(int type, const char *text)
{
    static uint8_t buf[HDR + MSG_MAX];
    static uint32_t seq;
    if (!usb_ok || dead) return -1;
    size_t n = strlen(text);
    if (n > MSG_MAX) n = MSG_MAX;
    xSemaphoreTake(usb_mtx, portMAX_DELAY);
    put_header(buf, type, n, seq++);
    memcpy(buf + HDR, text, n);
    const int r = usb_send(buf, n + HDR);
    xSemaphoreGive(usb_mtx);
    return r;
}

uint64_t usb_link_bytes_sent(void) { return sent; }
size_t usb_link_ring_fill(void) { return head - ld_acq(&tail); }
size_t usb_link_ring_max(void) { return max_fill; }
