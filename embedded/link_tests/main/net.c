/* Wi-Fi station, TCP server and output streaming for the demo.  See net.h. */
#include "net.h"

#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "dhcpserver/dhcpserver.h"
#include "nvs_flash.h"

#define RING_BYTES (4u << 20)      /* PSRAM: ~2 s of lossless output at 22 fps */
#define SEND_CHUNK 8192
#define GOT_IP BIT0

static EventGroupHandle_t ev;
static esp_ip4_addr_t my_ip;
static int wifi_up;                 /* driver initialised and started */
static int ap_mode;                 /* 1: the ESP is the access point */
static esp_netif_t *ap_netif;
static volatile int client_fd = -1;
static int server_started;

static uint8_t *ring;
static uint32_t head, tail;         /* monotonic byte counters; ring index = counter % RING_BYTES */
static volatile int streaming, lost;
static TaskHandle_t sender;
static uint64_t sent_bytes, stall_us, sender_cpu0;
static size_t max_fill;

static inline uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static inline void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

/* ------------------------------------------------------------------ Wi-Fi */
static void on_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (ap_mode) {
        if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED) printf("AP station joined\n");
        if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STADISCONNECTED) printf("AP station left\n");
        return;
    }
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        xEventGroupClearBits(ev, GOT_IP);
        esp_wifi_connect();                           /* keep trying (hotspot switched off, out of range, ...) */
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        my_ip = ((ip_event_got_ip_t *)data)->ip_info.ip;
        xEventGroupSetBits(ev, GOT_IP);
    }
}

static void wifi_init_once(void)
{
    static int done;
    if (done) return;
    done = 1;
    esp_err_t r = nvs_flash_init();                   /* Wi-Fi keeps its configuration (credentials) in NVS */
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    esp_netif_init();
    esp_event_loop_create_default();
    esp_netif_create_default_wifi_sta();
    ap_netif = esp_netif_create_default_wifi_ap();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&cfg);
    ev = xEventGroupCreate();
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_event, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_event, NULL);
    esp_wifi_set_mode(WIFI_MODE_STA);
}

static int wait_ip(char *ip, size_t iplen, int timeout_ms)
{
    EventBits_t b = xEventGroupWaitBits(ev, GOT_IP, pdFALSE, pdFALSE, pdMS_TO_TICKS(timeout_ms));
    if (!(b & GOT_IP)) return -1;
    snprintf(ip, iplen, IPSTR, IP2STR(&my_ip));
    return 0;
}

int net_wifi_connect(const char *ssid, const char *pass, char *ip, size_t iplen, int timeout_ms)
{
    wifi_init_once();
    wifi_config_t wc = {0};
    if (ssid) {                                       /* new credentials (stored in NVS by the driver) */
        memcpy(wc.sta.ssid, ssid, strnlen(ssid, sizeof wc.sta.ssid));          /* SSID may use all 32 bytes */
        if (pass) memcpy(wc.sta.password, pass, strnlen(pass, sizeof wc.sta.password));
        wc.sta.pmf_cfg.capable = true;
        wc.sta.sae_pwe_h2e = WPA3_SAE_PWE_BOTH;       /* phone hotspots may use WPA2 or WPA3 */
        if (wifi_up) {                                /* the driver refuses a new config while connecting */
            esp_wifi_stop();
            wifi_up = 0;
        }
        ap_mode = 0;
        esp_wifi_set_mode(WIFI_MODE_STA);
        xEventGroupClearBits(ev, GOT_IP);
        if (esp_wifi_set_config(WIFI_IF_STA, &wc) != ESP_OK) return -3;
    } else {                                          /* boot: use the stored credentials, if any */
        if (esp_wifi_get_config(WIFI_IF_STA, &wc) != ESP_OK || !wc.sta.ssid[0]) return -2;
        printf("WIFI trying stored network '%s'\n", (const char *)wc.sta.ssid);
    }
    if (!wifi_up) {
        esp_wifi_start();                             /* STA_START event -> connect */
        wifi_up = 1;
    }
    esp_wifi_set_ps(WIFI_PS_NONE);                    /* no modem sleep: full throughput, low latency */
    return wait_ip(ip, iplen, timeout_ms);
}

/* Access point: the laptop joins the ESP's own network (one radio hop, no phone in the path).
 * The DHCP server does not offer a router, so the laptop keeps its internet route (e.g. USB tethering). */
int net_ap_start(const char *ssid, const char *pass, int channel, int bw40, char *ip, size_t iplen)
{
    wifi_init_once();
    if (wifi_up) {
        esp_wifi_stop();
        wifi_up = 0;
    }
    ap_mode = 1;
    wifi_config_t wc = {0};
    memcpy(wc.ap.ssid, ssid, strnlen(ssid, sizeof wc.ap.ssid));
    wc.ap.ssid_len = (uint8_t)strnlen(ssid, sizeof wc.ap.ssid);
    memcpy(wc.ap.password, pass, strnlen(pass, sizeof wc.ap.password));
    wc.ap.channel = (uint8_t)channel;
    wc.ap.authmode = WIFI_AUTH_WPA2_PSK;
    wc.ap.max_connection = 2;
    wc.ap.pmf_cfg.required = false;
    esp_wifi_set_mode(WIFI_MODE_AP);
    if (esp_wifi_set_config(WIFI_IF_AP, &wc) != ESP_OK) return -1;
    esp_netif_dhcps_stop(ap_netif);
    dhcps_offer_t no_router = 0;
    esp_netif_dhcps_option(ap_netif, ESP_NETIF_OP_SET, ESP_NETIF_ROUTER_SOLICITATION_ADDRESS, &no_router, sizeof no_router);
    esp_netif_dhcps_start(ap_netif);
    if (esp_wifi_start() != ESP_OK) return -2;
    wifi_up = 1;
    esp_wifi_set_bandwidth(WIFI_IF_AP, bw40 ? WIFI_BW40 : WIFI_BW20);
    esp_netif_ip_info_t info;
    esp_netif_get_ip_info(ap_netif, &info);
    snprintf(ip, iplen, IPSTR, IP2STR(&info.ip));
    return 0;
}

/* ------------------------------------------------------------------ TCP server */
static void accept_task(void *arg)
{
    const int port = (int)(intptr_t)arg;
    int ls = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(ls, (struct sockaddr *)&a, sizeof a) || listen(ls, 1)) {
        printf("ERR tcp server on port %d\n", port);
        vTaskDelete(NULL);
        return;
    }
    for (;;) {
        int fd = accept(ls, NULL, NULL);
        if (fd < 0) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }
        int old = client_fd;
        client_fd = fd;                               /* the newest client wins */
        if (old >= 0) close(old);
    }
}

int net_server_start(uint16_t port)
{
    if (server_started) return 0;
    server_started = 1;
    return xTaskCreatePinnedToCore(accept_task, "accept", 4096, (void *)(intptr_t)port, 4, NULL, 0) == pdPASS ? 0 : -1;
}

int net_client_connected(void) { return client_fd >= 0; }

/* ------------------------------------------------------------------ streaming */
static uint64_t task_runtime_us(TaskHandle_t t)
{
    TaskStatus_t st;
    vTaskGetInfo(t, &st, pdFALSE, eInvalid);
    return st.ulRunTimeCounter;
}

static void sender_task(void *arg)
{
    for (;;) {
        ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(5));
        for (;;) {
            const uint32_t t = tail, h = ld_acq(&head);
            if (h == t) break;
            const int fd = client_fd;
            if (lost || fd < 0) {                     /* nobody to send to: drop, never block the encoder */
                lost = 1;
                st_rel(&tail, h);
                break;
            }
            const uint32_t off = t % RING_BYTES;
            uint32_t n = h - t;
            if (n > RING_BYTES - off) n = RING_BYTES - off;
            if (n > SEND_CHUNK) n = SEND_CHUNK;
            const int r = send(fd, ring + off, n, 0);   /* blocks while the TCP window is full */
            if (r <= 0) {
                lost = 1;
                continue;
            }
            sent_bytes += (uint32_t)r;
            st_rel(&tail, t + (uint32_t)r);
        }
    }
}

int net_stream_begin(void)
{
    if (client_fd < 0) return 0;
    if (!ring) ring = heap_caps_malloc(RING_BYTES, MALLOC_CAP_SPIRAM);
    if (!ring) return 0;
    if (!sender) xTaskCreatePinnedToCore(sender_task, "sender", 4096, NULL, 7, &sender, tskNO_AFFINITY);
    head = tail = 0;
    sent_bytes = stall_us = 0;
    max_fill = 0;
    lost = 0;
    sender_cpu0 = task_runtime_us(sender);
    streaming = 1;
    return 1;
}

void net_stream_write(const uint8_t *d, size_t n)
{
    if (!streaming) return;
    while (n) {
        const uint32_t h = head, used = h - ld_acq(&tail);
        if (used > max_fill) max_fill = used;
        if (used == RING_BYTES) {                     /* full: wait for the sender (counts as a stall) */
            const int64_t t0 = esp_timer_get_time();
            while (head - ld_acq(&tail) == RING_BYTES && !lost) {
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
    xTaskNotifyGive(sender);
}

void net_stream_end(net_stats_t *st)
{
    const int64_t t0 = esp_timer_get_time();
    while (head != ld_acq(&tail) && !lost) {
        xTaskNotifyGive(sender);
        vTaskDelay(1);
    }
    streaming = 0;
    memset(st, 0, sizeof *st);
    st->drain_us = esp_timer_get_time() - t0;
    st->bytes_sent = sent_bytes;
    st->stall_us = stall_us;
    st->max_fill = max_fill;
    st->sender_cpu_us = task_runtime_us(sender) - sender_cpu0;
    st->client_lost = lost;
}

uint64_t net_blast(uint64_t bytes)
{
    static uint8_t buf[SEND_CHUNK];
    for (int i = 0; i < SEND_CHUNK; i++) buf[i] = (uint8_t)(i * 7 + 1);
    uint64_t done = 0;
    while (done < bytes) {
        const int fd = client_fd;
        if (fd < 0) break;
        size_t n = bytes - done < SEND_CHUNK ? (size_t)(bytes - done) : SEND_CHUNK;
        int r = send(fd, buf, n, 0);
        if (r <= 0) break;
        done += (uint32_t)r;
    }
    return done;
}
