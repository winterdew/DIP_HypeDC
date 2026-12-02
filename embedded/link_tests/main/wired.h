/*
 * Wired output links for the demo: native USB (TinyUSB CDC) and UART0 (CH343 bridge), used together.
 *
 * The compressed stream goes into a PSRAM ring; one sender task per link takes the next chunk (up to
 * WIRED_CHUNK bytes) and sends it as a frame
 *     0xA5 0x5A  type (u8)  len (u16 LE)  seq (u32 LE)  payload[len]
 * so the faster link carries more chunks; the laptop reorders the data frames by seq.
 * Types: 0 data (seq = data chunk number), 1 statistics, 2 run start, 3 run end (ASCII "key=value ...",
 * USB only, own seq counter).  The demo uses the USB link only (the UART link costs a whole core).  On UART0, frames
 * and text lines share the port: text is ASCII and never contains 0xA5, and each frame is written
 * with one driver call (atomic with respect to printf, which also goes through the driver).
 */
#ifndef WIRED_H
#define WIRED_H

#include <stddef.h>
#include <stdint.h>

#define WIRED_CHUNK 2048
#define WIRED_HDR 9
enum { WIRED_DATA = 0, WIRED_STATS = 1, WIRED_BEGIN = 2, WIRED_END = 3 };

typedef struct {
    uint64_t bytes[2];        /* payload bytes per link: [0] USB, [1] UART */
    uint32_t frames[2];
    uint64_t stall_us;        /* encoder waited for room in the ring */
    size_t max_fill;
    int64_t drain_us;
    int dead[2];              /* link gave up (host not reading) */
} wired_stats_t;

int wired_init(void);                                  /* TinyUSB CDC; call once at boot */
int wired_stream_begin(int use_usb, int use_uart);     /* returns 1 if at least one link is on */
void wired_stream_write(const uint8_t *d, size_t n);
void wired_stream_end(wired_stats_t *st);
int wired_active(void);
int wired_send_msg(int type, const char *text);         /* small text message frame on USB */
uint64_t wired_bytes_sent(void);
size_t wired_ring_fill(void);
size_t wired_ring_max(void);

#endif
