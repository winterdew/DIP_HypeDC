/*
 * Output link to the laptop: native USB (TinyUSB CDC, ~1.1 MB/s at ~18 CPU cycles per byte).
 *
 * The compressed stream is written into a 4 MB PSRAM ring; a sender task (priority above the encoder) sends it as
 * frames of up to USB_LINK_CHUNK bytes. Small text messages (statistics, run start / end) are sent directly.
 * Frame:  0xA5 0x5A  type (u8)  len (u16 LE)  seq (u32 LE)  payload[len]
 *   type 0 = compressed stream data (seq = chunk number), 1 = statistics, 2 = run start, 3 = run end
 *   (types 1-3: ASCII "key=value ..."; own seq counter).
 */
#ifndef USB_LINK_H
#define USB_LINK_H

#include <stddef.h>
#include <stdint.h>

#define USB_LINK_CHUNK 2048
enum { USB_DATA = 0, USB_STATS = 1, USB_BEGIN = 2, USB_END = 3 };

typedef struct {
    uint64_t bytes;          /* stream bytes sent */
    uint64_t stall_us;       /* time the encoder waited for room in the ring */
    size_t max_fill;         /* peak ring fill */
    int64_t drain_us;        /* time from usb_link_end() until everything was sent */
    int dead;                /* the host stopped reading for 3 s: the rest of the stream was dropped */
} usb_link_stats_t;

int usb_link_init(void);                                 /* TinyUSB + sender task; 0 ok */
int usb_link_begin(void);                                /* start a stream; 1 ok */
void usb_link_write(const uint8_t *d, size_t n);         /* encoder output sink */
void usb_link_end(usb_link_stats_t *st);                 /* send the rest, stop */
int usb_link_send_msg(int type, const char *text);       /* 0 ok */
uint64_t usb_link_bytes_sent(void);
size_t usb_link_ring_fill(void);
size_t usb_link_ring_max(void);

#endif
