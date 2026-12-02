/*
 * Wi-Fi station + one-client TCP server for streaming the compressed output to the laptop.
 *
 *   net_wifi_connect(ssid, pass, ...)  join a network (Wi-Fi power save off); returns 0 and the IP as text
 *   net_server_start(port)             accept task: the newest client replaces any earlier one
 *   net_stream_begin()                 if a client is connected, stream this run (returns 1), else 0
 *   net_stream_write(d, n)             called from the encoder's output sink: copies into a PSRAM ring;
 *                                      a sender task moves the ring to the socket.  Waits (and counts the
 *                                      wait) only when the ring is full.
 *   net_stream_end(&stats)             wait until everything is sent (or the client is gone)
 */
#ifndef NET_H
#define NET_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t bytes_sent;
    uint64_t stall_us;        /* time the encoder waited for room in the ring */
    size_t max_fill;          /* peak ring fill, bytes */
    int64_t drain_us;         /* time from the net_stream_end() call until the ring was empty */
    uint64_t sender_cpu_us;   /* CPU time of the sender task during the stream (FreeRTOS run-time stats) */
    int client_lost;
} net_stats_t;

int net_wifi_connect(const char *ssid, const char *pass, char *ip, size_t iplen, int timeout_ms);
int net_ap_start(const char *ssid, const char *pass, int channel, int bw40, char *ip, size_t iplen);
int net_server_start(uint16_t port);
int net_client_connected(void);
int net_stream_begin(void);
void net_stream_write(const uint8_t *d, size_t n);
void net_stream_end(net_stats_t *st);
/* send `bytes` of a fixed pattern from internal RAM as fast as possible (link / CPU test); returns bytes sent */
uint64_t net_blast(uint64_t bytes);

#endif
