/*
 * Live compression demo (embedded/demo), driven by the laptop app in demo_webapp/.
 *
 * The board reads a HYPSO-1 capture from its SD card at a chosen frame rate (the sensor's line rate), compresses
 * it in real time with the line-free coder A3 on both cores, and streams the compressed bytes and live statistics
 * to the laptop over native USB (see usb_link.h for the frame format).
 *
 * Ports: UART0 via the CH343 bridge (115200 baud) for commands and status text; native USB (TinyUSB CDC) for the
 * stream.  Commands (one line each; every reply ends with "END", then the board prints "READY"):
 *   demo <doha|palliser|erie|santarem|finnmark> <max error, -1 = lossless> <fps 1..30>
 *        replies "DEMO started ...", runs the capture (see run.c), then "SUM key=value ..." and "END".
 *        During the run, "stop" ends it at the current line.
 *   ping  -> "PONG"     (the laptop app checks that the demo firmware is running)
 *   ls    -> "FILE <name>" for every file in /sd/hsi
 *
 * Code: main.c (boot, commands), run.c (one run), usb_link.c (USB stream), sd_card.c (SD card),
 * hsc_esp.c / hsc_esp.h (the encoder: a copy of embedded/custom_coder/main, keep in sync).
 */
#include <stdio.h>
#include <string.h>

#include "driver/uart.h"
#include "driver/uart_vfs.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "run.h"
#include "sd_card.h"
#include "usb_link.h"

static const char *const CAPTURES[][2] = {          /* demo name -> file in /sd/hsi */
    {"doha", "doha.bip"},
    {"palliser", "palliser.bip"},
    {"palliserIslands", "palliser.bip"},
    {"erie", "erie.bip"},
    {"santarem", "santarem.bip"},
    {"finnmark", "finnmark.bip"},
};

static void read_line(char *line, size_t size)
{
    size_t len = 0;
    for (;;) {
        uint8_t c;
        if (uart_read_bytes(UART_NUM_0, &c, 1, portMAX_DELAY) != 1) continue;
        if (c == '\n' || c == '\r') {
            if (len) break;
            continue;
        }
        if (len < size - 1) line[len++] = (char)c;
    }
    line[len] = 0;
}

static void cmd_demo(const char *args)
{
    char cap[24] = {0};
    int m = -1, fps = 12;
    const char *file = NULL;
    if (sscanf(args, "%23s %d %d", cap, &m, &fps) >= 1)
        for (size_t i = 0; i < sizeof CAPTURES / sizeof CAPTURES[0]; i++)
            if (!strcmp(cap, CAPTURES[i][0])) file = CAPTURES[i][1];
    if (!file || m < -1 || m > 1000 || fps < 1 || fps > 30) {
        printf("ERR usage: demo <doha|palliser|erie|santarem|finnmark> <max error, -1 = lossless> <fps 1..30>\nEND\n");
        return;
    }
    run_demo(cap, file, m, fps);
}

void app_main(void)
{
    uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0);
    uart_vfs_dev_use_driver(UART_NUM_0);          /* printf and the stop watcher share the UART driver */
    printf("\nHSC demo\n");
    esp_err_t err = sd_mount();
    printf("SD mount: %s\n", esp_err_to_name(err));
    printf("USB CDC: %s\n", usb_link_init() == 0 ? "ok" : "FAILED");
    printf("internal RAM free %u (largest block %u), PSRAM free %u\n",
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));

    char line[160];
    for (;;) {
        printf("READY\n");
        fflush(stdout);
        read_line(line, sizeof line);
        if (!strncmp(line, "demo ", 5)) cmd_demo(line + 5);
        else if (!strcmp(line, "ping")) printf("PONG\nEND\n");
        else if (!strcmp(line, "ls")) sd_list();
        else printf("ERR unknown command: %s\nEND\n", line);
    }
}
