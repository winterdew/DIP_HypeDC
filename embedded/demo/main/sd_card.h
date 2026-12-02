/*
 * SD card (SDMMC 1-bit, 40 MHz) mounted at /sd, with the captures in /sd/hsi/<name>.bip.
 * Wiring: CS/DAT3 GPIO10 (driven high), CMD GPIO11, CLK GPIO12, DAT0 GPIO13.
 */
#ifndef SD_CARD_H
#define SD_CARD_H

#include "esp_err.h"

#define SD_MOUNT "/sd"

esp_err_t sd_mount(void);
void sd_list(void);          /* prints "FILE <name>" for every file in /sd/hsi, then "END" */

#endif
