/* SD card mount.  See sd_card.h. */
#include "sd_card.h"

#include <dirent.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "diskio_impl.h"
#include "driver/gpio.h"
#include "driver/sdmmc_host.h"
#include "esp_vfs_fat.h"
#include "ff.h"
#include "sdmmc_cmd.h"

#define PIN_D3  GPIO_NUM_10
#define PIN_CMD GPIO_NUM_11
#define PIN_CLK GPIO_NUM_12
#define PIN_D0  GPIO_NUM_13

static sdmmc_card_t *card;

/* FatFs only understands primary MBR partitions, but Windows may put the FAT32 volume in a logical drive inside
 * an extended partition (type 0x05 / 0x0F).  So the partition table is read here and FatFs is given a disk
 * driver that starts at the FAT volume's first sector. */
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
static uint32_t le32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }

static esp_err_t find_fat_volume(void)
{
    static uint8_t s[512] __attribute__((aligned(4)));
    if (sdmmc_read_sectors(card, s, 0, 1) != ESP_OK) return ESP_FAIL;
    if (!memcmp(s + 82, "FAT32", 5) || !memcmp(s + 54, "FAT", 3)) {     /* no partition table */
        part_lba = 0;
        part_sectors = card->csd.capacity;
        return ESP_OK;
    }
    if (s[510] != 0x55 || s[511] != 0xAA) return ESP_FAIL;
    for (int i = 0; i < 4; i++) {
        const uint8_t *e = s + 446 + 16 * i;
        if (is_fat_type(e[4])) {
            part_lba = le32(e + 8);
            part_sectors = le32(e + 12);
            return ESP_OK;
        }
        if (is_ext_type(e[4])) {                                        /* first logical drive */
            static uint8_t ebr[512] __attribute__((aligned(4)));
            if (sdmmc_read_sectors(card, ebr, le32(e + 8), 1) != ESP_OK) return ESP_FAIL;
            const uint8_t *l = ebr + 446;
            if (!is_fat_type(l[4])) return ESP_FAIL;
            part_lba = le32(e + 8) + le32(l + 8);
            part_sectors = le32(l + 12);
            return ESP_OK;
        }
    }
    return ESP_FAIL;
}

esp_err_t sd_mount(void)
{
    gpio_reset_pin(PIN_D3);
    gpio_set_direction(PIN_D3, GPIO_MODE_OUTPUT);
    gpio_set_level(PIN_D3, 1);
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.max_freq_khz = SDMMC_FREQ_HIGHSPEED;
    host.flags &= ~SDMMC_HOST_FLAG_DDR;
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 1;
    slot.clk = PIN_CLK;
    slot.cmd = PIN_CMD;
    slot.d0 = PIN_D0;
    slot.d1 = slot.d2 = slot.d3 = GPIO_NUM_NC;
    slot.d4 = slot.d5 = slot.d6 = slot.d7 = GPIO_NUM_NC;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    static sdmmc_card_t raw;
    esp_err_t err = sdmmc_host_init();
    if (err == ESP_OK) err = sdmmc_host_init_slot(host.slot, &slot);
    if (err == ESP_OK) err = sdmmc_card_init(&host, &raw);
    if (err != ESP_OK) return err;
    card = &raw;
    card->host.unaligned_multi_block_rw_max_chunk_size = 64;            /* 32 KB bounce buffer for PSRAM reads */
    if (find_fat_volume() != ESP_OK) {
        printf("no FAT volume found in the partition table\n");
        return ESP_FAIL;
    }
    BYTE pdrv;
    if (ff_diskio_get_drive(&pdrv) != ESP_OK) return ESP_FAIL;
    ff_diskio_register(pdrv, &dk_impl);
    static char drv[3];
    drv[0] = (char)('0' + pdrv);
    drv[1] = ':';
    drv[2] = 0;
    esp_vfs_fat_conf_t conf = {.base_path = SD_MOUNT, .fat_drive = drv, .max_files = 2};
    FATFS *fs;
    err = esp_vfs_fat_register(&conf, &fs);
    if (err != ESP_OK) return err;
    FRESULT fr = f_mount(fs, drv, 1);
    if (fr != FR_OK) {
        printf("f_mount failed (%d)\n", (int)fr);
        return ESP_FAIL;
    }
    printf("SD: FAT volume at sector %" PRIu32 ", %" PRIu32 " MB\n", part_lba, part_sectors / 2048);
    return ESP_OK;
}

void sd_list(void)
{
    DIR *d = opendir(SD_MOUNT "/hsi");
    if (!d) {
        printf("ERR cannot open " SD_MOUNT "/hsi\nEND\n");
        return;
    }
    struct dirent *e;
    while ((e = readdir(d))) printf("FILE %s\n", e->d_name);
    closedir(d);
    printf("END\n");
}
