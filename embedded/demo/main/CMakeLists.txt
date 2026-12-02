# hsc_esp.c / hsc_esp.h are copies of embedded/custom_coder/main (the verified encoder); keep them in sync.
idf_component_register(SRCS "main.c" "run.c" "usb_link.c" "sd_card.c" "hsc_esp.c"
                       INCLUDE_DIRS "."
                       REQUIRES fatfs sdmmc esp_driver_sdmmc esp_driver_gpio esp_driver_uart esp_timer esp_hw_support heap)
# Core A (pass 1) code in flash, core B in IRAM: the fastest placement measured for A3S (results/esp32_dual).
target_compile_definitions(${COMPONENT_LIB} PRIVATE HSC_A_FLASH)
