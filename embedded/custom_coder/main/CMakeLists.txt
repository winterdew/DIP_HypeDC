idf_component_register(SRCS "main.c" "hsc_esp.c"
                       INCLUDE_DIRS "."
                       REQUIRES fatfs sdmmc esp_driver_sdmmc esp_driver_gpio esp_driver_uart esp_timer esp_hw_support esp_rom heap)
# Set HSC_PROFILE=1 in the environment when building to get per-stage cycle counts in the SUM output.
if(DEFINED ENV{HSC_PROFILE})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE HSC_PROFILE)
endif()
# Set HSC_STAGE=1 to copy each input line from PSRAM to internal RAM before encoding (experiment).
if(DEFINED ENV{HSC_STAGE})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE HSC_STAGE)
endif()
# Set HSC_A_FLASH=1 to keep the producer (pass 1 / core A) code in flash instead of IRAM.
if(DEFINED ENV{HSC_A_FLASH})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE HSC_A_FLASH)
endif()
