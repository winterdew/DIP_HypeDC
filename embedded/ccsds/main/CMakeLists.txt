idf_component_register(SRCS "main.c" "ccsds_slim.c"
                       INCLUDE_DIRS "."
                       REQUIRES fatfs sdmmc esp_driver_sdmmc esp_driver_gpio esp_driver_uart esp_timer esp_hw_support esp_rom heap)
# Set CS_PROFILE=1 in the environment when building to get per-stage cycle counts in the SUM output.
if(DEFINED ENV{CS_PROFILE})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE CS_PROFILE)
endif()
# Note: compiling ccsds_slim.c with -O3 -funroll-loops was measured ~16% slower on the S3 than -O2.
# Set CS_NO_IRAM=1 to keep the dual-core consumer (cs_split_consume) in flash instead of IRAM.
if(DEFINED ENV{CS_NO_IRAM})
    target_compile_definitions(${COMPONENT_LIB} PRIVATE CS_NO_IRAM)
endif()
