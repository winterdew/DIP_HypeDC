# Build the C CCSDS-123 encoder/decoder.  Windows (MinGW): mingw32-make   Linux/macOS: make
CC ?= gcc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -Wno-unused-parameter

ifeq ($(OS),Windows_NT)
EXE = ccsds_west.exe
else
EXE = ccsds_west
endif

$(EXE): main.c ccsds123.c ccsds123.h
	$(CC) $(CFLAGS) -o $@ main.c ccsds123.c

clean:
	rm -f $(EXE)
