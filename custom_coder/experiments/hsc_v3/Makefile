# Custom line-free compressor (HSC).  Windows (MinGW): mingw32-make   Linux/macOS: make
CC ?= gcc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function

ifeq ($(OS),Windows_NT)
EXE = hsc3.exe
else
EXE = hsc3
endif

$(EXE): main.c hsc.c hsc.h npy_io.h
	$(CC) $(CFLAGS) -o $@ main.c hsc.c

clean:
	rm -f $(EXE)
