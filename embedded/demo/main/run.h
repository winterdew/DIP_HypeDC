/*
 * One demo run: a HYPSO-1 capture read from the SD card at `fps` lines per second, compressed with A3 on both
 * cores (band split at band 110), streamed over USB with live statistics.  Blocks until the run is over;
 * "stop" on the UART ends it early.
 */
#ifndef RUN_H
#define RUN_H

/* capture: name reported to the laptop; file: name in /sd/hsi; abs_limit: max error, -1 = lossless */
void run_demo(const char *capture, const char *file, int abs_limit, int fps);

#endif
