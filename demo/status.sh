#!/bin/bash
# One line per Pi: the pim-serve rank, its resident memory, and the 5 V input.
for p in 1 2 3 4; do
  ssh pi$p 'printf "%s  rank %s  RSS %4d MB  5V %.2f V  uptime %s\n" "$(hostname)" "$(pgrep -a pim-serve | sed "s/.*--rank \([0-9]\).*/\1/")" "$(( $(ps -o rss= -C pim-serve | head -1) / 1024 ))" "$(vcgencmd pmic_read_adc EXT5V_V | sed "s/.*=//; s/V//")" "$(uptime -p | sed "s/up //")"' 2>/dev/null
done
