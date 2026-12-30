#!/bin/bash
# Build the C prototypes into build/. Needs a C compiler and libzstd (found with pkg-config, or under the prefix ZSTD).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
CC=${CC:-cc}
if [ -n "${ZSTD:-}" ]; then Z="-I$ZSTD/include -L$ZSTD/lib -Wl,-rpath,$ZSTD/lib"; else Z="$(pkg-config --cflags --libs-only-L libzstd)"; fi
if [ "$(uname -s)" = Darwin ]; then E=dylib; else E=so; fi
if [ "$(uname -m)" = x86_64 ]; then BASE="-march=x86-64"; WIDE="-march=x86-64-v3"; else BASE=""; WIDE=""; fi
jobs=()
lib() { out=$1; src=$2; shift 2; $CC -O3 -shared -fPIC -Iranks_prediction "$@" -o "build/$out.$E" "$src" $Z -lzstd -lm & jobs+=($!); }

for k in 24 32; do
  lib "libxc2-$k" cross_channel/xc2.c $BASE -DNK=$k           # slot order of Neuropixels 1.0 (24) and 2.0 (32)
  lib "libxc2-$k-wide" cross_channel/xc2.c $WIDE -DNK=$k      # the same with AVX2
done
if [ "$(uname -m)" = x86_64 ]; then                           # the first version, with channel groups, has x86 code only
  lib libxc cross_channel/xc.c $BASE
  lib libxc-wide cross_channel/xc.c $WIDE
fi
lib librp5 ranks_prediction/rp.c $WIDE                        # ranks and prediction (version 5)
lib librp6 ranks_prediction/rp6.c $WIDE                       # with the shared signal and noise groups (version 6)
lib librp6-nogroups ranks_prediction/rp6.c $WIDE -DNOGRP=1
lib librp6-noshared ranks_prediction/rp6.c $WIDE -DNOCM=1
lib libresiduals6 ranks_prediction/residuals6.c $WIDE
for j in "${jobs[@]}"; do wait "$j"; done   # some files take a minute
echo "built build/*.$E"
