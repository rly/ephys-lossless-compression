#!/bin/sh
# Builds the C helpers that the pilot scripts load with ctypes from this directory (macOS, Apple silicon).
set -e
cd "$(dirname "$0")"
cc -O3 -mcpu=apple-m1 -shared -fPIC -o libinv.dylib inv.c
cc -O3 -shared -fPIC -o libnpxpred.dylib npxpred.c
cc -O3 -mcpu=apple-m1 -shared -fPIC -o librc.dylib rc.c
cc -O3 -shared -fPIC -o liblms.dylib lms.c
cc -O3 -mcpu=apple-m1 -shared -fPIC -o libnpxfast.dylib npxfast.c
