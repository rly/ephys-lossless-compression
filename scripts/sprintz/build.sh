#!/bin/sh
# Build spz_cli, which reports Sprintz's compressed sizes, from the Sprintz authors' benchmark fork of lzbench
# (Sprintz and the Huff0 coder of zstd 1.4), for x86_64 with AVX2 and BMI2, as the Sprintz code requires.
# On Apple silicon the binary runs under Rosetta 2.
# Usage: scripts/sprintz/build.sh <work directory>
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$1
commit=580c4f0
mkdir -p "$work"
cd "$work"
[ -d lzbench ] || git clone -q https://github.com/dblalock/lzbench.git lzbench
git -C lzbench checkout -q "$commit"
mkdir -p obj
flags="-arch x86_64 -O3 -DNDEBUG -mavx2 -mbmi2 -Wno-everything"
for s in univariate_8b delta predict sprintz_delta sprintz_delta_rle sprintz_xff sprintz_xff_rle sprintz_delta_lowdim \
         sprintz_xff_lowdim sprintz format; do
    clang++ $flags -std=c++14 -c lzbench/sprintz/$s.cpp -o obj/$s.o
done
z=lzbench/zstd/lib
for s in common/entropy_common common/error_private common/fse_decompress common/debug compress/fse_compress \
         compress/hist compress/huf_compress decompress/huf_decompress; do
    clang $flags -I$z/common -c $z/$s.c -o obj/$(basename $s).o
done
clang++ $flags -std=c++14 -Ilzbench/sprintz -Ilzbench "$here/spz_cli.cpp" obj/*.o -o spz_cli
echo "built $work/spz_cli"
