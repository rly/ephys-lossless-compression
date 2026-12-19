"""Rewrite part of a deltazig dataset through h5py and compare the chunk sizes before and after.

A synthetic (60000, 64) int16 random walk is written with blosc2_deltazig.write_dataset in chunks of (30000, 64).
The first chunk is then assigned the same values through h5py, which compresses it with the filter's cd_values, and
the sizes of both chunks are printed, along with the size of the same chunk compressed with shuffle and zstd alone.

Usage: python explored/h5py_rewrite.py OUT.h5
"""
import sys

import blosc2_deltazig as bd
import h5py
import numpy as np


def main():
    bd.use_plugin()
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.integers(-20, 21, size=(60000, 64)), axis=0).astype(np.int16)
    with h5py.File(sys.argv[1], "w") as f:
        bd.write_dataset(f, "x", x, chunks=(30000, 64))
        d = f["x"]
        before = [d.id.get_chunk_info(i).size for i in range(2)]
        d[:30000] = x[:30000]
        after = [d.id.get_chunk_info(i).size for i in range(2)]
        print("chunk sizes before", before, "after", after)
        print("values intact:", np.array_equal(d[:], x))
        p = bd.encode_chunk(x[:30000], bd.time_blocks((30000, 64)), filters=(bd.Filter.SHUFFLE,), codec=bd.Codec.ZSTD,
                            clevel=1)
        print("plain shuffle+zstd chunk size", len(p))


if __name__ == "__main__":
    main()
