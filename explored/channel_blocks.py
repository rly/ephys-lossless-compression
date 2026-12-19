"""deltazig with blocks of 16 or 64 channels at full chunk height, against one-channel blocks and blocks of 2000
samples by 16 or all channels.

For each recording, every segment is compressed in one-second chunks with each block shape, and the compression ratio
and the encoding and decoding speeds (MB/s of uncompressed data, one thread) are printed.

Usage: python explored/channel_blocks.py [recording ID ...]
"""
import sys

import numpy as np

from elc import manifest
from elc.codecs import F, blosc2_codec
from elc.run import run_chunked

DEFAULT = ["ibl-cshl047-ap", "keyes-ceanpx01-ap", "buzsaki-ms21-128", "xiao-ephys77-32", "ibl-cshl047-lf",
           "jazayeri-perle-lf", "buzsaki-ms21-lfp"]
SHAPES = [("1ch", lambda s: (s[0], 1)), ("16ch", lambda s: (s[0], min(16, s[1]))),
          ("64ch", lambda s: (s[0], min(64, s[1]))), ("2000x16", lambda s: (min(2000, s[0]), min(16, s[1]))),
          ("2000xall", lambda s: (min(2000, s[0]), s[1]))]


def main():
    codecs = [(n, blosc2_codec(f"deltazig-{n}", "", (F.DELTAZIG, F.SHUFFLE), 1, b, family="deltazig")) for n, b in SHAPES]
    recs = {r.id: r for r in manifest.load()}
    print(f"{'recording':22s} " + " ".join(f"{n:>20s}" for n, _ in SHAPES))
    print(f"{'':22s} " + " ".join(f"{'ratio  enc  dec':>20s}" for _ in SHAPES))
    for rid in sys.argv[1:] or DEFAULT:
        rec = recs[rid]
        out = []
        for _, c in codecs:
            raw = comp = es = ds = 0
            for path in rec.segment_paths():
                x = np.load(path)
                k, nb, e, d = run_chunked(c, x, rec.chunk_samples)
                raw += k * rec.chunk_samples * x.shape[1] * 2
                comp += nb
                es += e
                ds += d
            out.append(f"{raw / comp:6.3f} {raw / es / 1e6:5.0f} {raw / ds / 1e6:5.0f}")
        print(f"{rid:22s} " + " ".join(f"{o:>20s}" for o in out), flush=True)


if __name__ == "__main__":
    main()
