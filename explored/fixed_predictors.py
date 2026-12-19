"""Order-0 entropy of the residuals of fixed integer predictors along time, for each recording.

Each recording's middle segment is read, and up to 5 one-second chunks of it are used. For every 32nd part of the
channels (every channel when there are fewer than 32), the entropy of the residual of each predictor is computed, and
the mean over channels is printed in bits per sample with the predictor that gave the lowest value. Recordings
without a middle segment (the single-channel benchcompress arrays) are skipped.

Usage: python explored/fixed_predictors.py
"""
import numpy as np

from elc import manifest

PREDICTORS = {
    "x1": lambda x: x[1:-1],
    "2x1-x2": lambda x: 2 * x[1:-1] - x[:-2],
    "(3x1-x2)/2": lambda x: (3 * x[1:-1] - x[:-2]) >> 1,
    "(x1+x2)/2": lambda x: (x[1:-1] + x[:-2]) >> 1,
    "(7x1-3x2)/4": lambda x: (7 * x[1:-1] - 3 * x[:-2]) >> 2,
}


def entropy(r):
    _, c = np.unique(r, return_counts=True)
    p = c / c.sum()
    return -(p * np.log2(p)).sum()


def main():
    print(f"{'recording':26s} {'group':24s} " + " ".join(f"{k:>11s}" for k in PREDICTORS) + "   best")
    for r in manifest.load():
        path = r.segment_path(0.5)
        if not path.exists():
            continue
        x = np.load(path, mmap_mode="r")
        n = int(r.rate)
        hs = {k: [] for k in PREDICTORS}
        for i in range(min(5, x.shape[0] // n)):
            c = x[i * n:(i + 1) * n].astype(np.int64)
            for k, f in PREDICTORS.items():
                res = c[2:] - f(c)
                hs[k].append(np.mean([entropy(res[:, j]) for j in range(0, c.shape[1], max(1, c.shape[1] // 32))]))
        h = {k: np.mean(v) for k, v in hs.items()}
        print(f"{r.id:26s} {r.group[:24]:24s} " + " ".join(f"{h[k]:11.3f}" for k in PREDICTORS) + "   " + min(h, key=h.get),
              flush=True)


if __name__ == "__main__":
    main()
