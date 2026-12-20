# ephys-lossless-compression

A benchmark of lossless compression codecs for raw multichannel extracellular electrophysiology recordings, using public data from DANDI and the Allen Institute's open data on AWS, so that anyone can reproduce it.

Results are shown on a single page, https://rly.github.io/ephys-lossless-compression/ (built from [docs/index.html](docs/index.html)), and are in `results/`. A first draft of a paper is in [paper/draft.md](paper/draft.md), open work is in [TODO.md](TODO.md), and ideas that were tried, with the scripts that tried them, are in [explored/README.md](explored/README.md).

This is preliminary work from December 2026 that has not been reviewed by anyone other than the author, and the results will change as recordings and codecs are added. All timings are from one laptop.

The code, the analyses, the results page and the draft were written with Claude Opus 5.5 (Anthropic), an AI model, under the direction of Ryan Ly.

## What is measured

- **Recordings.** 51 series from 18 dandisets, the Allen Brain Observatory's Neuropixels raw data (Visual Coding, Visual Behavior and Dynamic Gating), the open data of the Allen Institute for Neural Dynamics (AIND), and the AIND ephys compression benchmark data (the recordings of Buccino et al., 2023, from AIND and the International Brain Laboratory): Neuropixels 1.0, Ultra, Opto and 2.0 probes (AP and LF bands), and silicon and polymer probes recorded with Intan and SpikeGadgets systems (16 to 512 channels, 20 to 30 kHz), plus downsampled LFP. In addition, the three raw single-channel arrays of [benchcompress](https://concept-collection.github.io/benchcompress/) (DANDI 000409, 000876 and 001290) are summarized as a group of their own. All are listed, with asset IDs and series paths, in [datasets.toml](datasets.toml).
- **Segments.** Three segments of each recording, at 20%, 50% and 80% of its length, 10 seconds long (20 seconds for LF and LFP series). Only these byte ranges are downloaded.
- **Chunks.** Each segment is split into chunks of one second of all channels, the unit that each codec compresses, as in an HDF5 or Zarr dataset chunked by time.
- **benchcompress arrays.** Each is the first 500,000 samples of one channel, compressed as a single chunk as in benchcompress, so its ratios can be compared with benchcompress results of the same name.
- **Lossless check.** Every decoded chunk is compared with the original, and all bytes that a decoder needs are counted.
- **Speed.** Encoding and decoding on one thread, in memory, in MB (10^6 bytes) of uncompressed data per second.

The codecs are listed in `src/elc/codecs.py`: gzip, Blosc2 (zstd with bitshuffle, one-channel blocks, bytedelta), the deltazig Blosc2 filter from [blosc2-deltazig](https://github.com/rly/blosc2-deltazig), the deltazig format (version 0.1, a draft) through its C library from [deltazig](https://github.com/NeurodataWithoutBorders/deltazig), pcodec in time-major and channel-major order, WavPack as used by the Allen Institute, mtscomp as used by the International Brain Laboratory, and [muxpred](https://github.com/rly/muxpred).

## Running it

The deltazig filter, the deltazig C library and muxpred are C libraries built from their own repositories. The filter and muxpred have been built and tested on macOS on Apple silicon and on Linux (on arm64, and on x86-64 under emulation), and the C library on macOS on Apple silicon only. All timings are from macOS on Apple silicon.

```bash
conda env create -f environment.yml
conda activate ephys-lossless-compression
git clone https://github.com/rly/blosc2-deltazig ../blosc2-deltazig
(cd ../blosc2-deltazig && ./build.sh && pip install -e .)
git clone https://github.com/rly/muxpred ../muxpred
(cd ../muxpred && ./build.sh && pip install -e .)
git clone https://github.com/NeurodataWithoutBorders/deltazig ../deltazig
make -C ../deltazig/c          # libzstd is found with pkg-config; DELTAZIG_LIBRARY names the library if it is elsewhere
pip install -e .
pytest tests

python -m elc.extract          # streams the segments into data/ (about 26 GB); ELC_DATA sets another directory
python -m elc.run              # results/raw/<recording>.json
python -m elc.summarize        # results/summary.csv, summary.json, benchcompress.json
python -m elc.bounds           # results/bounds.json, order-0 entropy after simple predictors
python scripts/explainer_data.py  # results/explainer.json, the data for the page's explanation of deltazig and muxpred
python scripts/make_page.py    # docs/index.html
python scripts/tables.py       # paper/tables.md, the result tables of the draft
python scripts/subset_reads.py # results/subset_reads.csv, reads of a few channels from HDF5 files
python scripts/block_length.py # results/block_length.csv, deltazig's ratio and speed by block length
python scripts/mode_choice.py  # results/mode_choice.csv, deltazig's mode chosen every 64 chunks or once per recording, estimated from results/raw
scripts/sprintz/build.sh <dir>  # builds Sprintz's x86_64 size tool from the authors' code (Rosetta 2 on Apple silicon)
python scripts/sprintz/run.py <dir>/spz_cli  # results/sprintz.csv, Sprintz's compressed sizes (no timings)
python scripts/scan_dandi.py   # results/dandi_scan.csv and .jsonl, a census of raw recordings on DANDI (slow)
python scripts/readme_figures.py  # figures of the page's explanation, for the READMEs of blosc2-deltazig and muxpred
```

`scripts/readme_figures.py` takes screenshots of docs/index.html with headless Chrome (set `CHROME` to its path outside macOS) and writes light and dark PNGs to `../blosc2-deltazig/docs` and `../muxpred/docs`.

`notebooks/not_as_acquired.ipynb` shows, for each of the six series in the "Not as acquired" group, which software wrote the stored values, the line of code that changed them, and the pattern that the change left in the values. It reads the extracted segments and the files' metadata from DANDI, and is run with `jupyter execute --inplace notebooks/not_as_acquired.ipynb`. `notebooks/rescaled_codes.ipynb` shows the same for the twenty AIND and Allen recordings in the "Neuropixels AP band, rescaled" group, whose values were rescaled without merging any two codes, and is run in the same way.

`elc.extract` takes recording IDs as arguments, and `elc.run` takes `--recordings` and `--codecs`, to run a subset.

## Results format

`results/raw/<recording>.json` has one row per segment and codec, with raw and compressed bytes, encode and decode seconds, and the time at which the row was measured, and the machine and package versions. Rows measured before the harness recorded times carry the time of the git commit that first stored their values (`timestamp_source` is `"git commit"` for these and `"run"` for the others), and the measurement came before that commit. `results/summary.json` has the per-recording totals and the per-group summaries that the page shows. `results/benchcompress.json` holds the same results as records in the format of [benchcompress](https://github.com/concept-collection/benchcompress), one per recording and codec, with sizes and times per chunk, and the time at which the last segment of the record was measured. `results/subset_reads.csv` has the time to read 1, 16, 64 or all channels of one segment from HDF5 files written with gzip and with deltazig at several block shapes, through h5py and by decompressing only the Blosc2 blocks that overlap the channels. `results/block_length.csv` has deltazig's compressed size and encode and decode seconds for each recording with blocks of 250 to 8000 samples, whole chunks, 256 KiB to 4 MiB, and `blosc2_deltazig.time_blocks` (the length the benchmark uses), each spanning all channels, with the number of rows by which Blosc2 extended each chunk to a whole number of blocks.

## License

BSD 3-Clause.
