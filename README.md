# ephys-lossless-compression

A benchmark of lossless compression codecs for raw multichannel extracellular electrophysiology recordings, using public data from DANDI, the Allen Institute's open data on AWS, figshare and Zenodo, so that anyone can reproduce it.

Results are shown on a single page, https://rly.github.io/ephys-lossless-compression/ (built from [docs/index.html](docs/index.html)), and are in `results/`. A first draft of a paper is in [paper/draft.md](paper/draft.md), open work is in [TODO.md](TODO.md), and ideas that were tried, with the scripts that tried them, are in [explored/README.md](explored/README.md).

This is preliminary work from December 2026 and January 2027 that has not been reviewed by anyone other than the author, and the results will change as recordings and codecs are added. All timings are from one laptop.

The code, the analyses, the results page and the draft were written with Claude Opus 5.5 and Claude Opus 5.6 (Anthropic), AI models, under the direction of Ryan Ly.

## What is measured

- **Recordings.** 91 series from 24 dandisets, the Allen Brain Observatory's Neuropixels raw data (Visual Coding, Visual Behavior and Dynamic Gating), the open data of the Allen Institute for Neural Dynamics (AIND), the AIND ephys compression benchmark data (the recordings of Buccino et al., 2023, from AIND and the International Brain Laboratory), two datasets on figshare and two on Zenodo: Neuropixels 1.0, Ultra, Opto and 2.0 probes (AP and LF bands), and silicon and polymer probes recorded with Intan and SpikeGadgets systems (16 to 512 channels, 20 to 30 kHz), plus downsampled LFP. In addition, the three raw single-channel arrays of [benchcompress](https://concept-collection.github.io/benchcompress/) (DANDI 000409, 000876 and 001290) are summarized as a group of their own. All are listed, with asset IDs and series paths, in [datasets.toml](datasets.toml).
- **Segments.** Three segments of each recording, at 20%, 50% and 80% of its length, 10 seconds long (20 seconds for LF and LFP series). Only these byte ranges are downloaded.
- **Chunks.** Each segment is split into chunks of one second of all channels, the unit that each codec compresses, as in an HDF5 or Zarr dataset chunked by time.
- **benchcompress arrays.** Each is the first 500,000 samples of one channel, compressed as a single chunk as in benchcompress, so its ratios can be compared with benchcompress results of the same name.
- **Lossless check.** Every decoded chunk is compared with the original, and all bytes that a decoder needs are counted.
- **Speed.** Encoding and decoding on one thread, in memory, in MB (10^6 bytes) of uncompressed data per second.

The codecs are listed in `src/elc/codecs.py`: gzip, Blosc2 (zstd with bitshuffle, one-channel blocks, bytedelta) through the chunk library of [blosc2-deltazig](https://github.com/rly/blosc2-deltazig), which calls c-blosc2 the way the HDF5-Blosc2 filter does, the deltazig format (version 0.1, a draft) through its C library from [deltazig](https://github.com/NeurodataWithoutBorders/deltazig), the same format with the value maps and the prediction of its [pull request 13](https://github.com/NeurodataWithoutBorders/deltazig/pull/13), which is open and may change (`deltazig-pr13` with its default options, and `deltazig-pr13-prediction` with prediction turned on), the format with column groups of fewer than all channels (a proposed extension, built from the specification's `column-groups` branch), pcodec in time-major and channel-major order, WavPack as used by the Allen Institute, mtscomp as used by the International Brain Laboratory, and [muxpred](https://github.com/rly/muxpred).

## Running it

blosc2-deltazig (for the Blosc2 configurations), the deltazig C library and muxpred are C libraries built from their own repositories. blosc2-deltazig and muxpred have been built and tested on macOS on Apple silicon and on Linux (on arm64, and on x86-64 under emulation), and the deltazig C library on macOS on Apple silicon and, in its repository's continuous integration, on Linux on x86-64 (in 64-bit and 32-bit builds). The deltazig-v0.1 configurations were measured with commit 5e2a820 of the deltazig repository's main branch, the deltazig-pr13 configurations with commit 6cd01a3 of its pull request 13, and the configurations named deltazig-groups with commit 54380af of its `column-groups` branch, which also provides the region decoding of `scripts/subset_reads.py`. Later commits of both branches changed the C interface, so build the measured commits. Commit 54380af has column groups but no split, and the wrapper in `src/elc` has passed the split to that branch since 54e7ebc, so commands that use the 54380af library need the wrapper from 81f56a0, as shown below. Each row of the results records the commit. Without `--codecs`, `elc.run` runs the deltazig configurations that the library named by `DELTAZIG_LIBRARY` supports (deltazig-v0.1, deltazig-pr13 or deltazig-groups) and skips the others, and it refuses a library that is older than its source files, because the commit recorded for it would be wrong. All timings are from macOS on Apple silicon, except the files from a cloud machine that are named below.

```bash
conda env create -f environment.yml
conda activate ephys-lossless-compression
git clone https://github.com/rly/blosc2-deltazig ../blosc2-deltazig
(cd ../blosc2-deltazig && ./build.sh && pip install -e .)
git clone https://github.com/rly/muxpred ../muxpred
(cd ../muxpred && ./build.sh && pip install -e .)
git clone https://github.com/NeurodataWithoutBorders/deltazig ../deltazig
git -C ../deltazig checkout 5e2a820  # the measured commit, whose C interface the wrapper in src/elc expects
make -C ../deltazig/c          # libzstd is found with pkg-config; DELTAZIG_LIBRARY names the library if it is elsewhere
git -C ../deltazig worktree add --detach ../deltazig-column-groups 54380af && make -C ../deltazig-column-groups/c  # the measured commit of the column-groups branch
git -C ../deltazig fetch origin pull/13/head && git -C ../deltazig worktree add --detach ../deltazig-pr13 6cd01a3 && make -C ../deltazig-pr13/c  # the measured commit of pull request 13
pip install -e .
pytest tests

python -m elc.extract          # streams the segments into data/ (about 49 GB); ELC_DATA sets another directory
python -m elc.run              # results/raw/<recording>.json

# commands that use the library of pull request 13
DELTAZIG_LIBRARY=../deltazig-pr13/c/build/libdeltazig.dylib pytest tests  # the deltazig-pr13 configurations
DELTAZIG_LIBRARY=../deltazig-pr13/c/build/libdeltazig.dylib python -m elc.run --codecs deltazig-pr13 deltazig-pr13-prediction

# commands that use the library of the column-groups branch at 54380af, with the wrapper that fits it
git checkout 81f56a0 -- src/elc/codecs.py src/elc/deltazig_c.py
DELTAZIG_LIBRARY=../deltazig-column-groups/c/build/libdeltazig.dylib pytest tests  # the deltazig-groups configurations
DELTAZIG_LIBRARY=../deltazig-column-groups/c/build/libdeltazig.dylib python -m elc.run --codecs deltazig-groups-64ch deltazig-groups-16ch deltazig-groups-1ch
DELTAZIG_LIBRARY=../deltazig-column-groups/c/build/libdeltazig.dylib python scripts/subset_reads.py  # results/subset_reads.csv, reads of a few channels from HDF5 files
DELTAZIG_LIBRARY=../deltazig-column-groups/c/build/libdeltazig.dylib python scripts/group_timing.py  # results/group_timing.csv, column groups of 64, 16 and 1 channel and all channels, timed in turn
git checkout HEAD -- src/elc/codecs.py src/elc/deltazig_c.py

python -m elc.summarize        # results/summary.csv, summary.json, benchcompress.json
python -m elc.bounds           # results/bounds.json, order-0 entropy after simple predictors
python scripts/explainer_data.py  # results/explainer.json, the data for the page's explanation of deltazig and muxpred
python scripts/make_page.py    # docs/index.html
python scripts/tables.py       # paper/tables.md, the result tables of the draft
python scripts/block_length.py # results/block_length.csv, the deltazig format's ratio and speed by tile length
python scripts/split_rules.py  # results/split_rules.csv, the deltazig format's ratio with other rules for the split, in mode 0 (slow)
python scripts/split_rules.py --mode trial  # results/split_rules_modetrial.csv, the same with the trial of the mode (slow)
python scripts/chunk_length.py # results/chunk_length.csv, ratios and speeds of the LF band and LFP in chunks of 1, 4 and 10 s
python scripts/long_tiles.py   # results/long_tiles.csv, deltazig on the same chunks with tiles longer than recommended
python scripts/split_timing.py # results/split_timing.csv, speeds of deltazig with and without the split, timed alternately
python scripts/library_timing.py <base>/libdeltazig.dylib <new>/libdeltazig.dylib --out results/library_timing_<name>.csv  # two builds of the deltazig library on the same chunks, timed alternately
scripts/sprintz/build.sh <dir>  # builds Sprintz's x86_64 size tool from the authors' code (Rosetta 2 on Apple silicon)
python scripts/sprintz/run.py <dir>/spz_cli  # results/sprintz.csv, Sprintz's compressed sizes (no timings)
python scripts/scan_dandi.py   # results/dandi_scan.csv and .jsonl, a census of raw recordings on DANDI (slow)
python scripts/readme_figures.py  # figures of the page's explanation, for the deltazig repository's docs and muxpred's README
```

The scripts below measure [pull request 13](https://github.com/NeurodataWithoutBorders/deltazig/pull/13) of the deltazig repository, which adds value maps, prediction and checksums to the format, against the commit of the main branch before it. The results behind that pull request are in the files that they name. They were measured with commit 24a4517 of it, which used the predictor by default and ranks for smaller savings, and not with the later commit of the deltazig-pr13 configurations.

```bash
git -C ../deltazig worktree add --detach ../deltazig-main 3bea207 && make -C ../deltazig-main/c
git -C ../deltazig worktree add --detach ../deltazig-pr13-24a4517 24a4517 && make -C ../deltazig-pr13-24a4517/c
LIBRARIES="../deltazig-main/c/build/libdeltazig.dylib ../deltazig-pr13-24a4517/c/build/libdeltazig.dylib"  # .so on Linux

python scripts/library_ratios.py $LIBRARIES  # results/library_ratios.csv, ratios on every segment, each decoded and compared; streams the segments that are not in data/
python scripts/library_ratios.py --summarize results/library_ratios.csv  # its tables again
python scripts/chunk_timing.py $LIBRARIES --recordings $(cat scripts/timed_recordings.txt)  # results/chunk_timing.csv, speeds on 18 chunks of one second, against pcodec
python scripts/chunk_timing.py $LIBRARIES --recordings $(cat scripts/timed_recordings.txt) --channels 64 80 96 112 --rounds 7 --out results/chunk_timing_few_channels.csv
pip install -e ".[images]"
python scripts/fetch_images.py  # excerpts of elevation, satellite and climate data, into data/images (about 520 MB)
python scripts/image_compression.py $LIBRARIES  # results/image_compression.csv, ratios and speeds on them
pip install zstandard xxhash
python scripts/format_figures.py --deltazig ../deltazig-pr13-24a4517  # figures of value maps and prediction, into docs/ of that worktree; needs headless Chrome (CHROME)
```

In `results/library_ratios.csv`, the 62 recordings with `new_commit` b70c6a3 were measured by an earlier version of the script, and the other 32 by this one with commit 24a4517. The C library of the two commits differs in one comment, and 15 segments measured with both have the same sizes. `results/chunk_timing.csv`, `results/chunk_timing_few_channels.csv` and `results/image_compression.csv` are from one cloud virtual machine with an Intel Xeon processor.

`results/library_ratios_default.csv` and `results/chunk_timing_default.csv` are from the same scripts with later commits of that pull request (2164d3b and 07d8c71), whose default options leave out the predictor and use a value map only if it saves 10%. Their columns and rows named `no_predictor` are the default options. The first has the 36 recordings whose chunks had value maps at commit 24a4517 without a predictor, because the chunks of the other 58 do not change. Commit 07d8c71 finds the value maps faster and gives the same sizes, and its C library is that of 6cd01a3. To measure them again, name the library of ../deltazig-pr13 and another file with `--out`.

`results/chunk_timing_m1.csv` has the speeds on an Apple M1 Pro, of commit c92330e of that pull request. They were measured by an earlier version of `scripts/chunk_timing.py` with the same chunks and options, in two runs of 3 rounds with all channels and of 5 with fewer.

`scripts/readme_figures.py` takes screenshots of docs/index.html with headless Chrome (set `CHROME` to its path outside macOS) and writes light and dark PNGs to `../deltazig/docs` and `../muxpred/docs`.

`notebooks/not_as_acquired.ipynb` shows, for five of the six series in the "Not as acquired" group, which software wrote the stored values, the line of code that changed them, and the pattern that the change left in the values. It reads the extracted segments and the files' metadata from DANDI, and is run with `jupyter execute --inplace notebooks/not_as_acquired.ipynb`. `notebooks/rescaled_codes.ipynb` shows the same for the twenty AIND and Allen recordings in the "Neuropixels 1.0 AP band, rescaled" and "Neuropixels 2.0, rescaled" groups and the five Allen recordings in the "Neuropixels LF band, rescaled" group, whose values were rescaled without merging any two codes, and is run in the same way. `notebooks/open_ephys_np2_scale.ipynb` documents a Neuropixels 2.0 recording that was measured and then left out of the benchmark, because its values were stored with the step of a 14-bit probe although the probe has a 12-bit converter. It downloads what it needs.

`elc.extract` takes recording IDs as arguments, and `elc.run` takes `--recordings` and `--codecs`, to run a subset.

## Decoding within a preprocessing pass

`scripts/preprocessing_pass.py` times one SpikeInterface pass (band-pass filter, global median reference and whitening, in float32, on one thread) over 15 s of each of four Neuropixels AP recordings, with the chunks stored in HDF5 files. No HDF5 filter of deltazig exists, so every codec is read in the same way, by direct chunk reads followed by decoding in Python's process. Reading gzip in this way took within 1% of the time of reading it through h5py. The files were in the operating system's cache, and the output was discarded. The table has the ranges over the four recordings of the medians of five rounds.

| Codec | Share of the pass spent on decoding | Share with a cache of three chunks |
|---|---|---|
| gzip 4 | 20% to 30% | 8% to 13% |
| pcodec 12 | 10% | 4% |
| deltazig pull request 13, default | 4% to 6% | 1% to 2% |
| deltazig pull request 13, with prediction | 7% to 8% | 2% to 3% |

With prediction, the pass took 2% to 3% longer than with deltazig's default options, and about 1% longer with the cache. The filter needs samples on both sides of each window of one second, so each window touches three chunks, and HDF5's default chunk cache is smaller than one of these chunks. Each chunk is therefore decoded about three times, unless the reader keeps the last chunks. The shares were the same within 1 percentage point with eight passes running at once (`results/preprocessing_pass_parallel.csv`, two recordings). The pass took about 0.8 s per second of recording. A faster pass, such as one on a GPU, would spend a larger share on decoding, and the later steps of spike sorting are not included.

```bash
pip install spikeinterface  # 0.106.2 was used, in an environment of its own
DELTAZIG_LIBRARY=../deltazig-pr13/c/build/libdeltazig.dylib python scripts/preprocessing_pass.py --workdir <dir> --check-h5py  # results/preprocessing_pass.csv
python scripts/preprocessing_pass.py --summarize results/preprocessing_pass.csv
```

For `results/preprocessing_pass_parallel.csv`, eight copies of the script ran at once with `--rounds 2` and `--seed` 10 to 17, each on one recording and with its own `--workdir` and `--out`. Both files were measured with commit 8263cea of pull request 13.

## How much the timings vary

`scripts/timing_variation.py` measures three codecs on eight recordings 16 times, each time in a new process and in a shuffled order, with the procedure of `elc.run`. deltazig-pr13 is measured under two names in each repeat. The table has the differences between two measurements of the same codec on the same data, as the 95th percentile and the largest over all pairs of repeats.

| Compared | Encoding: 95th percentile | Encoding: largest | Decoding: 95th percentile | Decoding: largest |
|---|---|---|---|---|
| One AP recording (4 recordings) | 7% | 12% | 9% | 16% |
| One other recording (2 LF band, 1 LFP, 1 wideband) | 29% | 91% | 1% | 3% |
| Mean over the 8 recordings | 5% | 10% | 2% | 3% |

The large differences in encoding are from xiao-ephys77-lfp, whose chunks are 64 kB. Without it, no encoding speed differed by more than 12%. Measuring two codecs right after each other did not remove the differences: on the AP band, the two names of deltazig-pr13 still differed by up to 12% in decoding. Keeping the shortest of three repeats did not remove them either. On one AP recording, a difference in speed of less than about 15% from single runs is therefore not reliable. A difference in the mean over eight recordings is reliable from about 3% in decoding and 10% in encoding.

```bash
DELTAZIG_LIBRARY=../deltazig-pr13/c/build/libdeltazig.dylib python scripts/timing_variation.py  # results/timing_variation.csv
```

## Results format

`results/raw/<recording>.json` has one row per segment and codec, with raw and compressed bytes, encode and decode seconds, and the time at which the row was measured, and the machine and package versions. Rows of the deltazig C library also record the commit that the library was built from (with `-dirty` if its source files differed from that commit) and the version of libzstd (`library`), because a file's versions are those of its latest run. Rows measured before the harness recorded times carry the time of the git commit that first stored their values (`timestamp_source` is `"git commit"` for these and `"run"` for the others), and the measurement came before that commit. `results/summary.json` has the per-recording totals and the per-group summaries that the page shows. `results/benchcompress.json` holds the same results as records in the format of [benchcompress](https://github.com/concept-collection/benchcompress), one per recording and codec, with sizes and times per chunk, and the time at which the last segment of the record was measured. `results/subset_reads.csv` has the time to read 1, 16, 64 or all channels of one segment from HDF5 files written with gzip, through h5py, and with the deltazig format in column groups of all, 64, 16 or 1 channels, by decoding whole chunks and by decoding only the tiles that hold the channels. `results/block_length.csv` has the deltazig format's compressed size and encode and decode seconds for each recording with tiles of 250 to 8000 samples, whole chunks, 256 KiB to 4 MiB, and the length that the specification recommends, each spanning all channels, with the length of the last tile of each chunk.

## License

BSD 3-Clause.
