# TODO

## Data

- [ ] Optical physiology (two-photon calcium imaging, widefield, voltage imaging) and other data types (behavior video, EEG, ECoG, intracellular recordings). Ephys comes first.
- [ ] More Neuropixels 2.0 recordings. DANDI 001470 (Neuropixels 2.0 four-shank probes, NP2014) is the only one so far; add single-shank 2.0 data and check that 2.0 probes, which multiplex their ADCs differently from 1.0, get a model of their own in muxpred.
- [ ] Jazayeri lab DANDI 000897 cannot be used as deposited. Its `acquisition/ElectricalSeriesVP0` is declared as float64 with 32 columns, but the bytes are int16 samples. Read as float64, the values are NaN or near 1e-308, and read as int16 they look like a normal extracellular signal. In the file checked from sub-mahler, whose probe is listed as a 64-channel V-Probe, the layout that fits best is 2 consecutive samples of 64 channels in each stored row. In files from sub-amadeus, the dandi-compute team found 4 consecutive samples of 32 channels in each row (assessment of 2026-11-30 in dandi-compute/dandi-compute-core, docs/assessments/2026-11-30.md), and they report the same problem in the lab's DANDI 001275. The files therefore declare a quarter or a half of their true duration. No conversion code is public. Add the recording only after the series has been rewritten as int16 by the dandiset owners.
- [ ] Allen Institute raw data: the Visual Coding `spike_band.dat` files on S3 are common-median referenced, and the `lfp_band.dat` values span more than 10 bits. Find truly raw Allen recordings and document what processing the Visual Coding files went through. The `allen-brain-observatory` bucket also has `raw-data/` folders under `visual-behavior-neuropixels/` and `dynamic-gating/`, of which only a few files were opened during the census (see `SOURCES.md`).
- [ ] Raw recordings from the AIND `aind-open-data` bucket (public, listable). In December 2026 it held about 1,150 raw `ecephys_*` sessions, each stored as zarr v2 with lossless WavPack (level 3, chunks of 30000 samples by 384 channels). The sampled sessions use Neuropixels 1.0, NP1300 (Opto), NP1110 (Ultra), NP2000, NP2004, NP2010, NP2014, NP2020 (Quad Base) and NP2021 probes, so the bucket can fill the Neuropixels 2.0 and Ultra gaps. The project with the most sessions is Cell Type Lookup Table (387 sessions). Of these sessions, 115 are labeled OpenScope, and all of their AP streams that were read are Neuropixels 1.0. The session descriptions do not name the OpenScope project, but subject IDs link them to the dandisets: the 115 sessions come from 63 subjects, and these include all 16 subjects of 001637, 7 of 8 in 001568, 3 of 17 in 001191, 3 of 10 in 001417 and 1 of 2 in 001416. The extractor needs a zarr reader, and the stored WavPack size gives a free whole-recording reference ratio.
- [ ] OpenScope Neuropixels data on DANDI. The dandisets checked in December 2026 (000253, 001191, 001416, 001417, 001568, 001637) hold only LFP, either 96 of the 384 channels as uncompressed int16 or float32 with gzip, so raw data must come from `aind-open-data`. One claim (unverified) says older OpenScope projects (Credit Assignment, Illusion, Sequence Learning, Global/Local Oddball) have raw probe files in `s3://allen-brain-observatory/`, but the bucket's top level lists only `dynamic-gating/`, `visual-behavior-neuropixels/`, `visual-coding-2p/` and `visual-coding-neuropixels/`.
- [ ] Recordings from Figshare, Zenodo, GIN and institutional repositories. `SOURCES.md` lists candidates, how they can be accessed, and the readers that would be needed. Example: UCL's "Chronic recordings from Neuropixels 2.0 probes in mice" (https://rdr.ucl.ac.uk/articles/dataset/Chronic_recordings_from_Neuropixels_2_0_probes_in_mice/24411841, figshare article 24411841, 86 files, 1.5 TB, CC BY-NC-SA 4.0). Each session is one tar file of about 30 GB, so the extractor would have to read the tar headers with HTTP Range requests to find a member's offset. The license allows benchmarking, but derived segments should not be redistributed outside its terms.
- [ ] More recordings per lab and more segments per recording, chosen at random positions with a fixed seed, to give confidence intervals.
- [ ] Recordings with time-corrected (ADC-shift-corrected) Neuropixels data, to measure how much the multichannel model of muxpred loses when the sampling stagger has been removed.

## Codecs

- [ ] FLAC and other audio codecs (OptimFROG, MPEG-4 ALS) for reference.
- [ ] The ITU-T T.261 / ISO/IEC 23003-8 codec, which DANDI's compression-comparisons-t261-study evaluated in lossy mode; check whether it has a lossless mode and add it.
- [ ] Zarr v3 codec pipelines (for example `numcodecs` Delta + Blosc2) as they would be written by a Zarr user.
- [ ] A Zarr v3 array-to-array codec that takes a zigzagged difference along a chosen axis (and optionally the Haar transform of deltazz across the other axes), followed by the standard Blosc codec with shuffle and zstd. It would bring deltazz's transform to Zarr without a custom Blosc filter, and the axis parameter would serve data whose correlated axis is not the first (an axis argument has also been proposed for pcodec, so the two could share a design). On one second of the IBL AP band (December 2026), a zigzagged time difference over the whole chunk followed by Zarr's standard Blosc codec (Blosc1, shuffle, zstd level 1, blocks of 2000 rows) gave the same ratio as Blosc2 on the same bytes (3.52), and so did numcodecs' Shuffle followed by zstd without Blosc. Without zigzag (numcodecs' Delta) the ratio was 2.65. The inverse must be compiled: in NumPy (a cumulative sum) it ran at about 360 MB/s, slower than the decompression itself. Measure the speed of a compiled version through zarr-python on all recordings. The Blosc2 filter itself keeps axis 0, because its decoder adds whole rows at a time and every NWB TimeSeries has time first.
- [ ] muxpred: replace the adaptive range coder with an rANS coder with static per-chunk tables to speed up decoding; generalize the multichannel stage to other probes (learn neighbor sets from the data instead of the Neuropixels 1.0 layout).
- [ ] muxpred: detect value grids that are not an exact common step. The Allen LF-band files store 10-bit codes multiplied by about 24.04 and rounded, so all values of a channel fall in a few residues mod 24; pcodec (level 8) reaches 3.02 on them and muxpred 2.00.
- [ ] muxpred: an independent check of the format by someone other than its author (a second decoder written from the README).

## Measurement

- [ ] Timings on x86-64 hardware (Intel and AMD) and on Linux. All timings so far are from one Apple silicon laptop. Both codecs have been built and tested on Linux with gcc, on arm64 and on x86-64 under emulation, but not timed there. On x86-64, blosc2-deltazz's build compiles Blosc2's SSE2 shuffle only; building its AVX2 kernels would be needed for fair x86-64 timings.
- [ ] Multithreaded encode and decode.
- [ ] Read speed through HDF5 for other chunk shapes. `scripts/subset_reads.py` measures reads through h5py from one-second chunks of all channels; chunks of fewer channels (for example 7500 samples by 64 channels, or 16384 by 32 as trodes_to_nwb writes) are not yet measured, and they change both the codecs that use all channels (muxpred, the Haar mode) and the cost of reading a few channels.
- [ ] Rerun all recordings in one session. The stored timings were measured on different days, and an unchanged configuration measured up to 35% faster on one day than on another, so comparisons between groups and medians over all recordings mix sessions.
- [ ] Repeat each timing several times and report spread; time with the machine otherwise idle and on a fixed CPU frequency where possible.

## Upstream and community

Drafts only; nothing has been posted.

- [ ] c-blosc2: propose a registered filter ID for deltazz (delta along the first block axis with zigzag), or a generalization of the existing DELTA filter that takes a stride from the B2ND block shape. Draft the issue with the benchmark numbers.
- [ ] c-blosc2: propose the fast narrow-block copy in `b2nd_get_slice_cbuffer` (patch 0002 in blosc2-deltazz) as a performance improvement, with a benchmark.
- [ ] HDF5-Blosc2 filter and hdf5plugin: let `cd_values` carry a block shape and a filter pipeline, so that ordinary h5py and PyNWB writes can use one-channel blocks, bytedelta or deltazz without direct chunk writes.
- [ ] benchcompress: contribute the multichannel recordings and the codecs (deltazz, muxpred, pcodec channel-major) once results are stable; discuss with Jeremy Magland whether to merge this benchmark page into benchcompress.
- [ ] Allen Institute (AIND) ephys compression benchmarks: share the results and offer deltazz and muxpred as candidates.
- [ ] NWB: recommend compression settings for raw ecephys in the NWB best practices and in the planned configuration tool.

## Paper

- [ ] Finish the draft in `paper/draft.md` with final numbers, figures, and related work checked against the sources.
- [ ] Decide on authorship and venue (arXiv first).
