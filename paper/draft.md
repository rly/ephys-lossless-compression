# Lossless compression of raw extracellular electrophysiology recordings

Ryan Ly

*First draft, December 18, 2026. Numbers in the Results are from `results/summary.json` and will change as recordings are added.*

## Abstract

Most raw extracellular recordings in public archives are compressed with gzip, which halves their size, or are not compressed at all. We compared 16 lossless codec configurations on 26 raw recordings from 18 public dandisets and the Allen Brain Observatory, covering Neuropixels 1.0, Ultra and 2.0 probes, silicon and polymer probes with 16 to 512 channels, and LF-band and LFP series, plus one re-referenced recording. Codecs that model each channel's time series compressed the raw recordings about 1.8 times better than gzip: averaged over the raw recordings, pcodec on transposed chunks reached a compression ratio of 3.01, WavPack 2.99, and gzip 1.68. Their speeds differed by more than an order of magnitude. We describe deltazz, a Blosc2 filter that takes each channel's difference between consecutive samples inside the HDF5-Blosc2 filter. With zstd, it reached a mean ratio of 2.92 (97% of pcodec's) while it decoded at a median of 1.5 GB/s on one thread, about six times as fast as gzip, 1.8 times as fast as pcodec and 19 times as fast as WavPack. We also describe muxpred, which predicts each sample from its own channel's past and, for Neuropixels probes, from neighboring channels and from the channels converted just before it by the probe's multiplexed converters. On the AP band of eight Neuropixels recordings it reached a mean ratio of 3.78, 9% more than its own per-channel model and 11% more than WavPack, the best of the other codecs, and on the LF band of five recordings 4.38, at a decoding speed below 100 MB/s. Two recordings showed how much the stored values matter: values written at a coarser step than one, or rescaled into other units, were compressed well only by codecs that detect such structure. The harness and all results are public, and every recording can be downloaded in part from public archives to reproduce them.

## 1. Introduction

Raw extracellular recordings are the largest part of most electrophysiology datasets. A one-hour Neuropixels 1.0 recording of the action-potential (AP) band takes about 83 GB as 16-bit integers. Most recordings in the DANDI archive are stored in NWB files on HDF5, which compresses data through HDF5 filters. In a survey of two files from every NWB dandiset in August 2026, every compressed ElectricalSeries used HDF5's built-in deflate (gzip) filter, almost always at level 4, and 45 of the 121 dandisets with ElectricalSeries stored them uncompressed. gzip reduces raw recordings by a factor of about two.

Better codecs exist. The Allen Institute for Neural Dynamics compresses its Neuropixels data with WavPack, an audio codec, after a comparison of lossless and lossy codecs by Buccino et al. (2023). The International Brain Laboratory compresses its raw data with mtscomp, which takes the difference between consecutive samples and compresses the result with zlib. pcodec, a general codec for numerical sequences, also does well on such data. These codecs differ by large factors in their speed, and most of them cannot be used through HDF5. A codec for raw data in a shared archive needs a high compression ratio, a decoding speed that does not slow down analyses that read the raw data, and support in the file formats and libraries that people use.

We compared lossless codecs on a range of public recordings, and we describe two codecs built for this kind of data. The first, deltazz, is a Blosc2 filter that takes each channel's difference between consecutive samples, so that HDF5 files compressed with the HDF5-Blosc2 filter get close to the compression ratio of WavPack and pcodec while they are decoded faster than gzip. The second, muxpred, predicts each sample from its own channel's past and from neighboring channels, using a model of how a Neuropixels 1.0 probe samples its channels. It gives the highest compression ratio we measured on Neuropixels 1.0 data, at a lower speed.

## 2. Data

We used 27 series from 18 public dandisets and from the Allen Brain Observatory's Visual Coding Neuropixels raw data on AWS (Table 1, and `datasets.toml` for the asset IDs and series paths). We chose recordings to cover the probes and acquisition systems in common use: Neuropixels 1.0, Neuropixels Ultra and Neuropixels 2.0 probes recorded with SpikeGLX or Open Ephys, and silicon and polymer probes with 16 to 512 channels recorded with Intan- and SpikeGadgets-based systems. We included the Neuropixels LF band and downsampled local field potential (LFP) series as a separate group because of their different spectra. For each recording we used three segments, at 20%, 50% and 80% of its length, each 10 seconds long (20 seconds for LF and LFP series). Only the bytes of these segments were downloaded, by reading the NWB files remotely with h5py and remfile or by HTTP range requests.

The values in these files are not all raw samples of the analog-to-digital converters. The Allen Visual Coding AP-band files were common-median referenced before they were stored: the median across channels is exactly zero at every sample. We report this recording separately. The Allen LF-band values span about 14 bits, more than the probe's 10-bit converter, so they were also processed in some way. The IBL recordings are stored as acquired, without correction of the time offsets between channels that are converted at different times.

Table 1. The recordings. Channels and rates are those of the stored series.

| Recording | Group | Probe | Channels | Rate (Hz) | Source |
|---|---|---|---|---|---|
| ibl-cshl047-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000409 |
| ibl-zad025-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000409 |
| jazayeri-perle-ap | Neuropixels AP band | Neuropixels 1.0 NHP | 384 | 30000 | DANDI 000620 |
| npultra-zye0031-ap | Neuropixels AP band | Neuropixels Ultra | 384 | 30000 | DANDI 000957 |
| keyes-ceanpx01-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 001203 |
| lemerre-147463-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000473 |
| mohapatra-m509-ap | Neuropixels AP band | Neuropixels 2.0 four-shank (NP2014) | 384 | 30000 | DANDI 001470 |
| dwiel-np07-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 001765 |
| jazayeri-perle-vprobe | Wideband, other probes | Plexon V-Probe, 64 channels | 64 | 30000 | DANDI 000620 |
| frank-despereaux-128 | Wideband, other probes | polymer probes (SpikeGadgets), 128 channels | 128 | 30175 | DANDI 000115 |
| frank-pippin-256 | Wideband, other probes | polymer probes (SpikeGadgets), 256 channels | 256 | 30175 | DANDI 001280 |
| frank-wilbur-512 | Wideband, other probes | polymer probes (SpikeGadgets), 512 channels | 512 | 29959 | DANDI 001942 |
| buzsaki-ms21-128 | Wideband, other probes | silicon probes (Intan), 128 channels | 128 | 20000 | DANDI 000059 |
| buzsaki-yutamouse33-96 | Wideband, other probes | silicon probes, 96 channels | 96 | 20000 | DANDI 000003 |
| buzsaki-cgm32-128 | Wideband, other probes | silicon probes (Intan), 128 channels | 128 | 20000 | DANDI 000233 |
| buzsaki-ymv07-64 | Wideband, other probes | silicon probe, 64 channels | 64 | 20000 | DANDI 000166 |
| buzsaki-e1513f1-128 | Wideband, other probes | silicon probes (Intan), 128 channels | 128 | 30000 | DANDI 000552 |
| buzsaki-fcamk3-32 | Wideband, other probes | silicon probe (Intan), 32 channels | 32 | 30000 | DANDI 000568 |
| xiao-ephys77-32 | Wideband, other probes | 32 channels | 32 | 30000 | DANDI 001687 |
| froemke-v118-16 | Wideband, other probes | 16 channels | 16 | 30000 | DANDI 000114 |
| ibl-cshl047-lf | LF band and LFP | Neuropixels 1.0 | 384 | 2500 | DANDI 000409 |
| jazayeri-perle-lf | LF band and LFP | Neuropixels 1.0 NHP | 384 | 2500 | DANDI 000620 |
| npultra-zye0031-lf | LF band and LFP | Neuropixels Ultra | 384 | 2500 | DANDI 000957 |
| keyes-ceanpx01-lf | LF band and LFP | Neuropixels 1.0 | 384 | 2500 | DANDI 001203 |
| allen-vc-715093703-lf | LF band and LFP | Neuropixels Phase 3a | 384 | 2500 | Allen Brain Observatory (AWS) |
| buzsaki-ms21-lfp | LF band and LFP | silicon probes (Intan), 128 channels | 128 | 1250 | DANDI 000059 |
| allen-vc-715093703-ap | Preprocessed | Neuropixels Phase 3a | 384 | 30000 | Allen Brain Observatory (AWS) |

## 3. Codecs

All codecs compress one chunk at a time, where a chunk holds one second of all channels of a recording, as a dataset chunked by time in HDF5 or Zarr. A chunk is an array of int16 values of shape (samples, channels). HDF5 and Zarr store a chunk in row-major order, so the values of all channels at one sample are stored together ("time-major"). Codecs that see the chunk as a flat sequence of values therefore see an interleaving of channels unless the chunk is transposed ("channel-major").

**gzip.** zlib at level 4 on the time-major chunk, which is what the HDF5 deflate filter stores.

**Blosc2.** Blosc2 splits a chunk into blocks, passes each block through a pipeline of filters, and compresses each block with a codec such as zstd. The HDF5-Blosc2 filter stores each chunk as a B2ND frame, whose blocks are themselves arrays with a shape chosen by the writer. We measured zstd at levels 6 and 9 with bitshuffle and the block shape that the HDF5-Blosc2 filter chooses by default (for one second of a Neuropixels recording, 512 samples by 384 channels), zstd level 6 with bitshuffle and blocks one channel wide, and Blosc2's built-in bytedelta filter (after a byte shuffle) with zstd level 1 and blocks one channel wide. Blocks one channel wide hold one channel's consecutive samples, so filters see each channel's time series. They can be written with HDF5's direct chunk write and are read by the standard HDF5-Blosc2 filter.

**deltazz.** A new Blosc2 filter. For a block of shape (n0, n1, ..., nk), it replaces every value with its difference from the value n1 × ... × nk elements earlier, which in a (samples, channels) block is the same channel's previous sample, and maps the signed difference to an unsigned value by zigzag encoding (0, −1, 1, −2, 2 become 0, 1, 2, 3, 4). A byte shuffle and zstd follow. Differences of either sign that are small then have a high byte of zero, which zstd stores in almost no space. The arithmetic wraps at the width of the type, so the transform is exactly invertible. Because the difference is taken along the first axis of the block, blocks that span all channels work as well as blocks one channel wide, and they are faster to decode, because the inverse transform adds whole rows and the decompressed blocks need no rearrangement. We measured blocks of 2000 samples by all channels with zstd levels 1 and 6, and blocks one channel wide with zstd level 1.

**pcodec.** pcodec (Loncaric et al., 2025) at its default level 8 and at level 12, on the time-major chunk and on the channel-major (transposed) chunk. The transposes are included in the times.

**WavPack.** WavPack level 3 in lossless mode, through the wavpack-numcodecs package as the Allen Institute uses it.

**mtscomp.** mtscomp with the IBL defaults (zlib, difference along time, one-second chunks). mtscomp compresses a whole file, so we ran it on each segment, which it splits into one-second chunks itself.

**muxpred.** A new codec. Each channel is first predicted from its previous 16 samples by a linear predictor with integer coefficients fitted to the chunk. For Neuropixels 1.0 probes, the residual is predicted again from residuals that a decoder already has: the mean residual of the channels converted in the previous time slot of the multiplexed converters, the residuals of channels within two probe rows at the same sample (if they are decoded earlier) and at the three previous samples, and the channel's own three previous residuals. The weights are fitted to each chunk by least squares. Each channel's final residuals are coded with an adaptive range coder whose counts start from a Gaussian of the channel's width. All coefficients and weights are stored in the chunk. On a Neuropixels 1.0 probe, 32 converters each convert 12 channels in turn within each sample period, so noise shared by the channels (from the reference, for example) is sampled at slightly different times by the channels of different slots. The multichannel stage uses this structure, and also the noise shared by neighboring sites. We also ran muxpred's per-channel model alone (without the multichannel stage) on every recording, and the Neuropixels 1.0 model on all 384-channel Neuropixels recordings, including those from probes whose converters may be multiplexed differently.

## 4. Measurements

Every decoded chunk was compared with the original. All bytes that a decoder needs, including headers and stored coefficients, are counted in the compressed size. The compression ratio of a recording is its total uncompressed size divided by its total compressed size over the three segments. Encoding and decoding were timed in memory on one thread of an Apple M1 Pro (macOS), with the faster of two runs kept when a run took less than half a second. Speeds are in MB (10^6 bytes) of uncompressed data per second. Blosc2 configurations were encoded and decoded through the same c-blosc2 calls that the HDF5-Blosc2 filter makes, from hdf5plugin 7.1.0's copy of c-blosc2 with the deltazz filter added, but without HDF5 itself. For each group of recordings we report the mean of the per-recording compression ratios and the median of the per-recording speeds.

As reference points, we computed the order-0 entropy of each channel's values in five chunks of each recording after three simple predictors (none, the difference between consecutive samples, and a least-squares linear predictor of order 16). A coder that codes each value independently with the channel's value distribution, and stores nothing else, would reach a compression ratio of 16 bits divided by this entropy.

## 5. Results

### 5.1 Neuropixels AP band

Table 2 shows the results for the AP band of eight Neuropixels recordings (six with Neuropixels 1.0 or its variants, one Neuropixels Ultra, and one Neuropixels 2.0 four-shank probe).

Table 2. Neuropixels AP band. Ratios are means over recordings, and speeds are medians over recordings, on one thread.

| Codec | Recordings | Ratio, mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-np1 | 8 | 3.78 | 3.34 to 4.19 | 18 | 88 |
| muxpred-perchannel | 8 | 3.48 | 2.12 to 4.14 | 33 | 71 |
| wavpack-3 | 8 | 3.41 | 2.56 to 3.85 | 52 | 75 |
| pcodec-12-cm | 8 | 3.40 | 2.08 to 3.97 | 138 | 770 |
| pcodec-8-cm | 8 | 3.38 | 2.07 to 3.95 | 140 | 778 |
| deltazz-zstd1-1ch | 8 | 3.37 | 2.02 to 3.98 | 524 | 563 |
| deltazz-zstd1-2000 | 8 | 3.35 | 2.06 to 3.90 | 1,417 | 2,251 |
| deltazz-zstd6-2000 | 8 | 3.24 | 2.06 to 3.67 | 121 | 1,671 |
| blosc2-zstd1-bytedelta-1ch | 8 | 3.03 | 1.75 to 3.51 | 402 | 526 |
| blosc2-zstd6-bitshuffle-1ch | 8 | 2.78 | 1.91 to 3.36 | 174 | 525 |
| mtscomp | 8 | 2.55 | 1.58 to 3.04 | 9 | 234 |
| blosc2-zstd9-bitshuffle | 8 | 2.45 | 2.28 to 2.75 | 35 | 963 |
| pcodec-8-tm | 8 | 2.44 | 1.96 to 2.75 | 135 | 1,271 |
| blosc2-zstd6-bitshuffle | 8 | 2.32 | 2.15 to 2.54 | 331 | 1,134 |
| blosc2-zstd1-bytedelta-2000 | 8 | 2.05 | 1.91 to 2.30 | 672 | 904 |
| gzip-4 | 8 | 1.90 | 1.52 to 2.17 | 68 | 330 |

gzip, the codec of almost all compressed ecephys data on DANDI, gave a ratio of 1.90. Blosc2 with zstd and bitshuffle, with the block shape that the HDF5-Blosc2 filter chooses by default, gave 2.32 to 2.45, and pcodec on time-major chunks 2.44. All of these see each chunk with the channels interleaved. Codecs that model each channel's time series did much better: pcodec on transposed chunks (3.38), WavPack (3.41) and deltazz (3.35 with blocks of 2000 samples by all channels, 3.37 with one-channel blocks) were within 2% of each other. They differed in speed by a factor of 30: deltazz decoded at a median of 2.3 GB/s and encoded at 1.4 GB/s, pcodec decoded at 780 MB/s, and WavPack at 75 MB/s.

muxpred's per-channel model gave 3.48, 2% more than the best of the other codecs (WavPack), and its Neuropixels 1.0 model gave 3.78, 9% more than its per-channel model and 11% more than WavPack. The gain from the multichannel stage was largest in the noisiest recording (DANDI 001765, rats under anesthesia), where it raised the ratio from 2.12 to 3.34, which suggests that much of that recording's noise is shared across channels. The Neuropixels 1.0 model also helped on the Neuropixels Ultra recording (3.89, compared with 3.77 per channel) and on the Neuropixels 2.0 recording (3.68, compared with 3.49), although the model was built for the multiplexing of the 1.0 probe. Its decoder ran at 88 MB/s, slower than every other codec except WavPack (75 MB/s) and muxpred's per-channel model.

Two Blosc2 settings that need no new filter, and can be read by the HDF5-Blosc2 filter that hdf5plugin distributes today, were in between. One-channel blocks raised the ratio of zstd with bitshuffle from 2.32 to 2.78. Blosc2's built-in bytedelta filter with one-channel blocks gave 3.03 on average, but its ratio depended on the recording: it was within 0.1% of deltazz on one IBL recording and 13% below it on another. bytedelta takes differences of each byte of the shuffled values separately, so its high-byte stream is noisy whenever a channel's values cross a multiple of 256. In the first recording, nearly all values lay between −301 and 16, a range in which the high byte rarely changes, and in the second they spanned zero.

### 5.2 Other probes

Table 3 shows the results for 12 wideband recordings from silicon and polymer probes. Their ratios were lower than those of Neuropixels data, because the recordings keep the low frequencies and are digitized with 16-bit converters, whose lowest bits hold mostly noise.

Table 3. Wideband recordings from other probes.

| Codec | Recordings | Ratio, mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-perchannel | 12 | 2.53 | 1.95 to 3.36 | 29 | 44 |
| wavpack-3 | 12 | 2.49 | 1.93 to 3.26 | 51 | 79 |
| pcodec-12-cm | 12 | 2.45 | 1.93 to 3.22 | 57 | 806 |
| pcodec-8-cm | 12 | 2.44 | 1.93 to 3.20 | 111 | 817 |
| deltazz-zstd1-1ch | 12 | 2.41 | 1.80 to 3.18 | 438 | 470 |
| deltazz-zstd1-2000 | 12 | 2.39 | 1.81 to 3.16 | 914 | 1,373 |
| deltazz-zstd6-2000 | 12 | 2.39 | 1.86 to 3.10 | 237 | 1,459 |
| blosc2-zstd1-bytedelta-1ch | 12 | 2.16 | 1.68 to 2.78 | 334 | 462 |
| blosc2-zstd6-bitshuffle-1ch | 12 | 2.00 | 1.67 to 2.66 | 122 | 513 |
| pcodec-8-tm | 12 | 1.94 | 1.49 to 2.74 | 109 | 1,021 |
| blosc2-zstd9-bitshuffle | 12 | 1.88 | 1.56 to 2.64 | 22 | 730 |
| mtscomp | 12 | 1.85 | 1.48 to 2.42 | 15 | 179 |
| blosc2-zstd1-bytedelta-2000 | 12 | 1.84 | 1.56 to 2.31 | 596 | 1,185 |
| blosc2-zstd6-bitshuffle | 12 | 1.81 | 1.49 to 2.56 | 233 | 894 |
| gzip-4 | 12 | 1.45 | 1.24 to 2.21 | 35 | 226 |

The ordering of the codecs was the same as for Neuropixels data, but the per-channel codecs were closer together: muxpred's per-channel model 2.53, WavPack 2.49, pcodec 2.44 and deltazz 2.39, compared with gzip at 1.45. In one recording (DANDI 000003), the values in the segments we checked are all multiples of 4. pcodec and WavPack detect such a step, and zstd compresses the constant low bits that it leaves, while muxpred reached 3.26 on this recording only after we added a stage that divides out a common step per channel (without it, 2.32).

### 5.3 LF band and LFP

Table 4. Neuropixels LF band (five recordings) and one LFP series downsampled to 1250 Hz (DANDI 000059). muxpred's Neuropixels 1.0 model ran only on the five 384-channel recordings.

| Codec | Recordings | Ratio, mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-np1 | 5 | 4.38 | 2.00 to 5.63 | 18 | 80 |
| pcodec-12-cm | 6 | 3.68 | 1.81 to 5.73 | 136 | 841 |
| pcodec-8-cm | 6 | 3.64 | 1.81 to 5.66 | 141 | 855 |
| deltazz-zstd6-2000 | 6 | 3.50 | 1.74 to 4.99 | 56 | 799 |
| wavpack-3 | 6 | 3.42 | 1.83 to 4.79 | 36 | 68 |
| muxpred-perchannel | 6 | 3.38 | 1.46 to 5.47 | 34 | 70 |
| deltazz-zstd1-2000 | 6 | 3.38 | 1.71 to 5.13 | 477 | 1,021 |
| deltazz-zstd1-1ch | 6 | 3.22 | 1.63 to 4.95 | 338 | 426 |
| blosc2-zstd1-bytedelta-1ch | 6 | 2.92 | 1.55 to 4.34 | 231 | 344 |
| mtscomp | 6 | 2.76 | 1.41 to 4.26 | 10 | 234 |
| blosc2-zstd6-bitshuffle-1ch | 6 | 2.48 | 1.41 to 3.84 | 81 | 418 |
| blosc2-zstd9-bitshuffle | 6 | 2.42 | 1.50 to 3.24 | 25 | 649 |
| pcodec-8-tm | 6 | 2.28 | 1.50 to 2.74 | 134 | 1,199 |
| blosc2-zstd6-bitshuffle | 6 | 2.21 | 1.46 to 2.79 | 239 | 949 |
| blosc2-zstd1-bytedelta-2000 | 6 | 2.03 | 1.50 to 2.33 | 561 | 773 |
| gzip-4 | 6 | 1.87 | 1.22 to 2.36 | 64 | 304 |

On the five Neuropixels LF-band recordings, muxpred's Neuropixels 1.0 model gave a mean of 4.38, compared with 4.01 for pcodec on transposed chunks, 3.71 for deltazz and 3.70 for WavPack. Shared signals across channels are strong in the LF band, so the multichannel stage gained more there (from 3.77 per channel). The Allen Visual Coding LF file was the exception. Every value of one of its channels in a one-second chunk lay within a band of 7 consecutive values modulo 24, so the stored values are close to the 10-bit converter codes multiplied by about 24, as when the codes are converted to units of 0.195 µV. pcodec detected this structure and reached 3.02, while the other codecs reached at most 2.48, and muxpred 2.00.

### 5.4 A re-referenced recording

The Allen Visual Coding AP-band file was common-median referenced before it was stored. Re-referencing removes the noise shared by all channels, which left the multichannel model of muxpred almost nothing to use (2.16, compared with 2.14 per channel). The best ratios were 2.65 (pcodec) and 2.62 (deltazz with one-channel blocks), below those of the raw Neuropixels recordings, but this recording also differs from them in probe type and in lab.

### 5.5 Entropy after simple predictors

For the raw Neuropixels AP recordings, the order-0 entropy after an order-16 linear predictor corresponds to ratios of 2.14 to 4.14 (Table 5 in `paper/tables.md`), and the per-channel codecs came within a few percent of it: for the first IBL recording, 3.59 for the entropy, 3.53 for pcodec and 3.57 for muxpred's per-channel model. muxpred's Neuropixels 1.0 model exceeded this reference in every raw Neuropixels AP-band recording (3.82 for the same IBL recording), because it uses information from other channels, which the per-channel entropy does not. For the recordings whose values lie on a coarse grid (DANDI 000003 and the Allen files), the linear predictor destroys the grid, and its residual has a higher entropy than the first difference.

### 5.6 Block shape and zstd level for deltazz

Blocks of 2000 samples by all channels gave mean ratios within 1% of one-channel blocks for the AP-band and wideband recordings and 5% higher for the LF band, and they decoded 2.4 to 4 times as fast (group medians), because the inverse transform adds whole rows of the block and the decompressed blocks are already in the chunk's order. zstd level 6 instead of 1 did not help consistently: it changed the ratio by −7% to +16% depending on the recording, and it encoded 4 to 12 times more slowly (group medians). zstd level 1 is therefore our default.

## 6. Discussion

For raw extracellular recordings, the choice of codec matters more than its settings: codecs that see each channel as a time series compressed the raw recordings about 1.8 times better than gzip, and they compressed them to within a few percent of each other. The remaining differences between these codecs are in speed and in where they can be used. WavPack compresses well but decodes at under 100 MB/s on one thread, which is slower than reading a file from a fast disk, so analyses that read raw data many times, such as spike sorting or motion correction, become slower. pcodec decodes at about 800 MB/s but is available in Zarr and not in HDF5. deltazz decodes at about 1.5 GB/s inside the HDF5 filter pipeline, faster than gzip by a factor of six, but it is a new filter that the Blosc developers would have to register and that existing readers would have to include.

For NWB files that are written today, Blosc2 with one-channel blocks and bytedelta is readable by the HDF5-Blosc2 filter that hdf5plugin already distributes, and it reached about 90% of deltazz's ratio, but its ratio depends on the recording's offsets. Writing such files requires direct chunk writes, because the HDF5-Blosc2 filter's settings cannot select a block shape or a filter pipeline. Adding these settings to the filter would let HDMF and PyNWB use one-channel blocks without changes to how files are read.

muxpred shows that predicting from other channels is worth more than a better per-channel model: its multichannel stage added 9% on the AP band and 16% on the LF band of Neuropixels recordings, while its per-channel model gained only a few percent over WavPack and pcodec. Its speed is a limitation: it decodes at under 100 MB/s on one thread, and its decoder is limited by the adaptive range coder. Its multichannel model also assumes the channel order and converter multiplexing of Neuropixels 1.0. A version for other probes could learn which channels predict each other from the data. Recordings that have already been re-referenced lose most of what the multichannel model can use, which is one more reason for archives to keep raw data as acquired.

The stored values of two of our recordings were not the converter's integer codes but rescaled versions of them. Codecs that detect a common step or grid (pcodec in both cases, and WavPack, zstd and muxpred for a step that divides all values) recover most of the loss, and others do not. Writers of NWB files can avoid the problem by storing the converter's codes as integers and setting the ElectricalSeries `conversion` attribute, which is what NWB intends.

This benchmark has limitations. We measured three 10-second segments per recording, so rare events such as large artifacts are not represented in proportion. All timings are from one Apple M1 Pro, on one thread, in memory, and the relative speeds of the codecs may differ on x86 processors and with several threads. We timed Blosc2 codecs through the same c-blosc2 calls as the HDF5-Blosc2 filter, but not through HDF5, whose own overhead per chunk adds to all HDF5 codecs alike. The two new codecs have been tested only on macOS on Apple silicon, and the filter ID of deltazz is not registered.

## 7. Code and data availability

The benchmark harness, the dataset list, the results and this draft are at https://github.com/rly/ephys-lossless-compression. The deltazz filter, with the HDF5-Blosc2 plugin build, is at https://github.com/rly/blosc2-deltazz, and muxpred at https://github.com/rly/muxpred. All recordings are public.

## References

- Buccino, A. P., Winter, O., Bryant, D., Feng, D., Svoboda, K., and Siegle, J. H. (2023). Compression strategies for large-scale electrophysiology data. *Journal of Neural Engineering*, 20, 056009. https://doi.org/10.1088/1741-2552/acf5a4
- Loncaric, M., Jeppesen, N., and Zinberg, B. (2025). Pcodec: better compression for numerical sequences. arXiv:2502.06112.
- International Brain Laboratory. mtscomp. https://github.com/int-brain-lab/mtscomp
- DANDI. compression-comparisons-t261-study (a reproduction of Buccino et al. (2023) with the ITU-T T.261 codec). https://github.com/dandi/compression-comparisons-t261-study
- Magland, J. benchcompress. https://github.com/concept-collection/benchcompress
- Blosc Development Team. c-blosc2. https://github.com/Blosc/c-blosc2
