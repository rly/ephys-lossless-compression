# Lossless compression of raw extracellular electrophysiology recordings

Ryan Ly

*First draft, December 18, 2026, revised December 20, 2026. This is preliminary work that has not been reviewed by anyone other than the author. The numbers in the Results are from `results/summary.json` and will change as recordings and codecs are added. All timings are from one laptop. The code, the analyses and this text were written with Claude Opus 5.5 (Section 8).*

## Abstract

Most raw extracellular recordings in public archives are compressed with gzip or are not compressed at all. We compared 20 lossless codec configurations on 25 raw recordings from 15 public dandisets and the AIND ephys compression benchmark data, covering Neuropixels 1.0, Ultra and 2.0 probes and silicon probes with 16 to 128 channels, in the AP band, the Neuropixels LF band, and downsampled LFP. Codecs that model each channel's time series compressed these recordings 1.7 to 1.8 times better than gzip: the harmonic mean of the compression ratios over the raw recordings was 2.85 for pcodec on transposed chunks, 2.89 for WavPack, and 1.64 for gzip. Their speeds differed by more than an order of magnitude. We describe deltazig, which takes each channel's difference between consecutive samples and can also apply an integer Haar transform across the channels of each sample. We have drafted a specification of deltazig as a chunk format of its own, to be used through its own HDF5 filter and Zarr codec, and we measured it through its C library and through a prototype that runs as a Blosc2 filter. With zstd, and with the Haar transform used on the chunks where a trial on the first part of the chunk showed that it helped, the C library reached a harmonic mean ratio of 2.90, 2% more than pcodec and 0.4% more than WavPack, and decoded at a median of 2.1 GB/s on one thread, 7 times as fast as gzip, 2.7 times as fast as pcodec and 28 times as fast as WavPack. We also describe muxpred, which predicts each sample from its own channel's past and, for Neuropixels probes, from neighboring channels and from the channels converted just before it by the probe's multiplexed converters. On the AP band of twelve Neuropixels recordings it reached 3.77, 9% more than deltazig, the best of the other codecs, and 10% more than its own per-channel model and WavPack, and on the LF band of four recordings 4.94, 5% more than deltazig and 19% more than pcodec, at a decoding speed below 100 MB/s. Twenty-six further recordings had been rescaled, requantized or re-referenced before they were stored. On six Neuropixels recordings from the Allen Institute for Neural Dynamics whose codes had been divided by 12 or 15, including three Neuropixels 2.0 probes, the codecs ranked as on the raw recordings, and muxpred gave the highest ratio on each. Rescaling by a factor that is not an integer, as in three recordings from the Allen Brain Observatory and in the twelve AIND recordings of the AIND ephys compression benchmark data, left a grid in the values that only pcodec exploited fully, and requantization to whole microvolts raised every codec's ratio by removing about 2.4 bits of noise per sample. On the three single-channel arrays of the benchcompress benchmark, our WavPack results matched benchcompress's exactly, and muxpred's per-channel model exceeded the best codec listed there. The harness and all results are public, and every recording can be downloaded in part from public archives to reproduce them.

## 1. Introduction

Raw extracellular recordings are the largest part of most electrophysiology datasets. A one-hour Neuropixels 1.0 (Jun et al., 2017) recording of the action-potential (AP) band takes about 83 GB as 16-bit integers. Most recordings in the DANDI Archive (RRID:SCR_017571) are stored in Neurodata Without Borders (NWB) files (Rübel et al., 2022) on HDF5, which compresses data through HDF5 filters. In a scan of every public dandiset in December 2026, 96 dandisets held an ElectricalSeries sampled at 15 kHz or more with at least two channels. Of these, 72 compressed it with HDF5's built-in deflate (gzip) filter, almost always at level 4, and 24 stored it uncompressed. On the raw recordings of this study, gzip gave compression ratios of 1.22 to 2.36, and less than 1.6 on every wideband recording.

Better codecs exist. The Allen Institute for Neural Dynamics compresses its Neuropixels data with WavPack (Bryant), an audio codec, after a comparison of lossless and lossy codecs by Buccino et al. (2023). The International Brain Laboratory compresses its raw data with mtscomp, which takes the difference between consecutive samples and compresses the result with zlib. pcodec (Loncaric et al., 2025), a general codec for numerical sequences, also does well on such data. These codecs differ by large factors in their speed, and most of them cannot be used through HDF5. For raw data in a shared archive, a codec should have a high compression ratio, a decoding speed that does not slow down analyses that read the raw data, and support in the file formats and libraries that people use.

Buccino et al. (2023) compared codecs on Neuropixels 1.0 and 2.0 recordings stored in Zarr. For lossless compression, the audio codecs FLAC and WavPack gave compression ratios 6% (Neuropixels 1.0) and 10% (Neuropixels 2.0) higher than the best general-purpose codecs, and WavPack reached 3.59 on Neuropixels 1.0 and 2.27 on Neuropixels 2.0 data. WavPack's lossy hybrid mode raised these ratios to about 7 without adverse effects on spike sorting. Their tools are part of SpikeInterface (Buccino et al., 2020), which can write recordings to Zarr with these codecs through numcodecs and wavpack-numcodecs. DANDI reproduced their lossless results and compared WavPack's hybrid mode with the lossy ITU-T T.261 codec (DANDI, compression-comparisons-t261-study). benchcompress (Magland) compares lossless codecs on one-dimensional arrays, including single channels of three Neuropixels recordings, and its best codec on these arrays combines a linear predictor with an asymmetric numeral systems (ANS) coder. Outside neuroscience, Sprintz (Blalock et al., 2018) compresses multichannel 8-bit and 16-bit integer time series from sensors. It predicts each sample from its own channel's previous samples, either by the previous sample or by a one-parameter predictor that is fitted online, zigzag-encodes the errors, packs each channel's errors in blocks of eight samples to the width of the largest one, and Huffman-codes the packed bytes. In HDF5, filters other than deflate are distributed by hdf5plugin, which includes the HDF5-Blosc2 filter. Blosc2 (Blosc Development Team) splits data into blocks and provides shuffle, bitshuffle, delta and bytedelta filters, followed by codecs such as zstd (Collet and Kucherawy, 2021).

Neuropixels probes convert their channels with a small number of multiplexed converters, so the channels of a probe are not sampled at the same instant. The converter tables of each probe type are documented by SpikeGLX and probeinterface (Garcia et al., 2022), and ibllib and SpikeInterface use them to correct the resulting time shifts before spike sorting. We use the same structure for prediction.

We extend this work in three ways. We measured recordings from many labs, probes and acquisition systems in a public archive, alongside Neuropixels data. We included codecs that model each channel's time series and that can be used, or are designed to be used, in the HDF5 filter pipeline, where most NWB files are compressed. We also measured how processing before storage, such as rescaling, re-referencing and requantization, changes the compression ratio.

We compared lossless codecs on a range of public recordings, and we describe two codecs built for this kind of data. The first, deltazig, takes each channel's difference between consecutive samples and, where it helps, transforms each sample across channels. We have specified it as a chunk format of its own and written a C library for it. It reached the compression ratio of WavPack and pcodec, and exceeded it on Neuropixels data, and its C library decoded the raw recordings 7 times as fast as gzip decoded them. The second, muxpred, predicts each sample from its own channel's past and from neighboring channels, using a model of how a Neuropixels 1.0 probe samples its channels. It gives the highest compression ratio we measured on Neuropixels data, at a lower speed.

## 2. Data

We used 51 multichannel series from 18 public dandisets, from the Allen Brain Observatory's Neuropixels raw data on AWS from the Visual Coding (Siegle et al., 2021), Visual Behavior and Dynamic Gating projects, from the open data of the Allen Institute for Neural Dynamics (AIND) on AWS, and from the AIND ephys compression benchmark data on AWS, which hold the recordings that Buccino et al. (2023) compressed, and three single-channel arrays from two further dandisets (Table 1, and `datasets.toml` for the asset IDs, series paths and URLs). The data are cited under Data references. We chose recordings to cover the probes and acquisition systems in common use: Neuropixels 1.0 (Jun et al., 2017), Neuropixels Ultra (Ye et al., 2023), Neuropixels Opto and Neuropixels 2.0 (Steinmetz et al., 2021) probes recorded with SpikeGLX or Open Ephys, and silicon and polymer probes with 16 to 512 channels recorded with Intan, SpikeGadgets and Blackrock systems. For each multichannel recording we used three segments, at 20%, 50% and 80% of its length, each 10 seconds long (20 seconds for LF and LFP series). Only the bytes of these segments were downloaded, by reading the NWB files remotely with h5py and remfile, by HTTP range requests, or, for the AIND recordings, which are stored as zarr arrays compressed with WavPack, by downloading and decoding only the chunks that hold the segments.

We grouped the recordings by the kind of signal they hold, because the spectrum of the signal and the resolution of the converter determine how well it can be compressed. The groups are the Neuropixels AP band (12 recordings), wideband recordings from other probes (8), the Neuropixels LF band (4), and LFP downsampled from other probes (1). These 25 recordings, from 15 dandisets and the AIND ephys compression benchmark data, hold the converter's integer codes as acquired, or the codes multiplied by an integer, and we call them the raw recordings. Four of the AP-band recordings come from the benchmark data, where IBL's compressed files had been decompressed and stored as 16-bit integers with no other processing.

The values of six other series were processed before they were stored, so that they are not the converter's codes, and we report them as a separate group ("not as acquired"). The values of both Allen Visual Coding files are in units of 0.195 µV. In the AP-band file, Allen's median subtraction program subtracted, at every sample, the median of each group of every 24th channel, so that every group has a value of exactly zero at every sample and the median across channels is zero. The values of the LF-band file are the 10-bit codes multiplied by about 24 and rounded, so the rescaling preserved all information, but the values lie on a grid whose step is not an integer. The three Frank lab files were written by the rec_to_nwb converter, which multiplies the Intan codes (steps of 0.195 µV) by 0.195 and converts the products to int16 ([`mda_data_manager.py`, line 15](https://github.com/LorenFrankLab/rec_to_nwb/blob/1ee4f4fa7c5062cd669f57cc1b6f5a893d791026/rec_to_nwb/processing/nwb/components/mda/mda_data_manager.py#L15)). This conversion truncates toward zero, so about five codes were merged into each stored value, and the 11 codes from −5 to 5 were stored as 0. In all three files, the value 0 is 2.2 times as frequent as the values −1 and 1, as truncation predicts. The lab's current converter, trodes_to_nwb, applies the same conversion ([`convert_ephys.py`, line 299](https://github.com/LorenFrankLab/trodes_to_nwb/blob/49c7155b4629a85de1643dc404ce5ec9cfd247db/src/trodes_to_nwb/convert_ephys.py#L299)). The values of the Jazayeri lab V-probe recording are also in whole microvolts, rounded rather than truncated, and they were already in whole microvolts in the file from which the NWB file was written. In all four series, five or six codes were stored as each whole microvolt, so the histograms of the values have a ripple with a period of about 7.8 values. The requantization removes about log2(1/0.195) = 2.4 bits of noise from every sample, so it raises the compression ratio of every codec, while the information it removes cannot be recovered. The software that wrote each of these six series, the code that changed the values, and the patterns in the values are shown in `notebooks/not_as_acquired.ipynb`.

Twenty further Neuropixels recordings, eighteen from AIND and two from the Allen Brain Observatory, hold codes that were rescaled before storage without merging any two codes, and we report them as a group of their own ("Neuropixels AP band, rescaled"). AIND's pipeline used SpikeInterface to subtract an integer offset from each channel of the values written by Open Ephys, which are in units of 0.195 µV, and to divide the result by 12 (Neuropixels 1.0, Ultra and Opto probes) or 15 (Neuropixels 2.0 probes) before storing it as int16. Each divisor is slightly smaller than the step between codes, so that a few of the integers in each channel's range never occur (up to 6% of them, and almost none in the Opto recording). The Allen Visual Behavior and Dynamic Gating files hold the 10-bit codes multiplied by about 12.02 and rounded, like the Visual Coding LF file, but unlike the Visual Coding AP file they were not re-referenced. The twelve AIND recordings of the compression benchmark data hold the values that Open Ephys wrote, in units of 0.195 µV, before any division: the codes of four Neuropixels 1.0 probes multiplied by about 12.02, and the codes of eight Neuropixels 2.0 single-shank probes multiplied by about 3.91, both rounded. Their values therefore lie on grids whose step is not an integer, like those of the Allen files. The Open Ephys settings of one of the eight sessions name the probe an NP2000, and the other seven sessions are not in AIND's open data, so their part numbers could not be checked. Six of the eight Neuropixels 2.0 recordings reach the limits of their range during large low-frequency events, in up to 1.9% of the samples of a segment. Because these rescalings preserved all information, the recordings are not mixed with the "not as acquired" group. But the values are not the converter's codes, and the grids that the rescaling left can raise or lower a codec's ratio, so the recordings are not counted as raw either. The Neuropixels 2.0 recordings of this group (single-shank, four-shank and one shank of a Quad Base probe) hold one wideband stream, as does the raw Neuropixels 2.0 recording in the AP-band group. The provenance that AIND stored with each recording and the patterns in the values are shown in `notebooks/rescaled_codes.ipynb`.

The single-channel arrays are those of benchcompress (Magland), a benchmark of lossless codecs on one-dimensional arrays: the first 500,000 samples of channel 101 of an IBL recording (DANDI 000409), of channel 45 of a recording in DANDI 000876, and of channel 0 of a macaque recording in DANDI 001290, all from Neuropixels probes. Each array is compressed as one chunk, as in benchcompress, so that the results can be compared with those published there.

Table 1. The recordings. Channels and rates are those of the stored series.

| Recording | Group | Probe | Channels | Rate (Hz) | Source |
|---|---|---|---|---|---|
| ibl-cshl047-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000409 |
| ibl-zad025-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000409 |
| ibl-zad026-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| ibl-zad029-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| ibl-swc054-p0-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| ibl-swc054-p1-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| jazayeri-perle-ap | Neuropixels AP band | Neuropixels 1.0 NHP | 384 | 30000 | DANDI 000620 |
| npultra-zye0031-ap | Neuropixels AP band | Neuropixels Ultra | 384 | 30000 | DANDI 000957 |
| keyes-ceanpx01-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 001203 |
| lemerre-147463-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 000473 |
| mohapatra-m509-ap | Neuropixels AP band | Neuropixels 2.0 four-shank (NP2014) | 384 | 30000 | DANDI 001470 |
| dwiel-np07-ap | Neuropixels AP band | Neuropixels 1.0 | 384 | 30000 | DANDI 001765 |
| buzsaki-ms21-128 | Wideband, other probes | silicon probes (Intan) | 128 | 20000 | DANDI 000059 |
| buzsaki-yutamouse33-96 | Wideband, other probes | silicon probes | 96 | 20000 | DANDI 000003 |
| buzsaki-cgm32-128 | Wideband, other probes | silicon probes (Intan) | 128 | 20000 | DANDI 000233 |
| buzsaki-ymv07-64 | Wideband, other probes | silicon probe | 64 | 20000 | DANDI 000166 |
| buzsaki-e1513f1-128 | Wideband, other probes | silicon probes (Intan) | 128 | 30000 | DANDI 000552 |
| buzsaki-fcamk3-32 | Wideband, other probes | silicon probe (Intan) | 32 | 30000 | DANDI 000568 |
| xiao-ephys77-32 | Wideband, other probes | not stated (Blackrock CerePlex Direct acquisition) | 32 | 30000 | DANDI 001687 |
| froemke-v118-16 | Wideband, other probes | not stated | 16 | 30000 | DANDI 000114 |
| ibl-cshl047-lf | Neuropixels LF band | Neuropixels 1.0 | 384 | 2500 | DANDI 000409 |
| jazayeri-perle-lf | Neuropixels LF band | Neuropixels 1.0 NHP | 384 | 2500 | DANDI 000620 |
| npultra-zye0031-lf | Neuropixels LF band | Neuropixels Ultra | 384 | 2500 | DANDI 000957 |
| keyes-ceanpx01-lf | Neuropixels LF band | Neuropixels 1.0 | 384 | 2500 | DANDI 001203 |
| buzsaki-ms21-lfp | LFP, other probes | silicon probes (Intan) | 128 | 1250 | DANDI 000059 |
| aind-682745-np1-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | AIND open data (AWS) |
| aind-741753-ultra-ap | Neuropixels AP band, rescaled | Neuropixels Ultra (NP1110) | 384 | 30000 | AIND open data (AWS) |
| aind-790025-opto-ap | Neuropixels AP band, rescaled | Neuropixels Opto (NP1300) | 384 | 30000 | AIND open data (AWS) |
| aind-890751-np2004 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank (NP2004) | 384 | 30000 | AIND open data (AWS) |
| aind-796263-np2014 | Neuropixels AP band, rescaled | Neuropixels 2.0 four-shank (NP2014) | 384 | 30000 | AIND open data (AWS) |
| aind-836656-np2020 | Neuropixels AP band, rescaled | Neuropixels 2.0 Quad Base (NP2020) | 384 | 30000 | AIND open data (AWS) |
| aind-625749-np1-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-634568-np1-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-634569-np1-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-634571-np1-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-595262-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-602454-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-612962b-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-612962c-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-618197-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-618318-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-618384-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| aind-621362-np2 | Neuropixels AP band, rescaled | Neuropixels 2.0 single-shank | 384 | 30000 | AIND ephys compression benchmark (AWS) |
| allen-vbn-1044385384-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | Allen Brain Observatory (AWS) |
| allen-dg-1187475832-ap | Neuropixels AP band, rescaled | Neuropixels 1.0 | 384 | 30000 | Allen Brain Observatory (AWS) |
| allen-vc-715093703-ap | Not as acquired | Neuropixels Phase 3a | 384 | 30000 | Allen Brain Observatory (AWS) |
| allen-vc-715093703-lf | Not as acquired | Neuropixels Phase 3a | 384 | 2500 | Allen Brain Observatory (AWS) |
| jazayeri-perle-vprobe | Not as acquired | Plexon V-Probe | 64 | 30000 | DANDI 000620 |
| frank-despereaux-128 | Not as acquired | polymer probes (SpikeGadgets) | 128 | 30175 | DANDI 000115 |
| frank-pippin-256 | Not as acquired | polymer probes (SpikeGadgets) | 256 | 30175 | DANDI 001280 |
| frank-wilbur-512 | Not as acquired | polymer probes (SpikeGadgets) | 512 | 29959 | DANDI 001942 |
| ecephys-000409-ch101 | Single channels (benchcompress) | Neuropixels 1.0 | 1 | 30000 | DANDI 000409 |
| ecephys-000876-ch45 | Single channels (benchcompress) | Neuropixels 1.0 | 1 | 30000 | DANDI 000876 |
| ecephys-001290-ch0 | Single channels (benchcompress) | Neuropixels (subtype not stated) | 1 | 30000 | DANDI 001290 |

## 3. Codecs

All codecs compress one chunk at a time, where a chunk holds one second of all channels of a recording, as a dataset chunked by time in HDF5 or Zarr. A chunk is an array of int16 values of shape (samples, channels). HDF5 and Zarr store a chunk in row-major order, so the values of all channels at one sample are stored together ("time-major"). Codecs that see the chunk as a flat sequence of values therefore see an interleaving of channels unless the chunk is transposed ("channel-major").

**gzip.** zlib at level 4 on the time-major chunk, which is what the HDF5 deflate filter stores.

**Blosc2.** Blosc2 splits a chunk into blocks, passes each block through a pipeline of filters, and compresses each block with a codec such as zstd. The HDF5-Blosc2 filter stores each chunk as a B2ND frame, whose blocks are themselves arrays with a shape set by the writer. We measured zstd at levels 6 and 9 with bitshuffle and the default block shape of the HDF5-Blosc2 filter (for one second of a Neuropixels recording, 512 samples by 384 channels), zstd level 6 with bitshuffle and blocks one channel wide, and Blosc2's built-in bytedelta filter (after a byte shuffle) with zstd level 1, in blocks one channel wide and in blocks of all channels up to 2000 samples long (as for deltazig, below). Blocks one channel wide hold one channel's consecutive samples, so filters see each channel's time series. In blocks of all channels, consecutive bytes of a shuffled byte stream belong to neighboring channels at the same sample, so bytedelta takes differences across channels. They can be written with HDF5's direct chunk write and are read by the standard HDF5-Blosc2 filter.

**deltazig.** A new transform, which we measured in two forms: as a Blosc2 filter (blosc2-deltazig, the prototype), and through the C library of the deltazig format (below). For a block of shape (n0, n1, ..., nk), it replaces every value with its difference from the value n1 × ... × nk elements earlier, which in a (samples, channels) block is the same channel's previous sample, and maps the signed difference to an unsigned value by zigzag encoding (0, −1, 1, −2, 2 become 0, 1, 2, 3, 4). A byte shuffle and zstd follow. Differences of either sign that are small then have a high byte of zero, which zstd stores in almost no space. The arithmetic wraps at the width of the type, so the transform is exactly invertible. This mode is close to the delta mode of Sprintz (Blalock et al., 2018), which also zigzag-encodes each channel's difference from its previous sample. deltazig removes the unused high bits with a byte shuffle and zstd, where Sprintz packs bits in blocks of eight samples, and the prototype runs as a Blosc2 filter, so it can be used through HDF5. Because the difference is taken along the first axis of the block, blocks that span all channels work as well as blocks one channel wide, and they are faster to decode, because the inverse transform adds whole rows and the decompressed blocks need no rearrangement. A second mode of the filter applies an integer Haar transform across each row of differences before the zigzag encoding: each pair of neighboring values is replaced by their difference and their rounded mean, and the means are transformed again in the same way until one value is left. A signal shared by neighboring channels then ends up in a few values, and the other values hold the smaller differences between neighboring channels. The transform is exactly invertible, and the mode is stored in each chunk. Because the better mode depends on the recording more than on the chunk, the writer can compress the first chunk, and every 64th chunk after it, in both modes, and use the mode that gave the smaller chunk until the next trial (the sampled choice). All deltazig configurations used zstd level 1. At zstd levels up to 5, Blosc2 compresses each byte stream of a shuffled block separately, so the high bytes, which deltazig makes nearly constant, are compressed on their own. We measured blocks of all channels (deltazig), blocks one channel wide (deltazig-1ch) and 64 channels wide (deltazig-64ch), each spanning the whole chunk in time, and blocks of all channels in three further ways: always with the Haar transform (deltazig-haar), with the mode chosen for each chunk by compressing it both ways (deltazig-auto), and with the sampled choice (deltazig-sampled). In the benchmark, each segment was tried on its first chunk.

Blosc2 extends a chunk to a whole number of blocks and compresses the extension as data, which slows both encoding and decoding (section 5.8). Blocks of all channels were therefore given the largest length up to 2000 samples that divides the chunk length: 2000 samples for chunks of 20000, 30000 and 500000 samples, 1250 for the 2500-sample chunks of Neuropixels LF-band recordings and for the 1250-sample chunks of the downsampled LFP (one block per chunk), and 1775 for the 30175-sample chunks of two Frank lab recordings. The chunk length of the third Frank lab recording, 29959 samples, is a prime number, so its chunks were split into 15 blocks of 1998 samples, which extend each chunk by 11 samples.

**The deltazig format (deltazig-v0.1).** The specification of the deltazig format (version 0.1, a draft) defines an encoded chunk as a header, which holds the type, shape and parameters of the chunk, followed by a directory of tiles and the compressed tiles. Each tile holds consecutive samples of all channels. The encoder applies the time difference, the optional Haar transform and the zigzag encoding of the prototype to each tile, splits the zigzag-encoded values into byte planes, each of which holds one byte of every value, and stores each plane as it is, as a plane of zeros, or as one zstd frame, without Blosc2. The mode is chosen for each chunk by compressing the chunk's first tile in both modes. The tiles have the length that the specification recommends: 2000 samples, fewer if 2000 samples of all channels would take more than 1,536,000 bytes, or more if they would take less than 64 KiB, after which the chunk is split into tiles of nearly equal length. For the chunks of this benchmark, the tiles were 2000 samples long for chunks of 20000 and 30000 samples, 1250 for the LF band and the LFP, 1886 for chunks of 30175 samples, 1498 for chunks of 29959 samples, and 31,250 for the single-channel arrays. We used zstd level 1. The C library checks every chunk against the conditions of the specification before decoding it.

**pcodec.** pcodec (Loncaric et al., 2025) at its default level 8 and at level 12, on the time-major chunk and on the channel-major (transposed) chunk. The transposes are included in the times.

**WavPack.** WavPack level 3 in lossless mode, through the wavpack-numcodecs package as the Allen Institute uses it.

**mtscomp.** mtscomp with the IBL defaults (zlib, difference along time, one-second chunks). mtscomp compresses a whole file, so we ran it on each segment, which it splits into one-second chunks itself.

**muxpred.** A new codec. Each channel is first predicted from its previous 16 samples by a linear predictor with integer coefficients fitted to the chunk. For Neuropixels 1.0 probes, the residual is predicted again from residuals that a decoder already has: the mean residual of the channels converted in the previous time slot of the multiplexed converters, the residuals of channels within two probe rows at the same sample (if they are decoded earlier) and at the three previous samples, and the channel's own three previous residuals. The weights are fitted to each chunk by least squares. Each channel's final residuals are coded with an adaptive range coder whose counts start from a Gaussian of the channel's width. All coefficients and weights are stored in the chunk. On a Neuropixels 1.0 probe, each of 32 converters converts 12 AP-band channels in turn in every 33 µs sample period, followed by one LF-band channel, so that the period is divided into 13 slots and the AP-band channels of consecutive slots are sampled about 2.6 µs apart (SpikeGLX documentation; probeinterface). Channel c is converted in slot (c mod 24) div 2, so the two channels of a probe row share a slot. Noise shared by the channels (from the reference, for example) is therefore sampled at slightly different times by the channels of different slots. The multichannel stage uses this structure, and also the noise shared by neighboring sites. If all values of a channel in a chunk share a common step (for example, all are multiples of 4), the channel is divided by the step before prediction. We also ran muxpred's per-channel model alone (without the multichannel stage) on every recording, and the Neuropixels 1.0 model on all 384-channel Neuropixels recordings. The Neuropixels Ultra probe (NP1110) has the same converter table as Neuropixels 1.0 in probeinterface. The Neuropixels 2.0 four-shank probe (NP2014) has 24 converters that each convert 16 channels, and the converter table of the Phase 3a probe of the Allen recordings was not checked.

## 4. Measurements

Every decoded chunk was compared with the original. All bytes that a decoder needs, including headers and stored coefficients, are counted in the compressed size. The compression ratio of a recording is its total uncompressed size divided by its total compressed size over the three segments. Encoding and decoding were timed in memory on one thread of an Apple M1 Pro (macOS), with the faster of two runs kept when a run took less than half a second. Speeds are in MB (10^6 bytes) of uncompressed data per second. Blosc2 configurations were encoded and decoded through the same c-blosc2 calls that the HDF5-Blosc2 filter makes, from hdf5plugin 7.1.0's copy of c-blosc2 with the deltazig filter added, but without HDF5 itself. The deltazig format was encoded and decoded by its C library (deltazig commit 3ac31f0, linked to libzstd 1.5.7), called from Python through ctypes. For each group of recordings we report the harmonic mean of the per-recording compression ratios and the median of the per-recording speeds. The harmonic mean is the overall compression ratio that would result if the same amount of data were compressed from each recording, so it follows the bytes stored, and every recording counts equally. The arithmetic mean of the ratios gives a gain on a recording that already compresses well more weight than the bytes it saves: raising a ratio from 3 to 4 saves a twelfth of the raw size, and raising it from 2.0 to 2.5 saves a tenth.

As reference points, we computed the order-0 entropy of each channel's values in five chunks of each recording after three simple predictors (none, the difference between consecutive samples, and a least-squares linear predictor of order 16). A coder that codes each value independently with the channel's value distribution, and stores nothing else, would reach a compression ratio of 16 bits divided by this entropy.

## 5. Results

### 5.1 Neuropixels AP band

The results for the AP band of twelve Neuropixels recordings (ten with Neuropixels 1.0 or its variants, one Neuropixels Ultra, and one Neuropixels 2.0 four-shank probe) are in Table 2.

Table 2. Neuropixels AP band. Ratios are harmonic means over recordings, and speeds are medians over recordings, on one thread.

| Codec | Recordings | Ratio, harmonic mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-np1 | 12 | 3.77 | 3.34 to 4.19 | 17 | 87 |
| deltazig-auto | 12 | 3.46 | 2.79 to 3.90 | 644 | 2,016 |
| deltazig-v0.1 | 12 | 3.46 | 2.79 to 3.90 | 1,287 | 2,702 |
| deltazig-sampled | 12 | 3.46 | 2.79 to 3.90 | 1,186 | 2,020 |
| deltazig-haar | 12 | 3.43 | 2.79 to 3.83 | 1,254 | 1,968 |
| muxpred-perchannel | 12 | 3.43 | 2.12 to 4.14 | 33 | 71 |
| wavpack-3 | 12 | 3.41 | 2.56 to 3.85 | 49 | 74 |
| pcodec-12-cm | 12 | 3.35 | 2.08 to 3.97 | 134 | 764 |
| pcodec-8-cm | 12 | 3.34 | 2.07 to 3.95 | 135 | 772 |
| deltazig-1ch | 12 | 3.32 | 2.02 to 3.98 | 513 | 559 |
| deltazig-64ch | 12 | 3.31 | 2.04 to 3.91 | 992 | 1,566 |
| deltazig | 12 | 3.29 | 2.06 to 3.90 | 1,374 | 2,256 |
| blosc2-zstd1-bytedelta-1ch | 12 | 2.93 | 1.75 to 3.51 | 392 | 518 |
| blosc2-zstd6-bitshuffle-1ch | 12 | 2.76 | 1.91 to 3.36 | 178 | 524 |
| mtscomp | 12 | 2.52 | 1.58 to 3.04 | 9 | 232 |
| blosc2-zstd9-bitshuffle | 12 | 2.46 | 2.28 to 2.75 | 31 | 943 |
| pcodec-8-tm | 12 | 2.45 | 1.96 to 2.75 | 131 | 1,262 |
| blosc2-zstd6-bitshuffle | 12 | 2.33 | 2.15 to 2.54 | 348 | 1,167 |
| blosc2-zstd1-bytedelta | 12 | 2.03 | 1.91 to 2.30 | 649 | 838 |
| gzip-4 | 12 | 1.90 | 1.52 to 2.17 | 68 | 331 |

gzip, the codec of almost all compressed ecephys data on DANDI, gave a ratio of 1.90. Blosc2 with zstd and bitshuffle, with the default block shape of the HDF5-Blosc2 filter, gave 2.33 to 2.46, and pcodec on time-major chunks 2.45. All of these see each chunk with the channels interleaved. Codecs that model each channel's time series did much better: muxpred's per-channel model (3.43), WavPack (3.41), pcodec on transposed chunks (3.34 at level 8, 3.35 at level 12) and deltazig with its time difference alone (3.29 with blocks of 2000 samples by all channels, 3.32 with one-channel blocks) were within about 4% of each other. Their order depended on one recording, the noisiest (DANDI 001765, rats under anesthesia), on which WavPack gave 2.56, while muxpred's per-channel model gave 2.12, pcodec 2.08 and deltazig 2.06. On each of the other eleven recordings, muxpred's per-channel model gave a higher ratio than WavPack. These codecs differed in speed by a factor of 30: deltazig decoded at a median of 2.3 GB/s and encoded at 1.4 GB/s, pcodec decoded at 770 MB/s, and WavPack at 74 MB/s.

With the sampled choice of the Haar mode, deltazig gave 3.46, 1% more than WavPack. Most of this gain came from two recordings (Section 5.9). It decoded at a median of 2.0 GB/s, 10% more slowly than with the time difference alone. Only part of this difference comes from the Haar mode, which was chosen by the trials in at least one segment of seven of the twelve recordings. On the five recordings on which the time difference alone was chosen in every segment, so that the same transform was decoded, the sampled configuration was still decoded 1% to 12% more slowly, so differences of this size are within the variation of our timings. The C library of the deltazig format (deltazig-v0.1) gave the same ratio (3.46), decoded at a median of 2.7 GB/s, 3.5 times as fast as pcodec, and encoded at 1.3 GB/s. muxpred's Neuropixels 1.0 model gave 3.77, 9% more than deltazig with the sampled choice, 10% more than its own per-channel model and 10% more than WavPack. The gain from the multichannel stage was largest in the noisiest recording (DANDI 001765, rats under anesthesia), where it raised the ratio from 2.12 to 3.34, which suggests that much of that recording's noise is shared across channels. The Neuropixels 1.0 model also helped on the Neuropixels Ultra recording (3.89, compared with 3.77 per channel), whose converters are multiplexed in the same way, and on the Neuropixels 2.0 recording (3.68, compared with 3.49), although the converters of that probe are multiplexed differently. On that probe, the "previous slot" of the model does not follow the converter order, and we did not measure which of the model's predictors account for the gain. Its decoder ran at 87 MB/s, slower than every other codec except WavPack (75 MB/s) and muxpred's per-channel model.

Two Blosc2 settings that need no new filter, and can be read by the HDF5-Blosc2 filter that hdf5plugin distributes today, were in between. One-channel blocks raised the ratio of zstd with bitshuffle from 2.31 to 2.71. Blosc2's built-in bytedelta filter with one-channel blocks gave 2.88, but its ratio depended on the recording: it was within 0.1% of deltazig on one IBL recording and 12% below it on another. bytedelta takes differences of each byte of the shuffled values separately, so its high-byte stream is noisy whenever a channel's values cross a multiple of 256. In the first recording, nearly all values lay between −301 and 16, a range in which the high byte rarely changes, and in the second they spanned zero.

### 5.2 Wideband recordings from other probes

The results for eight wideband recordings from silicon probes are in Table 3. Their ratios were lower than those of Neuropixels data, because the recordings keep the low frequencies, and those whose acquisition system is stated (Intan or Blackrock) were digitized with 16-bit converters, whose lowest bits hold mostly noise.

Table 3. Wideband recordings from other probes.

| Codec | Recordings | Ratio, harmonic mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-perchannel | 8 | 2.21 | 1.95 to 3.26 | 28 | 40 |
| wavpack-3 | 8 | 2.17 | 1.93 to 3.09 | 49 | 80 |
| pcodec-12-cm | 8 | 2.17 | 1.93 to 3.14 | 50 | 790 |
| pcodec-8-cm | 8 | 2.16 | 1.93 to 3.12 | 103 | 785 |
| deltazig-auto | 8 | 2.12 | 1.81 to 3.10 | 335 | 1,194 |
| deltazig-v0.1 | 8 | 2.12 | 1.81 to 3.10 | 870 | 1,329 |
| deltazig-sampled | 8 | 2.12 | 1.81 to 3.10 | 591 | 1,145 |
| deltazig-1ch | 8 | 2.12 | 1.80 to 3.12 | 409 | 443 |
| deltazig-64ch | 8 | 2.11 | 1.81 to 3.07 | 666 | 835 |
| deltazig | 8 | 2.11 | 1.81 to 3.10 | 737 | 1,208 |
| deltazig-haar | 8 | 2.04 | 1.76 to 2.44 | 591 | 1,097 |
| blosc2-zstd1-bytedelta-1ch | 8 | 1.89 | 1.68 to 2.72 | 306 | 419 |
| blosc2-zstd6-bitshuffle-1ch | 8 | 1.79 | 1.67 to 2.49 | 119 | 501 |
| pcodec-8-tm | 8 | 1.74 | 1.49 to 2.19 | 96 | 991 |
| blosc2-zstd1-bytedelta | 8 | 1.69 | 1.56 to 2.19 | 527 | 1,150 |
| blosc2-zstd9-bitshuffle | 8 | 1.68 | 1.56 to 2.16 | 21 | 655 |
| mtscomp | 8 | 1.65 | 1.48 to 2.37 | 16 | 174 |
| blosc2-zstd6-bitshuffle | 8 | 1.63 | 1.49 to 2.07 | 194 | 853 |
| gzip-4 | 8 | 1.30 | 1.24 to 1.52 | 33 | 218 |

The per-channel codecs were closer together than on Neuropixels data: muxpred's per-channel model gave 2.21, WavPack and pcodec 2.17, and deltazig 2.11, compared with gzip at 1.30. The Haar mode of deltazig did not help on these recordings. It lowered the ratio of six of the eight by 1% to 21%, the sampled choice kept the time difference alone on them, and deltazig with the sampled choice gave 2.12, as did the C library, which decoded at a median of 1.3 GB/s. In one recording (DANDI 000003), the values in the segments we checked are all multiples of 4, which is a lossless rescaling. pcodec and WavPack detect such a step and muxpred divides it out, and these codecs and deltazig reached 3.09 to 3.26 on this recording.

### 5.3 Neuropixels LF band and LFP

Table 4. Neuropixels LF band (four recordings).

| Codec | Recordings | Ratio, harmonic mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| muxpred-np1 | 4 | 4.94 | 4.43 to 5.63 | 17 | 77 |
| deltazig-v0.1 | 4 | 4.72 | 4.15 to 5.15 | 573 | 2,166 |
| deltazig-auto | 4 | 4.71 | 4.14 to 5.14 | 345 | 1,182 |
| deltazig-sampled | 4 | 4.71 | 4.14 to 5.14 | 606 | 1,180 |
| deltazig-haar | 4 | 4.69 | 4.14 to 5.11 | 664 | 1,155 |
| muxpred-perchannel | 4 | 4.14 | 3.43 to 5.47 | 33 | 71 |
| pcodec-12-cm | 4 | 4.14 | 3.43 to 5.73 | 137 | 837 |
| wavpack-3 | 4 | 4.12 | 3.59 to 4.79 | 36 | 64 |
| pcodec-8-cm | 4 | 4.11 | 3.41 to 5.66 | 140 | 848 |
| deltazig | 4 | 3.95 | 3.41 to 5.14 | 731 | 1,254 |
| deltazig-64ch | 4 | 3.94 | 3.39 to 5.00 | 531 | 1,223 |
| deltazig-1ch | 4 | 3.78 | 3.26 to 4.95 | 373 | 424 |
| blosc2-zstd1-bytedelta-1ch | 4 | 3.41 | 3.08 to 4.34 | 247 | 345 |
| mtscomp | 4 | 3.10 | 2.56 to 4.26 | 10 | 232 |
| blosc2-zstd6-bitshuffle-1ch | 4 | 2.84 | 2.45 to 3.84 | 87 | 400 |
| blosc2-zstd9-bitshuffle | 4 | 2.81 | 2.45 to 3.24 | 27 | 637 |
| blosc2-zstd6-bitshuffle | 4 | 2.56 | 2.31 to 2.79 | 233 | 975 |
| pcodec-8-tm | 4 | 2.48 | 2.32 to 2.74 | 132 | 1,183 |
| blosc2-zstd1-bytedelta | 4 | 2.25 | 2.16 to 2.33 | 664 | 806 |
| gzip-4 | 4 | 2.01 | 1.83 to 2.36 | 68 | 310 |

On the four Neuropixels LF-band recordings, muxpred's Neuropixels 1.0 model gave 4.94, 19% more than pcodec on transposed chunks and than its own per-channel model (both 4.14). Signals shared across channels are strong in the LF band, so the multichannel stage gained more there than on the AP band. The Haar mode of deltazig used the same shared signals: with the sampled choice, deltazig gave 4.71, 5% less than muxpred and 14% more than WavPack (4.12), at a median decoding speed of 1.2 GB/s. With the time difference alone, deltazig gave 3.95. The C library gave 4.72 and decoded at a median of 2.2 GB/s, 1.8 times as fast as the prototype with the sampled choice.

On the one LFP series from another probe (128 channels downsampled to 1250 Hz, DANDI 000059), WavPack gave the highest ratio (2.04), followed by muxpred's per-channel model (2.01), deltazig with the Haar mode (1.88, and 1.89 with the C library), pcodec (1.81) and deltazig with the time difference alone (1.63 to 1.72). These values are smooth, and the order-16 predictor of muxpred has coefficients of magnitude up to about 11 on this series.

### 5.4 Neuropixels AP band, rescaled

The results for the twenty Neuropixels AP-band recordings whose codes were rescaled without loss before storage (section 2) are in Table 5. They fall into two kinds, and the codecs ranked differently on each.

Table 5. Neuropixels AP band, rescaled.

| Codec | Recordings | Ratio, harmonic mean | Ratio, range | Encode (MB/s) | Decode (MB/s) |
|---|---|---|---|---|---|
| pcodec-12-cm | 20 | 2.68 | 2.07 to 3.55 | 110 | 767 |
| pcodec-8-cm | 20 | 2.63 | 2.01 to 3.54 | 114 | 772 |
| deltazig-auto | 20 | 2.38 | 1.76 to 3.56 | 346 | 1,000 |
| deltazig-sampled | 20 | 2.38 | 1.76 to 3.56 | 608 | 1,010 |
| deltazig-v0.1 | 20 | 2.38 | 1.76 to 3.56 | 655 | 1,248 |
| deltazig-64ch | 20 | 2.36 | 1.76 to 3.53 | 541 | 836 |
| deltazig-1ch | 20 | 2.36 | 1.74 to 3.53 | 345 | 403 |
| deltazig | 20 | 2.36 | 1.76 to 3.53 | 666 | 1,006 |
| muxpred-np1 | 20 | 2.32 | 1.83 to 4.02 | 15 | 44 |
| muxpred-perchannel | 20 | 2.20 | 1.73 to 3.70 | 27 | 40 |
| deltazig-haar | 20 | 2.19 | 1.70 to 3.55 | 714 | 1,000 |
| wavpack-3 | 20 | 2.18 | 1.73 to 3.57 | 53 | 81 |
| blosc2-zstd1-bytedelta-1ch | 20 | 2.14 | 1.68 to 3.17 | 319 | 427 |
| mtscomp | 20 | 2.03 | 1.57 to 2.69 | 9 | 213 |
| blosc2-zstd6-bitshuffle-1ch | 20 | 1.98 | 1.54 to 2.97 | 153 | 565 |
| blosc2-zstd9-bitshuffle | 20 | 1.90 | 1.45 to 3.08 | 22 | 848 |
| pcodec-8-tm | 20 | 1.80 | 1.30 to 3.24 | 105 | 1,107 |
| blosc2-zstd6-bitshuffle | 20 | 1.77 | 1.38 to 2.83 | 255 | 1,139 |
| blosc2-zstd1-bytedelta | 20 | 1.75 | 1.45 to 2.57 | 628 | 1,219 |
| gzip-4 | 20 | 1.52 | 1.21 to 2.49 | 45 | 228 |

On the six AIND recordings, which were divided by 12 or 15 after an integer offset was subtracted, the codecs ranked as on the raw AP band. muxpred's Neuropixels 1.0 model gave the highest ratio on every one of them (3.69 to 4.02, harmonic mean 3.81), 2% to 17% more than its own per-channel model and 5% to 14% more than WavPack. These include the three Neuropixels 2.0 probes (single-shank, four-shank and Quad Base), whose converters are multiplexed differently from those of Neuropixels 1.0. deltazig with the sampled choice (3.50), muxpred's per-channel model (3.49) and WavPack (3.47) were within 1% of each other, and pcodec on transposed chunks gave 3.35 at level 8. The Haar mode raised the ratio of five of the six recordings by 3% to 10% and lowered that of the Neuropixels Ultra recording by 3%. The integers that never occur in these recordings are a small share of each channel's range, so the values do not lie on a grid that a codec could detect, and a coder that gives them the probability of their neighbors loses only about 0.09 bits per sample (for the recording with the most absent values, 5.9%), or about 2% of the compressed size.

On the fourteen recordings whose values are the codes multiplied by a factor that is not an integer and rounded, pcodec gave the highest ratio on every one, because it detected the grid, as on the Allen Visual Coding LF file (section 5.5). On the two Allen files and the four Neuropixels 1.0 recordings of the AIND benchmark data, whose step is about 12.02, pcodec at level 12 gave 2.63 to 3.34, deltazig with its time difference alone 2.00 to 2.90, muxpred's Neuropixels 1.0 model 1.83 to 2.16, and WavPack 1.73 to 2.03. deltazig kept part of pcodec's advantage because zstd's entropy coding assigns no space to byte values that do not occur (section 5.11). On the eight Neuropixels 2.0 recordings of the benchmark data, whose step is about 3.91, the codecs were closer: pcodec at level 12 gave 2.07 to 2.26 (harmonic mean 2.14), muxpred's Neuropixels 1.0 model 1.93, and deltazig, muxpred's per-channel model and WavPack 1.84 or 1.85. The Haar mode lowered deltazig's ratio on all fourteen recordings, by 0.6% to 24%, and the sampled choice kept the time difference alone. These fourteen recordings set the order of the group as a whole, in which pcodec at level 12 had the highest harmonic mean (2.68), ahead of deltazig with the sampled choice and the C library (both 2.38), muxpred's Neuropixels 1.0 model (2.32) and WavPack (2.18).

### 5.5 Recordings that were not stored as acquired

Table 6. Compression ratios of the six recordings whose stored values are not the converter's codes. The last column is an estimate of WavPack's ratio on the original codes (see text).

| Recording | Processing | gzip-4 | deltazig | deltazig-sampled | pcodec-12-cm | wavpack-3 | muxpred-perchannel | muxpred-np1 | wavpack-3 on codes (estimate) |
|---|---|---|---|---|---|---|---|---|---|
| allen-vc-715093703-ap | median of every 24th channel subtracted | 1.53 | 2.54 | 2.54 | 2.65 | 2.10 | 2.14 | 2.16 |  |
| allen-vc-715093703-lf | codes × about 24 | 1.88 | 2.39 | 2.39 | 3.09 | 1.83 | 1.78 | 2.00 |  |
| jazayeri-perle-vprobe | whole µV, rounded | 2.21 | 3.16 | 3.16 | 3.22 | 3.26 | 3.36 |  | 2.20 |
| frank-despereaux-128 | whole µV, truncated | 1.49 | 2.54 | 2.87 | 2.60 | 2.82 | 2.96 |  | 1.99 |
| frank-pippin-256 | whole µV, truncated | 1.56 | 2.83 | 2.95 | 2.88 | 2.95 | 2.92 |  | 2.06 |
| frank-wilbur-512 | whole µV, truncated | 1.63 | 2.90 | 3.04 | 2.98 | 3.07 | 3.02 |  | 2.11 |

The two Allen files show the two ways in which processing before storage affects compression. Re-referencing the AP band removed the noise shared by all channels, which left the multichannel model of muxpred almost nothing to use (2.16, compared with 2.14 per channel). In the LF band, the values are codes multiplied by about 24. pcodec detected this grid and reached 3.09, while the other codecs reached at most 2.39 (deltazig), and WavPack 1.83. The rescaling preserved all information, but it lowered the ratio of every codec except pcodec.

The four recordings in whole microvolts were compressed better than raw recordings from similar probes (WavPack 2.8 to 3.3, compared with a harmonic mean of 2.17 for the wideband recordings), because the requantization removed about 2.4 bits of noise from every sample. If those bits are added back to WavPack's compressed size, its ratio on the original codes would have been about 2.2 for the V-probe and 2.0 to 2.1 for the Frank lab recordings, in the range of the other raw wideband recordings (1.9 to 2.2 for WavPack on Intan and Blackrock codes, excluding DANDI 000003). Among the codecs, muxpred's per-channel model gave the highest ratio on two of these four recordings, WavPack on one, and WavPack and deltazig with the sampled choice tied on the fourth (2.95). The Haar mode raised the ratio of the three Frank lab recordings by 4% to 13%.

### 5.6 Comparison with benchcompress

Table 7. The three single-channel arrays of benchcompress, each compressed as one chunk. The benchcompress columns are the results published by benchcompress for its own WavPack configuration and for its best codec (ANS with linear prediction, "ANS-lpc"). The last column is the order-0 entropy bound after an order-16 linear predictor.

| Array | wavpack-3 | benchcompress wavpack-3 | benchcompress ANS-lpc | pcodec-8-cm | deltazig-1ch | muxpred-perchannel | Entropy bound (LPC 16) |
|---|---|---|---|---|---|---|---|
| ecephys-000409-ch101 | 3.116 | 3.116 | 3.161 | 3.174 | 3.142 | 3.193 | 3.191 |
| ecephys-000876-ch45 | 3.478 | 3.478 | 3.536 | 3.534 | 3.510 | 3.604 | 3.613 |
| ecephys-001290-ch0 | 3.672 | 3.672 | 3.911 | 3.806 | 3.772 | 3.937 | 3.947 |

Our WavPack ratios matched those of benchcompress to three decimals on all three arrays, so the two harnesses measure the same thing. muxpred's per-channel model exceeded benchcompress's best codec on all three arrays, by 0.7% to 1.9%, and came within 0.3% of the entropy bound. pcodec was within 3% of ANS-lpc, and deltazig with one-channel blocks was 0.6% to 3.6% below it, at a median of 0.4 GB/s for encoding and 0.6 GB/s for decoding. On these one-channel arrays, deltazig blocks of 2000 samples hold only 4 kB, too little for zstd, so their ratio was 6% lower than with one block per chunk. A tile of the deltazig format holds at least 64 KiB at the recommended length, so the C library split each array into 16 tiles of 31,250 samples. Its ratios were 4.8% to 7.1% higher than with blocks of 2000 samples and within 0.3% of those of one-channel blocks, and it decoded at a median of 1.1 GB/s.

### 5.7 Entropy after simple predictors

For the raw Neuropixels AP recordings, the order-0 entropy after an order-16 linear predictor corresponds to ratios of 2.14 to 4.14 (`paper/tables.md`), and the per-channel codecs came within a few percent of it: for the first IBL recording, 3.59 for the entropy, 3.53 for pcodec and 3.57 for muxpred's per-channel model. muxpred's Neuropixels 1.0 model exceeded this reference in every raw Neuropixels AP-band recording (3.82 for the same IBL recording), because it uses information from other channels, which the per-channel entropy does not. For the recordings whose values lie on a coarse grid (DANDI 000003, the Allen files and the AIND files of the compression benchmark data), the linear predictor destroys the grid, and its residual has a higher entropy than the first difference.

A fixed second-order predictor would be a cheap extension of deltazig. However, the predictor 2x[t−1] − x[t−2] raised the order-0 entropy of the residuals by 0.3 to 1.5 bits per sample compared with the first difference on 48 of 51 multichannel recordings. Three milder fixed predictors ((3x[t−1] − x[t−2])/2, (x[t−1] + x[t−2])/2 and (7x[t−1] − 3x[t−2])/4) saved at most 0.15 bit, except on the Neuropixels Ultra LF band, where the best of them saved 0.46 bit, and 2x[t−1] − x[t−2] saved 0.35 bit. We therefore kept the first difference in deltazig.

### 5.8 Block shape and zstd level for deltazig

Blocks of all channels gave ratios 0.8% lower than one-channel blocks for the AP band (by up to 3.8%, on one IBL recording), within 0.3% of them for the wideband recordings and 4% higher for the Neuropixels LF band, and they decoded 2.5 to 4.0 times as fast (group medians), because the inverse transform adds whole rows of the block and the decompressed blocks are already in the chunk's order.

Blocks of 64 channels, which span the whole chunk in time, gave ratios within 0.5% of blocks of all channels in every group of multichannel recordings. On the AP-band and wideband recordings they decoded at 69% of the speed of the all-channel blocks (median 1.6 compared with 2.3 GB/s on the AP band), and on the rescaled AP band at 83%, because each decompressed block has to be copied into the chunk with a stride. On the Neuropixels LF band, whose chunks are 2500 samples long, they decoded at 98% of that speed.

The length of blocks of all channels mattered little for the ratio of multichannel recordings. In a separate measurement of deltazig with blocks from 250 samples long to whole chunks (`results/block_length.csv`), the harmonic mean ratio of each group rose by at most 1.5% from the shortest blocks to the longest, and blocks of up to 2000 samples, chosen as in section 3, were within 0.2% of whole chunks. Longer blocks decoded more slowly: whole chunks decoded 20% more slowly than blocks of 2000 samples on the AP band (group medians), 8% more slowly on the rescaled AP band and 29% more slowly on the wideband recordings. A block length that does not divide the chunk length slowed both encoding and decoding by more than the added size. Blocks of 2000 samples extend the 2500-sample chunks of the Neuropixels LF band to 4000 samples, and with blocks of 1250 samples, which divide the chunk, the four recordings were encoded 1.5 times and decoded 1.3 times as fast (group medians), at the same ratio. The single-channel arrays were the exception to the small effect on the ratio: a block of 2000 samples of one channel holds only 4 kB, and it gave a ratio 6% lower than one block per chunk (section 5.6). We based the tile length that the specification of the deltazig format recommends (section 3) on these measurements.

### 5.9 The Haar mode of deltazig

The Haar mode helped where neighboring channels carry a common signal. It raised the ratio of three of the four Neuropixels LF-band recordings by 17% to 38%, of the downsampled LFP by 10%, of the three Frank lab recordings by 4% to 13%, of three of the twelve Neuropixels AP-band recordings by 35% (DANDI 001765, the recording in which muxpred's multichannel stage also gained most), 6% (DANDI 001203) and 6% (ibl-swc054-p0-ap), and of five of the six rescaled recordings from AIND's open data by 3% to 10%. On the other recordings it changed the ratio by −24% to +2%, and it lowered it most on the recordings whose values lie on a grid (the four Neuropixels 1.0 files of the AIND benchmark data, −14% to −24%, DANDI 000003, −21%, and the four Allen files, −18%, −12%, −11% and −11%), probably because the rounded means of the transform do not keep the grid. Chunks in the Haar mode were decoded more slowly on 42 of the 51 multichannel recordings, by up to 27%.

The sampled choice, which compressed the first chunk of each segment in both modes, gave ratios within 0.2% of choosing the mode for every chunk on every recording but one (ibl-zad029-ap, 0.3%). On 48 of the 51 multichannel recordings, the same mode was chosen in all three segments, so the better mode depends on the recording, not on the chunk. The median encoding speed of the sampled choice was 14% lower than that of the time difference alone on the AP band and 17% lower on the LF band, while choosing for every chunk halved it. For long recordings, these measurements overstate the cost of the trials. Each segment of the benchmark is only 10 or 20 chunks long, so one chunk in 10 or 20 was compressed in both modes, while a writer with the default trial interval compresses one chunk in 64 in both modes. We therefore estimated the encoding time of each segment from the times of the two fixed modes on the same segment, as the time of the chosen mode plus the time of the other mode divided by the trial interval (`scripts/mode_choice.py`). At the benchmark's interval, the median speeds estimated this way were within 5% of the measured ones in every group but the one LFP recording (6%). At one trial in 64 chunks, the estimated median encoding speed was 1,276 MB/s on the AP band and 655 MB/s on the LF band, 7% and 10% lower than that of the time difference alone. The trials account for about 1% of the encoding speed, and the rest of the cost comes from the Haar mode, which is encoded more slowly than the time difference alone.

Because the chosen mode rarely changed within a recording, we also computed the result of choosing the mode once per recording, from a trial on its first chunk. Its median encoding speed was 1,270 MB/s on the AP band and 664 MB/s on the LF band, and it gave the same ratio as the sampled choice on 48 of the 51 multichannel recordings. The exceptions are the three recordings on which the chosen mode differed between segments. The ratios of mohapatra-m509-ap and ibl-zad029-ap were 0.01% and 0.16% lower. On aind-790025-opto-ap, the time difference alone was chosen in the first segment and the Haar mode in the other two, so the ratio was 3.2% lower.

The C library of the deltazig format chose the mode for each chunk by compressing the chunk's first tile in both modes. Its ratios were 0.16% lower to 0.27% higher than those of the prototype with the sampled choice on the 51 multichannel recordings, but the two also differ in how the bytes are compressed (byte planes, compared with Blosc2's shuffled blocks) and, on the three Frank lab recordings, in tile length, so this difference does not measure the choice of mode alone. Its median encoding speed was 1,287 MB/s on the AP band, 9% higher than that of the prototype with the sampled choice, and 573 MB/s on the LF band, 5% lower.

### 5.10 Reading a few channels

Many analyses read a few channels over a long time window, for example the channels near one unit or one shank. A reader that decompresses whole chunks spends the same time for one channel as for all of them, while a reader that decompresses only the Blosc2 blocks that overlap the requested channels can do much less work when the blocks are narrow. We wrote the middle segment of three recordings to HDF5 files with gzip and with deltazig at four block shapes, and we timed reads of 1, 16, 64 and all channels in two ways: through h5py, whose filter pipeline decompresses every chunk it touches, and by reading each compressed chunk directly and decompressing only the overlapping blocks with c-blosc2's slicing function (`scripts/subset_reads.py`). The files were in the operating system's cache, so the times measure decompression and copying, not disk access.

Table 8. Time (ms) to read 10 seconds of the AP band of an IBL recording (384 channels), the faster of three reads. Through h5py the time did not depend on the number of channels, so its range over 1 to 384 channels is shown.

| File | Size (MB) | h5py | Overlapping blocks, 1 channel | 16 channels | 64 channels | 384 channels |
|---|---|---|---|---|---|---|
| gzip-4 | 120 | 717 to 736 | | | | |
| deltazig, 2000 samples × all channels | 66 | 108 to 129 | 105 | 102 | 109 | 122 |
| deltazig, 64-channel blocks | 66 | 138 to 150 | 31 | 32 | 39 | 154 |
| deltazig, 16-channel blocks | 66 | 184 to 204 | 18 | 19 | 46 | 205 |
| deltazig, 1-channel blocks | 66 | 411 to 434 | 12 | 28 | 85 | 436 |

Through h5py, narrower blocks only made reads slower than all-channel blocks, by 16% to 40% for 64-channel blocks and 58% to 71% for 16-channel blocks on this recording, depending on the number of channels read. When only the overlapping blocks were decompressed, reading 16 channels took 19 ms from 16-channel blocks, 102 ms from all-channel blocks and 719 ms from the gzip file through h5py. A 128-channel wideband recording and the Neuropixels LF band showed the same pattern: one channel of the LF band took 23 ms from all-channel blocks, 8 ms from 64-channel blocks and 4 ms from 16-channel blocks. No reader in common use decompresses only the overlapping blocks of deltazig chunks today. The HDF5 filter pipeline decompresses whole chunks, and python-blosc2, which b2h5py uses for such reads of Blosc2 data in HDF5 files, cannot decode the unregistered deltazig filter.

### 5.11 Comparison with Sprintz

Because the time difference of deltazig is close to the delta mode of Sprintz (Blalock et al., 2018), we also measured Sprintz's compression ratios on the same chunks. The authors' code requires the AVX2 and BMI2 instructions of x86-64 processors, so we built it from the authors' benchmark repository and ran it under emulation (Rosetta 2) on our Apple M1 Pro. Timings under emulation say little about the speed on x86-64 hardware, so we report ratios only. We measured both of Sprintz's predictors, the previous sample (delta) and a linear predictor that is fitted to the data while they are compressed (FIRE), each followed by Huffman coding with Huff0, as in the Sprintz paper. The values were offset to unsigned 16-bit integers, and every block was decoded again and compared with the original (`scripts/sprintz`, `results/sprintz.csv`).

In the Sprintz paper, the data were compressed in blocks of at most 127 KiB, the largest input that Huff0 accepts. With 384 channels, such a block holds only 169 samples, and Sprintz's ratios on the Neuropixels AP band were then 7% to 16% lower than with each one-second chunk compressed as one block (harmonic mean 2.66 against 3.07). We therefore compare the results for whole chunks, in which Sprintz's output was Huffman-coded in consecutive pieces of 127 KiB.

Sprintz gave a lower ratio than deltazig with the time difference alone on 53 of the 54 recordings. On the raw Neuropixels AP band, its ratios were 4% to 8% lower (harmonic mean 3.07 against 3.29), and on the LF band, they were up to 6.5% lower, except on jazayeri-perle-lf, where they were 0.2% higher. On single channels, they were 0.1% to 2.2% lower. The differences were largest on recordings whose values or differences take only some of the integers in their range: 29% on the recording from DANDI 000003, whose differences are all multiples of 4, 16% to 24% on the four Allen Brain Observatory files, and 26% to 30% on the four Neuropixels 1.0 files of the AIND benchmark data. Sprintz packs each group of eight differences of a channel into the number of bits needed by the largest of them, so bits that never change are stored with every difference, while zstd's entropy coding of the shuffled bytes in deltazig assigns no space to values that do not occur. FIRE gave ratios within 1% of delta on 45 of the 54 recordings and up to 7.5% lower ratios on the other nine, which are the nine recordings just named. So on these data, the fitted predictor gained nothing over the previous sample.

## 6. Discussion

For raw extracellular recordings, the choice of codec matters more than its settings: codecs that see each channel as a time series compressed the raw recordings 1.7 to 1.8 times better than gzip, and they compressed them to within 5% of each other. The remaining differences between these codecs are in speed and in where they can be used. WavPack compresses well but decodes at under 100 MB/s on one thread, which is slower than reading a file from a fast disk, so analyses that read raw data many times, such as spike sorting or motion correction, become slower. pcodec decodes at about 770 MB/s but is available in Zarr and not in HDF5. The C library of the deltazig format decodes the raw recordings at a median of 2.1 GB/s, 7 times as fast as gzip, but the format is new, and existing readers would have to include it. Chunks written by the prototype, a Blosc2 filter, cannot be decoded without the metadata of the Blosc2 array, and readers would depend on the filter being part of c-blosc2. We have therefore drafted deltazig as a chunk format of its own (https://github.com/NeurodataWithoutBorders/deltazig). Each encoded chunk holds its own type, shape and parameters. The format is to be used through its own HDF5 filter and Zarr codec, both built on the C library, and neither has been written yet.

Buccino et al. (2023) found that audio codecs compressed Neuropixels data 6% to 10% better than the best general-purpose codecs. In our measurements, a general-purpose codec (zstd) came within 3% to 4% of WavPack on the AP band, the wideband recordings and the LF band once deltazig had taken each channel's difference between consecutive samples, so most of the advantage of the audio codecs on these data comes from their prediction along time, which a simple filter can provide. With the Haar mode, deltazig exceeded WavPack by 1% on the AP band and by 14% on the LF band, because it also used the signal shared across channels, which WavPack does not see. We added the recordings of their benchmark (`s3://aind-benchmark-data/ephys-compression/`) to ours, so that our measurements can be compared with theirs on the same files. On the four IBL recordings, WavPack gave 3.28 to 3.67 (harmonic mean 3.52), close to the 3.59 that they reported for Neuropixels 1.0. On the files of their four AIND Neuropixels 1.0 recordings as stored, WavPack gave 1.99 to 2.03, and on those of their eight Neuropixels 2.0 recordings 1.79 to 1.91 (harmonic mean 1.84), lower than the 2.27 that they reported for Neuropixels 2.0. The values of these twelve files are those that Open Ephys wrote, which lie on a grid with a step of about 12.02 (Neuropixels 1.0) or 3.91 (Neuropixels 2.0) units of 0.195 µV, and WavPack does not exploit the grid (section 5.4). Their ratios would be higher if the values had been divided by the step before compression, as AIND's pipeline does for its open data (section 2), but we did not check how their ratios were computed. The step of the eight Neuropixels 2.0 recordings is 0.763 µV, about a quarter of the 3.03 µV step of our four-shank NP2014 probe, so their samples hold about 2 more bits of noise each, which is why every codec gave lower ratios on them than on our raw Neuropixels 2.0 recording (WavPack 3.33). The values of the three Neuropixels 2.0 recordings from AIND's open data in our rescaled group imply a step of 3.06 µV, close to that of our NP2014 probe, and WavPack gave 3.33 to 3.55 on them.

For NWB files that are written today, Blosc2 with one-channel blocks and bytedelta is readable by the HDF5-Blosc2 filter that hdf5plugin already distributes, and it reached 89% of the ratio of deltazig with the time difference alone, but its ratio depends on the recording's offsets. Writing such files requires direct chunk writes, because the settings of the HDF5-Blosc2 filter cannot select a block shape or a filter pipeline. Adding these settings to the filter would let HDMF and PyNWB use one-channel blocks without changes to how files are read.

The block shape also affects how fast a few channels can be read. Blocks of 64 channels compressed as well as all-channel blocks. When whole chunks were read, they decoded about 30% more slowly on the AP-band and wideband recordings, and when only the overlapping blocks were decompressed, reads of up to 64 channels were 1.6 to 3.4 times faster, depending on the recording. This gain depends on readers that skip blocks, such as b2h5py for Blosc2 data. Each chunk of the deltazig format holds a directory of its tiles, so a reader can decode only the tiles that hold the requested samples, and a function for such reads is part of the C library. In version 0.1, every tile spans all channels, so a reader cannot skip channels. Tiles of fewer channels are reserved for a later version.

muxpred shows that predicting from other channels is worth more than a better per-channel model: its multichannel stage added 10% on the AP band and 19% on the LF band of Neuropixels recordings, while its per-channel model was within 2% of WavPack in every group of raw recordings. Part of this gain is obtained by the Haar mode of deltazig, whose C library decodes about 30 times as fast as muxpred: it reached 92% of muxpred's ratio on the AP band and 95% on the LF band. muxpred's speed is a limitation: it decodes at under 100 MB/s on one thread, and its decoder is limited by the adaptive range coder. Its multichannel model also assumes the channel order and converter multiplexing of Neuropixels 1.0. A version for other probes could learn which channels predict each other from the data. Recordings that have already been re-referenced lose most of what the multichannel model can use, which is one more reason for archives to keep raw data as acquired.

The stored values of 26 of our recordings were not the converter's codes, and the two kinds of processing had opposite effects. Rescaling by an integer, as in DANDI 000003, cost nothing with codecs that detect a common step. Dividing by a number slightly smaller than the step between codes, as AIND did, left values that are almost consecutive integers, and the codecs ranked on them as on raw codes. Rescaling by a factor that is not an integer, as in the Allen Visual Coding LF file, the Visual Behavior and Dynamic Gating AP files and the Open Ephys files of the AIND ephys compression benchmark data, left a grid that only pcodec exploited fully. WavPack's ratios were 32% to 41% below pcodec's on the files whose step is about 12 or 24, and 12% to 15% below on the Neuropixels 2.0 files, whose step is about 3.9. Requantization to whole microvolts, as in the Frank lab and V-probe files, raised every codec's ratio, but only because it discarded about 2.4 bits per sample of the recorded signal, which is lossy compression. Ratios on such files should not be compared with ratios on raw codes. Writers of NWB files can avoid both problems by storing the converter's codes as integers and setting the ElectricalSeries `conversion` attribute to the size of one code in volts, which is how the NWB schema represents scaled integer data. rec_to_nwb stored the codes in this way until January 2021 ([8709e96](https://github.com/LorenFrankLab/rec_to_nwb/commit/8709e9647b5a8d5664cd34271bf78c5bfe705141)).

This benchmark has limitations. We measured three segments of 10 seconds (20 seconds for LF and LFP series) per recording, so rare events such as large artifacts are not represented in proportion. The recordings come from 20 dandisets, the Allen Brain Observatory, the open data of AIND and the AIND ephys compression benchmark data, and many probes, species and acquisition systems are not yet included (`SOURCES.md` lists candidates). All timings are from one Apple M1 Pro, on one thread, in memory, and the relative speeds of the codecs may differ on x86 processors and with several threads. We timed Blosc2 codecs through the same c-blosc2 calls as the HDF5-Blosc2 filter, but not through HDF5, whose own overhead per chunk adds to all HDF5 codecs alike. Each timing is the faster of at most two runs on a laptop whose load and CPU frequency were not controlled, so small differences in speed should not be relied on. Two configurations that decoded the same chunks (deltazig, and deltazig with the sampled choice on recordings where the time difference alone was chosen in every segment) differed in median decoding speed by up to 12%. The two new codecs were written in December 2026 and have not been reviewed by anyone other than the author. The prototype of deltazig and muxpred have been tested on macOS on Apple silicon and on Linux (on arm64, and on x86-64 under emulation), and the C library of the deltazig format only on macOS on Apple silicon. The filter ID of the prototype is not registered, so files written with it can be read only with our build of the filter, and the deltazig format has no HDF5 filter or Zarr codec yet.

## 7. Code and data availability

The benchmark harness, the dataset list, the results and this draft are at https://github.com/rly/ephys-lossless-compression, and the results are shown at https://rly.github.io/ephys-lossless-compression/. The prototype deltazig filter, with the HDF5-Blosc2 plugin build, is at https://github.com/rly/blosc2-deltazig, the specification of the deltazig format, its C library, a reference implementation in Python and conformance test files are at https://github.com/NeurodataWithoutBorders/deltazig, and muxpred is at https://github.com/rly/muxpred. All recordings are public, and the dandisets are cited under Data references.

## 8. Use of AI tools

The code of the benchmark harness and of the deltazig and muxpred codecs, the analyses, the results page and the text of this draft were written with Claude Opus 5.5 (Anthropic), an AI model, under the direction of the author. The author is responsible for the content.

## References

- Blalock, D., Madden, S., and Guttag, J. (2018). Sprintz: time series compression for the Internet of Things. *Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies*, 2(3), 93. https://doi.org/10.1145/3264903
- Blosc Development Team. b2h5py. https://github.com/Blosc/b2h5py
- Blosc Development Team. c-blosc2. https://github.com/Blosc/c-blosc2
- Blosc Development Team. python-blosc2. https://github.com/Blosc/python-blosc2
- Bryant, D. WavPack. https://www.wavpack.com
- Buccino, A. P., Hurwitz, C. L., Garcia, S., Magland, J., Siegle, J. H., Hurwitz, R., and Hennig, M. H. (2020). SpikeInterface, a unified framework for spike sorting. *eLife*, 9, e61834. https://doi.org/10.7554/eLife.61834
- Buccino, A. P., Winter, O., Bryant, D., Feng, D., Svoboda, K., and Siegle, J. H. (2023). Compression strategies for large-scale electrophysiology data. *Journal of Neural Engineering*, 20, 056009. https://doi.org/10.1088/1741-2552/acf5a4
- Collet, Y., and Kucherawy, M. (2021). Zstandard compression and the 'application/zstd' media type. RFC 8878. https://www.rfc-editor.org/rfc/rfc8878
- DANDI. compression-comparisons-t261-study (a reproduction of Buccino et al. (2023) and a comparison with the ITU-T T.261 codec). https://github.com/dandi/compression-comparisons-t261-study
- DANDI Archive. RRID:SCR_017571. https://dandiarchive.org
- Garcia, S., Sprenger, J., Holtzman, T., and Buccino, A. P. (2022). ProbeInterface: a unified framework for probe handling in extracellular electrophysiology. *Frontiers in Neuroinformatics*, 16, 823056. https://doi.org/10.3389/fninf.2022.823056
- h5py. https://www.h5py.org
- hdf5plugin. https://github.com/silx-kit/hdf5plugin
- HDMF. https://github.com/hdmf-dev/hdmf
- International Brain Laboratory. ibllib. https://github.com/int-brain-lab/ibllib
- International Brain Laboratory. mtscomp. https://github.com/int-brain-lab/mtscomp
- Jun, J. J., Steinmetz, N. A., Siegle, J. H., et al. (2017). Fully integrated silicon probes for high-density recording of neural activity. *Nature*, 551, 232–236. https://doi.org/10.1038/nature24636
- Karsh, B. SpikeGLX documentation. https://billkarsh.github.io/SpikeGLX/
- Loncaric, M., Jeppesen, N., and Zinberg, B. (2025). Pcodec: better compression for numerical sequences. arXiv:2502.06112.
- Magland, J. benchcompress. https://github.com/concept-collection/benchcompress
- Magland, J. remfile. https://github.com/magland/remfile
- numcodecs. https://github.com/zarr-developers/numcodecs
- PyNWB. https://github.com/NeurodataWithoutBorders/pynwb
- Rübel, O., Tritt, A., Ly, R., et al. (2022). The Neurodata Without Borders ecosystem for neurophysiological data science. *eLife*, 11, e78362. https://doi.org/10.7554/eLife.78362
- Siegle, J. H., Jia, X., Durand, S., et al. (2021). Survey of spiking in the mouse visual system reveals functional hierarchy. *Nature*, 592, 86–92. https://doi.org/10.1038/s41586-020-03171-x
- Steinmetz, N. A., Aydin, C., Lebedeva, A., et al. (2021). Neuropixels 2.0: a miniaturized high-density probe for stable, long-term brain recordings. *Science*, 372, eabf4588. https://doi.org/10.1126/science.abf4588
- wavpack-numcodecs. https://github.com/AllenNeuralDynamics/wavpack-numcodecs
- Ye, Z., Shelton, A. M., et al. (2023). Ultra-high density electrodes improve detection, yield, and cell type identification in neuronal recordings. bioRxiv. https://doi.org/10.1101/2023.08.23.554527
- Zarr. https://zarr.dev

### Data references

Each dandiset is cited at its most recent published version, or at its draft version if it has none. The single-channel arrays of benchcompress come from DANDI 000409, 000876 and 001290.

- Allen Institute. Allen Brain Observatory, Dynamic Gating raw data, session 1187475832. AWS Open Data. https://allen-brain-observatory.s3.amazonaws.com/dynamic-gating/raw-data/1187475832/
- Allen Institute. Allen Brain Observatory, Visual Behavior Neuropixels raw data, session 1044385384. AWS Open Data. https://allen-brain-observatory.s3.amazonaws.com/visual-behavior-neuropixels/raw-data/1044385384/
- Allen Institute. Allen Brain Observatory, Visual Coding Neuropixels raw data, session 715093703. AWS Open Data. https://allen-brain-observatory.s3.amazonaws.com/visual-coding-neuropixels/raw-data/715093703/
- Allen Institute for Neural Dynamics. AIND open data, raw electrophysiology sessions ecephys_682745_2023-08-17_14-40-40 (OpenScope), ecephys_741753_2024-08-07_11-33-59 (NP Ultra), ecephys_790025_2025-06-25_10-16-16 (Cell Type Lookup Table), ecephys_796263_2025-09-19_13-39-47 (Ephys Platform), ecephys_836656_2026-05-12_15-33-35 (Discovery Brain Wide Circuit Dynamics) and ecephys_890751_2026-12-17_10-46-28 (Discovery Neuromodulation). AWS Open Data, CC BY 4.0. https://registry.opendata.aws/allen-nd-open-data/
- Allen Institute for Neural Dynamics and International Brain Laboratory. AIND ephys compression benchmark data (the recordings of Buccino et al., 2023), folders aind-np1, aind-np2 and ibl-np1. AWS Open Data, CC BY 4.0. https://registry.opendata.aws/allen-nd-ephys-compression/
- Calvigioni, D., Fuzik, J., Le Merre, P., et al. (2026). Esr1+ hypothalamic-habenula neurons shape aversive states (Version 0.261121.1750) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000473/0.261121.1750
- Carcea, I., Caraballo, N. L., Marlin, B. J., et al. (2023). Oxytocin neurons enable social transmission of maternal behaviour (Version 0.230602.1643) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000114/0.230602.1643
- Christian, H. (2024). MVMNDA (Version draft) [Data set]. DANDI Archive. https://dandiarchive.org/dandiset/000876/draft
- Comrie, A. (2026). Comrie et al. (2024) Hippocampal representations of alternative possibilities are flexibly generated to meet cognitive demands (Version draft) [Data set]. DANDI Archive. https://dandiarchive.org/dandiset/001942/draft
- Coulter, M., and Frank, L. (2024). Closed-loop modulation of remote hippocampal representations with neurofeedback (Version 0.241218.2300) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.001280/0.241218.2300
- Gillespie, A., Astudillo Maya, D., Denovellis, E., et al. (2021). Hippocampal replay reflects specific past experiences rather than a plan for subsequent choice (Version 0.210914.1732) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000115/0.210914.1732
- Huszár, R., Zhang, Y., Blockus, H., and Buzsáki, G. (2026). Preconfigured dynamics in the hippocampus are guided by embryonic birthdate and rate of neurogenesis (Version 0.261113.1035) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000552/0.261113.1035
- International Brain Laboratory, Benson, B., Benson, J., et al. (2026). IBL - Brain Wide Map (Version 0.260309.1324) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000409/0.260309.1324
- Keyes, L., Mills, F., Lee, C. R., et al. (2026). Data supporting "Amygdalostriatal transition zone neurons encode sustained cue responses to guide defensive behaviors" (Version 0.261103.1719) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.001203/0.261103.1719
- Mohapatra, M., Leaman, K., Janssen, M. A., Baker, C., and van der Meer, M. (2026). Representation of predictable and unpredictable odor sequences in the mouse hippocampus (Version draft) [Data set]. DANDI Archive. https://dandiarchive.org/dandiset/001470/draft
- Neuropixels recordings in anesthetized rats (saline vs. LSD) with intracranial electrical stimulation (2026) (Version draft) [Data set]. DANDI Archive. https://dandiarchive.org/dandiset/001765/draft
- Petersen, P., and Buzsáki, G. (2026). Cooling of medial septum reveals theta phase lag coordination of hippocampal cell assemblies (Version 0.261115.0311) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000059/0.261115.0311
- Senzai, Y., Fernandez-Ruiz, A., and Buzsáki, G. (2025). Layer-specific physiological features and interlaminar interactions in the primary visual cortex of the mouse (Version 0.250624.0434) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000166/0.250624.0434
- Senzai, Y., Fernandez-Ruiz, A., and Buzsáki, G. (2026). Physiological properties and behavioral correlates of hippocampal granule cells and mossy cells (Version 0.261122.2143) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000003/0.261122.2143
- Tingley, D., McClain, K., Kaya, E., Carpenter, J., and Buzsáki, G. (2025). A metabolic function of the hippocampal sharp wave-ripple (Version 0.250624.0414) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000233/0.250624.0414
- Valero, M., Zutshi, I., Yoon, E., and Buzsáki, G. (2026). Probing subthreshold dynamics of hippocampal neurons by pulsed optogenetics (Version 0.261203.0131) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000568/0.261203.0131
- Watters, N., Gabel, J., and Jazayeri, M. (2026). Multi-object working memory in macaque frontal cortex (Version 0.261204.0247) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000620/0.261204.0247
- Windolf, C. (2026). Neuropixels pulsation datasets (Version 0.260827.1449) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.001290/0.260827.1449
- Xiao, W., Severson, K., Prevosto, V., and Wang, F. (2026). Data related to "Xiao, Severson, et al. (2026) Peri-head distance coding in the mouse brainstem" (Version 0.260821.2126) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.001687/0.260821.2126
- Ye, Z., Shaker, J., and Steinmetz, N. (2024). Neuropixels Ultra probe imposed motion dataset (Version 0.240731.0249) [Data set]. DANDI Archive. https://doi.org/10.48324/dandi.000957/0.240731.0249
