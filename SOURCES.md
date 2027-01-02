# Sources of public raw extracellular recordings

This file lists where more raw recordings (AP band or wideband, sampled at 15 kHz or more, as acquired) can be found for the benchmark. It is a census made in December 2026 from a scan of DANDI and from searches of other repositories, so the counts are estimates and some entries have not been opened. Statements about a dataset come from its documentation or from the files that were opened during the census, and those that were not checked are marked. Recordings that are already in `datasets.toml` are not repeated here. Those in `heldout_datasets.toml` are kept unseen for a test of deltazig's encoder and must not be compressed before it. The same file names four labs that are left for a later test. For five of the six series in the benchmark whose values were changed before storage (the "Not as acquired" group, including the Allen Visual Coding files), `notebooks/not_as_acquired.ipynb` shows which software wrote the values and the evidence for each change. For the twenty AIND and Allen recordings whose codes were rescaled without merging any two of them (in the "Neuropixels 1.0 AP band, rescaled" and "Neuropixels 2.0, rescaled" groups), `notebooks/rescaled_codes.ipynb` shows the same.

## How many datasets exist

| Source | Datasets with raw high-rate data | Notes |
|---|---|---|
| DANDI | 96 dandisets with a candidate series (rate of 15 kHz or more, at least 2 channels); 43 int16 dandisets are not yet in the benchmark | From `scripts/scan_dandi.py`, results in `results/dandi_scan.csv` |
| AIND `aind-open-data` bucket | about 1,150 raw sessions | Six sessions are in the benchmark. In the streams that were opened, the values had been rescaled before storage (see the notes in `datasets.toml` and TODO.md). Excerpts of five more sessions (625749, 634568, 634569, 634571 and 595262) are in the benchmark from the AIND ephys compression benchmark data, which hold the values that Open Ephys wrote. |
| AIND ephys compression benchmark data (`aind-benchmark-data/ephys-compression`) | 16 recordings and 2 simulations | The recordings of Buccino et al. (2023), all 16 in the benchmark: four IBL Neuropixels 1.0 AP-band excerpts with the 10-bit codes, and four Neuropixels 1.0 AP-band and eight Neuropixels 2.0 single-shank excerpts from AIND with the values that Open Ephys wrote. Each is an uncompressed int16 file, so any segment can be read with a range request. The two MEArec files are simulated. |
| Allen `allen-brain-observatory` bucket | about 150 Visual Behavior Neuropixels and 65 Dynamic Gating raw sessions | The AP band of one session of each, and the LF band of two Visual Behavior sessions, are in the benchmark. In the AP-band files that were opened, the values are 10-bit codes in units of 0.195 µV, so consecutive values differ by about 12.02, and they were not re-referenced. The LF-band files of the benchmark, from these Visual Behavior sessions and three Visual Coding sessions, have a grid of the same kind with a step of about 24.04, truncated toward zero (`notebooks/rescaled_codes.ipynb`, section 6). Whether all sessions are stored in this way has not been checked. |
| IBL S3 (`ibl-brain-wide-map-public`) | 699 probe insertions in 459 sessions (29.5 TB as mtscomp) | Same recordings as DANDI 000409 |
| GIN (DOI archive) | 9 confirmed, estimate 14 to 20 | About 55 of 528 DOIs are invasive ephys |
| Zenodo | about 12 confirmed, estimate 25 to 50 | About 7% of 168 search hits |
| figshare (with UCL RDR and Janelia) | about 10 confirmed, estimate 15 to 35 | About 8% of search hits |
| Dryad | 3 confirmed, estimate 5 to 12 | Downloads need a login |
| EBRAINS | 1 to 3 | "Free access" often means spike-sorted data only |
| CRCNS and the Buzsaki databank | about 10 CRCNS datasets plus the databank (more than 1,000 sessions) | Need an account or a Globus login; probably overlaps DANDI in part (not checked) |
| OSF | 0 found | |
| Scientific Data descriptors | 6 confirmed and 3 borderline among 24 checked (35 to 45 exist) | Mostly hosted on GIN |

Outside DANDI, about 50 distinct datasets were identified after removing mirrors (Paulk human Neuropixels on Dryad and Zenodo, the Sharf organoids on Zenodo and Dryad, Brochier on GIN and EBRAINS, Horváth on GIN and Hugging Face, SPE-1 on CRCNS and Google Drive, IBL, Buzsaki). Assuming that keyword search finds 40% to 60% of them and that repositories not searched (Harvard Dataverse, Mendeley, ETH, Edmond, ScienceDB, DABI, lab web pages) hold 10 to 50 more, we estimate that there are about 70 to 180 such datasets outside DANDI, with about 3,000 to 6,000 recording sessions, most of them from AIND, Allen, IBL and the Buzsaki lab. Together with the 96 dandisets, the benchmark could draw on roughly 170 to 280 datasets.

## Access

- **Range requests.** Zenodo, figshare, OSF, the EBRAINS free buckets and the zip archives on `doi.gin.g-node.org` honor HTTP Range requests. Zenodo returns HTTP 429 after many small requests. figshare file URLs redirect to presigned S3 links that expire after about 10 seconds, so the link has to be requested again for each read. Files under `gin.g-node.org/.../raw/` ignore Range and send the whole file.
- **Zip archives.** The GIN DOI zips store their members uncompressed, so after the central directory is read, any byte of any member can be fetched. Zenodo and figshare zips mostly use deflate, so a member must be decompressed from its start. Zenodo 14363732 uses Deflate64, which Python's `zipfile` cannot read.
- **Logins.** Dryad (HTTP 401 for anonymous API downloads), CRCNS, the Buzsaki Globus endpoint, ScienceDB and kachery-cloud (SpikeForest recordings outside DANDI 000618) need an account. Licenses of such sources may forbid redistributing stored segments.
- **Archives without random access.** 7z and rar archives (Dryad hdr7sqvt1, Zenodo 8271239, figshare 11734446) and tar.gz files (Zenodo 1205233) would have to be downloaded whole or segments stored once.

## Readers the extractor would need

- Formats: SpikeGLX `.bin` and `.meta`, mtscomp `.cbin`, Open Ephys binary and `.continuous`, Blackrock `.ns5` and `.ns6` (NSx 2.1, 2.3 and 3.0), TDT tanks, Neuralynx `.ncs`, Intan `.rhd` and `.rhs`, Plexon `.plx` and NeuroExplorer `.nex`, NWB 1.0.6, NIX, 3Brain `.brw`, MaxWell and MCS HDF5, and zarr with WavPack.
- Containers: zip with ZIP64 (Range into stored members), uncompressed tar (index built from the 512-byte headers with Range reads), and nested zips.

## Candidates that add diversity

Grouped by what they would add. "Raw" was checked from file headers or documentation unless marked unverified.

**Primates and humans**

- TVSD (Papale et al. 2024), GIN 10.12751/g-node.hc7zlv: macaque V1, V4 and IT, 1024 channels of Utah arrays, Blackrock `.ns6` at 30 kHz (NSx 2.3 and 3.0), CC BY 4.0, 3.2 TB in stored zips.
- Chen et al. 2022, GIN 10.12751/g-node.i20kyh: macaque V1 and V4 resting state, 16 Utah arrays (1024 channels) on 8 Cerebus systems, `.ns6` at 30 kHz, CC BY 4.0.
- Brochier et al. 2018 reach to grasp, GIN 10.12751/g-node.f83565: macaque motor cortex, 96-channel Utah array, `.ns5` and `.ns6`. The header of monkey N reports a 250 Hz low-pass, which contradicts the paper, so its spectrum should be checked.
- Studeničová et al. 2026, GIN 10.12751/g-node.xg19b5: macaque and human V1, 2,477 NIX files (raw broadband inferred from file names, unverified).
- Paulk et al. 2022 human Neuropixels, Zenodo 5899237 (also Dryad and DANDI 000397): SpikeGLX AP at 30 kHz, CC0. One recording (Pt01, from DANDI) is in `datasets.toml`. The `*_aligned_0.bin` files are motion interpolated and not raw.
- Chung et al. 2022 human Neuropixels (UCSF), Dryad 10.7272/Q6ST7N3B: 8 participants, 283 GB, Dryad login.
- Human lateral occipital cortex, Utah arrays, figshare 28319411 (225 GB, deflate zips) and figshare 30311629 (19.5 GB, separate `.ns6` files, CC BY 4.0).
- O'Doherty and Sabes broadband (monkey Indy), Zenodo (for example 1302833): macaque M1, 96-channel Utah array, TDT at 24.4 kHz in NWB 1.0.6. The stored values lie on a grid of 0.305 µV steps, which suggests that the TDT floating-point samples were requantized when the files were written, so these values are probably not as acquired (the conversion code has not been traced).
- Schieber lab floating microelectrode arrays, Dryad 10.5061/dryad.cvdncjtfq: macaque, 512 channels across 8 areas, Ripple `.ns5`, Dryad login.

**Other Neuropixels probes and species**

- Steinmetz et al. 2021 imposed motion, figshare 10.6084/m9.figshare.14024495: mouse, Neuropixels 1.0 and 2.0 recorded at the same time, SpikeGLX, 195 GB, CC BY 4.0. The three Neuropixels 2.0 files are in `datasets.toml`, and so is the first of the three Neuropixels 1.0 files recorded beside them. The other two are not.
- UCL chronic Neuropixels 2.0, figshare 24411841: 86 tar files, 1.5 TB, CC BY-NC-SA 4.0. Six sessions, two from each of the three mice, are in `datasets.toml`. The probes are test-phase versions with a 14-bit converter. figshare answers HTTP 429 to several requests at once.
- Figshare 33416962 (head direction cells in head-fixed mice, chronic four-shank Neuropixels 2.0 according to the preprint): not usable here, because its five pickle files hold 17 GB in total for many sessions, too little for raw recordings, and the arrays at the start of the larger files belong to pandas tables and not to a raw signal.
- Stringer et al. 2019 eight probes, UCL RDR 10.5522/04/21828975: Neuropixels 1.0 `.cbin`, 1.6 TB in tar files, CC0. The file of the first probe in the one archive that was checked is named `ap_CAR.cbin`, so the recordings are probably common-average referenced. The data were not read.
- SpikeInterface training dataset, Zenodo 20726062: mouse MEC, Neuropixels 2.0 (NP2013) through Open Ephys, plus tetrodes, CC BY 4.0. The Neuropixels recording was measured and then left out of the benchmark on December 30, 2026, because its scale does not match its probe. The settings name a 12-bit four-shank probe (the record page calls it a single-shank probe), and the codes have the noise and the pattern of rare codes of 12-bit probes, but the values were stored with the step of a 14-bit probe (0.763 µV per code), so the stored voltages appear to be about four times too small. Open Ephys's Neuropixels plugin 0.6.4, which wrote the file, scales every Neuropixels 2.0 probe as a 14-bit probe. The codes themselves are intact. With the right scale, the stored integers would lie about four times further apart, so the compression ratios of the file as stored do not represent either kind of recording. Without it, the mean ratio of the group "Neuropixels 2.0, rescaled" is up to 2.5% lower, depending on the codec (2.16 instead of 2.21 for deltazig, 2.37 instead of 2.41 for pcodec at level 12), and the order of the five codecs with the highest means does not change. The evidence, and the results that were left out, are in `notebooks/open_ephys_np2_scale.ipynb`. This has not been confirmed with the authors of the dataset.
- Kremkow lab, Zenodo 6850116: mouse superior colliculus, Neuropixels 1.0 through Open Ephys, CC BY 4.0, 3.5 GB.
- Open Ephys Neuropixels on Zenodo: 15310703 (cerebellum with licking artifacts) and 14449576 (Neuropixels 2.0, band-pass filtered before storage, in `datasets.toml`).
- FINCHPIX, gin.g-node.org/Colorenz/FINCHPIX: zebra finch LMAN and Area X during song, Neuropixels 1.0, 7 birds, CC BY-NC-SA 4.0. One file may be truncated. The segment of bird o11y3 that was read holds the codes of the converter, but the server sends files only from the start and cut the download off, and the license does not allow commercial use, so the dataset is not in `datasets.toml`.
- Zebra finch sleep, gin.g-node.org/E4-Leblois/npx_sleep_2024: Neuropixels 1.0, CC BY 4.0.
- Neuroseeker 1440-channel CMOS probe, EBRAINS (search.kg.ebrains.eu/instances/73bb52d7-d217-4da1-98f8-d81e10063499): rat, about 134 GB per session.

**Other probes and acquisition systems**

- Horváth et al. 2021, GIN 10.12751/g-node.arf7ol: rat neocortex, 128-site silicon probe, Intan at 20 kHz, 110 NWB files, CC BY 4.0.
- Parkinsonian rat with deep brain stimulation, GIN 10.12751/g-node.lzvqb5: 40 kHz wideband in `.nex` files, with stimulation artifacts.
- Rat auditory cortex, GIN 10.12751/g-node.k9t4b5: TDT tanks, 1,181 blocks.
- ROSE rolled flexible probe, Zenodo 15498935: rat V1, 128-channel polymer probe, Intan `.rhd` at 20 kHz, CC BY 4.0.
- Kampff lab paired recordings (Neto et al. 2016; Marques-Smith et al. 2018) and the ultra-dense survey (255 sites at 5 µm), on public Google Drive folders, licenses not stated.
- Hippocampal sharp-wave ripple disruption, figshare+ 10.25452/figshare.plus.24161064: rat, Neuralynx `.ncs` at 32 kHz, CC BY 4.0.
- Locust antennal lobe (Pouzat), Zenodo 21589: 16-channel silicon probe at 15 kHz, CC0.
- Cane toad with flexible mesh electronics, Dryad 10.5061/dryad.np5hqc03s: Intan at 20 kHz, Dryad login.

**In vitro and high-density arrays**

- Sharf et al. 2022 human organoids, Zenodo 6578989: MaxOne (about 1,000 routed electrodes) at 20 kHz, and Neuropixels 1.0 at 30 kHz (SpikeGLX), CC0. One Neuropixels recording is in `datasets.toml`.
- CASCADE-MEA, Zenodo 19161615: rat cultures on MCS MEA2100 (24-bit), Cortical Labs CL1 and MaxOne organoids, CC BY 4.0.
- BioCam hippocampal-cortical slices, Zenodo 13284452 and 10620559, and 3Brain cultures, GIN 10.12751/g-node.9sypk7: 4,096 channels at 13.6 kHz (below the 15 kHz cut, but a distinct case of 12-bit data).
- Mouse retina with electrical stimulation, GIN 10.12751/g-node.0blveb: MCS CMOS-MEA `.cmcr`.

**Rejected**

- Recordings that are filtered or downsampled before storage: Yger et al. 2018 retina (Zenodo 1205233, high-pass at 100 Hz), Bougou et al. 2025 (EBRAINS, multi-unit activity above 750 Hz), Trumpis et al. 2019 (4 kHz), and Steinmetz's Phase 3 sample (UCL RDR 25232962), whose full file is common-average referenced.
- Neuropixels 1.0 files on DANDI whose values are not the codes of the converter: 000363 (one file read: the median across channels is 0 at 88% of the samples, and almost no power is left below 150 Hz, so the signal was filtered and re-referenced) and 001788 (two files read: the values are about 12 apart, as Open Ephys writes them).
- Datasets with only sorted spikes or derived data: UnitRefine (figshare 28282799), the zebra finch Neuropixels set on GIN (sq844j), and several Zenodo and figshare entries.
- Datasets whose stated raw files are missing: the linguistic single-neuron dataset (Scientific Data s41597-025-05839-3), whose OSF project 26sgq has no raw folder.
