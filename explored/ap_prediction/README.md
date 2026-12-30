# Scripts of "Ranks and prediction across channels"

The entries that these scripts belong to are in [../README.md](../README.md), and their results in [../results/ap_prediction](../results/ap_prediction). They were written for one-off use and are kept as a record. The code is dense, and the names of variables are short.

## Running them

1. Extract the segments of the recordings with `python -m elc.extract`. `paths.py` finds them.
2. Run `./build.sh`, which compiles the C files into `build/`. It needs a C compiler and libzstd.
3. Run a script from its own directory, for example `cd ranks_prediction && python tap.py ibl-cshl047-ap`. Scripts that take a number instead of a recording process every fourth recording, starting at that number (0 to 3). Output goes to the screen or to `build/out/`.

Besides the packages of the benchmark, some scripts need numba, scipy, PyTorch or muxpred. `cross_channel` and `ranks_grid` need the C library of deltazig.

The paths were changed from those of the original workspace. After that, the scripts were run on ibl-cshl047-ap or mohapatra-m509-ap only, on x86-64 Linux, and the ratios of the prototypes on them match those in the results to three decimals (the byte counts differ slightly with the version of libzstd). `pre.py`, `buz.py`, `buzent.py`, `buzspd.py`, `maps.py`, and `bench.py`, `summ.py` and `tables.py` in `ranks_grid` were not run again, because they need more data or builds. In `prediction_only_ratios.csv` and `spikes_ceiling.csv`, the names that start with odor-M509 are other sessions and probes of the mouse of mohapatra-m509-ap (DANDI 001470), which are not in the benchmark. The CSV files were collected from the original runs by hand-written code that is not included.

## cross_channel: prediction without ranks

- `xc.c`, `xc.py`: the prototype for the slot order of Neuropixels 1.0. `xc2.c`, `xc2.py`: the same for both slot orders, with NEON.
- `explore.py`: helpers and the first search for inputs.
- `fast.py`, `slow.py`: ratios on all 30 chunks, and on 6 chunks with more variants, pcodec 12 and muxpred. `np2.py`: the same for Neuropixels 2.0.
- `speed.py`, `sp2.py`: speeds.

## ranks_grid: ranks, and a step and an offset, in deltazig

- `bench.py`: ratios and speeds of builds of deltazig. They were made from commits d352752 (main), 818c2a8 (ranks) and f41b16f (grid), and `DZ_BUILDS` names the directory that holds them. `summ.py` summarizes.
- `gaps.py`: are the unused integers regularly spaced? `tables.py`: other codings of the tables of ranks.
- `ranks-margin.patch`: ranks only where they win by 3%, on 818c2a8.

## ranks_prediction: the prototype and its experiments

- `rp.c`, `rp.py`: the fifth version. `rp6.c`, `rp6.py`: the sixth. `residuals6.c`: the residuals of a stream of the sixth.
- `bench.py`: speeds of both versions and pcodec 12. `full.py`: ratios. `ab.py`: the sixth version with only the shared signal or only the noise groups. `st.py`: strength of the stripes, and distance to the entropy.
- `common.py`, `com.py`: loading of the 12 and of the 34 recordings.
- `tap.py`: greedy choice of inputs. `rank.py`: ranks before prediction. `dnl.py`: uneven codes. `ent.py`, `ent2.py`: statistics that follow the noise level. `noise.py`, `an1.py`: noise, its spectrum and correlations.
- `pre.py`: trained weights. `lms.py`: adaptive filter. `nn.py`: neural network. `spk.py`: spikes.
- `buz.py`, `buzent.py`, `buzspd.py`: other probes. `grp.py`: groups by noise level on other probes.
- `a1.py`, `a2.py`: what the fifth version leaves. `c1.py` to `c6.py`, `c3sz.py`: steps towards the shared signal and the noise groups.
- `cl.py`: what a linear predictor could still save after the sixth version. It is wrong for recordings where ranks are used, because it compares ranks with raw values. `sh.py`: signals per shank, and bad channels. `maps.py`: the channel maps that `sh.py` reads, from the NWB files on DANDI (`python maps.py ../build/out/maps1.json recording ...`).
