# Lossless Policy Folding

Research code for *Lossless Policy Folding for Federated Graph Reinforcement Learning in IoT Edge Networks*, by Alpana Suman and Suddhendhu DasMahapatra.

Version **v1.0.0** implements affine actor folding, masked log-odds contrasts and incremental updates to admissible action sets. It includes independent numerical tests on generated actors. The original simulation and trained checkpoints are outside the scope of this release.

## What you can reproduce

| Analysis | Program or data |
| --- | --- |
| Exact fold and compact decoder | [export.py](artifact/export.py) |
| 32,767 four-action mask families | [study.py](artifact/study.py) |
| 1,023 mask updates, Table VIII | [updates.csv](artifact/results/updates.csv) |
| Precision and decision changes, Table IX and Fig. 7 | [cases.csv](artifact/results/cases.csv) |
| Single-actor CPU timing, Fig. 8 | [timing.csv](artifact/results/timing.csv) |
| Figures 5 and 6 and Table VI arithmetic | [Reported service summaries](artifact/reported.json) |
| Editable diagrams and plots | [drawio_figures.py](artifact/drawio_figures.py) |

For the ten-strategy example, the full export keeps ten score rows. The original masks use seven actions in one connected component, so six affine contrasts suffice for probabilities on those masks. The smaller representation can require extra work when the application needs a greedy decision.

Use a fresh output directory for each run.

## Quick check

The study ran on Windows 11 with Python 3.12.10, NumPy 2.3.5, threadpoolctl 3.6.0 and one OpenBLAS 0.3.30 thread. Run the commands below from the directory containing this README.

    python -m pip install -r requirements.txt
    python -B artifact/verify.py

The verifier recomputes the precision summaries, checks the update histogram, derives actor-level timing percentiles and checks rounding of the service equivalence slack from the reported endpoints. It also checks the export under a weighted parameter average and sequential mask updates. Use normal Python with assertions enabled.

## Rerun the independent tests

    python artifact/study.py --out rerun
    python artifact/export.py --out rerun

The numerical and timing tests use distinct seeds. For a faster numerical pass, add --skip-timing to the first command. Timings depend on hardware and process scheduling. The archived timings are retained in artifact/results/. The study refuses to overwrite its prior results. Use another new directory to repeat a run.

* study.py enumerates the 32,767 nonempty families of masks on four actions. It compares generated heads on 36,864 ordinary and 36,864 deliberately close inputs per representation and precision. It also measures projection and greedy selection across 40 actors. The FP16 condition stores coefficients at half precision and computes products in FP32.
* export.py contains the affine fold, forest decoder, in-memory NPZ round trip and incremental update. It checks all 1,023 single-mask additions to the nominal family plus a separate two-component example. Array indices are zero-based. The numbered example in Fig. 4 uses one-based labels.
* results/cases.csv stores 1,728 actor-by-mask summaries. Each record summarizes 256 paired evaluations. Inputs are shared across methods. The field n_gap_lt_2e4 counts source gaps below 0.0002.
* results/timing.csv stores 3,360 block means in ns per call. Each block contains 300 calls. Fig. 8 takes each actor's median across seven blocks, converts it to microseconds and summarizes the 40 actor medians. Percentiles use NumPy's linear convention.
* results/updates.csv records each ten-bit candidate mask, count of newly enabled actions, required coefficient rows and maximum reconstruction error. Bit j denotes action j.
* results/summary.json contains the run environment, test aggregates, graph enumeration, timing percentiles and the SHA-256 of the archived study script.
* reported.json contains the original manuscript's rounded service intervals and three strategy shares. The original simulator, raw traces and 320 trained hierarchical checkpoints are outside this archive. This code cannot rerun the claims for trained policies.

## Regenerate the figures

    python artifact/drawio_figures.py --out generated

This creates TNSM_Figures.drawio and eight individual diagram files in generated/pages/. The script reads the archived data by default. To use a complete rerun, add --results rerun. Plot limits are fixed for this manuscript. If a new machine gives wider ranges, expand the axis limits and tick positions in the generator before exporting. The generator checks the bounds to avoid hiding observations.

With draw.io Desktop installed, the following Windows command also writes cropped vector PDFs to generated/figures/. Export was tested with draw.io Desktop 31.4.5 and the fonts Arial and Times New Roman.

    python artifact/drawio_figures.py --out generated --drawio "C:\Program Files\draw.io\draw.io.exe"

Figures 1 through 4 are construction diagrams. Figure 2 uses 17 two-segment check marks. Figures 5 and 6 use reported.json. Figures 7 and 8 use cases.csv and timing.csv. Changing diagram labels by hand does not update the underlying data. Regeneration overwrites existing diagram files under the chosen output directory.
