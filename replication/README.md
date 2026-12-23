# Replication materials for "fdfi: Disentangled Feature Importance in Python"


This folder contains the software and the replication materials for all
computational results in the manuscript.

## 1. Folder structure

```
replication/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── environment.yml
├── fdfi-0.3.0.tar.gz
├── case_study/
│   ├── case_studies.py
│   ├── data/
│   │   ├── sens50_processed_dataset.csv
│   │   ├── feature_group.csv
│   │   └── CTG.xls
│   ├── outputs/
│   │   ├── case1_feature_scores.csv
│   │   ├── case1_group_results_X.csv
│   │   ├── case2_feature_results.csv
│   │   └── case2_group_results.csv
│   └── figures/
│       ├── case1_group_importance.pdf
│       ├── fig3_ctg_correlation_heatmap.pdf
│       ├── fig4_ctg_diagnostics.pdf
│       ├── fig5_ctg_global_importance.pdf
│       ├── fig6_ctg_confidence_intervals.pdf
│       └── fig7_ctg_per_sample_summary.pdf
└── simulation/
    ├── run_benchmark.py
    ├── rerun_parallel.py
    ├── simulation.py
    ├── simulation_plot.py
    ├── results/
    │   ├── simulation_benchmark_cpi.csv
    │   ├── simulation_benchmark_scpi.csv
    │   ├── runtime_results.csv
    │   └── runtime_summary.csv
    └── figures/
        ├── fig1_benchmark_cpi.pdf
        ├── fig2_runtime.pdf
        └── figB1_benchmark_scpi.pdf
```

**Top level**

- `fdfi-0.3.0.tar.gz`: source code of fdfi 0.3.0, the version described in
  the manuscript and used by these scripts. The simulation results in
  `simulation/results/` were computed with fdfi 0.2.1, except those of FDFI
  and the times of OT, EOT and FDFI, computed with 0.3.0; version 0.3.0
  changes the inference interface, not the benchmark calculations, and gives
  the same numbers.
- `requirements.txt`: the Python packages and versions of the replication
  environment.
- `requirements-lock.txt`: the complete list of installed packages, including
  indirect dependencies, from the Linux environment used for the reruns
  (`pip freeze`; the `torch` wheel is the CUDA build).
- `environment.yml`: the same environment for conda.

**`case_study/`**

- `case_studies.py`: replication script for both case studies. Case study 1
  (Section 4) applies the EOT explainer to the HIV sens50 data. Case study 2
  (Section 5) applies the Flow explainer to the CTG data.
- `data/sens50_processed_dataset.csv`, `data/feature_group.csv`: data for Case
  study 1, the HIV-1 sens50 neutralization data of Magaret et al. (2019, PLoS
  Computational Biology 15(4), e1006952), as processed by Du, Roeder, and
  Wasserman (2025, arXiv:2507.00260), with the biological feature groups.
- `data/CTG.xls`: data for Case study 2, the Cardiotocography data of Campos and
  Bernardes (2000) from the UCI Machine Learning Repository
  (doi:10.24432/C51S4N), licensed under CC BY 4.0.
- `outputs/`: tables written by `case_studies.py`: per-feature scores and
  group results for Case study 1, and feature and group results for Case
  study 2.
- `figures/`: figures produced by `case_studies.py`. Files `fig3_*` to `fig7_*`
  are Figures 3–7 in the manuscript. `case1_group_importance.pdf` is a
  supplementary plot for Case study 1 and is not shown in the manuscript.

**`simulation/`**

- `run_benchmark.py`: main script. It draws Figures 1, 2 and B.1 from the saved
  results, or reruns the simulations.
- `rerun_parallel.py`: reruns the simulations with the same design, seeds and
  inference as `run_benchmark.py --rerun`, but spreads the seeds over parallel
  worker processes (Section 3.3).
- `simulation.py`: data-generating processes, competing methods and
  performance measures.
- `simulation_plot.py`: plotting functions.
- `results/simulation_benchmark_cpi.csv`, `results/simulation_benchmark_scpi.csv`:
  benchmark summaries over 50 seeds (Figures 1 and B.1), computed with fdfi 0.2.1
  (FDFI with 0.3.0) by `rerun_parallel.py`. Their `mean_runtime_seconds`
  columns are wall-clock times of worker processes sharing one machine and its
  GPU, and are not used in the manuscript (Figure 2 comes from the runtime
  study). The FDFI times, from fdfi 0.3.0, cover flow training and one
  cross-fitted call that gives both averagings, and are repeated in the cpi
  and scpi rows; the DFI-OT and DFI-EOT times, from fdfi 0.2.1, cover one
  averaging each.
- `results/runtime_results.csv`, `results/runtime_summary.csv`: evaluation
  times over 16 repetitions (Figure 2). The OT, EOT and FDFI times were
  measured with fdfi 0.3.0 on the same machine as the other methods; the times
  of LOCO, CPI, nLOCO, dLOCO and SHAP, which do not call fdfi, are from the
  earlier run.
- `figures/`: Figures 1, 2 and B.1 as reported in the manuscript.

## 2. Installation

The replication environment uses Python 3.13.18. Run the following commands in
this folder.

With pip (requires an existing Python 3.13 installation):

```bash
python3.13 -m venv .venv            # Windows: py -3.13 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```


With conda:

```bash
conda env create -f environment.yml
conda activate fdfi-replication
```

Both files pin the same package versions. The path `./fdfi-0.3.0.tar.gz` in
`requirements.txt` is relative, so the command must be run in this folder.
Installing the bundled source archive needs internet access to download its
build tool (setuptools). To reproduce the Linux environment exactly, install
`requirements-lock.txt` instead of `requirements.txt`.

Read explainer output with methods such as `results.get_phi_X()` and
`results.get_se_X()`. For inference, use `ci.get_score()`, `ci.get_ci()`
(the lower and upper bounds), `ci.get_pvalue()` and `ci.get_ranking()`.
Both result classes also provide `summary_frame()` for a pandas table.

## 3. Replication

All reported results were computed on one Linux machine with dual Intel Xeon
Platinum 8580 CPUs (240 logical cores), 1 TB of RAM, and an NVIDIA RTX PRO 6000
Blackwell Workstation Edition GPU. The case studies, the benchmark results of
FDFI, and the times of OT, EOT and FDFI were computed in the environment of
`requirements-lock.txt` (Python 3.13.18, fdfi 0.3.0). The other benchmark
results (LOCO, CPI, DFI-OT and DFI-EOT) and times (LOCO, CPI, nLOCO, dLOCO and
SHAP) are from earlier runs with Python 3.10.19. A rerun of all benchmark
settings with two seeds in the current environment gave the same results for
these four methods up to rounding. Rerun results may differ slightly from the
reported ones in numerical values because of differences in hardware.

### 3.1 Case studies (Sections 4 and 5)

The script locates its data and output folders relative to itself, so it can
be run from any folder:

```bash
python case_study/case_studies.py
```

The flow in Case study 2 is trained on the CPU, as for the reported results,
even when a GPU is available; training on a GPU gives slightly different
values. To use a GPU, set `CUDA_VISIBLE_DEVICES` before running the script.

All numerical results are printed to the console. The figures are saved in
`case_study/figures/` and the tables in `case_study/outputs/`.

On this machine, Case study 1 (HIV sens50) took about 12 minutes and Case
study 2 (CTG) about 3 minutes; on a laptop CPU the script takes about one
hour.

The script reads all data from `case_study/data/` and needs no internet
connection.

### 3.2 Simulation (Section 3.5 and Appendix B)

Run the following commands in `simulation/`:

```bash
cd simulation
python run_benchmark.py                     # Figures 1, 2 and B.1 from results/
python run_benchmark.py --rerun             # rerun both simulations
python run_benchmark.py --rerun benchmark   # rerun Figures 1 and B.1 only
python run_benchmark.py --rerun runtime     # rerun Figure 2 only
```

The commands work as follows.

- `python run_benchmark.py` reads the saved results in `results/` and draws
  Figures 1, 2 and B.1 in `figures/`. This is the quick way to check the
  simulation figures without rerunning the simulations.
- `python run_benchmark.py --rerun benchmark` repeats the benchmark of
  Appendix B.1–B.2 with 50 seeds and draws Figures 1 and B.1.
- `python run_benchmark.py --rerun runtime` repeats the runtime study of
  Appendix B.3 with 16 repetitions and draws Figure 2.
- `python run_benchmark.py --rerun` runs both studies.
- `--seeds N` reruns with the first `N` seeds instead of 50 (benchmark) or 16
  (runtime), for example `python run_benchmark.py --rerun --seeds 1` to check
  the setup. Rerun results and figures are written to `rerun/`, in separate
  folders per seed count (for example `rerun/results_1seeds/`), so a check run
  does not interfere with a full run.
- Without a GPU, the flow of FDFI is trained on the CPU, which is much slower.

**Platform.** The simulated covariates are drawn with NumPy's
`multivariate_normal`, whose draws depend on the linear-algebra library that
NumPy uses. With the versions in `requirements-lock.txt`, Linux x86-64, the
platform of the reported results, draws the same covariates, so reruns there
match the reported results up to the small hardware differences noted above.
On other platforms, such as macOS on Apple silicon, the same seeds give
different covariates, and the rerun results agree with the reported ones only
within Monte Carlo error.

**Approximate running times.** On the machine described above, FDFI flow
matching used the GPU and the other methods used the CPUs. The running times
are roughly estimated as follows:

| Command | Reproduces | Approximate time |
|---|---|---|
| `python run_benchmark.py` | Figures 1, 2, and B.1 from saved results | A few seconds |
| `python run_benchmark.py --rerun benchmark` | Figures 1 and B.1 | About 40 hours |
| `python run_benchmark.py --rerun runtime` | Figure 2 | About 50 hours |
| `python run_benchmark.py --rerun` | Figures 1, 2, and B.1 | About 90 hours |

### 3.3 Parallel rerun of the simulations

`run_benchmark.py --rerun` runs the seeds one after another. On a machine with
many cores, `rerun_parallel.py` gives the same results in a few hours by
running the seeds in parallel worker processes, which share one GPU for flow
training. It was used to compute the results in `results/` with fdfi 0.2.1,
and those of FDFI and the OT, EOT and FDFI times with fdfi 0.3.0
(`benchmark --families FDFI` and `runtime`, then `merge`):

```bash
cd simulation
python rerun_parallel.py benchmark --workers 50 --threads 4              # DFI-OT, DFI-EOT, FDFI
python rerun_parallel.py benchmark --baselines --workers 50 --threads 4  # LOCO, CPI
python rerun_parallel.py runtime    # OT, EOT and FDFI times for Figure 2
python rerun_parallel.py merge      # update results/ and draw Figures 1, 2 and B.1
```

- `--workers` sets the number of worker processes and `--threads` the number
  of CPU threads of each worker. Each worker runs the full design for its share
  of the 50 seeds.
- `benchmark` runs only the fdfi methods given with `--families`, if any
  (e.g. `--families FDFI`).
- `runtime` runs sequentially, as in `run_benchmark.py`, because it records
  wall-clock times. Run it on an otherwise idle machine. It times only OT, EOT
  and FDFI, or the methods given with `--methods` (e.g. `--methods OT EOT`);
  the times of the other methods are kept from `results/runtime_results.csv`.
  On another machine, use `python run_benchmark.py --rerun runtime` instead,
  which times all methods; otherwise Figure 2 mixes times from two machines.
- `merge` replaces the rows of every method that was rerun in `results/` and
  keeps the other rows. It needs all 50 seeds of the benchmark.
- Intermediate results are written to `rerun/parallel/`, which holds one
  selection of `--families` and one of `--methods`. Before running another
  selection, run `merge` and move that folder away.

On the machine described above, with 50 workers of 4 threads, the benchmark took
about 3.5 hours for DFI-OT, DFI-EOT and FDFI (about 1.5 hours for FDFI alone)
and about 45 minutes for LOCO and CPI. The runtime step took about 3 hours.
