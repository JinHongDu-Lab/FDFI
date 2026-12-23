"""Rerun the simulation study in parallel, by method group.

This script runs the same design, seeds and inference as
``run_benchmark.py --rerun``, but splits the 50 seeds over worker processes.
It was used to update Figures 1, 2 and B.1 to fdfi 0.2.1, and FDFI and the
OT, EOT and FDFI times to fdfi 0.3.0 (``benchmark --families FDFI``, then
``merge --base``):

    python rerun_parallel.py benchmark --workers 50 --threads 4
    python rerun_parallel.py benchmark --baselines --workers 50 --threads 4
    python rerun_parallel.py runtime
    python rerun_parallel.py merge          # write results/ and the figures

``benchmark`` runs DFI-OT, DFI-EOT and FDFI (or those given with
``--families``); ``--baselines`` runs LOCO and CPI. ``runtime`` times OT, EOT
and FDFI only (or those given with ``--methods``); the LOCO, CPI, nLOCO, dLOCO
and SHAP timings do not call fdfi and are kept from
``results/runtime_results.csv``.
``merge`` replaces the rows of every group that was rerun. After a benchmark
run of only some ``--families``, give ``merge --base`` the feature results of
the run being updated (its ``rerun/parallel/feature_results.csv``): the new
rows replace its rows in place, so every method keeps the bootstrap seeds of
its summary, which depend on the position of its rows.

Worker processes share one GPU for flow training. The runtime study runs
sequentially and should be run on an otherwise idle machine, because it
records wall-clock times.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "rerun" / "parallel"
FDFI_RUNTIME_METHODS = ("OT", "EOT", "FDFI")
FDFI_FAMILIES = ("DFI-OT", "DFI-EOT", "FDFI")


def _limit_threads(threads):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)


def _benchmark_shard(shard, seeds, threads, baselines, families=FDFI_FAMILIES):
    """Run one method group for one subset of the 50-seed schedule."""
    _limit_threads(threads)
    sys.path.insert(0, str(HERE))
    import torch
    import simulation

    torch.set_num_threads(threads)
    if baselines:
        simulation.FDFI_FAMILIES = ()
    else:
        simulation.BASELINE_METHODS = ()
        simulation.FDFI_FAMILIES = tuple(families)
    simulation.run_runtime_experiment = lambda *a, **k: []

    def make_predictor(seed, n_estimators):
        # Fitted with the shard's threads; predicts serially (simulation._Forest).
        return simulation._Forest(
            n_estimators=n_estimators, max_depth=None, min_samples_leaf=5,
            random_state=seed, n_jobs=threads,
        )

    simulation._make_predictor = make_predictor
    settings = simulation.settings

    def shard_settings(mode):
        cfg = settings(mode)
        cfg["seed_schedule"] = [cfg["seed_schedule"][i] for i in seeds]
        cfg["repetitions"] = len(seeds)
        return cfg

    simulation.settings = shard_settings
    group = "baselines" if baselines else "benchmark"
    out = WORK / group / f"shard_{shard:02d}"
    out.mkdir(parents=True, exist_ok=True)
    simulation.run_experiment("fifty_seed", out, out, out)
    return shard


def run_benchmark(workers, threads, n_seeds, baselines, families=FDFI_FAMILIES):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    shards = [list(range(n_seeds))[i::workers] for i in range(workers)]
    shards = [s for s in shards if s]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(len(shards), mp_context=ctx) as pool:
        futures = [
            pool.submit(_benchmark_shard, i, s, threads, baselines, families)
            for i, s in enumerate(shards)
        ]
        for future in futures:
            print(f"shard {future.result()} done", flush=True)


def run_runtime(n_seeds, methods=FDFI_RUNTIME_METHODS):
    _limit_threads(1)
    sys.path.insert(0, str(HERE))
    import simulation

    simulation.RUNTIME_METHODS = tuple(methods)
    if n_seeds:
        simulation.D3_RUNTIME_REPETITIONS = n_seeds
    out = WORK / "runtime"
    out.mkdir(parents=True, exist_ok=True)
    simulation.run_runtime_experiment("d3", out, out, out)


def _replace_rows(saved, new, keys):
    """Replace the rows of the methods in ``new``, keeping the order of ``saved``."""
    import pandas as pd

    def index(frame):
        frame = frame[keys].copy()
        if "rho" in keys:
            frame["rho"] = frame["rho"].round(6)
        return pd.MultiIndex.from_frame(frame)

    rerun = saved["method"].isin(set(new["method"]))
    old_index, new_index = index(saved[rerun]), index(new)
    if (len(old_index) != len(new_index) or not new_index.is_unique
            or not old_index.isin(new_index).all()):
        raise SystemExit(
            f"the rerun rows of {', '.join(sorted(set(new['method'])))} do not "
            "match the saved rows one to one"
        )
    rows = pd.Series(range(len(new)), index=new_index)[old_index].to_numpy()
    merged = saved.copy()
    for column in saved.columns:
        if column in new.columns:
            merged.loc[rerun, column] = new[column].to_numpy()[rows]
    return merged


def merge(base=None):
    import pandas as pd

    def read(path):
        # Exact round trip, so that the rows kept are written unchanged.
        return pd.read_csv(path, float_precision="round_trip")

    sys.path.insert(0, str(HERE))
    import simulation
    from run_benchmark import plot

    results = HERE / "results"

    pattern = "shard_*/simulation_feature_results.csv"
    shard_files = sorted((WORK / "benchmark").glob(pattern))
    shard_files += sorted((WORK / "baselines").glob(pattern))
    if shard_files:
        features = pd.concat([read(f) for f in shard_files], ignore_index=True)
        shard_methods = set(features["method"])
        failed = features[features["status"] != "SUCCESS"]
        if len(failed):
            example = failed["error"].iloc[0]
            raise SystemExit(f"{len(failed)} failed rows, e.g. {example}")
        schedule = simulation.settings("fifty_seed")["seed_schedule"]
        index = {seed: i for i, seed in enumerate(schedule)}
        features["repetition"] = features["seed"].map(index)
        groups = (set(FDFI_FAMILIES), {"LOCO", "CPI"})
        partial = any(
            0 < len(group & set(features["method"])) < len(group) for group in groups
        )
        if base is not None:
            keys = ["sweep", "n", "rho", "seed", "method", "resampling_version", "feature"]
            features = _replace_rows(read(base), features, keys)
        elif partial:
            raise SystemExit(
                "only some methods of a group were rerun: give --base, the "
                "feature results of the run being updated"
            )
        features.to_csv(WORK / "feature_results.csv", index=False)
        summary = simulation.summarize(features, 2000)
        rerun = set(summary["method"]) & set(shard_methods)
        summary = summary[summary["method"].isin(rerun)]
        for version in ("cpi", "scpi"):
            path = results / f"simulation_benchmark_{version}.csv"
            saved = read(path)
            keep = summary["resampling_version"].isin(["baseline", version])
            merged = _replace_rows(
                saved, summary[keep], ["sweep", "n", "rho", "method", "resampling_version"]
            )
            merged.to_csv(path, index=False)
            print(f"wrote {path} (rerun: {', '.join(sorted(rerun))})")

    runtime_file = WORK / "runtime" / "simulation_runtime_results.csv"
    if runtime_file.exists():
        new = read(runtime_file)
        failed = new[new["status"] != "SUCCESS"]
        if len(failed):
            raise SystemExit(f"{len(failed)} failed runtime rows")
        path = results / "runtime_results.csv"
        saved = read(path)
        # Replace only the methods that were rerun.
        merged = _replace_rows(saved, new, ["n", "repetition", "method"])
        merged.to_csv(path, index=False)
        simulation.summarize_runtime(merged).to_csv(
            results / "runtime_summary.csv", index=False
        )
        print(f"wrote {path}")

    plot(results, HERE / "figures")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("benchmark", "runtime", "merge"))
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--baselines", action="store_true",
                        help="benchmark LOCO and CPI instead of the fdfi methods")
    parser.add_argument("--families", nargs="+", choices=FDFI_FAMILIES,
                        default=list(FDFI_FAMILIES),
                        help="fdfi methods run by benchmark (default: all three)")
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of seeds (default: 50 benchmark, 16 runtime)")
    parser.add_argument("--methods", nargs="+", choices=FDFI_RUNTIME_METHODS,
                        default=list(FDFI_RUNTIME_METHODS),
                        help="methods timed by runtime (default: OT EOT FDFI)")
    parser.add_argument("--base", type=Path, default=None,
                        help="merge: feature results of the run being updated, "
                             "needed after a run of only some --families")
    args = parser.parse_args()
    if args.step == "benchmark":
        run_benchmark(args.workers, args.threads, args.seeds or 50, args.baselines,
                      args.families)
    elif args.step == "runtime":
        run_runtime(args.seeds, args.methods)
    else:
        merge(args.base)


if __name__ == "__main__":
    main()
