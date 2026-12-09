### Python script to switch finished RascalC runs (DESI Y3 pre-recon, see run_covs.py) from the naive to the effective number of randoms (Michael Rashkovetskyi, 2026).
# Runs launched before `effective_no_def=True` was added to run_covs.py normalized the randoms by their simple count, N_ran, in the C++ code.
# With effective_no_def=True, N_ran is replaced by N_ran,eff = (sum w)^2 / sum(w^2), so each tracer's normalization norm = N_ran / N_data is multiplied by f = N_ran,eff / N_ran.
# In "legendre_projected" mode the C++ code also divides by RR counts that are themselves rescaled by 1/norm, which makes the raw covariance terms depend on the normalization as follows:
#   c2_{ij}    ~ norm_i * norm_j  (includes jackknife c2j)
#   c3_{i,jk}  ~ norm_i           (the first index, includes jackknife c3j)
#   c4_{ij,kl} ~ 1                (independent)
# so the terms can be switched without re-running the C++ code. The (jackknife-tuned) shot-noise rescaling and everything downstream are then recomputed by make_covs.py.
#
# For every selected run (and every existing outdir_N with a numeric suffix, which make_covs.py can concatenate) the script
#   1. rescales the Raw_Covariance_Matrices_*.npz files, renaming the originals with a numeric suffix (like run_covs.py does for the whole output directory);
#   2. renames the dependent results (post-processing results in the directory, cov_txt/ and lsstypes covariances including the combined-region ones) in the same way, so that make_covs.py rebuilds them from the rescaled terms;
#   3. appends a marker line to log.txt in the directory, which prevents repeated rescaling. Directories already run with -effective_norm are skipped.

import os, sys, re
from glob import glob
import numpy as np
import argparse

# Settings of the runs and the post-processing, must be kept in sync with run_covs.py and make_covs.py
version = 'data-dr2-v2.5'
regs = ('SGC', 'NGC')
reg_comb = "GCcomb"
tracers = ['BGS_BRIGHT-21.35'] + ['LRG'] * 3 + ['ELG_LOPnotqso'] * 2 + ['QSO', 'LRG+ELG_LOPnotqso'] # as in run_covs.py
zs = [(0.1, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.1), (0.8, 1.1), (1.1, 1.6), (0.8, 2.1), (0.8, 1.1)]
nrandoms_dict = {'LRG': 4, 'ELG_LOPnotqso': 5, 'LRG+ELG_LOPnotqso': 5, 'BGS_BRIGHT-21.35': 2, 'QSO': 4}
njack = 60
max_l = 4
nbin = 45 # make_covs.py
rmax = 180 # make_covs.py
skip_r_bins = 5 # make_covs.py
r_step = rmax // nbin
rmin_real = r_step * skip_r_bins
xilabel = "".join(str(i) for i in range(0, max_l + 1, 2))
max_backups = 10 # same as the number of directory suffixes tried in make_covs.py

LOG_NAME = "log.txt"
EFFECTIVE_FLAG = "-effective_norm" # appears in the C++ command line recorded in the log of runs that used the effective number
MARKER = "Rescaled covariance terms from the naive to the effective number of randoms"


def preserve(filename: str, max_num: int = max_backups) -> str | None: # same convention as in run_covs.py; returns the new name
    if not os.path.exists(filename): return None
    for i in range(max_num + 1):
        trial_name = filename + "_" + str(i)
        if not os.path.exists(trial_name):
            os.rename(filename, trial_name)
            print(f"Found existing {filename}, renamed into {trial_name}.")
            return trial_name
    raise RuntimeError(f"Could not back up {filename}, aborting.")


def term_factor(key: str, factors: list[float]) -> float:
    """Factor by which the raw covariance term (as named in the Raw_Covariance_Matrices npz) changes when the tracer normalizations are multiplied by `factors`."""
    name = key.removesuffix("_full")
    term, _, indices = name.partition("_")
    term = term.removesuffix("j") # jackknife terms scale in the same way
    if term == "c2": return factors[int(indices[0]) - 1] * factors[int(indices[1]) - 1]
    if term == "c3": return factors[int(indices[0]) - 1] # indices are "i,jk"
    if term == "c4": return 1.
    raise ValueError(f"Do not know how to rescale {key}; only the c2, c3 and c4 terms (also jackknife) of Legendre projected runs are supported")


def rescale_raw_file(filename: str, factors: list[float], dry_run: bool = False) -> None:
    with np.load(filename) as f:
        old = dict(f)
    new = {key: value * term_factor(key, factors) for key, value in old.items()} # fails before touching anything if there are unsupported terms
    if dry_run:
        print(f"Would rescale {filename}")
        return
    backup = preserve(filename)
    try: np.savez_compressed(filename, **new)
    except BaseException:
        if os.path.exists(filename): os.remove(filename) # incomplete file
        os.rename(backup, filename) # restore the original
        raise


def raw_files(dirname: str) -> list[str]:
    return sorted(glob(os.path.join(dirname, "Raw_Covariance_Matrices_*.npz"))) # backups end with a numeric suffix and are not matched


def already_effective(dirname: str, assume_naive: bool) -> str | None:
    "Reason why the directory must not be rescaled, None if it can be."
    logname = os.path.join(dirname, LOG_NAME)
    if not os.path.isfile(logname):
        if assume_naive: return None
        return f"no {LOG_NAME} to tell whether the run used the naive or the effective number (use --assume-naive if sure it was naive, e.g. for directories produced by concatenation)"
    with open(logname) as f: log = f.read()
    if MARKER in log: return "already rescaled by this script"
    if EFFECTIVE_FLAG in log: return f"the run used {EFFECTIVE_FLAG}"
    return None


def get_efficiency(tracer: str, z_range: tuple[float, float], reg: str) -> float:
    "N_ran,eff / N_ran of the randoms exactly as they were used in run_covs.py"
    from clustering_statistics.tools import read_clustering_catalog, propose_fiducial
    catalog_options = dict(version=version, tracer=tracer, region=reg, zrange=z_range, nran=nrandoms_dict[tracer], concatenate=True, weight="default-FKP")
    catalog_options = propose_fiducial(kind='catalog', tracer=tracer, zrange=z_range, analysis='protected') | catalog_options
    data_catalog = read_clustering_catalog(kind='data', **catalog_options) # data first, like in run_covs.py, since it may affect the randoms (combined tracer)
    del data_catalog
    weights = np.asarray(read_clustering_catalog(kind='randoms', **catalog_options)["INDWEIGHT"], dtype=np.float64)
    n_eff = np.sum(weights)**2 / np.sum(weights**2)
    print(f"N_randoms: naive={len(weights)}, effective={n_eff}")
    return n_eff / len(weights)


def downstream_files(tracer: str, z_range: tuple[float, float], reg: str) -> list[str]:
    "Region and combined-region covariance files made by make_covs.py"
    from clustering_statistics.tools import get_stats_fn
    z_min, z_max = z_range
    files = []
    for r in (reg, reg_comb):
        base = f"cov_txt/{version}/xi{xilabel}_{tracer}_{r}_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC"
        files += [base + "_Gaussian.txt", base + ".txt"]
        files.append(str(get_stats_fn(version=version, tracer=tracer, region=r, zrange=z_range, stats_dir='.', project='bao/rascalc', kind='covariance_particle2_correlation', weight='default-FKP')))
    return files


def results_files(dirname: str) -> list[str]:
    "Post-processing results inside the output directory, same names as make_covs.py gets"
    from RascalC import post_process_auto
    names = []
    for jackknife in (False, True):
        try: names.append(post_process_auto(dirname, load_sample_cov=False, jackknife=jackknife, skip_s_bins=skip_r_bins, print_function=lambda s: None, dry_run=True)["path"])
        except Exception as e: print(f"WARNING: could not determine the results filename (jackknife={jackknife}) in {dirname}: {e}")
    return names


def process_run(id: int, args: argparse.Namespace) -> None:
    reg = "NGC" if id % 2 else "SGC"
    tracer = tracers[id // 2]
    z_range = tuple(zs[id // 2])
    z_min, z_max = z_range
    print(f"=== Task {id}: {tracer}, z {z_min}-{z_max}, {reg} ===")

    outdir = os.path.join("outdirs", version, f"{tracer}_{reg}_z{z_min}-{z_max}")
    dirs = [d for d in [outdir] + [outdir + "_" + str(i) for i in range(max_backups + 1)] if os.path.isdir(d)]
    todo = []
    for d in dirs:
        if (reason := already_effective(d, args.assume_naive)): print(f"Skipping {d}: {reason}.")
        else: todo.append(d)
    if not todo:
        print("Nothing to do.")
        return

    factors = args.efficiency if args.efficiency else [get_efficiency(tracer, z_range, reg)] # single tracer here
    print(f"Normalization factors (N_eff/N) per tracer: {factors}")
    if not all(0 < f <= 1 + 1e-9 for f in factors): raise ValueError(f"Unexpected efficiencies {factors}: must be in (0, 1]")

    converted = []
    for d in todo:
        if not raw_files(d) and os.path.isdir(os.path.join(d, "CovMatricesAll")):
            if args.dry_run: print(f"Would collect the raw covariance matrices in {d} first.")
            else:
                from RascalC.raw_covariance_matrices import collect_raw_covariance_matrices
                collect_raw_covariance_matrices(d) # unfinished runs are skipped by default checks
        files = raw_files(d)
        if not files:
            print(f"WARNING: no raw covariance matrices in {d} (run not finished?), skipping it.")
            continue
        for filename in files: rescale_raw_file(filename, factors, args.dry_run)
        if not args.dry_run:
            with open(os.path.join(d, LOG_NAME), "a") as f: f.write(f"{MARKER}: normalization factors {factors}\n")
        converted.append(d)

    if not converted: return
    # Preserve everything that depends on the changed terms, so that make_covs.py rebuilds it from the rescaled ones
    dependent = [name for d in converted for name in results_files(d)] + downstream_files(tracer, z_range, reg)
    for name in dependent:
        if args.dry_run:
            if os.path.exists(name): print(f"Would preserve {name}")
        else: preserve(name)
    if not args.dry_run: print("Done; run make_covs.py to rebuild the results and covariances from the rescaled terms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Switch finished DESI Y3 pre-recon RascalC runs from the naive to the effective number of randoms by rescaling the raw covariance terms")
    parser.add_argument("ids", type=int, nargs="*", help="numbers of the runs, as in run_covs.py task array (encode tracer, redshift bin and region)")
    parser.add_argument("--all", action="store_true", help="process all runs")
    parser.add_argument("-n", "--dry-run", action="store_true", help="only report what would be done (still reads the catalogs)")
    parser.add_argument("--assume-naive", action="store_true", help=f"also process directories without {LOG_NAME} (e.g. produced by concatenation), assuming they have the naive number of randoms")
    parser.add_argument("--efficiency", type=float, nargs="+", help="N_eff/N of the randoms (one number per tracer) to use instead of computing them from the catalogs")
    args = parser.parse_args()

    ids = list(range(2 * len(tracers))) if args.all else args.ids
    if not ids: parser.error("select runs with ids or --all")
    if bad := [i for i in ids if not 0 <= i < 2 * len(tracers)]: parser.error(f"ids out of range: {bad}")
    for id in ids: process_run(id, args)
