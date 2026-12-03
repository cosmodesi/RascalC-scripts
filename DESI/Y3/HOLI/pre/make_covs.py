# This script generates all covs

import os
from datetime import datetime
import asdf
import hashlib
from typing import Callable
import traceback
import numpy as np
from clustering_statistics.tools import get_stats_fn, read_clustering_catalog, propose_fiducial
from RascalC.raw_covariance_matrices import cat_raw_covariance_matrices, collect_raw_covariance_matrices
from RascalC import post_process_auto
from RascalC.utils import blank_function
from RascalC.cov_utils import export_cov_legendre, get_shot_noise_rescaling
from RascalC.combine_regions import combine_covs_legendre
from RascalC.lsstypes_utils.sample_cov_multipoles import sample_cov_multipoles_from_lsstypes_files

max_l = 4
nbin = 45 # radial bins for output cov
rmax = 180 # maximum output cov radius in Mpc/h

jackknife = 1
njack = 60 if jackknife else None
make_mock_cov = 1

skip_r_bins = 5
skip_l = 0

r_step = rmax // nbin
rmin_real = r_step * skip_r_bins

xilabel = "".join([str(i) for i in range(0, max_l+1, 2)])

# Settings for filenames
version_default = 'holi-v4-altmtl'
version_overrides = {'BGS_BRIGHT-21.35': 'holi-bgs-v2-altmtl', 'ELG_LOPnotqso': 'holi-v3-altmtl'}
mock_ids = np.arange(5)

stats_dir = '/dvs_ro/cfs/cdirs/desi/science/cai/desi-clustering/dr2/summary_statistics'

regs = ('SGC', 'NGC') # regions for filenames
reg_comb = "GCcomb"

tracers = ['LRG'] * 3 + ['ELG_LOPnotqso'] * 2 + ['BGS_BRIGHT-21.35', 'QSO', 'LRG+ELG_LOPnotqso']
zs = [(0.4, 0.6), (0.6, 0.8), (0.8, 1.1), (0.8, 1.1), (1.1, 1.6), (0.1, 0.4), (0.8, 2.1), (0.8, 1.1)]

# density_rescaling_tracers = ['ELG_LOPnotqso', 'QSO'] # number of galaxies/density is known to mismatch between mocks and data for these tracers, so we try to scale the shot-noise rescaling accordingly to correct for this
density_rescaling_tracers = ['QSO'] # running older ELG version, it shouldn't need density rescaling
if density_rescaling_tracers: data_version = 'data-dr2-v2' # version of the data to use for density rescaling.

hash_dict_file = "make_covs.hash_dict.asdf"
if os.path.isfile(hash_dict_file):
    # Load hash dictionary from file
    with asdf.open(hash_dict_file) as af:
        hash_dict = af["goal_deps_hashes"]
else:
    # Initialize hash dictionary as empty
    hash_dict = {}
# Hash dict keys are goal filenames, the elements are also dictionaries with dependencies/sources filenames as keys

# Set up logging
logfile = "make_covs.log.txt"

def print_and_log(s: object = "") -> None:
    print(s)
    print_log(s)
print_log = lambda l: os.system(f"echo \"{l}\" >> {logfile}")

print_and_log(datetime.now())
print_and_log(f"Executing {__file__}")

def my_make(goal: str, deps: list[str], recipe: Callable[[], None], force: bool = False, verbose: bool = False) -> None:
    need_make, current_dep_hashes = hash_check(goal, deps, force=force, verbose=verbose)
    if need_make:
        print_and_log(f"Making {goal} from {deps}")
        try:
            # make sure the directory exists
            goal_dir = os.path.dirname(goal)
            if goal_dir: os.makedirs(goal_dir, exist_ok=True) # creating empty directory throws an error
            # now can actually run
            recipe()
        except Exception as e:
            traceback.print_exc()
            print_and_log(f"{goal} not built: {e}")
            return
        hash_dict[goal] = current_dep_hashes # update the dependency hashes only if the make was successfully performed
        print_and_log()

def hash_check(goal: str, srcs: list[str], force: bool = False, verbose: bool = False) -> tuple[bool, dict]:
    # First output indicates whether we need to/should execute the recipe to make goal from srcs
    # Also returns the src hashes in the dictionary current_src_hashes
    current_src_hashes = {}
    for src in srcs:
        if not os.path.exists(src):
            if verbose: print_and_log(f"Can not make {goal} from {srcs}: {src} missing\n") # and next operations can be omitted
            return False, current_src_hashes
        current_src_hashes[src] = sha256sum(src)
    if not os.path.exists(goal) or force: return True, current_src_hashes # need to make if goal is missing or we are forcing, but hashes needed to be collected beforehand, also ensuring the existence of sources
    try:
        if set(current_src_hashes.values()) == set(hash_dict[goal].values()): # comparing to hashes of sources used to build the goal last, regardless of order and names. Collisions seem unlikely
            if verbose: print_and_log(f"{goal} uses the same {srcs} as previously, no need to make\n")
            return False, current_src_hashes
    except KeyError: pass # if hash dict is empty need to make, just proceed
    return True, current_src_hashes

def sha256sum(filename: str, buffer_size: int = 128*1024) -> str: # from https://stackoverflow.com/a/44873382
    h = hashlib.sha256()
    b = bytearray(buffer_size)
    mv = memoryview(b)
    with open(filename, 'rb', buffering=0) as f:
        while n := f.readinto(mv):
            h.update(mv[:n])
    return h.hexdigest()

# Make steps for making covs
for tracer, z_range in zip(tracers, zs):
    version = version_overrides.get(tracer, version_default)
    project_common = 'full_shape/split_randoms'
    tlabels = [tracer]
    z_min, z_max = z_range
    reg_results = {mock_id: [] for mock_id in mock_ids}
    if jackknife: reg_results_jack = {mock_id: [] for mock_id in mock_ids}
    if tracer in density_rescaling_tracers: reg_results_density_rescaled = {mock_id: [] for mock_id in mock_ids}
    for reg in regs:
        if make_mock_cov:
            # set the mock covariance matrix filename
            mock_cov_name = f"cov_txt/{version}/xi" + xilabel + "_" + "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_cov_sample.txt"
            if not os.path.isfile(mock_cov_name): # make the mock sample covariance matrix only if it doesn't already exist. even finding all the (existing) xi_filenames is rather slow
                stats_kws = dict(version=version, tracer=tracer, region=reg, zrange=z_range, stats_dir=stats_dir, project=project_common, kind='particle2_correlation', weight='default-FKP') # no jackknife
                xi_filenames = get_stats_fn(imock='*', **stats_kws) # dubious mocks excluded by renaming their dirs
                print_and_log(f"Found {len(xi_filenames)} realizations for {mock_cov_name}")
                my_make(mock_cov_name, [], lambda: sample_cov_multipoles_from_lsstypes_files([xi_filenames], mock_cov_name, max_l=max_l, r_step=r_step, r_max=rmax)) # empty dependencies should result in making this only if the destination file is missing; checking hashes of ~1000 mock files has been taking long

        if tracer in density_rescaling_tracers: # number of galaxies/density is known to mismatch between mocks and data for some tracers, so we try to scale the shot-noise rescaling accordingly to correct for this
            def make_density_rescaled_mock_cov(mock_cov_name: str, mock_cov_name_density_rescaled: str) -> None:
                catalog_options = dict(tracer=tracer, region=reg, zrange=z_range, weight="default-FKP")
                catalog_options = propose_fiducial(kind='catalog', tracer=tracer, zrange=z_range, analysis='full_shape') | catalog_options # fill missing options with proposed fiducial, but keep the existing ones
                mock_catalog = read_clustering_catalog(version=version, imock=mock_ids[0], kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                N_eff_mock = np.sum(mock_catalog["INDWEIGHT"])**2 / np.sum(mock_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                del mock_catalog # free up memory
                data_catalog = read_clustering_catalog(version=data_version, kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                N_eff_data = np.sum(data_catalog["INDWEIGHT"])**2 / np.sum(data_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                del data_catalog # free up memory
                ratio = N_eff_mock / N_eff_data
                print_and_log(f"{tracer} {z_range} {reg}: {N_eff_mock=}, {N_eff_data=}, mock/data {ratio=}")
                cov = np.loadtxt(mock_cov_name)
                cov *= ratio**2 # rescale the covariance by the square of the ratio of effective numbers. This should be right in the shot-noise dominated regime; in cosmic-variance dominated regime, the density has no effect
                np.savetxt(mock_cov_name_density_rescaled, cov, header=f"# generated from {mock_cov_name} by rescaling by the square of the mock/data {ratio=} of effective numbers")
            
            mock_cov_name_density_rescaled = f"cov_txt/{version}/xi" + xilabel + "_" + "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_cov_sample_density_rescaled.txt"
            my_make(mock_cov_name_density_rescaled, [mock_cov_name], lambda: make_density_rescaled_mock_cov(mock_cov_name, mock_cov_name_density_rescaled))

        for mock_id in mock_ids:
            outdir = os.path.join('outdirs', version, f"mock{mock_id}", "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}") # output file directory
            if not os.path.isdir(outdir): # try to find the dirs with suffixes and concatenate samples from them
                outdirs_w_suffixes = [outdir + "_" + str(i) for i in range(11)] # append suffixes
                outdirs_w_suffixes = [dirname for dirname in outdirs_w_suffixes if os.path.isdir(dirname)] # filter only existing dirs
                if len(outdirs_w_suffixes) == 0: continue # can't really do anything else
                cat_raw_covariance_matrices(nbin, f"l{max_l}", outdirs_w_suffixes, [None] * len(outdirs_w_suffixes), outdir, print_function=print_and_log) # concatenate subsamples
            
            raw_name = os.path.join(outdir, f"Raw_Covariance_Matrices_n{nbin}_l{max_l}.npz")
            if not os.path.isfile(raw_name): # run the raw matrix collection, which creates this file. Non-existing file breaks the logic in my_make()
                collect_raw_covariance_matrices(outdir, print_function=print_and_log)

            # Gaussian covariances

            results_name = post_process_auto(outdir, load_sample_cov=False, jackknife=False, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=blank_function, dry_run=True)["path"]
            reg_results[mock_id].append(results_name)

            cov_dir = f"cov_txt/{version}/mock{mock_id}"
            cov_name = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC_Gaussian.txt"

            # RascalC results depend on full output (most straightforwardly)
            my_make(results_name, [raw_name],
                    lambda: post_process_auto(outdir, load_sample_cov=False, jackknife=False, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=print_and_log))
            # Recipe: run post-processing; extra convergence check included by default

            # Individual cov file depends on RascalC results
            my_make(cov_name, [results_name], lambda: export_cov_legendre(results_name, max_l, cov_name))
            # Recipe: export cov

            # Jackknife post-processing
            if jackknife:
                results_name_jack = post_process_auto(outdir, load_sample_cov=False, jackknife=True, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=blank_function, dry_run=True)["path"]
                reg_results_jack[mock_id].append(results_name_jack)

                # RascalC results depend on full output (most straightforwardly)
                my_make(results_name_jack, [raw_name],
                        lambda: post_process_auto(outdir, load_sample_cov=False, jackknife=True, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=print_and_log))
                # Recipe: run post-processing; extra convergence check included by default

                cov_name_jack = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC.txt"
                # Individual cov file depends on RascalC results
                my_make(cov_name_jack, [results_name_jack], lambda: export_cov_legendre(results_name_jack, max_l, cov_name_jack))
                # Recipe: run convert cov

                if tracer in density_rescaling_tracers: # number of galaxies/density is known to mismatch between mocks and data for some tracers, so we try to scale the shot-noise rescaling accordingly to correct for this
                    results_name_density_rescaled = post_process_auto(outdir, out_dir=outdir+"/density_rescaled", load_sample_cov=False, jackknife=False, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=blank_function, dry_run=True)["path"]
                    reg_results_density_rescaled[mock_id].append(results_name_density_rescaled)
        
                    cov_name_density_rescaled = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC_density_rescaled.txt"

                    def post_process_density_rescaled(jackknife_results_name: str, outdir: str) -> None:
                        alpha = get_shot_noise_rescaling(jackknife_results_name) # jackknife shot-noise rescaling
                        catalog_options = dict(tracer=tracer, region=reg, zrange=z_range, weight="default-FKP")
                        catalog_options = propose_fiducial(kind='catalog', tracer=tracer, zrange=z_range, analysis='full_shape') | catalog_options # fill missing options with proposed fiducial, but keep the existing ones
                        mock_catalog = read_clustering_catalog(version=version, imock=mock_id, kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                        N_eff_mock = np.sum(mock_catalog["INDWEIGHT"])**2 / np.sum(mock_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                        del mock_catalog # free up memory
                        data_catalog = read_clustering_catalog(version=data_version, kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                        N_eff_data = np.sum(data_catalog["INDWEIGHT"])**2 / np.sum(data_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                        del data_catalog # free up memory
                        ratio = N_eff_mock / N_eff_data
                        print_and_log(f"{tracer} {z_range} {reg}: {N_eff_mock=}, {N_eff_data=}, mock/data {ratio=}")
                        alpha *= ratio # rescale the shot-noise rescaling by the ratio of effective numbers. Shot noise goes as 1/n or 1/N, so alpha_mock * N_eff_mock / N_eff_data should be  correct
                        post_process_auto(outdir, out_dir=outdir+"/density_rescaled", shot_noise_rescaling1=alpha, load_sample_cov=False, jackknife=False, skip_s_bins=skip_r_bins, skip_l=skip_l, print_function=print_and_log)
        
                    # RascalC results depend on full output (most straightforwardly), but now also on the jackknife results (via shot-noise rescaling)
                    my_make(results_name_density_rescaled, [raw_name, results_name_jack], lambda: post_process_density_rescaled(results_name_jack, outdir))
                    # Recipe: run post-processing; extra convergence check included by default
        
                    # Individual cov file depends on RascalC results
                    my_make(cov_name_density_rescaled, [results_name_density_rescaled], lambda: export_cov_legendre(results_name_density_rescaled, max_l, cov_name_density_rescaled))
                    # Recipe: export cov
    
    if make_mock_cov:
        # set the mock covariance matrix filename
        mock_cov_name = f"cov_txt/{version}/xi" + xilabel + "_" + "_".join(tlabels + [reg_comb]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_cov_sample.txt"
        if not os.path.exists(mock_cov_name): # make the mock sample covariance matrix only if it doesn't already exist. even finding all the (existing) xi_filenames is rather slow
            stats_kws = dict(version=version, tracer=tracer, region=reg_comb, zrange=z_range, stats_dir=stats_dir, project=project_common, kind='particle2_correlation', weight='default-FKP') # no jackknife
            xi_filenames = get_stats_fn(imock='*', **stats_kws) # dubious mocks excluded by renaming their dirs
            print_and_log(f"Found {len(xi_filenames)} realizations for {mock_cov_name}")
            my_make(mock_cov_name, [], lambda: sample_cov_multipoles_from_lsstypes_files([xi_filenames], mock_cov_name, max_l=max_l, r_step=r_step, r_max=rmax)) # empty dependencies should result in making this only if the destination file is missing; checking hashes of ~1000 mock files has been taking long

        if tracer in density_rescaling_tracers: # number of galaxies/density is known to mismatch between mocks and data for some tracers, so we try to scale the shot-noise rescaling accordingly to correct for this
            def make_density_rescaled_mock_cov(mock_cov_name: str, mock_cov_name_density_rescaled: str) -> None:
                catalog_options = dict(tracer=tracer, region='ALL', zrange=z_range, weight="default-FKP") # region='GCcomb' does not work here, instead region='ALL' should be ok
                catalog_options = propose_fiducial(kind='catalog', tracer=tracer, zrange=z_range, analysis='full_shape') | catalog_options # fill missing options with proposed fiducial, but keep the existing ones
                mock_catalog = read_clustering_catalog(version=version, imock=mock_ids[0], kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                N_eff_mock = np.sum(mock_catalog["INDWEIGHT"])**2 / np.sum(mock_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                del mock_catalog # free up memory
                data_catalog = read_clustering_catalog(version=data_version, kind='data', **catalog_options) # redshift cut already done since we provided zrange; INDWEIGHT multiplied by FKP due to weight="default-FKP"
                N_eff_data = np.sum(data_catalog["INDWEIGHT"])**2 / np.sum(data_catalog["INDWEIGHT"]**2) # probably better than just len(data_catalog) because insensitive to zero-weight objects and less sensitive to low-weight objects
                del data_catalog # free up memory
                ratio = N_eff_mock / N_eff_data
                print_and_log(f"{tracer} {z_range} {reg_comb}: {N_eff_mock=}, {N_eff_data=}, mock/data {ratio=}")
                cov = np.loadtxt(mock_cov_name)
                cov *= ratio**2 # rescale the covariance by the square of the ratio of effective numbers. This should be right in the shot-noise dominated regime; in cosmic-variance dominated regime, the density has no effect
                np.savetxt(mock_cov_name_density_rescaled, cov, header=f"# generated from {mock_cov_name} by rescaling by the square of mock/data {ratio=} of effective numbers")
            
            mock_cov_name_density_rescaled = f"cov_txt/{version}/xi" + xilabel + "_" + "_".join(tlabels + [reg_comb]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_cov_sample_density_rescaled.txt"
            my_make(mock_cov_name_density_rescaled, [mock_cov_name], lambda: make_density_rescaled_mock_cov(mock_cov_name, mock_cov_name_density_rescaled))

    for mock_id in mock_ids:
        # obtain the counts names
        reg_counts_names = [get_stats_fn(version=version, imock=mock_id, tracer=tracer, region=reg, zrange=z_range, stats_dir=stats_dir, project=project_common, kind='particle2_correlation', weight='default-FKP') for reg in regs] # no jackknife
        if any(not os.path.isfile(fn) for fn in reg_counts_names): reg_counts_names = [get_stats_fn(version=version, imock=mock_id, tracer=tracer, region=reg, zrange=z_range, stats_dir=".", project='full_shape/base', kind='particle2_correlation', weight='default-FKP', jackknife=dict(nsplits=njack)) for reg in regs] # fall back to local counts with jackknives
        cov_dir = f"cov_txt/{version}/mock{mock_id}" # reset the cov_dir name

        if len(reg_counts_names) == len(regs): # if we have pycorr files for all regions
            if len(reg_results[mock_id]) == len(regs): # if we have RascalC results for all regions
                # Combined Gaussian cov

                cov_name = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg_comb]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC_Gaussian.txt" # combined cov name

                # Comb cov depends on the region RascalC results
                my_make(cov_name, reg_results[mock_id], lambda: combine_covs_legendre(*reg_results[mock_id], *reg_counts_names, cov_name, max_l, r_step=r_step, skip_r_bins=skip_r_bins, print_function=print_and_log))
                # Recipe: run combine covs

            if jackknife and len(reg_results_jack[mock_id]) == len(regs): # if jackknife and we have RascalC jack results for all regions
                # Combined rescaled cov
                cov_name_jack = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg_comb]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC.txt" # combined cov name

                # Comb cov depends on the region RascalC results
                my_make(cov_name_jack, reg_results_jack[mock_id], lambda: combine_covs_legendre(*reg_results_jack[mock_id], *reg_counts_names, cov_name_jack, max_l, r_step=r_step, skip_r_bins=skip_r_bins, print_function=print_and_log))
                # Recipe: run combine covs
            
            if tracer in density_rescaling_tracers and len(reg_results_density_rescaled[mock_id]) == len(regs): # if we have RascalC density-rescaled results for all regions
                # Combined rescaled cov
                cov_name_density_rescaled = f"{cov_dir}/xi" + xilabel + "_" + "_".join(tlabels + [reg_comb]) + f"_z{z_min}-{z_max}_default_FKP_lin{r_step}_s{rmin_real}-{rmax}_cov_RascalC_density_rescaled.txt" # combined cov name

                # Comb cov depends on the region RascalC results
                my_make(cov_name_density_rescaled, reg_results_density_rescaled[mock_id], lambda: combine_covs_legendre(*reg_results_density_rescaled[mock_id], *reg_counts_names, cov_name_density_rescaled, max_l, r_step=r_step, skip_r_bins=skip_r_bins, print_function=print_and_log))
                # Recipe: run combine covs

# Save the updated hash dictionary
asdf.dump(dict(goal_deps_hashes=hash_dict), hash_dict_file)

print_and_log(datetime.now())
print_and_log("Finished execution.")
