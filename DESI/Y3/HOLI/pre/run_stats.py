"""
Script to run a large batch of clustering measurements on an interactive GPU node.
To run on NERSC, use the following commands:
```bash
salloc -N 1 -C "gpu&hbm80g" -t 04:00:00 --gpus 4 --qos interactive --account desi_g
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main
# module unload desi-clustering
srun -n 4 python run_stats.py
```
"""
import os
from pathlib import Path
import functools

import numpy as np
from desipipe import setup_logging

from clustering_statistics import tools

setup_logging()

def run_stats(tracer='LRG', project='', version='holi-v3-altmtl', onthefly=None, imocks=[150], stats_dir=Path(os.getenv('SCRATCH')) / 'measurements', stats=['mesh2_spectrum'], weight='default-FKP', analysis='full_shape', regions=['NGC','SGC'], ibatch=None, postprocess=None, zranges=None, do_jackknife=False, **kwargs):
    # Everything inside this function will be executed on the compute nodes;
    # This function must be self-contained; and cannot rely on imports from the outer scope.
    import os
    import sys
    import functools
    from pathlib import Path
    import jax
    from jax import config
    config.update('jax_enable_x64', True)
    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'
    try: jax.distributed.initialize()
    except RuntimeError: print('Distributed environment already initialized')
    else: print('Initializing distributed environment')
    from clustering_statistics import tools, setup_logging, compute_stats_from_options, fill_fiducial_options, postprocess_stats_from_options
    setup_logging()

    cache = {}
    if zranges is None:
        raise ValueError('Please provide zranges.')
    for imock in imocks:
        for region in regions:
            mesh2_spectrum = {'cut': True if 'shape' in analysis else None, 
                              'auw': True if 'altmtl' in version and onthefly is None and 'shape' in analysis else None}
            window_mesh2_spectrum = {'cut': True if 'shape' in analysis else None}
            
            options = dict(catalog=dict(version=version, tracer=tracer, zrange=zranges, region=region, weight=weight, imock=imock), 
                           mesh2_spectrum=mesh2_spectrum, window_mesh2_spectrum=window_mesh2_spectrum,
                           particle2_correlation={'jackknife': {'nsplits': 60}} if do_jackknife else {},
                           window_mesh3_spectrum={'ibatch': ibatch} if isinstance(ibatch, tuple) else {'computed_batches': ibatch})
            options = fill_fiducial_options(options, analysis=analysis)
            
            for itracer in options['catalog']:
                options['catalog'][itracer]['zranges'] = zranges # override fiducial zranges 
                options['catalog'][itracer]['expand']  = {'parent_randoms_fn': tools.get_catalog_fn(kind='parent_randoms', version='data-dr2-v2', tracer=itracer, nran=options['catalog'][itracer]['nran']), 'from_data': ['Z', 'WEIGHT_SYS', 'FRAC_TLOBS_TILES']}
                if onthefly == 'complete':
                    options['catalog'][itracer]['complete'] = {}
                elif onthefly == 'reshuffle':
                    options['catalog'][itracer]['reshuffle'] = {'merged_data_fn': tools.get_catalog_fn(kind='data', **(options['catalog'][itracer] | dict(region='ALL')))}                
            
            get_stats_fn = functools.partial(tools.get_stats_fn, stats_dir=stats_dir, project=project, extra=onthefly if onthefly else '')
            compute_stats_from_options(stats, analysis=analysis, get_stats_fn=get_stats_fn, cache=cache, **options)

    # postprocess
    if postprocess:
        postprocess_options = dict(catalog=dict(version=version, tracer=tracer, zrange=zranges, weight=weight, imock=imocks[0]), imocks=imocks,
                                   combine_regions={'stats': stats}, mesh2_spectrum=mesh2_spectrum, window_mesh2_spectrum=window_mesh2_spectrum, particle2_correlation={'jackknife': {'nsplits': 60}} if do_jackknife else {})
        postprocess_stats_from_options(postprocess, analysis=analysis, get_stats_fn=get_stats_fn, **postprocess_options)


def postprocess_stats(tracer='LRG', analysis='full_shape', project='', version='holi-v3-altmtl', onthefly=None, imocks=[150], stats_dir=Path(os.getenv('SCRATCH')) / 'measurements', stats=['mesh2_spectrum'], weight='default-FKP', postprocess=['combine_regions'], zranges=None, do_jackknife=False, **kwargs):
    from clustering_statistics import postprocess_stats_from_options
    if zranges is None:
        zranges = tools.propose_fiducial('zranges', tracer, analysis=analysis)
    options = dict(catalog=dict(version=version, tracer=tracer, zrange=zranges, weight=weight, imock=imocks[0]), imocks=imocks, combine_regions={'stats': stats}, mesh2_spectrum={'cut': True, 'auw': True}, window_mesh2_spectrum={'cut': True}, particle2_correlation={'jackknife': {'nsplits': 60}} if do_jackknife else {})
    stats_dir_kws = dict(stats_dir=stats_dir, project=project)
    if onthefly == 'complete':
        get_stats_fn = functools.partial(tools.get_stats_fn, extra='complete', **stats_dir_kws)
    elif onthefly == 'reshuffle':
        get_stats_fn = functools.partial(tools.get_stats_fn, extra='reshuffle', **stats_dir_kws)
    else:
        get_stats_fn = functools.partial(tools.get_stats_fn, **stats_dir_kws)

    postprocess_stats_from_options(postprocess, analysis=analysis, get_stats_fn=get_stats_fn, **options)



if __name__ == '__main__':

    stats, postprocess = [], []
    version_default = 'holi-v4-altmtl'
    version_overrides = {'BGS_BRIGHT-21.35': 'holi-bgs-v2-altmtl', 'ELG_LOPnotqso': 'holi-v3-altmtl'}
    check_for_existing_measurements = True
    
    imocks2run = np.arange(5)
    # imocks2run = np.arange(1)
    # stats_dir  = Path(os.getenv('SCRATCH')) / 'cai-dr2-benchmarks'
    # if version == 'holi-v3-altmtl':
    #     # do not perform measurements on dubious mocks
    #     bad_imocks = np.loadtxt('../helper_scripts/dubious_holi-v3-altmtl.txt',dtype=int)
    #     imocks2run = imocks2run[~np.isin(imocks2run,bad_imocks)]
    # stats_dir  = tools.base_stats_dir
    stats_dir = Path(".")

    # run fiducial full_shape
    stats = ['particle2_correlation']
    do_jackknife = True
    postprocess = ['combine_regions']
    analysis = 'full_shape'
    project  = f'{analysis}/base'
    weight   = 'default-FKP'
    regions  = ['NGC', 'SGC']
    # tracers = ['BGS_BRIGHT-21.35', 'LRG', 'ELG_LOPnotqso', 'LRG+ELG_LOPnotqso', 'QSO']
    # tracer_zranges = {tracer: None for tracer in tracers} # use None to run the default ranges
    # tracer_zranges  = {'BGS_BRIGHT-21.35': [(0.1, 0.4)], 'LRG': [(0.6, 0.8)], 'ELG_LOPnotqso': [(1.1, 1.6)], 'LRG+ELG_LOPnotqso': [(0.8, 1.1)], 'QSO': [(0.8, 2.1)]} # 1 zrange per tracer for 5 mocks, corresponding to following RascalC runs
    # tracer_zranges  = {'BGS_BRIGHT-21.35': [(0.1, 0.4)], 'LRG': [(0.6, 0.8)], 'QSO': [(0.8, 2.1)]} # 1 zrange per tracer for 5 mocks, only those with existing sample covariances now, corresponding to following RascalC runs
    tracer_zranges  = {'ELG_LOPnotqso': [(1.1, 1.6)]} # ELG2 for 5 mocks (v3), corresponding to following RascalC runs
    max_mocks_per_batch = 1

    # onthefly = 'reshuffle'
    # onthefly = 'complete'
    onthefly = None

    for imock in imocks2run:
        for tracer, zranges in tracer_zranges.items():
            version = version_overrides.get(tracer, version_default)
            if zranges is None:
                if 'png' in analysis:
                    # do not compute measurements for overlapping redshifts
                    zranges = tools.propose_fiducial('zranges', tracer, analysis=analysis)[:1]
                else:
                    zranges = tools.propose_fiducial('zranges', tracer, analysis=analysis)
            imocks_tmp = [imock]
            if check_for_existing_measurements:
                # exists, missing = tools.checks_if_exists_and_readable(get_fn=functools.partial(tools.get_catalog_fn, tracer=tracer[0] if isinstance(tracer, (list, tuple)) else tracer,
                #                                                                             region='NGC', version=version), test_if_readable=False, imock=imocks_tmp)[:2]
                # imocks = exists[1]['imock']
                imocks = imocks_tmp
                rerun = []
                for zrange in zranges:
                    for kind in stats:
                        stats_kws = dict(kind=kind, stats_dir=Path(str(stats_dir).replace('global','dvs_ro')),
                                        tracer=tracer, region=regions[-1], weight=weight, zrange=zrange, version=version, project=project, 
                                        jackknife=dict(nsplits=60), extra=onthefly if onthefly else '')
                        rexists, missing, unreadable = tools.checks_if_exists_and_readable(get_fn=functools.partial(tools.get_stats_fn, **stats_kws), test_if_readable=True, imock=imocks_tmp)
                        rerun += [imock for imock in imocks if (imock in unreadable[1]['imock']) or (imock not in rexists[1]['imock'])]
                imocks = sorted(set(rerun))
            else:
                imocks = imocks_tmp
                
            run_stats_kws = dict(tracer=tracer, stats_dir=stats_dir, project=project, version=version, stats=stats, analysis=analysis, onthefly=onthefly, zranges=zranges, regions=regions, weight=weight, do_jackknife=do_jackknife, postprocess=postprocess)
            batch_imocks = np.array_split(imocks, max(len(imocks) // max_mocks_per_batch, 1)) if len(imocks) else []
            for _imocks in batch_imocks:
                run_stats(imocks=_imocks, **run_stats_kws)
            # if postprocess:
            #     postprocess_stats(imocks=imocks, **run_stats_kws)