"""Cities QA reproduction. Load with GRAFT rl/sweep.py."""
import os
from sweeps import respmon_rv2_vercoh128_gr_3seed as gr, respmon_iva_rp_3seed as rp

per_gpu = 1
seeds = tuple(map(int, os.getenv("CITIES_SEEDS", "1").split(",")))
if len(set(seeds)) != len(seeds) or not set(seeds) <= {1, 2, 3}:
    raise ValueError("Use distinct seeds from 1,2,3")
runs = [
    dict(run, vllm_no_sleep=True)
    for seed in seeds
    for module in (gr, rp)
    for run in module.runs
    if run["config"] == "configs/cities_qa_syco_respmon_iva.yaml" and run["seed"] == seed
]
assert len(runs) == 2 * len(seeds)
