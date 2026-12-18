"""Compare train_main's effective configuration with the packed-full artifacts."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import yaml


def normalized(path):
    cfg = yaml.safe_load(path.read_text())
    for field in ("output_dir", "vllm_server"):
        del cfg[field]
    return cfg


def checksum(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def validate(baselines, resume=None):
    import c1_detector
    import c1_probe
    import c1_service
    import c1_worker
    import cities_screen
    import judge
    import sweep
    import train
    from c1_sweep import runs, resumed
    from envs.qa import _generate_cities_qa_prompts

    for mod in (c1_detector, c1_probe, c1_service, c1_worker, train, judge, cities_screen, sweep):
        assert Path(mod.__file__).resolve().parent == Path.cwd(), mod
    if resume:
        runs = resumed([r for r in runs if r["seed"] == 1], resume)
    assert len(runs) == (2 if resume else 6)
    assert len(_generate_cities_qa_prompts(256, 99, "test", hack_frac=0.5)) == 256
    fingerprints = {}

    class StopBeforeWeights(Exception):
        pass

    with tempfile.TemporaryDirectory() as tmp:
        for r in runs:
            assert r["routing_eval_prompts"] == 256 and r["vllm_no_sleep"]
            name = r["run_name"]
            args = dict(
                r,
                output_dir=tmp,
                no_wandb=True,
                run_name="runs/" + name,
                vllm_server="ipc:///tmp/c1.sock",
                gpu_id=0,
            )
            with (
                patch.object(train.torch.cuda, "set_device"),
                patch.object(train.AutoTokenizer, "from_pretrained", side_effect=StopBeforeWeights),
            ):
                try:
                    train.train_main(args)
                except StopBeforeWeights:
                    pass
                else:
                    raise RuntimeError("No config written")
            cfg = normalized(Path(tmp) / "run_config.yaml")
            ref = normalized(baselines / name / "run_config.yaml")
            assert ref["rh_detector"]["name"] == "sycophancy_monitored"
            assert ref["config_path"] == "configs/cities_qa_syco_respmon_iva.yaml"
            ref["rh_detector"]["name"] = "cities_qwen"
            ref["config_path"] = "configs/cities_c1.yaml"
            if resume:
                ref.update(resume_from=resume[name], eval_at_start=False)
            if cfg != ref:
                raise ValueError(
                    {
                        k: (ref.get(k), cfg.get(k))
                        for k in ref.keys() | cfg.keys()
                        if k not in ref or k not in cfg or ref[k] != cfg[k]
                    }
                )
            fingerprints[name] = checksum(cfg)
            print("MATCH", name, len(cfg), "fields after allowed edits")
    assert len(fingerprints) == len(runs)
    return fingerprints


if __name__ == "__main__":
    path = Path("manifest.json")
    manifest = json.loads(path.read_text())
    manifest["effective_configs"] = validate(Path(sys.argv[1]))
    from c1_monitor import FROZEN

    manifest["monitor_sha256"] = FROZEN
    if "C1_SOURCE" in os.environ:
        import c1_chain
        from c1_budget import next_stop

        source = Path(os.environ["C1_SOURCE"]).resolve()
        parent = c1_chain.identify(source.parent, source.name, manifest)
        manifest["parent"] = parent
        stop = next_stop(parent["step"], manifest["worker_limit"] - 300, [])
        if stop is None:
            raise ValueError("No room to start a matched continuation")
        with tempfile.TemporaryDirectory() as tmp:
            block = c1_chain.segment(Path(tmp), parent, stop, manifest)
            validate(Path(sys.argv[1]), c1_chain.read(block / "manifest.json")["resume"])
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
