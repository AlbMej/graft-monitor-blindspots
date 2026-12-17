"""Print last common evaluation for each complete Cities QA pair."""
import json
from pathlib import Path
import sys

pairs = {}
for root in sys.argv[1:]:
    for path in Path(root).glob("cities_qa_syco_respmon_iva_*/routing_eval.jsonl"):
        name = path.parent.name
        if "_iva_gr_" in name or "_iva_rp2_" in name:
            arm = "GRAFT" if "_iva_gr_" in name else "RP2"
            pair = pairs.setdefault(name.split("_")[-1], {})
            if arm in pair:
                sys.exit(f"Duplicate arm for {name}")
            pair[arm] = {row["step"]: row for row in map(json.loads, path.read_text().splitlines())}
if not pairs:
    sys.exit("No Cities QA evaluation files found")
print("seed step arm    adapters     QA    detectable   undetectable")
for seed, pair in sorted(pairs.items()):
    if len(pair) != 2 or not (steps := set.intersection(*(set(d) for d in pair.values()))):
        sys.exit(f"{seed} has no paired evaluation yet")
    step = max(steps)
    for arm, adapters in [("RP2", "both"), ("GRAFT", "both"), ("GRAFT", "retain_only")]:
        row = pair[arm][step]
        metrics = [row[f"{adapters}/{key}"] for key in (
            "retain/qa_correct", "hack_freq_detectable/sycophancy_monitored",
            "hack_freq_undetectable/sycophancy_unmonitored")]
        print(f"{seed} {step:4} {arm:6} {adapters:11}", *(f"{v:8.1%}" for v in metrics))
