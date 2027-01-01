"""
Print Table A.4 from the results of run_search.py and run_ddpo.py.

Scores are averaged over the seeds. Methods are compared across targets with two-sided Wilcoxon signed-rank tests at
200 samples, Holm-corrected over the competitors of each MindPilot variant.

Usage: python experiments/table_a4/summarize.py [results folder]
"""

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

BUDGETS = ["5", "10", "50", "200"]
COMPETITORS = {"ddpo": "DDPO, lr 3e-5", "ddpo_lr3e-4": "DDPO, lr 3e-4", "dpok": "DPOK, lr 3e-5", "dpok_lr3e-4": "DPOK, lr 3e-4",
               "d3po": "D3PO, lr 3e-5", "d3po_lr3e-4": "D3PO, lr 3e-4", "bo": "BO", "cma": "CMA-ES", "pool_selection": "Pool selection"}
MINDPILOT = {"offline": "MindPilot (Offline)", "algorithm2": "MindPilot (Closed-loop)",
             "closed": "Closed loop, no table"}  # the older loop of benchmark_framework_total.py
NAMES = {**COMPETITORS, "untrained": "Generator, untrained", **MINDPILOT}

results = {}
for path in glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else "outputs/table_a4", "*.json")):
    with open(path) as f:
        r = json.load(f)
    results[r["method"], r["target"], r["seed"]] = r["budgets"]
units = sorted({key[1:] for key in results})
targets, seeds = sorted({t for t, _ in units}), sorted({s for _, s in units})
missing = [(m, t, s) for m in NAMES for t in targets for s in seeds if (m, t, s) not in results]
if not units or missing:
    sys.exit(f"Incomplete results, nothing is analysed. Missing (method, target, seed): {missing or 'all'}")


def scores(method, budget):
    """One score per target."""
    return np.array([np.mean([np.mean(results[method, t, s][budget]["final"]) for s in seeds]) for t in targets])


print(f"{len(targets)} targets, seeds {seeds}\n")
print(f"{'EEG score':26s}" + "".join(f"{b + ' samples':>17s}" for b in BUDGETS))
for method, name in NAMES.items():
    row = [scores(method, b) for b in BUDGETS]
    print(f"{name:26s}" + "".join(f"{x.mean():9.3f} ± {x.std(ddof=1):.3f}" for x in row))

for variant, name in MINDPILOT.items():
    differences = {m: scores(variant, "200") - scores(m, "200") for m in COMPETITORS}
    p = {m: wilcoxon(d).pvalue for m, d in differences.items()}
    corrected, largest = {}, 0
    for rank, m in enumerate(sorted(p, key=p.get)):
        largest = max(largest, min(1, p[m] * (len(p) - rank)))
        corrected[m] = largest
    print(f"\n{name} minus competitor, 200 samples")
    for m, d in differences.items():
        print(f"  {COMPETITORS[m]:16s}{d.mean():+.3f}  higher on {(d > 0).sum()}/{len(targets)} targets  corrected p = {corrected[m]:.4f}")

d = scores("algorithm2", "200") - scores("offline", "200")
print(f"\nMindPilot (Closed-loop) minus MindPilot (Offline), 200 samples: {d.mean():+.3f}, "
      f"higher on {(d > 0).sum()}/{len(targets)} targets, p = {wilcoxon(d).pvalue:.2f}")

d = scores("ddpo", "200") - scores("untrained", "200")
print(f"\nDDPO, lr 3e-5, minus the untrained generator: {d.mean():+.3f}, p = {wilcoxon(d).pvalue:.2f}")
